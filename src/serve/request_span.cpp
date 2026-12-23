#include "serve/request_span.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ragon::serve {
namespace {

constexpr size_t kQueueRecords = 256, kQueueBytes = 64 << 10;  // one producer's share at the writer
constexpr auto kRetry = std::chrono::seconds(1);  // an absent writer is left alone this long
constexpr int kStalledMs = 1000;                  // a writer that takes nothing for this long is given up
constexpr auto kFinish = std::chrono::seconds(1);  // what the last records get to go out

bool hex_id(std::string_view s) {
  return s.find_first_not_of("0123456789abcdef") == s.npos && s.find_first_not_of('0') != s.npos;
}

// Fills `id` with random hex digits, never all zero.
template <size_t N>
void random_id(char (&id)[N]) {
  thread_local std::random_device random;
  do {
    for (size_t at = 0; at + 1 < N;)
      for (uint32_t v = random(), i = 0; i < 8; ++i, v >>= 4) id[at++] = "0123456789abcdef"[v & 15];
  } while (!hex_id(id));
}

constexpr size_t kHead = 4;  // a frame: its JSON's length, big-endian, and the JSON

// Fills in the head of a frame of `size` bytes.
void set_head(char* frame, size_t size) {
  for (size_t i = 0, n = size - kHead; i < kHead; ++i) frame[i] = char(n >> (24 - 8 * i));
}

// The connection to the writer; the sending thread's only.
class Wire {
 public:
  ~Wire() { close(); }

#ifdef _WIN32
  bool open(const std::string& endpoint) {
    // The writer reads this account from the connection; it may identify it, never act as it.
    for (int attempt = 0; attempt < 2; ++attempt) {
      h_ = CreateFileA(endpoint.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                       SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
      if (h_ != INVALID_HANDLE_VALUE) return true;
      if (GetLastError() != ERROR_PIPE_BUSY || !WaitNamedPipeA(endpoint.c_str(), kStalledMs)) return false;
    }
    return false;
  }
  bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
  bool write(std::string_view bytes) {
    for (size_t at = 0; at < bytes.size();) {
      DWORD n = 0;
      if (!WriteFile(h_, bytes.data() + at, static_cast<DWORD>(bytes.size() - at), &n, nullptr)) return false;
      at += n;
    }
    return true;
  }
  void close() {
    if (is_open()) CloseHandle(h_);
    h_ = INVALID_HANDLE_VALUE;
  }

 private:
  HANDLE h_ = INVALID_HANDLE_VALUE;
#else
  bool open(const std::string& endpoint) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd_ < 0) return false;
    const timeval stalled{kStalledMs / 1000, 0};
    setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &stalled, sizeof stalled);  // connect waits no longer either
#ifdef SO_NOSIGPIPE
    const int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    sockaddr_un to{};
    to.sun_family = AF_UNIX;
    std::memcpy(to.sun_path, endpoint.data(), endpoint.size());  // SpanSender checked the length
    if (::connect(fd_, reinterpret_cast<const sockaddr*>(&to), sizeof to) == 0) return true;
    close();
    return false;
  }
  bool is_open() const { return fd_ >= 0; }
  bool write(std::string_view bytes) {
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    for (size_t at = 0; at < bytes.size();) {
      const ssize_t n = ::send(fd_, bytes.data() + at, bytes.size() - at, flags);
      if (n <= 0) return false;
      at += static_cast<size_t>(n);
    }
    return true;
  }
  void close() {
    if (is_open()) ::close(fd_);
    fd_ = -1;
  }

 private:
  int fd_ = -1;
#endif
};

}  // namespace

std::optional<TraceParent> parse_traceparent(const std::string& header) {
  if (header.size() != 55 || header.compare(0, 3, "00-") != 0 || header[35] != '-' || header[52] != '-')
    return std::nullopt;
  TraceParent p{header.substr(3, 32), header.substr(36, 16), false};
  const std::string flags = header.substr(53);
  if (!hex_id(p.trace_id) || !hex_id(p.span_id) || flags.find_first_not_of("0123456789abcdef") != std::string::npos)
    return std::nullopt;
  p.sampled = std::stoi(flags, nullptr, 16) & 1;
  return p;
}

bool local_pipe_name(std::string_view endpoint) {
  constexpr std::string_view pipes = R"(\\.\pipe\)";
  constexpr std::string_view alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  if (endpoint.size() <= pipes.size() || endpoint.size() > 256 || endpoint.substr(0, pipes.size()) != pipes) return false;
  const std::string_view name = endpoint.substr(pipes.size());
  return alnum.find(name[0]) != alnum.npos &&
         std::all_of(name.begin(), name.end(), [&](char c) { return alnum.find(c) != alnum.npos || c == '.' || c == '-' || c == '_'; });
}

struct RequestSpan::Failure {
  const char *outcome, *kind;
};

namespace {
constexpr RequestSpan::Failure kRefused{"refused", "invalid_request"}, kNoMemory{"refused", "resource_exhausted"},
    kPoolFull{"error", "resource_exhausted"}, kInternal{"error", "internal"};
}  // namespace

RequestSpan::RequestSpan(SpanRecords records, const std::optional<TraceParent>& parent) : records_(std::move(records)) {
  random_id(span_id_);
  if (parent) {
    parent->trace_id.copy(trace_id_, sizeof trace_id_ - 1);
    parent->span_id.copy(parent_id_, sizeof parent_id_ - 1);
  } else {
    random_id(trace_id_);
  }
}

void RequestSpan::failed(std::string_view code) noexcept {
  const Failure* none = nullptr;
  failure_.compare_exchange_strong(none, code == "context_length_exceeded" ? &kRefused
                                         : code == "host_memory_low"       ? &kNoMemory
                                         : code == "kv_pool_exhausted"     ? &kPoolFull
                                                                           : &kInternal);
}

void RequestSpan::close(bool delivered) noexcept {
  if (closed_) return;
  closed_ = true;
  const Failure* failure = failure_;
  if (!failure && !admitted_) failure = &kRefused;  // answered before the scheduler: a 4xx
  const auto ns = [](auto d) {
    return std::max<long long>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
  };
  const int tokens = tokens_;
  // Every part has a longest form, 440 bytes together, so the record needs no allocation that could fail.
  char r[512];
  size_t n = 0;
  const auto add = [&](const char* format, auto... values) {
    n += static_cast<size_t>(std::snprintf(r + n, sizeof r - n, format, values...));
  };
  add(R"({"schema_version":1,"ts":%lld,"component":"engine","operation":"engine.request","trace_id":"%s","span_id":"%s")",
      ns(started_.time_since_epoch()), trace_id_, span_id_);
  if (*parent_id_) add(R"(,"parent_span_id":"%s")", parent_id_);
  add(R"(,"outcome":"%s")", failure ? failure->outcome : delivered ? "ok" : "cancelled");
  if (failure) add(R"(,"error_kind":"%s")", failure->kind);
  add(R"(,"duration_ns":%lld)", ns(std::chrono::steady_clock::now() - clock_));
  if (!failure && delivered && tokens >= 0) add(R"(,"count":%d)", tokens);
  add("%s", "}");
  try {
    records_(std::string_view(r, n));
  } catch (...) {
  }
}

struct SpanSender::State {
  std::string endpoint;
  // Drops the writer has not been told of. Outside the lock: a record is also dropped because the lock was taken.
  std::atomic<long> full{0}, unavailable{0};
  std::mutex mu;
  std::condition_variable changed;
  std::deque<std::string> queue;  // frames
  size_t bytes = 0;               // of the queue and the frame being sent
  bool closed = false, done = false;
  std::chrono::steady_clock::time_point end;  // of the wait for the thread, once closed

  // Tells the writer what was dropped since it was last told, if anything was. Like everything on the sending thread
  // it allocates nothing: a failure there would end the server.
  bool report(Wire& wire) {
    const long f = full.exchange(0), u = unavailable.exchange(0);
    if (!f && !u) return true;
    char frame[96];
    char* const json = frame + kHead;
    const size_t room = sizeof frame - kHead;
    const int n = !u   ? std::snprintf(json, room, R"({"dropped":{"queue_full":%ld}})", f)
                  : !f ? std::snprintf(json, room, R"({"dropped":{"unavailable":%ld}})", u)
                       : std::snprintf(json, room, R"({"dropped":{"queue_full":%ld,"unavailable":%ld}})", f, u);
    const size_t size = kHead + static_cast<size_t>(n);
    set_head(frame, size);
    if (wire.write({frame, size})) return true;
    full += f;
    unavailable += u;
    return false;
  }

  // Sends the drop counts and `frame` (empty: the counts alone). A connection the writer closed since (it was
  // restarted) is replaced once.
  bool deliver(Wire& wire, std::chrono::steady_clock::time_point& retry_at, std::string_view frame) {
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (!wire.is_open()) {
        const auto now = std::chrono::steady_clock::now();
        if (now < retry_at) return false;
        retry_at = now + kRetry;
        if (!wire.open(endpoint)) return false;
      }
      if (report(wire) && wire.write(frame)) return true;
      wire.close();  // part of a frame may be out: only a new connection starts at a boundary
      if (attempt == 0) retry_at = {};
    }
    return false;
  }

  void run() noexcept {
    Wire wire;
    std::chrono::steady_clock::time_point retry_at{};
    std::unique_lock<std::mutex> l(mu);
    for (;;) {
      changed.wait(l, [&] { return closed || !queue.empty(); });
      if (queue.empty()) break;
      std::string frame = std::move(queue.front());
      queue.pop_front();
      l.unlock();
      if (!deliver(wire, retry_at, frame)) unavailable += 1;
      const size_t size = frame.size();
      frame = {};  // freed outside the lock
      l.lock();
      bytes -= size;
    }
    l.unlock();
    if (full || unavailable) deliver(wire, retry_at, {});
    l.lock();
    done = true;
    changed.notify_all();
  }
};

SpanSender::SpanSender(const std::string& endpoint) : state_(std::make_shared<State>()) {
#ifdef _WIN32
  if (!local_pipe_name(endpoint))
    throw std::invalid_argument(R"(--telemetry takes the telemetry writer's local pipe, \\.\pipe\NAME)");
#else
  const size_t longest = sizeof(sockaddr_un{}.sun_path) - 1;
  if (endpoint.empty() || endpoint.size() > longest)
    throw std::invalid_argument("--telemetry takes the telemetry writer's local socket, a path of 1 to " +
                                std::to_string(longest) + " bytes");
#endif
  state_->endpoint = endpoint;
  std::thread([s = state_] { s->run(); }).detach();
}

void SpanSender::finish() noexcept {
  std::unique_lock<std::mutex> l(state_->mu);
  if (!state_->closed) state_->end = std::chrono::steady_clock::now() + kFinish;
  state_->closed = true;
  state_->changed.notify_all();
  state_->changed.wait_until(l, state_->end, [&] { return state_->done; });
}

void SpanSender::send(std::string_view record) noexcept {
  State& s = *state_;
  try {
    std::string frame(kHead, '\0');
    frame += record;
    const size_t size = frame.size();
    set_head(frame.data(), size);
    std::unique_lock<std::mutex> l(s.mu, std::try_to_lock);
    if (l && !s.closed && s.queue.size() < kQueueRecords && s.bytes + size <= kQueueBytes) {
      s.queue.push_back(std::move(frame));
      s.bytes += size;
      l.unlock();
      s.changed.notify_all();
      return;
    }
  } catch (...) {
  }
  s.full += 1;
}

}  // namespace ragon::serve
