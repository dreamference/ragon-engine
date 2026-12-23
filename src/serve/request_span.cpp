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

bool hex_id(const std::string& s) {
  return s.find_first_not_of("0123456789abcdef") == std::string::npos && s.find_first_not_of('0') != std::string::npos;
}

// A random ID of 8 * words hex digits, never all zero.
std::string random_id(int words) {
  thread_local std::random_device random;
  std::string id;
  do {
    id.clear();
    for (int w = 0; w < words; ++w)
      for (uint32_t v = random(), i = 0; i < 8; ++i, v >>= 4) id += "0123456789abcdef"[v & 15];
  } while (!hex_id(id));
  return id;
}

std::string framed(const std::string& json) {
  const uint32_t n = static_cast<uint32_t>(json.size());
  const char head[4] = {char(n >> 24), char(n >> 16), char(n >> 8), char(n)};
  return std::string(head, 4) + json;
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
  bool write(const std::string& bytes) {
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
  bool write(const std::string& bytes) {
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

RequestSpan::RequestSpan(SpanRecords records, const std::optional<TraceParent>& parent)
    : records_(std::move(records)), trace_id_(parent ? parent->trace_id : random_id(4)), span_id_(random_id(2)) {
  if (parent) parent_id_ = parent->span_id;
}

void RequestSpan::failed(const std::string& code) {
  if (outcome_) return;
  const bool memory = code == "host_memory_low", context = code == "context_length_exceeded";
  outcome_ = memory || context ? "refused" : "error";
  error_kind_ = context                                 ? "invalid_request"
                : memory || code == "kv_pool_exhausted" ? "resource_exhausted"
                                                        : "internal";
}

void RequestSpan::close(bool delivered) {
  if (closed_) return;
  closed_ = true;
  if (!outcome_ && !admitted_) {  // answered before the scheduler: a 4xx
    outcome_ = "refused";
    error_kind_ = "invalid_request";
  }
  const auto ns = [](auto d) {
    return std::to_string(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()));
  };
  std::string r = R"({"schema_version":1,"ts":)" + ns(started_.time_since_epoch()) +
                  R"(,"component":"engine","operation":"engine.request","trace_id":")" + trace_id_ + R"(","span_id":")" +
                  span_id_ + "\"";
  if (!parent_id_.empty()) r += R"(,"parent_span_id":")" + parent_id_ + "\"";
  r += std::string(R"(,"outcome":")") + (outcome_ ? outcome_ : delivered ? "ok" : "cancelled") + "\"";
  if (error_kind_) r += std::string(R"(,"error_kind":")") + error_kind_ + "\"";
  r += R"(,"duration_ns":)" + ns(std::chrono::steady_clock::now() - clock_);
  if (tokens_) r += R"(,"count":)" + std::to_string(*tokens_);
  records_(r + "}");
}

struct SpanSender::State {
  std::string endpoint;
  std::mutex mu;
  std::condition_variable changed;
  std::deque<std::string> queue;  // framed
  size_t bytes = 0;               // of the queue and the record being sent
  bool sending = false, closed = false;
  long full = 0, unavailable = 0;  // drops the writer has not been told of

  // What was dropped since the last report, as the frame the writer counts it from; empty when nothing was.
  static std::string report(long full, long unavailable) {
    std::string counts;
    if (full) counts += "\"queue_full\":" + std::to_string(full);
    if (unavailable) counts += (counts.empty() ? "" : ",") + ("\"unavailable\":" + std::to_string(unavailable));
    return counts.empty() ? "" : framed("{\"dropped\":{" + counts + "}}");
  }

  // Sends the drop counts and `record`. A connection the writer closed since (it was restarted) is replaced once.
  bool deliver(Wire& wire, std::chrono::steady_clock::time_point& retry_at, const std::string& record) {
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (!wire.is_open()) {
        const auto now = std::chrono::steady_clock::now();
        if (now < retry_at) return false;
        retry_at = now + kRetry;
        if (!wire.open(endpoint)) return false;
      }
      long f, u;
      {
        std::lock_guard<std::mutex> l(mu);
        f = std::exchange(full, 0);
        u = std::exchange(unavailable, 0);
      }
      const std::string drops = report(f, u);
      if (drops.empty() || wire.write(drops)) {
        if (wire.write(record)) return true;
      } else {
        std::lock_guard<std::mutex> l(mu);
        full += f;
        unavailable += u;
      }
      wire.close();  // part of a frame may be out: only a new connection starts at a boundary
      if (attempt == 0) retry_at = {};
    }
    return false;
  }

  void run() {
    Wire wire;
    std::chrono::steady_clock::time_point retry_at{};
    std::unique_lock<std::mutex> l(mu);
    for (;;) {
      changed.wait(l, [&] { return closed || !queue.empty(); });
      if (queue.empty()) return;
      const std::string record = std::move(queue.front());
      queue.pop_front();
      sending = true;
      l.unlock();
      const bool sent = deliver(wire, retry_at, record);
      l.lock();
      sending = false;
      bytes -= record.size();
      if (!sent) unavailable += 1;
      changed.notify_all();
    }
  }
};

SpanSender::SpanSender(const std::string& endpoint) : state_(std::make_shared<State>()) {
#ifdef _WIN32
  const size_t longest = 256;  // a pipe's name
#else
  const size_t longest = sizeof(sockaddr_un{}.sun_path) - 1;
#endif
  if (endpoint.empty() || endpoint.size() > longest)
    throw std::invalid_argument("--telemetry takes the telemetry writer's local endpoint, a path of 1 to " +
                                std::to_string(longest) + " bytes");
  state_->endpoint = endpoint;
  std::thread([s = state_] { s->run(); }).detach();
}

SpanSender::~SpanSender() {
  std::unique_lock<std::mutex> l(state_->mu);
  state_->closed = true;
  state_->changed.notify_all();
  state_->changed.wait_for(l, kRetry, [&] { return state_->queue.empty() && !state_->sending; });
}

void SpanSender::send(const std::string& record) {
  std::string frame = framed(record);
  std::lock_guard<std::mutex> l(state_->mu);
  if (state_->queue.size() >= kQueueRecords || state_->bytes + frame.size() > kQueueBytes) {
    state_->full += 1;
    return;
  }
  state_->bytes += frame.size();
  state_->queue.push_back(std::move(frame));
  state_->changed.notify_all();
}

}  // namespace ragon::serve
