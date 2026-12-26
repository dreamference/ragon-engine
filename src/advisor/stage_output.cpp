#include "advisor/stage_output.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <utility>

#include "advisor/last_words.hpp"

namespace ragon::advisor {
namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t kPage = 4096;

}  // namespace

ReaderView reader_view(const std::ostream& out) {
  if (&out != &std::cout && &out != &std::cerr) return {};
#ifdef _WIN32
  const HANDLE file = GetStdHandle(&out == &std::cout ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE);
  if (GetFileType(file) != FILE_TYPE_PIPE) return {};
  return {nullptr, [] { return size_t{1}; }};
#else
  const int fd = &out == &std::cout ? STDOUT_FILENO : STDERR_FILENO;
  struct stat s {};
  if (::fstat(fd, &s) != 0 || !S_ISFIFO(s.st_mode)) return {};
#ifdef __linux__
  return {[fd] {
            int n = 0;
            return ::ioctl(fd, FIONREAD, &n) == 0 ? size_t(n) : size_t{0};
          },
          nullptr};
#else
  return {nullptr, [fd] {  // a pipe that poll calls writable takes PIPE_BUF bytes at once, 512 on macOS
            pollfd p{fd, POLLOUT, 0};
            return ::poll(&p, 1, 0) == 1 ? size_t{512} : size_t{1};
          }};
#endif
#endif
}

AnswerStream::AnswerStream(std::ostream& out, std::function<void()> give_up, StreamLimits limits, ReaderView view)
    : out_(out), give_up_(std::move(give_up)), limits_(limits), view_(std::move(view)),
      size_(limits.bytes), ring_(new char[size_]) {
#ifdef SIGPIPE
  // A caller that is gone is a failed write on every system, not a signal that ends the program before it can say so.
  std::signal(SIGPIPE, SIG_IGN);
#endif
  writer_ = std::thread([this] { write(); });
  watcher_ = std::thread([this] { watch(); });
}

AnswerStream::~AnswerStream() {
  finish();
  writer_.join();
  watcher_.join();
}

void AnswerStream::token(uint32_t id) {
  if (line(std::to_string(id))) return;
  std::lock_guard lock(mu_);
  throw std::runtime_error(lost_ ? "the caller does not read the answer" : "nobody reads the answer any more");
}

bool AnswerStream::line(std::string_view text) { return put(text, true); }
bool AnswerStream::offer(std::string_view text) noexcept { return put(text, false); }

bool AnswerStream::put(std::string_view text, bool wait) {
  const size_t size = text.size() + 1;  // with its line end
  std::unique_lock lock(mu_);
  if (!wait) {
    // Not "when nothing waits": the short message said just before a large one may not be written yet.
    const bool room = size > limits_.bytes ? waiting_ <= limits_.bytes : waiting_ + size <= limits_.bytes;
    if (!room || (waiting_ + size > size_ && !grow(waiting_ + size))) {
      ++left_out_;
      return false;
    }
  }
  const size_t most = wait ? limits_.bytes : size_;
  for (size_t at = 0; at < size;) {
    changed_.wait(lock, [&] { return gone_ || lost_ || waiting_ < most; });
    if (gone_ || lost_) return false;
    const size_t tail = (head_ + waiting_) % size_;
    const size_t n = std::min({size - at, most - waiting_, size_ - tail});
    text.copy(&ring_[tail], n, at);  // all but the line end
    at += n;
    if (at == size) ring_[tail + n - 1] = '\n';
    waiting_ += n;
    changed_.notify_all();
  }
  return true;
}

bool AnswerStream::grow(size_t size) {
  std::unique_ptr<char[]> ring(new (std::nothrow) char[size]);
  if (!ring) return false;
  const size_t first = std::min(waiting_, size_ - head_);
  std::memcpy(&ring[0], &ring_[head_], first);
  std::memcpy(&ring[first], &ring_[0], waiting_ - first);
  ring_ = std::move(ring);
  size_ = size;
  head_ = 0;
  return true;
}

size_t AnswerStream::left_out() {
  std::lock_guard lock(mu_);
  return left_out_;
}

void AnswerStream::write() {
  char piece[kPage];
  std::unique_lock lock(mu_);
  while (true) {
    changed_.wait(lock, [this] { return ended_ || lost_ || waiting_ > 0; });
    if (lost_ || waiting_ == 0) return;
    size_t n = std::min({kPage, waiting_, size_ - head_});
    std::memcpy(piece, &ring_[head_], n);  // the ring may be another one before the write returns
    lock.unlock();                         // the bytes still count as waiting
    if (view_.piece) n = std::min(n, view_.piece());
    out_.write(piece, std::streamsize(n)).flush();
    lock.lock();
    head_ = (head_ + n) % size_;
    waiting_ -= n;
    ++written_;
    gone_ = !out_;
    changed_.notify_all();
    if (gone_) return;
  }
}

void AnswerStream::watch() {
  const auto tick = std::clamp<std::chrono::milliseconds>(limits_.stall / 20, std::chrono::milliseconds(1), std::chrono::seconds(1));
  std::unique_lock lock(mu_);
  while (true) {
    changed_.wait(lock, [this] { return ended_ || gone_ || waiting_ > 0; });
    if (gone_ || waiting_ == 0) return;
    uint64_t written = written_;
    size_t unread = view_.unread ? view_.unread() : 0;
    for (auto since = Clock::now(); waiting_ > 0 && !gone_;) {
      changed_.wait_for(lock, tick, [this] { return waiting_ == 0 || gone_; });
      const size_t left = view_.unread ? view_.unread() : 0;
      if (written_ != written || left < unread) since = Clock::now();
      written = written_;
      unread = left;
      if (waiting_ > 0 && !gone_ && Clock::now() - since >= limits_.stall) {
        lost_ = true;
        changed_.notify_all();
        lock.unlock();
        give_up_();
        lock.lock();
        given_up_ = true;
        changed_.notify_all();
        return;
      }
    }
  }
}

bool AnswerStream::finish() {
  std::unique_lock lock(mu_);
  ended_ = true;
  changed_.notify_all();
  changed_.wait(lock, [this] { return lost_ ? given_up_ : gone_ || waiting_ == 0; });
  return !gone_ && !lost_;
}

namespace {

std::ostream& untied(std::ostream& s) {
  // std::cerr flushes std::cout before each write, and would wait for the reader of the answers.
  s.tie(nullptr);
  return s;
}

}  // namespace

StageOutput::StageOutput(std::string program, std::ostream& out, std::ostream& err)
    : program_(std::move(program)),
      // The process ends whatever is still alive in it: a write to a full pipe cannot be called back, and returning from
      // main would wait for it. The system frees the model and closes the link.
      out_(untied(out),
           [this] {
             const auto stall = std::chrono::duration_cast<std::chrono::seconds>(stream_limits().stall).count();
             last_words(program_ + ": the caller read nothing for " + std::to_string(stall) +
                            " s; the rest of its answers is lost\n",
                        kLostExit);
           },
           stream_limits(), reader_view(out)),
      // Messages are worth no answer: when nobody reads them, the run goes on without.
      err_(untied(err), [] {}, stream_limits(), reader_view(err)) {}

bool StageOutput::ids_asked(bool to_file) {
  const char* const asked = std::getenv("RAGON_ADVISOR_STREAM_IDS");
  return !to_file && asked && std::string(asked) == "1";
}

int StageOutput::end(int code) {
  char text[256];  // the program may end because there is no memory
  if (!out_.finish()) {
    std::snprintf(text, sizeof text, "%s: the caller stopped reading before the end", program_.c_str());
    note(text);
    code = kLostExit;
  }
  if (const size_t n = err_.left_out()) {
    std::snprintf(text, sizeof text, "%s: messages left out because too many were unread or memory ran out: %zu",
                  program_.c_str(), n);
    err_.line(text);  // this one waits for room: the model and the link are gone
  }
  if (!err_.finish()) std::_Exit(code);  // its writer may be stuck for good, and all answers are out
  return code;
}

}  // namespace ragon::advisor
