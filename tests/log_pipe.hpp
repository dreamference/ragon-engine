// The process's stderr through a pipe while this lives, and a stage's messages on it as its program sends them
// (advisor/stage_output.hpp): a log and its reader, who may pause (POSIX).
#pragma once

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

#include "advisor/stage_output.hpp"

class LogPipe {
 public:
  LogPipe() : old_(dup(2)) {
    if (old_ < 0 || pipe(fd_) || dup2(fd_[1], 2) < 0) std::abort();
    output_.emplace("log", none_, std::cerr);  // it asks what stderr is
  }
  ~LogPipe() {
    auto end = std::async(std::launch::async, [this] { output_.reset(); });
    while (end.wait_for(std::chrono::milliseconds(5)) != std::future_status::ready) take(0);
    dup2(old_, 2), close(old_), close(fd_[0]), close(fd_[1]);
  }
  void say(std::string_view line) { output_->note(line); }
  // The reader pauses until line() or rest(): another message has filled the pipe and its writer waits.
  void pause() {
    // A Mac pipe can grow after poll first calls it full. Fill it from this thread before the driver runs.
    const std::string_view line = filler();
    const int flags = fcntl(fd_[1], F_GETFL);
    if (flags < 0 || fcntl(fd_[1], F_SETFL, flags | O_NONBLOCK) < 0) std::abort();
    size_t sent = 0;
    while (sent < line.size()) {
      const ssize_t n = write(fd_[1], line.data() + sent, line.size() - sent);
      if (n > 0) sent += size_t(n);
      else if (n < 0 && errno == EINTR) continue;
      else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
      else std::abort();
    }
    if (sent == line.size() || fcntl(fd_[1], F_SETFL, flags) < 0) std::abort();
    say(line.substr(sent));  // completes the same filler line once the reader resumes
  }
  bool full() const {
    pollfd p{fd_[1], POLLOUT, 0};
    return ::poll(&p, 1, 0) == 0;
  }
  // The next line without its end; what came until then if none ends in time.
  std::string line(std::chrono::milliseconds wait = std::chrono::seconds(10)) {
    const auto until = std::chrono::steady_clock::now() + wait;
    while (true) {
      const size_t end = text_.find('\n');
      if (end == std::string::npos) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
        if (left.count() <= 0 || !take(int(left.count()))) return std::exchange(text_, {});
        continue;
      }
      const std::string first = text_.substr(0, end);
      text_.erase(0, end + 1);
      if (first != filler()) return first;
    }
  }
  // Everything said until now: the lines arrive in order, so what stands before this one's own.
  std::string rest() {
    const std::string mark = "the log until here";
    say(mark);
    std::string all;
    for (std::string l; (l = line()) != mark;) {
      if (l.empty()) return all + "(the log ends)";
      all += l + "\n";
    }
    return all;
  }

 private:
  static const std::string& filler() {
    static const std::string x(size_t{2} << 20, 'x');  // more than a pipe holds, less than the queue
    return x;
  }
  bool take(int ms) {
    pollfd p{fd_[0], POLLIN, 0};
    char b[4096];
    if (::poll(&p, 1, ms) <= 0) return false;
    const ssize_t n = read(fd_[0], b, sizeof b);
    if (n <= 0) return false;
    text_.append(b, size_t(n));
    return true;
  }
  int fd_[2], old_;
  std::ostream none_{nullptr};  // no answers
  std::optional<ragon::advisor::StageOutput> output_;
  std::string text_;
};
