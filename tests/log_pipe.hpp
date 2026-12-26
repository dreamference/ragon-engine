// The process's stderr through a pipe while this lives: a log and its reader, who may pause (POSIX).
#pragma once

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <string>
#include <utility>

class LogPipe {
 public:
  LogPipe() : old_(dup(2)) {
    if (old_ < 0 || pipe(fd_) || dup2(fd_[1], 2) < 0) std::abort();
  }
  ~LogPipe() { dup2(old_, 2), close(old_), close(fd_[0]), close(fd_[1]); }
  // Fills the pipe: from here on a line waits for the reader, which is line() or rest().
  void fill() {
    const std::string x(4096, 'x');
    const int flags = fcntl(fd_[1], F_GETFL);
    fcntl(fd_[1], F_SETFL, flags | O_NONBLOCK);
    for (size_t n : {x.size(), size_t(1)})
      for (ssize_t w; (w = write(fd_[1], x.data(), n)) > 0;) fill_ += size_t(w);
    if (errno != EAGAIN || fcntl(fd_[1], F_SETFL, flags) < 0) std::abort();  // the flag is stderr's too
  }
  // The next line without its end; what came until then if none ends in time.
  std::string line(std::chrono::milliseconds wait = std::chrono::seconds(10)) {
    const auto until = std::chrono::steady_clock::now() + wait;
    size_t end;
    while ((end = text_.find('\n')) == std::string::npos) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
      if (left.count() <= 0 || !take(int(left.count()))) return rest();
    }
    const std::string first = text_.substr(0, end);
    text_.erase(0, end + 1);
    return first;
  }
  // What the log holds now.
  std::string rest() {
    while (take(0)) {
    }
    return std::exchange(text_, {});
  }

 private:
  bool take(int ms) {
    pollfd p{fd_[0], POLLIN, 0};
    char b[4096];
    if (::poll(&p, 1, ms) <= 0) return false;
    const ssize_t n = read(fd_[0], b, sizeof b);
    if (n <= 0) return false;
    const size_t filler = std::min(fill_, size_t(n));
    fill_ -= filler;
    text_.append(b + filler, size_t(n) - filler);
    return true;
  }
  int fd_[2], old_;
  size_t fill_ = 0;  // filler not read yet
  std::string text_;
};
