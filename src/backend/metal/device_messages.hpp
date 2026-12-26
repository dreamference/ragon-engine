// Device diagnostics go to the caller that owns the queue. A standalone Metal program reports to stderr;
// a stage queues the message and releases its model before its command returns the device's exit code.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

namespace ragon::metal {

// Only the command can handle a failed device. Conversation handlers catch std::exception to fail a single answer.
struct DeviceFailure {
  std::string line;
  int code;
};

struct DeviceMessages {
  std::function<void(const std::string&)> sink;

  void note(const std::string& line) const {
    if (sink) sink(line);
    else std::fprintf(stderr, "%s\n", line.c_str());
  }

  [[noreturn]] void fail(const std::string& line, int code) const {
    if (sink) throw DeviceFailure{line, code};
    note(line);
    std::exit(code);
  }
};

}  // namespace ragon::metal
