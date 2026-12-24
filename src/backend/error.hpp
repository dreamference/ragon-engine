// What a failed device call throws. Rule: memory that ran out keeps its type (std::bad_alloc), because its callers
// answer it differently: a conversation ends with oom and a reuse store is emptied, where any other failure is a
// protocol error or a prompt read again from its start.
#pragma once

#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"

namespace ragon::gpu {

// The device has no memory left. The text sits in the exception itself.
class MemoryError : public std::bad_alloc {
 public:
  explicit MemoryError(const std::string& what) noexcept { std::snprintf(what_, sizeof what_, "%s", what.c_str()); }
  const char* what() const noexcept override { return what_; }

 private:
  char what_[192];
};

// Throws for a call that returned `e` (not kSuccess): MemoryError or std::runtime_error. The runtime also keeps a
// failed call as the thread's last error; it is taken here, or the next check of launches would report it again.
[[noreturn]] inline void throw_error(Error e, const std::string& what) {
  (void)last_error();
  const std::string text = what + ": " + error_string(e);
  if (e == kOutOfMemory) throw MemoryError(text);
  throw std::runtime_error(text);
}

}  // namespace ragon::gpu
