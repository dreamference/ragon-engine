// What a failed device call throws. Rule: one failure ends one request. The runtime keeps a failed call as the thread's
// last error, and the next request's check of its launches would report it again, so it is taken here.
#pragma once

#include <new>
#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"

namespace ragon::gpu {

// For a call that returned `e` (not kSuccess) while a stage starts or a conversation opens: the text names the call.
[[noreturn]] inline void start_failed(Error e, const std::string& what) {
  (void)last_error();
  throw std::runtime_error(what + ": " + error_string(e));
}

// The same for a call of a request: no memory is std::bad_alloc, which the pair answers with oom.
[[noreturn]] inline void call_failed(Error e, const std::string& what) {
  if (e != kOutOfMemory) start_failed(e, what);
  (void)last_error();
  throw std::bad_alloc();
}

// Runs a request's device calls. A failed launch throws its text (core/launch.cuh) and leaves the error with the
// runtime: it is taken here, and no memory becomes std::bad_alloc.
template <typename F>
decltype(auto) calls(F&& f) {
  try {
    return f();
  } catch (...) {
    if (last_error() == kOutOfMemory) throw std::bad_alloc();
    throw;
  }
}

}  // namespace ragon::gpu
