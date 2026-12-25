// A device runtime's errors for host tests of src/backend/error.hpp: a failed call returns its code and stays the
// thread's last error until it is read, as CUDA's and HIP's do.
#pragma once
#include <utility>

namespace ragon::gpu {
enum Error { kSuccess, kOutOfMemory, kFault };
inline thread_local Error t_last = kSuccess;
inline Error last_error() { return std::exchange(t_last, kSuccess); }
inline Error failed(Error e) { return t_last = e; }  // what a call that fails with `e` returns
inline const char* error_string(Error e) { return e == kOutOfMemory ? "out of memory" : "device fault"; }
}  // namespace ragon::gpu
