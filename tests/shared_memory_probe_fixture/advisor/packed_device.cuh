// The stand-in device of tests/shared_memory_probe_tests.cpp: plain memory, and two readings that fail when told to.
// Both fail with one status and each with its own cause, as the Windows readings do, so only the cause tells them apart.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifndef _WIN32
#define _WIN32 1  // the readings are compiled only there; every system header is included by now
#endif
#ifndef RAGON_BACKEND_HIP
#define RAGON_BACKEND_HIP 1
#endif

namespace ragon::gpu {
enum Error { kSuccess = 0, kUnknown = 999 };
enum Direction { kH2D, kD2H };
inline const char *shared_cause = nullptr, *own_cause = nullptr;  // null: the reading succeeds
inline Error shared_usage(size_t* bytes, const char** why) {
  *bytes = 0;
  *why = shared_cause;
  return shared_cause ? kUnknown : kSuccess;
}
inline Error own_memory(size_t* free_bytes, size_t* total_bytes, const char** why) {
  *free_bytes = *total_bytes = 0;
  *why = own_cause;
  return own_cause ? kUnknown : kSuccess;
}
inline Error device_sync() { return kSuccess; }
inline Error memcpy_sync(void* to, const void* from, size_t n, Direction) {
  std::memcpy(to, from, n);
  return kSuccess;
}
}  // namespace ragon::gpu

namespace ragon::advisor {
inline void packed_check(gpu::Error err) {
  if (err != gpu::kSuccess) throw std::runtime_error("packed stage: unknown error");
}
inline void packed_start() {}
inline void packed_zero(void* to, size_t n) { std::memset(to, 0, n); }
class PackedBuffer {
 public:
  void allocate(size_t n, bool) {
    held.resize(n);
    data = held.data();
  }
  uint8_t* data = nullptr;

 private:
  std::vector<uint8_t> held;
};
struct Retile {
  uint8_t* dest;
  const uint8_t *values, *scales;
};
struct DeviceLaunch {
  void operator()(int, const Retile&) const {}
};
}  // namespace ragon::advisor
