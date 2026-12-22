// Host stand-in for the bench's checked device operations. A failed transfer leaves its destination untouched.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ragon::gpu {
using bf16 = std::uint16_t;
using Stream = void*;
enum Error { kSuccess, kFault };
enum CopyKind { kH2D, kD2H };

inline bool fault(const char* operation) {
  const char* selected = std::getenv("GLM53_TEST_FAULT");
  return selected && std::strcmp(operation, selected) == 0;
}
inline const char* error_string(Error) { return "injected device failure"; }
template <typename T>
Error device_alloc(T** p, std::size_t n) {
  if (fault("allocate")) return kFault;
  *p = static_cast<T*>(std::malloc(n));
  return *p ? kSuccess : kFault;
}
inline Error device_free(void* p) {
  std::free(p);
  return kSuccess;
}
inline Error memset_sync(void* p, int value, std::size_t n) {
  if (fault(value == 0x11 ? "fill reference" : "fill candidate")) return kFault;
  std::memset(p, value, n);
  return kSuccess;
}
inline Error memcpy_sync(void* dst, const void* src, std::size_t n, CopyKind kind) {
  static unsigned reads = 0;
  if (kind == kH2D && fault("upload")) return kFault;
  if (kind == kD2H && (fault("both readbacks") || fault(++reads % 2 ? "read reference" : "read candidate")))
    return kFault;
  std::memcpy(dst, src, n);
  return kSuccess;
}
inline Error last_error() { return fault("launch") ? kFault : kSuccess; }
inline Error device_sync() { return fault("synchronize") ? kFault : kSuccess; }
}  // namespace ragon::gpu
