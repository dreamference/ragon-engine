// The backend of tests/windows_memory_tests.cpp: an adapter whose two sizes the test sets, or that cannot be read.
#pragma once
#include <cstddef>

namespace ragon::gpu {
enum Error { kSuccess = 0, kUnread = 1 };
inline bool adapter_read = true;
inline Error own_memory(size_t* free_b, size_t* total_b, const char** why) {
  *free_b = adapter_read ? size_t(98110) << 20 : 0;
  *total_b = adapter_read ? size_t(98128) << 20 : 0;
  *why = adapter_read ? nullptr : "the test's adapter is not read";
  return adapter_read ? kSuccess : kUnread;
}
}  // namespace ragon::gpu
