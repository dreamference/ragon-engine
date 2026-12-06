// The host's available memory and the GPU carve-out's free memory (serve/admission.hpp, MemoryRoom).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include "serve/admission.hpp"

#if defined(RAGON_BACKEND_HIP)
#include "backend/runtime.hpp"
#endif

namespace ragon::serve {

long host_available_mb() {
#ifdef _WIN32
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof s;
  return GlobalMemoryStatusEx(&s) ? static_cast<long>(s.ullAvailPhys >> 20) : -1;
#else
  return mem_available_mb("/proc/meminfo");
#endif
}

long carve_out_free_mb() {
#if defined(RAGON_BACKEND_HIP)
  size_t free_b = 0, total_b = 0;
  return gpu::mem_info(&free_b, &total_b) == gpu::kSuccess ? static_cast<long>(free_b >> 20) : -1;
#else
  return -1;
#endif
}

}  // namespace ragon::serve
