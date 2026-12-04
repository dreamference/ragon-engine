// The host's available memory (serve/admission.hpp, host_available_mb).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include "serve/admission.hpp"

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

}  // namespace ragon::serve
