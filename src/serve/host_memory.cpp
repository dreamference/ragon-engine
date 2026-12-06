// The host's available and installed memory (serve/host_memory.hpp, host_available_mb and host_total_mb).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "serve/host_memory.hpp"

namespace ragon::serve {

long host_available_mb() {
#ifdef _WIN32
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof s;
  return GlobalMemoryStatusEx(&s) ? static_cast<long>(s.ullAvailPhys >> 20) : -1;
#elif defined(__APPLE__)
  int level = -1;
  uint64_t memsize = 0;
  size_t n = sizeof level, m = sizeof memsize;
  if (sysctlbyname("kern.memorystatus_level", &level, &n, nullptr, 0) != 0) return -1;
  if (sysctlbyname("hw.memsize", &memsize, &m, nullptr, 0) != 0) return -1;
  return level_available_mb(level, memsize);
#else
  return mem_available_mb("/proc/meminfo");
#endif
}

long host_total_mb() {
#ifdef _WIN32
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof s;
  return GlobalMemoryStatusEx(&s) ? static_cast<long>(s.ullTotalPhys >> 20) : -1;
#elif defined(__APPLE__)
  uint64_t memsize = 0;
  size_t n = sizeof memsize;
  return sysctlbyname("hw.memsize", &memsize, &n, nullptr, 0) == 0 ? static_cast<long>(memsize >> 20) : -1;
#else
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
  return pages > 0 && page > 0 ? static_cast<long>((size_t(pages) * size_t(page)) >> 20) : -1;
#endif
}

}  // namespace ragon::serve
