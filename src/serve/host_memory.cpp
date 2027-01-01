// The host's available and installed memory (serve/host_memory.hpp, host_available_mb and host_total_mb).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <libproc.h>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <sys/sysctl.h>

#include <cstdlib>
#include <cstring>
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

#ifdef __APPLE__
// Whether the file at `path` is the one this program's code is mapped from, by device and inode: an update may have put
// another version there since the program was started. False when either cannot be read.
static bool runs_from(const char* path) {
  proc_regionwithpathinfo code{};
  struct stat file {};
  if (proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, reinterpret_cast<uint64_t>(&runs_from), &code, sizeof code) !=
          static_cast<int>(sizeof code) ||
      stat(path, &file) != 0)
    return false;
  const vinfo_stat& mapped = code.prp_vip.vip_vi.vi_stat;
  return mapped.vst_dev == static_cast<uint32_t>(file.st_dev) && mapped.vst_ino == file.st_ino;
}
#endif

bool mac_returns_freed_blocks([[maybe_unused]] char** argv) {
#ifdef __APPLE__
  constexpr const char* kCache = "MallocLargeCache";
  if (const char* v = std::getenv(kCache); !v || std::strcmp(v, "0") != 0) {
    char exe[4096];
    uint32_t n = sizeof exe;
    // execv returns only when it failed; the measurement below then says what holds.
    if (_NSGetExecutablePath(exe, &n) == 0 && setenv(kCache, "0", 1) == 0 && runs_from(exe)) execv(exe, argv);
  }
  const auto charged = [] {
    rusage_info_v4 r{};
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&r)) == 0 ? r.ri_phys_footprint : 0;
  };
  constexpr size_t kBlock = size_t(64) << 20;
  const uint64_t before = charged();
  auto* block = static_cast<volatile char*>(std::malloc(kBlock));
  if (!block) return false;
  for (size_t i = 0; i < kBlock; i += 4096) block[i] = 1;
  const uint64_t held = charged();
  std::free(const_cast<char*>(block));
  const uint64_t after = charged();
  return before && after && held >= before + kBlock / 2 && after < before + kBlock / 2;
#else
  return true;
#endif
}

}  // namespace ragon::serve
