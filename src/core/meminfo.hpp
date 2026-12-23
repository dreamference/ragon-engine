// The host's available memory as Linux reports it: the one reader of /proc/meminfo's MemAvailable, shared by the
// servers' admission (serve/host_memory.hpp) and the advisor stages' memory guard (advisor/memory_guard.hpp).
// Host-only, no GPU headers.
#pragma once

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#ifdef __linux__
#include <unistd.h>
#endif

namespace ragon {

// MemAvailable in MB (MiB: the file's kB / 1024) from a /proc/meminfo-shaped file; -1 when it cannot be read.
inline long mem_available_mb(const std::string& path) {
  std::ifstream f(path);
  std::string key;
  long kb = 0;
  std::string unit;
  while (f >> key >> kb) {
    std::getline(f, unit);
    if (key == "MemAvailable:") return kb / 1024;
  }
  return -1;
}

// What MemAvailable, in MiB, will still lose while files are read, with no memory taken; -1 when it cannot be read.
// The kernel counts the file cache as available except min(half of it, the zones' low watermarks). So a box whose cache
// is empty reads higher than the same box with a full one, by up to the low watermarks: 3,515 MiB on a DGX Spark with
// vm.min_free_kbytes 1048576 and vm.watermark_scale_factor 200. A load of 90 GB of files fills the cache. A zone's
// "low" includes its "boost", which the kernel adds while it reclaims, for a second or for hours. That part is not
// counted: with a boost of 8,964 MiB the kernel also keeps about 13 GiB free, so the cache beside a stage that leaves
// 13.3 GiB stays at 6.4 GiB, and half of that is less than the low watermarks.
inline long cold_cache_mb(const std::string& meminfo, const std::string& zoneinfo, long page_bytes) {
  long file_kb = 0, low_pages = 0;
  int counters = 0, zones = 0;
  std::string line, key;
  for (std::ifstream f(meminfo); std::getline(f, line);) {
    std::istringstream l(line);
    long kb = 0;
    if (l >> key >> kb && (key == "Active(file):" || key == "Inactive(file):")) file_kb += kb, ++counters;
  }
  for (std::ifstream f(zoneinfo); std::getline(f, line);) {
    std::istringstream l(line);
    long pages = 0;
    if (!(l >> key >> pages)) continue;
    if (key == "boost") low_pages -= pages;
    if (key == "low") low_pages += pages, ++zones;
  }
  if (counters != 2 || zones == 0) return -1;
  const long low_kb = low_pages * (page_bytes / 1024);
  return (low_kb - std::min(file_kb / 2, low_kb) + 1023) / 1024;
}

inline long page_bytes() {
#ifdef __linux__
  return sysconf(_SC_PAGESIZE);
#else
  return 4096;
#endif
}

// The same on this box; 0 where the host is not Linux.
inline long cold_cache_mb() {
#ifdef __linux__
  return cold_cache_mb("/proc/meminfo", "/proc/zoneinfo", page_bytes());
#else
  return 0;
#endif
}

}  // namespace ragon
