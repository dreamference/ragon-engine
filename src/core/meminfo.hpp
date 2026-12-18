// The host's available memory as Linux reports it: the one reader of /proc/meminfo's MemAvailable, shared by the
// servers' admission (serve/host_memory.hpp) and the advisor stages' memory guard (advisor/memory_guard.hpp).
// Host-only, no GPU headers.
#pragma once

#include <fstream>
#include <string>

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

}  // namespace ragon
