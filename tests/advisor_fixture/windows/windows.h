// Win32 memory API stand-ins for the Linux CLI fixture.
#pragma once
#include <cstdint>
#include <cstdlib>

struct MEMORYSTATUSEX {
  unsigned dwLength;
  uint64_t ullAvailPhys, ullAvailPageFile;
};

inline bool GlobalMemoryStatusEx(MEMORYSTATUSEX* host) {
  if (host->dwLength != sizeof(*host) || std::getenv("FIXTURE_HOST_ERROR")) return false;
  host->ullAvailPhys = uint64_t(10240) << 20;
  const char* process = std::getenv("FIXTURE_PROCESS_MIB");
  host->ullAvailPageFile = uint64_t(process ? std::atol(process) : 10241) << 20;
  return true;
}
