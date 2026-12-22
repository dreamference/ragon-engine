#pragma once
#include <windows.h>

#include <psapi.h>

#include "advisor/memory_guard.hpp"
namespace ragon::advisor {
inline StageMemory windows_memory(void (*adapter)(long*, long*)) {
  StageMemory memory{-1};
  memory.dedicated = true;
  adapter(&memory.dedicated_mb, &memory.dedicated_total_mb);

  MEMORYSTATUSEX host{};
  host.dwLength = sizeof(host);
  if (GlobalMemoryStatusEx(&host)) {
    memory.host_mb = static_cast<long>(host.ullAvailPhys >> 20);
    memory.process_commit_mb = static_cast<long>(host.ullAvailPageFile >> 20);
  }

  PERFORMANCE_INFORMATION system{};
  if (GetPerformanceInfo(&system, sizeof(system)) && system.PageSize != 0) {
    // When the system has exhausted its commit limit, no further pages are available.
    const auto pages = system.CommitLimit - std::min(system.CommitLimit, system.CommitTotal);
    memory.commit_mb = static_cast<long>((uint64_t(pages) * system.PageSize) >> 20);
  }
  return memory;
}
}  // namespace ragon::advisor
