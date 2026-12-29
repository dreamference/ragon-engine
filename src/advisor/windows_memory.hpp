#pragma once
#include <windows.h>

#include <psapi.h>

#include "advisor/memory_guard.hpp"
#include "backend/runtime.hpp"

namespace ragon::advisor {
// What a stage's Windows box has now. The adapter's memory stays unknown (-1) when it cannot be read.
inline StageMemory windows_memory() {
  StageMemory memory{-1};
  memory.dedicated = true;
  size_t free = 0, total = 0;
  if (gpu::own_memory(&free, &total, &memory.unread) == gpu::kSuccess && total) {
    memory.dedicated_mb = static_cast<long>(free >> 20);
    memory.dedicated_total_mb = static_cast<long>(total >> 20);
  }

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
    // The limit is the memory Windows sees and all page files at their size of now.
    const auto files = system.CommitLimit - std::min(system.CommitLimit, system.PhysicalTotal);
    memory.page_file_mb = static_cast<long>((uint64_t(files) * system.PageSize) >> 20);
  }
  return memory;
}
}  // namespace ragon::advisor
