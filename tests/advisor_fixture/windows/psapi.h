#pragma once
#include <cstddef>
#include <cstdlib>

struct PERFORMANCE_INFORMATION {
  size_t CommitTotal, CommitLimit, PageSize;
};

inline bool GetPerformanceInfo(PERFORMANCE_INFORMATION* system, unsigned size) {
  if (size != sizeof(*system) || std::getenv("FIXTURE_SYSTEM_ERROR")) return false;
  system->PageSize = 8192;
  system->CommitTotal = 4000000;
  const char* pages = std::getenv("FIXTURE_FREE_PAGES");
  system->CommitLimit = system->CommitTotal + (pages ? std::atol(pages) : 10241 * 128);
  return true;
}
