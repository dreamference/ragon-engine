#pragma once
#include <cstddef>
#include <cstdlib>

struct PERFORMANCE_INFORMATION {
  size_t CommitTotal, CommitLimit, PhysicalTotal, PageSize;
};

inline bool GetPerformanceInfo(PERFORMANCE_INFORMATION* system, unsigned size) {
  if (size != sizeof(*system) || std::getenv("FIXTURE_SYSTEM_ERROR")) return false;
  system->PageSize = std::getenv("FIXTURE_NO_PAGE_SIZE") ? 0 : 8192;
  system->CommitTotal = 4000000;
  const char* pages = std::getenv("FIXTURE_FREE_PAGES");
  system->CommitLimit = system->CommitTotal + (pages ? std::atol(pages) : 10241 * 128);
  // The commit limit is the physical memory and the page file: 30,720 MiB of it unless the test says otherwise.
  const char* file = std::getenv("FIXTURE_PAGE_FILE_MIB");
  system->PhysicalTotal = system->CommitLimit - (file ? std::atol(file) : 30720) * 128;
  return true;
}
