#pragma once
#include <algorithm>
#include <climits>
#include <stdexcept>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
// The driver rounds up about 65 separate buffers: 1.3 MB in all if it rounds to 64 KiB, 69 MB if it rounds to 2 MiB.
inline constexpr long kDriverMarginMb = 64;
inline constexpr long kPinnedWindowsMb = 256;  // four upload windows of 64 MiB

struct PackedPressure {
  long peak_dedicated_mb = 0, min_host_mb = LONG_MAX, min_commit_mb = LONG_MAX, min_process_mb = LONG_MAX;
  size_t baseline_shared = 0;
  // Only a freshly pinned host window may increase the baseline. Device allocations use sample().
  void after_pin(StageMemory m, size_t shared, size_t window) {
    if (shared > baseline_shared && shared - baseline_shared > window)
      throw std::runtime_error("shared usage rose beyond the pinned upload window. Close what else uses the GPU.");
    baseline_shared = shared;
    sample(m, shared);
  }
  void sample(StageMemory m, size_t shared) {
    if (const auto why = m.box_refusal(); !why.empty()) throw std::runtime_error(why);
    peak_dedicated_mb = std::max(peak_dedicated_mb, m.dedicated_total_mb - m.dedicated_mb);
    min_host_mb = std::min(min_host_mb, m.host_mb);
    min_commit_mb = std::min(min_commit_mb, m.commit_mb);
    min_process_mb = std::min(min_process_mb, m.process_commit_mb);
    // This process's shared use grows when the dedicated segment is full.
    if (shared > baseline_shared)
      throw std::runtime_error("packed load spilled into shared memory. Close what else uses the GPU.");
    if (const auto why = m.running_refusal(); !why.empty()) throw std::runtime_error(why);
  }
  // `host` is what the caller will hold in ordinary host memory beside the plan. It is no part of the adapter's share.
  void admit(StageMemory m, size_t planned, size_t shared, size_t host = 0) {
    // The refusal comes before the first sample: it says what the person can change, also below a whole reserve.
    if (const auto why = m.refusal({planned, kDriverMarginMb, kPinnedWindowsMb, host}); !why.empty())
      throw std::runtime_error(why);
    baseline_shared = shared;
    sample(m, shared);
  }
};
}  // namespace ragon::advisor
