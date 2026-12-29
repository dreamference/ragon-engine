#pragma once
#include <algorithm>
#include <climits>
#include <stdexcept>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
// The driver rounds up about 65 separate buffers: 1.3 MB in all if it rounds to 64 KiB, 69 MB if it rounds to 2 MiB.
inline constexpr long kDriverMarginMb = 64;
inline constexpr long kPinnedWindowsMb = 256;  // four upload windows of 64 MiB
// What the GPU runtime may take of shared memory for itself in packed_start(). Measured on a Radeon 8060S with 96 GiB set
// aside: 12,832,768 bytes, the same in every run. 6,275,072 come with the first pin, 1,363,968 with the first fill,
// 4,194,304 with the first copy to plain memory, 16,384 with the first kernel and 983,040 with the third fill.
inline constexpr size_t kRuntimeSharedBytes = size_t(13) << 20;

struct PackedPressure {
  long peak_dedicated_mb = 0, min_host_mb = LONG_MAX, min_commit_mb = LONG_MAX, min_process_mb = LONG_MAX;
  size_t baseline_shared = 0;
  // The runtime's own memory comes once, before the first window, so that no window's limit has to hold it.
  void after_start(StageMemory m, size_t shared) {
    if (shared > baseline_shared && shared - baseline_shared > kRuntimeSharedBytes)
      throw std::runtime_error("the GPU runtime took more shared memory than its bound");
    baseline_shared = shared;
    sample(m, shared);
  }
  // After the start only a freshly pinned host window may increase the baseline. Device allocations use sample().
  void after_pin(StageMemory m, size_t shared, size_t window) {
    if (shared > baseline_shared && shared - baseline_shared > window)
      throw std::runtime_error("shared usage rose beyond the pinned upload window");
    baseline_shared = shared;
    sample(m, shared);
  }
  void sample(StageMemory m, size_t shared) {
    if (const auto why = m.box_refusal(); !why.empty()) throw std::runtime_error(why);
    peak_dedicated_mb = std::max(peak_dedicated_mb, m.dedicated_total_mb - m.dedicated_mb);
    min_host_mb = std::min(min_host_mb, m.host_mb);
    min_commit_mb = std::min(min_commit_mb, m.commit_mb);
    min_process_mb = std::min(min_process_mb, m.process_commit_mb);
    if (shared > baseline_shared) throw std::runtime_error("packed load spilled into shared memory");
    if (m.dedicated_mb < kDedicatedReserveMb || m.host_mb < kStartReserveMb || m.commit_mb < kStartReserveMb ||
        m.process_commit_mb < kStartReserveMb)
      throw std::runtime_error("packed load crossed a memory reserve");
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
