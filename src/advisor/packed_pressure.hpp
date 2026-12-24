#pragma once
#include <algorithm>
#include <climits>
#include <stdexcept>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
struct PackedPressure {
  long peak_dedicated_mb = 0, min_host_mb = LONG_MAX, min_commit_mb = LONG_MAX, min_process_mb = LONG_MAX;
  size_t baseline_shared = 0;
  // Only a freshly pinned host window may increase the baseline. Device allocations use sample().
  void after_pin(StageMemory m, size_t shared, size_t window) {
    if (shared > baseline_shared && shared - baseline_shared > window)
      throw std::runtime_error("shared usage rose beyond the pinned upload window");
    baseline_shared = shared;
    sample(m, shared);
  }
  static void require_readings(const StageMemory& m) {
    // Glm53StageModel::dedicated_memory gives -1 for both when the adapter's size or usage is unreadable.
    if (!m.dedicated || m.dedicated_mb < 0 || m.dedicated_total_mb <= 0 || m.dedicated_mb > m.dedicated_total_mb ||
        m.process_commit_mb < 0)
      throw std::runtime_error("missing or invalid dedicated adapter or process commit reading");
    if (const auto why = m.carve_out_refusal(); !why.empty()) throw std::runtime_error(why);
  }
  void sample(StageMemory m, size_t shared) {
    require_readings(m);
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
    require_readings(m);
    auto why = m.refusal(planned);
    if (!why.empty()) throw std::runtime_error(why);
    baseline_shared = shared;
    sample(m, shared);
    if ((m.dedicated_mb - kDedicatedReserveMb) * int64_t(1 << 20) - static_cast<int64_t>(planned) < (64LL << 20))
      throw std::runtime_error("packed load leaves less than the 64 MiB driver margin: other programs hold " +
                               std::to_string(m.dedicated_total_mb - m.dedicated_mb) +
                               " MiB of the dedicated GPU memory. Close what else uses the GPU.");
    const int64_t rows_mb = static_cast<int64_t>((host + (1 << 20) - 1) >> 20);
    if (m.host_mb - kStartReserveMb < 256 + rows_mb)
      throw std::runtime_error("insufficient host memory for four pinned upload windows and the check's rows");
    if (why = m.commit_refusal(planned + host); !why.empty()) throw std::runtime_error(why);
  }
};
}  // namespace ragon::advisor
