#pragma once
#include <algorithm>
#include <climits>
#include <stdexcept>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
struct PackedPressure {
  long peak_dedicated_mb = 0, min_host_mb = LONG_MAX, min_commit_mb = LONG_MAX, min_process_mb = LONG_MAX;
  size_t initial_shared = 0;
  void sample(StageMemory m, size_t shared) {
    if (!m.dedicated || m.dedicated_mb < 0 || m.dedicated_total_mb < kCarveOutMb ||
        m.dedicated_mb > m.dedicated_total_mb || m.process_commit_mb < 0)
      throw std::runtime_error("missing or invalid dedicated adapter or process commit reading");
    peak_dedicated_mb = std::max(peak_dedicated_mb, m.dedicated_total_mb - m.dedicated_mb);
    min_host_mb = std::min(min_host_mb, m.host_mb);
    min_commit_mb = std::min(min_commit_mb, m.commit_mb);
    min_process_mb = std::min(min_process_mb, m.process_commit_mb);
    if (shared > initial_shared) throw std::runtime_error("packed load spilled into shared memory");
    if (m.dedicated_mb < kDedicatedReserveMb || m.host_mb < kStartReserveMb || m.commit_mb < kStartReserveMb ||
        m.process_commit_mb < kStartReserveMb)
      throw std::runtime_error("packed load crossed a memory reserve");
  }
  void admit(StageMemory m, size_t planned, size_t shared) {
    initial_shared = shared;
    sample(m, shared);
    auto why = m.refusal(planned);
    if (!why.empty()) throw std::runtime_error(why);
    const int64_t free = std::min(m.dedicated_mb, m.dedicated_total_mb - kAdapterUseMb);
    if ((free - kDedicatedReserveMb) * int64_t(1 << 20) - static_cast<int64_t>(planned) < (64LL << 20))
      throw std::runtime_error("packed load leaves less than the 64 MiB driver margin");
    if (m.host_mb - kStartReserveMb < 256)
      throw std::runtime_error("insufficient headroom for four pinned upload windows");
  }
};
}  // namespace ragon::advisor
