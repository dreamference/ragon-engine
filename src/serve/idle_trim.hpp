// The heap's idle memory goes back to the system (glibc only).
//
// glibc keeps freed memory in its arenas for reuse, so a server's resident memory creeps up over hours of traffic
// although the live heap stays flat. Two fixed rules return it:
// - at start the mmap threshold is fixed at kMmapThreshold bytes: a block above it is mapped on its own and unmapped
//   on free, and the threshold no longer rises with the largest block freed (glibc's default), which kept such blocks
//   in the arenas;
// - once kIdleTrimAfter has passed with no request open (none queued, none running), the scheduler returns the
//   arenas' free pages with malloc_trim(0), once per idle period: never on the request path, never while a request is
//   open. A trim took 3-5 ms on the Linux AMD node.
// Together they ended a 135-min soak on the Linux AMD node at 238.6 MB anonymous memory against 282.9 MB without
// them, outputs token-identical, first token and decode within 0.2 %.
//
// Other C libraries (macOS, Windows) have neither call: there both are no-ops and the scheduler keeps its untimed wait
// (IdleTrim's deadline is only asked for where the trim exists).
// Host only: tests/idle_trim_tests.cpp checks the idle rule without a GPU.
#pragma once

#include <chrono>
#include <cstdlib>  // defines __GLIBC__ on glibc
#include <optional>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace ragon::serve {

inline constexpr std::chrono::seconds kIdleTrimAfter{20};  // idle this long before a trim
inline constexpr int kMmapThreshold = 128 * 1024;          // bytes; blocks above are mapped and unmapped on their own

// The idle rule. The scheduler calls due() at every turn of its wait with whether a request is open; due() returns
// true exactly once per idle period, at the first turn kIdleTrimAfter or more after the period began. A period begins
// at the first turn with no request open (the first turn after start included) and ends at the next turn with one.
class IdleTrim {
 public:
  using Clock = std::chrono::steady_clock;

  bool due(bool open, Clock::time_point now) {
    if (open) {
      idle_since_.reset();
      trimmed_ = false;
      return false;
    }
    if (!idle_since_) idle_since_ = now;
    if (trimmed_ || now - *idle_since_ < kIdleTrimAfter) return false;
    trimmed_ = true;
    return true;
  }

  // When the trim of the current idle period is due; none when no period is open or its trim is done.
  std::optional<Clock::time_point> deadline() const {
    if (!idle_since_ || trimmed_) return std::nullopt;
    return *idle_since_ + kIdleTrimAfter;
  }

 private:
  std::optional<Clock::time_point> idle_since_;
  bool trimmed_ = false;
};

// At start, before the heap grows: the fixed mmap threshold (see the top of this file). The idle trim returns the
// arenas' free pages to the system.
#if defined(__GLIBC__)
inline constexpr bool kHeapTrim = true;
inline void fix_mmap_threshold() { mallopt(M_MMAP_THRESHOLD, kMmapThreshold); }
inline void trim_heap() { malloc_trim(0); }
#else
inline constexpr bool kHeapTrim = false;
inline void fix_mmap_threshold() {}
inline void trim_heap() {}
#endif

}  // namespace ragon::serve
