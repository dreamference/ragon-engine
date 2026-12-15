// The heap's idle memory goes back to the system (glibc only).
//
// glibc keeps freed memory in its arenas for reuse, so a server's resident memory creeps up over hours of traffic
// although the live heap stays flat. Two fixed rules return it:
// - at start the mmap threshold is fixed at kMmapThreshold bytes: a block above it is mapped on its own and unmapped
//   on free, and the threshold no longer rises with the largest block freed (glibc's default), which kept such blocks
//   in the arenas;
// - once kIdleTrimAfter has passed with no request open, the scheduler returns the arenas' free pages with
//   malloc_trim(0), once per idle period. A request is open while its job is queued or running and, on the HTTP side,
//   from a POST's headers to the end of its response (GETs are answered at once and do not count: a health poll every
//   few seconds would keep the trim from ever running). The scheduler trims under its lock, and a request opens and a
//   job is submitted only under that lock, so no request starts while a trim runs: one that arrives waits for it, at
//   most once per idle period; a trim took 3-5 ms on the Linux AMD node.
// Together they ended a 135-min soak on the Linux AMD node at 238.6 MB anonymous memory against 282.9 MB without
// them, outputs token-identical, first token and decode within 0.2 %.
//
// Other C libraries (macOS, Windows) have neither call: there both are no-ops, next() never answers Trim or Until, and
// the scheduler waits as it did before.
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

// What the scheduler does at the end of a turn, after pick() has dropped the cancelled jobs and admitted what it could.
enum class IdleNext {
  Run,      // a request runs: back to stepping
  Poll,     // jobs wait for room: look again in a second
  Trim,     // the idle period's trim is due: trim, then take another turn
  Until,    // idle and the trim still owed: wait until deadline()
  Forever,  // wait for a notification (a job submitted, a request closed); nothing is owed
};

// The idle rule: one trim per idle period, kIdleTrimAfter after it began. A period begins at the first turn with
// nothing running, nothing queued and no HTTP request open (the first turn after start included). It ends when a
// request opens (request_open(), at once, so a request that opens and closes between two turns still ends it), when a
// job is admitted (busy()), and at a turn that sees a job running or queued.
class IdleTrim {
 public:
  using Clock = std::chrono::steady_clock;

  // on: the C library trims (kHeapTrim); off, next() never answers Trim or Until. Tests pass true on every library.
  explicit IdleTrim(bool on = kHeapTrim) : on_(on) {}

  void busy() {
    idle_since_.reset();
    trimmed_ = false;
  }

  // An HTTP request that may submit a job opened or closed; the scheduler calls these under its lock.
  void request_open() {
    ++open_;
    busy();
  }
  void request_closed() { --open_; }

  IdleNext next(bool running, bool queued, Clock::time_point now) {
    const bool open = open_ > 0;
    if (running || queued || open) {
      busy();
      return running ? IdleNext::Run : queued ? IdleNext::Poll : IdleNext::Forever;
    }
    if (!on_) return IdleNext::Forever;
    if (!idle_since_) idle_since_ = now;
    if (trimmed_) return IdleNext::Forever;
    if (now - *idle_since_ < kIdleTrimAfter) return IdleNext::Until;
    trimmed_ = true;
    return IdleNext::Trim;
  }

  // When the trim of the current idle period is due; none when no period is open or its trim is done.
  std::optional<Clock::time_point> deadline() const {
    if (!idle_since_ || trimmed_) return std::nullopt;
    return *idle_since_ + kIdleTrimAfter;
  }

 private:
  bool on_;
  int open_ = 0;  // HTTP requests open
  std::optional<Clock::time_point> idle_since_;
  bool trimmed_ = false;
};

}  // namespace ragon::serve
