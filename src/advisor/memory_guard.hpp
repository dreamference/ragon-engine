// A GLM-5.3 stage process keeps clear of its box's OOM killer. The run boxes' earlyoom sends SIGTERM at MemAvailable
// <= 5 % (6.1 GiB) with swap ignored and picks the largest OTHER process first: a stage that runs the box down takes the
// desktop and the node's services with it before itself. Rule: a stage refuses to load unless MemAvailable minus the
// bytes it plans to hold is at least kStartReserveMb, and once loading starts it exits with kLowMemoryExit as soon as
// MemAvailable falls below kFloorMb (8 GiB: 1.9 GiB above earlyoom's line, read every 100 ms), so the stage is the
// process that goes. Host-only.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "core/meminfo.hpp"

namespace ragon::advisor {

inline constexpr long kStartReserveMb = 10240;
inline constexpr long kFloorMb = 8192;
inline constexpr int kLowMemoryExit = 75;  // EX_TEMPFAIL: run again once the box has the memory
inline constexpr const char* kMeminfo = "/proc/meminfo";

// Why a stage that plans to hold `planned` bytes must not load with `avail_mb` available; empty when it may. An
// unreadable sample (-1) refuses too.
inline std::string refuse_load(long avail_mb, size_t planned, long reserve_mb = kStartReserveMb) {
  // Whole MiB rounded up without adding to `planned`: planned + 1 MiB - 1 wraps to 0 in size_t's last MiB.
  const int64_t need_mb = int64_t(planned >> 20) + ((planned & ((size_t(1) << 20) - 1)) != 0);
  if (avail_mb >= 0 && int64_t(avail_mb) - need_mb >= reserve_mb) return "";
  std::ostringstream o;
  if (avail_mb < 0) {
    o << "cannot read MemAvailable; the stage does not load without it";
  } else {
    o << "the stage plans " << need_mb << " MiB and must leave " << reserve_mb << " MiB available, but only "
      << avail_mb << " MiB is available: short by " << (need_mb + reserve_mb - avail_mb)
      << " MiB. Stop the model server or what else holds the memory, or move the cut.";
  }
  return o.str();
}

// A dedicated Windows adapter has three independent limits. Device free is the
// adapter-wide dedicated counter; shared system memory cannot stand in for it.
struct StageMemory {
  long host_mb;
  long dedicated_mb = -1;
  long commit_mb = -1;
  bool dedicated = false;
  std::string refusal(size_t planned) const {
    if (!dedicated) return refuse_load(host_mb, planned);
    if (host_mb < kStartReserveMb) return "host physical memory is below the stage reserve";
    if (dedicated_mb < 0) return "cannot read dedicated device memory";
    if (commit_mb < 0) return "cannot read system commit headroom";
    if (const auto why = refuse_load(dedicated_mb, planned, 12288); !why.empty())
      return "dedicated device memory: " + why;
    if (const auto why = refuse_load(commit_mb, planned); !why.empty())
      return "system commit headroom: " + why;
    return {};
  }
  long available_mb() const {
    return dedicated ? std::min({host_mb, dedicated_mb, commit_mb}) : host_mb;
  }
};

inline constexpr long kMacHeadroomMb = 16 * 1024;
inline constexpr uint64_t kMacWiredCeiling = uint64_t{48} << 30;

// Pressure and available memory are independent on Darwin. Only a normal pressure level
// (1) is admissible, even if the kernel still reports enough available bytes.
template <typename Read>
long mac_stage_available_mb(Read read) {
  int pressure = 0;
  if (!read("kern.memorystatus_vm_pressure_level", pressure) || pressure != 1) return -1;
  int percent = -1;
  uint64_t memsize = 0;
  if (!read("kern.memorystatus_level", percent) || !read("hw.memsize", memsize)) return -1;
  if (percent < 0 || percent > 100 || !memsize) return -1;
  // Retain the remainder: dividing first would lose a MiB at exactly 16 GiB free.
  const auto available = (memsize / 100) * percent + (memsize % 100) * percent / 100;
  return static_cast<long>(available >> 20);
}

// One platform's memory rule: the same sampler judges the load and feeds the watchdog.
struct StageMemoryPolicy {
  bool mac_chain;
  std::function<StageMemory()> sample;

  std::string refuse_stage_load(size_t planned) const {
    if (mac_chain && planned > kMacWiredCeiling) return "stage exceeds the 48 GiB wired ceiling";
    const StageMemory m = sample();
    if (!mac_chain) return m.refusal(planned);
    if (m.host_mb < 0) return "Darwin memory pressure or unavailable memory reading";
    return refuse_load(m.host_mb, planned, kMacHeadroomMb);
  }
  // The watchdog's reading. An unknown dedicated or commit counter cannot establish headroom: it reads as none.
  long available_mb() const {
    const StageMemory m = sample();
    const long avail = m.available_mb();
    return m.dedicated && avail < 0 ? 0 : avail;
  }
};

inline StageMemoryPolicy linux_stage_memory(std::string path = kMeminfo) {
  return {false, [path = std::move(path)] { return StageMemory{mem_available_mb(path)}; }};
}

inline StageMemoryPolicy darwin_stage_memory(const char* advisor_mac_chain, std::function<long()> available,
                                            std::string pair_meminfo = kMeminfo) {
  if (advisor_mac_chain && std::string(advisor_mac_chain) == "1")
    return {true, [available = std::move(available)] { return StageMemory{available()}; }};
  return linux_stage_memory(std::move(pair_meminfo));
}

inline StageMemoryPolicy stage_memory_policy() {
#ifdef __APPLE__
  return darwin_stage_memory(std::getenv("RAGON_ADVISOR_MAC_CHAIN"), [] {
    return mac_stage_available_mb([](const char* name, auto& value) {
      size_t size = sizeof value;
      return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && size == sizeof value;
    });
  });
#else
  return linux_stage_memory();
#endif
}

// From the first weight allocation through serving, sample every period. Linux skips an
// unreadable runtime sample. The Mac chain defers on pressure, a failed read or low headroom.
class MemoryWatchdog {
 public:
  using OnLow = std::function<void(long avail_mb)>;

  explicit MemoryWatchdog(std::string path = kMeminfo, long floor_mb = kFloorMb,
                          std::chrono::milliseconds period = std::chrono::milliseconds(100), OnLow on_low = exit_low)
      : MemoryWatchdog(linux_stage_memory(std::move(path)), floor_mb, period, std::move(on_low)) {}

  explicit MemoryWatchdog(const StageMemoryPolicy& policy,
                          std::chrono::milliseconds period = std::chrono::milliseconds(100))
      : MemoryWatchdog(policy, policy.mac_chain ? kMacHeadroomMb : kFloorMb, period,
                       policy.mac_chain ? exit_mac_low : exit_low) {}

  ~MemoryWatchdog() {
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  MemoryWatchdog(const MemoryWatchdog&) = delete;
  MemoryWatchdog& operator=(const MemoryWatchdog&) = delete;

  // One line on stderr, then std::_Exit(kLowMemoryExit): no destructors and no atexit handlers run while other
  // threads are inside the GPU runtime; the kernel frees the process's memory.
  static void exit_low(long avail_mb) {
    std::fprintf(stderr,
                 "memory guard: MemAvailable %ld MiB is below the %ld MiB floor; the stage exits (code %d) before the "
                 "box's OOM killer picks another process\n",
                 avail_mb, kFloorMb, kLowMemoryExit);
    std::fflush(stderr);
    std::_Exit(kLowMemoryExit);
  }

 private:
  MemoryWatchdog(StageMemoryPolicy policy, long floor_mb, std::chrono::milliseconds period, OnLow on_low)
      : policy_(std::move(policy)), floor_mb_(floor_mb), period_(period), on_low_(std::move(on_low)) {
    thread_ = std::thread([this] { run(); });
  }

  static void exit_mac_low(long available) {
    if (available < 0)
      std::fprintf(stderr, "memory guard: Darwin memory pressure or unavailable memory reading; deferring stage\n");
    else
      std::fprintf(stderr, "memory guard: %ld MiB available, below 16 GiB; deferring stage\n", available);
    std::fflush(stderr);
    std::_Exit(kLowMemoryExit);
  }

  void run() {
    std::unique_lock<std::mutex> l(m_);
    while (!stop_) {
      const long avail = policy_.available_mb();
      if (avail < floor_mb_ && (policy_.mac_chain || avail >= 0)) {
        l.unlock();
        on_low_(avail);
        return;
      }
      cv_.wait_for(l, period_, [this] { return stop_; });
    }
  }

  StageMemoryPolicy policy_;
  long floor_mb_;
  std::chrono::milliseconds period_;
  OnLow on_low_;
  std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace ragon::advisor
