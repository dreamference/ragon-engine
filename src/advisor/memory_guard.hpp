// A GLM-5.3 stage process keeps clear of its box's OOM killer. The run boxes' earlyoom sends SIGTERM at MemAvailable
// <= 5 % (6.1 GiB) with swap ignored and picks the largest OTHER process first: a stage that runs the box down takes the
// desktop and the node's services with it before itself. Rule: a stage refuses to load unless the free memory it can count
// on (MemAvailable less what filling the file cache takes, plus the free pages in the kernel's lists per CPU: start_memory)
// minus the bytes it plans to hold is at least kStartReserveMb, and once loading starts it exits with kLowMemoryExit as
// soon as MemAvailable falls below kFloorMb (8 GiB: 1.9 GiB above earlyoom's line, read every 100 ms), so the stage is the
// process that goes. The watchdog leaves the lists out because earlyoom does. Host-only.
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

#include "core/mac_memory.hpp"
#include "core/meminfo.hpp"

namespace ragon::advisor {

inline constexpr long kStartReserveMb = 10240;
inline constexpr long kFloorMb = 8192;
inline constexpr int kLowMemoryExit = 75;  // EX_TEMPFAIL: run again once the box has the memory
// How long a start waits, in seconds, when a raised low watermark may be all that keeps it from loading. A kernel that is
// reclaiming memory takes the raise back in one to two seconds; an idle one does not, and the start is then refused.
inline constexpr int kBoostWaitS = 30;
// How much of the free pages in the lists per CPU a start counts, at most: 2,048 MiB. The watchdog does not see them. This is
// the largest credit that keeps the projected MemAvailable at kFloorMb when the start fits exactly, the plan is held in full
// and the lists stay as they are. It leaves nothing over: one more MiB in the lists can then stop the stage (kLowMemoryExit).
inline constexpr long kParkedMostMb = kStartReserveMb - kFloorMb;
// What a stage plans for the free pages that the kernel takes into its lists per CPU while the stage loads and works, in
// MiB: MemAvailable falls by them as if the stage held them. Measured on the second box of a DGX Spark pair with full
// stores, four starts: 413 to 938 MiB at the lowest MemAvailable, 1,243 at most. Only Linux keeps such lists
// (StageMemory::lists_mb).
inline constexpr long kListsGrowMb = 1008;
inline constexpr const char* kMeminfo = "/proc/meminfo";
inline constexpr const char* kZoneinfo = "/proc/zoneinfo";

// Why a stage that plans to hold `planned` bytes must not load with `avail_mb` available, of which filling the file
// cache takes `cold_mb`, and `parked_mb` more free in the kernel's lists per CPU; empty when it may. An unreadable sample
// (-1) refuses too.
inline std::string refuse_load(long avail_mb, size_t planned, long reserve_mb = kStartReserveMb, long cold_mb = 0,
                               long parked_mb = 0) {
  // Whole MiB rounded up without adding to `planned`: planned + 1 MiB - 1 wraps to 0 in size_t's last MiB.
  const int64_t need_mb = int64_t(planned >> 20) + ((planned & ((size_t(1) << 20) - 1)) != 0);
  const long counted_mb = std::min(parked_mb, kParkedMostMb);
  if (avail_mb >= 0 && cold_mb >= 0 && int64_t(avail_mb) - cold_mb + counted_mb - need_mb >= reserve_mb) return "";
  std::ostringstream o;
  if (avail_mb < 0) {
    o << "cannot read MemAvailable; the stage does not load without it";
  } else if (cold_mb < 0) {
    o << "cannot read the file cache and the kernel's low watermark; the stage does not load without them";
  } else {
    o << "the stage plans " << need_mb << " MiB and must leave " << reserve_mb << " MiB available, but only "
      << avail_mb << " MiB is available";
    if (cold_mb > 0) o << ", " << cold_mb << " MiB of it only until the load has filled the file cache";
    if (parked_mb > 0) o << ", and " << parked_mb << " MiB more is free in the kernel's free lists per CPU";
    if (parked_mb > counted_mb) o << " (" << counted_mb << " of them count)";
    o << ": short by " << (need_mb + reserve_mb + cold_mb - avail_mb - counted_mb)
      << " MiB. Stop the model server or what else holds the memory, or move the cut.";
  }
  return o.str();
}

// Minimum dedicated capacity as reported by DXGI, in MiB.
inline constexpr long kCarveOutMb = 96 * 1024;
inline constexpr long kDedicatedReserveMb = 12288;
// What other processes are taken to hold in the dedicated segment when the counter shows less.
inline constexpr long kAdapterUseMb = 256;

// What a stage's box has, in MiB, read before the weights load; -1 is unreadable. `dedicated` is a Windows box, whose
// stage lives in the adapter's dedicated segment: the segment, host memory and system commit are three limits, none of
// which stands in for another. An allocation past the segment spills into shared memory without an error, so the plan
// must fit the segment beforehand. Elsewhere host memory alone decides.
struct StageMemory {
  long host_mb;
  long dedicated_mb = -1;  // the segment less what every process holds in it
  long commit_mb = -1;
  bool dedicated = false;
  long dedicated_total_mb = -1;
  long process_commit_mb = -1;
  long cold_mb = 0;  // the part of host_mb that filling the file cache takes (start_memory), read at a start
  long boost_mb = 0;  // the kernel's raise of the low watermarks, which lowers host_mb or adds to cold_mb (start_memory)
  long parked_mb = 0;  // free pages in the kernel's lists per CPU, not in host_mb (start_memory)
  long lists_mb = 0;  // what a stage plans for the growth of those lists: kListsGrowMb on Linux, none elsewhere

  // Why a stage that plans `planned` bytes must not load on this box; empty when it may.
  std::string refusal(size_t planned) const {
    if (!dedicated) {
      const std::string why = refuse_load(host_mb, planned, kStartReserveMb, cold_mb, parked_mb);
      if (why.empty() || boost_mb <= 0) return why;
      return why + " The kernel holds " + std::to_string(boost_mb) +
             " MiB of the box back for now (a raised low watermark), until it next reclaims memory. To end that at once, "
             "as root: `sysctl -w vm.watermark_scale_factor=$(sysctl -n vm.watermark_scale_factor)`.";
    }
    if (dedicated_total_mb < 0 || dedicated_mb < 0)
      return "cannot read the GPU's dedicated memory and its use; the stage does not load without them";
    if (host_mb < 0) return "cannot read available host memory; the stage does not load without it";
    if (commit_mb < 0) return "cannot read available system commit; the stage does not load without it";
    std::ostringstream o;
    if (dedicated_total_mb < kCarveOutMb) {
      o << "dedicated GPU memory: the adapter has " << dedicated_total_mb << " MiB and the stage needs at least "
        << kCarveOutMb << " MiB of dedicated memory reported by DXGI. Increase the dedicated GPU memory setting.";
      return o.str();
    }
    const long free_mb = std::min(dedicated_mb, dedicated_total_mb - kAdapterUseMb);
    if (const int64_t lack = short_by(free_mb, planned, kDedicatedReserveMb); lack > 0) {
      o << "dedicated GPU memory: the stage plans " << whole_mb(planned) << " MiB and must leave " << kDedicatedReserveMb
        << " MiB free, but only " << free_mb << " of " << dedicated_total_mb << " MiB is free: short by " << lack
        << " MiB, which would spill into shared memory. Close what else uses the GPU, or move the cut.";
      return o.str();
    }
    // The stage's weights are not host memory here, but Windows and the load's staging need this much of it.
    if (host_mb < kStartReserveMb) {
      o << "host memory: " << host_mb << " MiB is available and the stage needs " << kStartReserveMb << " MiB: short by "
        << kStartReserveMb - host_mb << " MiB. Close other programs.";
      return o.str();
    }
    // Windows charges dedicated allocations to the system commit as well.
    if (const int64_t lack = short_by(commit_mb, planned, kStartReserveMb); lack > 0) {
      o << "system commit: the stage plans " << whole_mb(planned) << " MiB and must leave " << kStartReserveMb
        << " MiB, but only " << commit_mb << " MiB is available: short by " << lack
        << " MiB. Enlarge the page file by at least that much.";
      return o.str();
    }
    if (process_commit_mb < 0) return "cannot read available process commit; the stage does not load without it";
    if (const int64_t lack = short_by(process_commit_mb, planned, kStartReserveMb); lack > 0) {
      o << "process commit: the stage plans " << whole_mb(planned) << " MiB and must leave " << kStartReserveMb
        << " MiB, but this process can commit only " << process_commit_mb << " MiB: short by " << lack
        << " MiB. Check the process or job memory limit.";
      return o.str();
    }
    return {};
  }
  // The stage does not fit now and may once the kernel takes the raised watermark back.
  bool boost_may_refuse(size_t planned) const {
    // At most this comes back: the boost once from the file cache and cold_mb together, once from reclaimable kernel
    // memory, and 1 MiB because host_mb and cold_mb are each rounded to a whole MiB.
    const long back_mb = 2 * boost_mb + 1;
    return !dedicated && boost_mb > 0 && !refusal(planned).empty() &&
           refuse_load(host_mb + back_mb, planned, kStartReserveMb, cold_mb, parked_mb).empty();
  }
  long available_mb() const {
    return dedicated ? std::min({host_mb, dedicated_mb, commit_mb, process_commit_mb}) : host_mb;
  }

 private:
  // Rounded up without adding to `bytes`, which would wrap in size_t's last MiB.
  static int64_t whole_mb(size_t bytes) { return int64_t(bytes >> 20) + ((bytes & ((size_t(1) << 20) - 1)) != 0); }
  static int64_t short_by(long avail_mb, size_t planned, long reserve_mb) {
    return whole_mb(planned) + reserve_mb - avail_mb;
  }
};

// Take a fresh sample for admission or the watchdog using the counters for this platform.
StageMemory stage_memory();

inline constexpr long kMacHeadroomMb = 16 * 1024;
inline constexpr uint64_t kMacWiredCeiling = uint64_t{48} << 30;

// Pressure and available memory are independent on Darwin. Only a normal pressure level
// (1) is admissible, even if the counters still show enough memory.
inline long mac_stage_available_mb(int pressure, const MacMemory& memory) {
  return pressure == 1 ? mac_available_mb(memory) : -1;
}

// The admission and watchdog rule of a stage: the Mac chain's, or the limits of the box itself (StageMemory).
struct StageMemoryPolicy {
  using Reader = std::function<long()>;
  bool mac_chain;
  std::function<StageMemory()> sample;

  std::string refuse_stage_load(size_t planned, const std::function<void()>& pause = one_second) const {
    if (mac_chain && planned > kMacWiredCeiling) return "stage exceeds the 48 GiB wired ceiling";
    StageMemory memory = sample();
    if (!mac_chain) {
      int waited = 0;
      for (; waited < kBoostWaitS && memory.boost_may_refuse(planned); ++waited) {
        if (waited == 0)
          std::fprintf(stderr, "memory guard: the kernel holds %ld MiB back for now (a raised low watermark); the start "
                               "waits up to %d s for it\n", memory.boost_mb, kBoostWaitS);
        pause();
        memory = sample();
      }
      const std::string why = memory.refusal(planned);
      return why.empty() || waited == 0 ? why : why + " The start waited " + std::to_string(waited) + " s for that.";
    }
    if (memory.host_mb < 0) return "Darwin memory pressure or unavailable memory reading";
    return refuse_load(memory.host_mb, planned, kMacHeadroomMb);
  }

  // The watchdog's reading. An unknown dedicated or commit counter cannot establish headroom during loading.
  long available_mb() const {
    const StageMemory memory = sample();
    const long available = memory.available_mb();
    return memory.dedicated && available < 0 ? 0L : available;
  }

  static void one_second() { std::this_thread::sleep_for(std::chrono::seconds(1)); }
};

inline StageMemoryPolicy linux_stage_memory(std::string path = kMeminfo, std::string zoneinfo = kZoneinfo) {
  return {false, [path = std::move(path), zoneinfo = std::move(zoneinfo)] {
            const StartMemory s = start_memory(path, zoneinfo, page_bytes());
            StageMemory m{s.available_mb};
            m.cold_mb = s.cold_mb;
            m.boost_mb = s.boost_mb;
            m.parked_mb = s.parked_mb;
            m.lists_mb = kListsGrowMb;
            return m;
          }};
}

inline StageMemoryPolicy darwin_stage_memory(const char* advisor_mac_chain, StageMemoryPolicy::Reader available,
                                           std::string pair_meminfo = kMeminfo,
                                           std::string pair_zoneinfo = kZoneinfo) {
  if (advisor_mac_chain && std::string(advisor_mac_chain) == "1")
    return {true, [available = std::move(available)] { return StageMemory{available()}; }};
  return linux_stage_memory(std::move(pair_meminfo), std::move(pair_zoneinfo));
}

inline StageMemoryPolicy stage_memory_policy() {
#ifdef __APPLE__
  auto policy = darwin_stage_memory(std::getenv("RAGON_ADVISOR_MAC_CHAIN"), [] {
    int pressure = 0;
    size_t size = sizeof pressure;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nullptr, 0) != 0) return -1L;
    return mac_stage_available_mb(pressure, read_mac_memory());
  });
  if (policy.mac_chain) return policy;
#endif
  return {false, stage_memory};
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
