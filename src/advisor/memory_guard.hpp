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

#include "core/mac_memory.hpp"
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

// The least dedicated capacity DXGI may report, in MiB: 256 below 96 GiB, as a box set to 96 GiB has read 95.8 GiB.
inline constexpr long kCarveOutMb = 96 * 1024 - 256;
// What a stage leaves free of the dedicated segment: the desktop's share, the driver's headroom and what the plan does
// not count. So nothing more is set aside for other programs; only what they are measured to hold is not free.
inline constexpr long kDedicatedReserveMb = 12288;
// What the page file size a refusal names has above the shortfall: the packed check's rows (512 MiB at 4,096 tokens),
// a peak up to 256 MiB above the plan, and other programs' changes between two readings (572 MiB in 95 minutes).
inline constexpr long kPageFileSpareMb = 2048;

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
  long page_file_mb = -1;  // the page files' size now; unknown in another box's receipt

  // Why the dedicated segment, once read, is too small for any stage; empty at 98,048 MiB and above.
  std::string carve_out_refusal() const {
    if (dedicated_total_mb >= kCarveOutMb) return {};
    return "dedicated GPU memory: the adapter has " + std::to_string(dedicated_total_mb) +
           " MiB and the stage needs at least " + std::to_string(kCarveOutMb) +
           " MiB. Set the dedicated GPU memory to 96 GiB.";
  }

  // Why a stage that plans `planned` bytes must not load on this box; empty when it may.
  std::string refusal(size_t planned) const {
    if (!dedicated) return refuse_load(host_mb, planned);
    if (dedicated_total_mb < 0 || dedicated_mb < 0)
      return "cannot read the GPU's dedicated memory and its use; the stage does not load without them";
    if (host_mb < 0) return "cannot read available host memory; the stage does not load without it";
    if (commit_mb < 0) return "cannot read available system commit; the stage does not load without it";
    if (std::string why = carve_out_refusal(); !why.empty()) return why;
    std::ostringstream o;
    if (const int64_t lack = short_by(dedicated_mb, planned, kDedicatedReserveMb); lack > 0) {
      o << "dedicated GPU memory: the stage plans " << whole_mb(planned) << " MiB and must leave " << kDedicatedReserveMb
        << " MiB free, but only " << dedicated_mb << " of " << dedicated_total_mb << " MiB is free and other programs hold "
        << dedicated_total_mb - dedicated_mb << " MiB: short by " << lack
        << " MiB, which would spill into shared memory. Close what else uses the GPU, or move the cut.";
      return o.str();
    }
    // The stage's weights are not host memory here, but Windows and the load's staging need this much of it.
    if (host_mb < kStartReserveMb) {
      o << "host memory: " << host_mb << " MiB is available and the stage needs " << kStartReserveMb << " MiB: short by "
        << kStartReserveMb - host_mb << " MiB. Close other programs.";
      return o.str();
    }
    return commit_refusal(planned);
  }

  // Why the box cannot commit `bytes` more, the plan and what the caller holds beside it; empty when it can. Windows
  // charges dedicated allocations to the system commit as well.
  std::string commit_refusal(size_t bytes) const {
    std::ostringstream o;
    if (const int64_t lack = short_by(commit_mb, bytes, kStartReserveMb); lack > 0) {
      o << "system commit: the stage plans " << whole_mb(bytes) << " MiB and must leave " << kStartReserveMb
        << " MiB, but only " << commit_mb << " MiB is available: short by " << lack << " MiB. " << page_file_advice(lack);
      return o.str();
    }
    if (process_commit_mb < 0) return "cannot read available process commit; the stage does not load without it";
    if (const int64_t lack = short_by(process_commit_mb, bytes, kStartReserveMb); lack > 0) {
      o << "process commit: the stage plans " << whole_mb(bytes) << " MiB and must leave " << kStartReserveMb
        << " MiB, but this process can commit only " << process_commit_mb << " MiB: short by " << lack
        << " MiB. Check the process or job memory limit.";
      return o.str();
    }
    return {};
  }
  long available_mb() const {
    return dedicated ? std::min({host_mb, dedicated_mb, commit_mb, process_commit_mb}) : host_mb;
  }

 private:
  // Rounded up without adding to `bytes`, which would wrap in size_t's last MiB.
  static int64_t whole_mb(size_t bytes) { return int64_t(bytes >> 20) + ((bytes & ((size_t(1) << 20) - 1)) != 0); }
  // Windows grows a page file of automatic size only once memory is short, and a load has run out of commit first. So
  // the person sets the size: what the file has now, the shortfall and the spare, in whole GiB.
  std::string page_file_advice(int64_t lack) const {
    std::ostringstream o;
    if (page_file_mb < 0) {
      o << "Enlarge that computer's page file by at least " << lack + kPageFileSpareMb << " MB";
    } else {
      o << "The page file is " << page_file_mb << " MB now";
    }
    o << ". The size that Windows manages does not grow in time for this load. In Windows, open System, Advanced system "
         "settings, Performance, Settings, Advanced, Virtual memory, Change. Turn off the automatic size and choose "
         "Custom size";
    if (page_file_mb >= 0) {
      const int64_t size = (page_file_mb + lack + kPageFileSpareMb + 1023) / 1024 * 1024;
      o << ", then enter " << size << " MB as both the initial and the maximum size";
    }
    o << ".";
    return o.str();
  }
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

  std::string refuse_stage_load(size_t planned) const {
    if (mac_chain && planned > kMacWiredCeiling) return "stage exceeds the 48 GiB wired ceiling";
    const StageMemory memory = sample();
    if (!mac_chain) return memory.refusal(planned);
    if (memory.host_mb < 0) return "Darwin memory pressure or unavailable memory reading";
    return refuse_load(memory.host_mb, planned, kMacHeadroomMb);
  }

  // The watchdog's reading. An unknown dedicated or commit counter cannot establish headroom during loading.
  long available_mb() const {
    const StageMemory memory = sample();
    const long available = memory.available_mb();
    return memory.dedicated && available < 0 ? 0L : available;
  }
};

inline StageMemoryPolicy linux_stage_memory(std::string path = kMeminfo) {
  return {false, [path = std::move(path)] { return StageMemory{mem_available_mb(path)}; }};
}

inline StageMemoryPolicy darwin_stage_memory(const char* advisor_mac_chain, StageMemoryPolicy::Reader available,
                                           std::string pair_meminfo = kMeminfo) {
  if (advisor_mac_chain && std::string(advisor_mac_chain) == "1")
    return {true, [available = std::move(available)] { return StageMemory{available()}; }};
  return linux_stage_memory(std::move(pair_meminfo));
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
