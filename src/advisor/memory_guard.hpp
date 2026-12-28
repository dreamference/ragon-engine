// A GLM-5.3 stage process keeps clear of its box's OOM killer. The run boxes' earlyoom sends SIGTERM at MemAvailable
// <= 5 % (6.1 GiB) with swap ignored and picks the largest OTHER process first: a stage that runs the box down takes the
// desktop and the node's services with it before itself. The watchdog checks MemAvailable every 100 ms and exits below
// kFloorMb, 1.9 GiB above earlyoom's line. Host-only.
#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <fstream>
#include <cstdint>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include "advisor/last_words.hpp"
#include "core/mac_memory.hpp"
#include "core/meminfo.hpp"

namespace ragon::advisor {

// A DGX Spark pair start requires 10,240 MiB after charging the plan and cold file cache.
// A stage within its plan leaves at least 8,192 MiB of MemAvailable alone. Readings between 8,192 and 10,240 MiB
// are normal because the start reserve includes credit for free pages in the per-CPU lists.
inline constexpr long kStartReserveMb = 10240;
inline constexpr long kFloorMb = 8192;
inline constexpr int kLowMemoryExit = 75;  // EX_TEMPFAIL: run again once the box has the memory
// How long a start waits, in seconds, when a raised low watermark may be all that keeps it from loading. A kernel that is
// reclaiming memory takes the raise back in one to two seconds; an idle one does not, and the start is then refused.
inline constexpr int kBoostWaitS = 30;
// List pages count only at admission. They provide no reserve once the stage starts.
inline constexpr long kParkedMostMb = kStartReserveMb - kFloorMb;
// What a stage plans for the free pages that the kernel takes into its lists per CPU while the stage loads and works, in
// MiB: MemAvailable falls by them as if the stage held them. Only Linux keeps such lists (StageMemory::cpu_lists).
// Measured on a DGX Spark pair with full stores, seven starts, from the start to the lowest MemAvailable: at most 502 on
// the first box, 243 to 1,312 on the second. The largest takes 98 MiB of the 2,048 between kStartReserveMb and kFloorMb.
inline constexpr long lists_grow_mb(int stage) { return stage == 0 ? 1008 : 1214; }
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
      << " MiB. Stop the model server or what else holds the memory.";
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

// What a stage takes from its box. All but `planned` is 0 unless the caller holds it.
struct StageNeed {
  size_t planned;      // on the GPU
  long driver_mb = 0;  // dedicated memory left free beside the reserve, for what the driver rounds up
  long pinned_mb = 0;  // host memory pinned for the upload
  size_t host = 0;     // ordinary host memory, which Windows charges to the commit as well
};

// What a stage's box has, in MiB, read before the weights load; -1 is unreadable. `dedicated` is a Windows box, whose
// stage lives in the adapter's dedicated segment: the segment, host memory, system commit and process commit are four
// limits, none of which stands in for another. An allocation past the segment spills into shared memory without an
// error, so the plan must fit the segment beforehand. Elsewhere host memory alone decides.
// Every refusal names the whole shortfall and the one thing to do about it. The product's planner answers the same
// readings in the same words (tests/tools/windows_pair_memory.json).
struct StageMemory {
  long host_mb;
  long dedicated_mb = -1;  // the segment less what every process holds in it
  long commit_mb = -1;
  bool dedicated = false;
  long dedicated_total_mb = -1;
  long process_commit_mb = -1;
  long page_file_mb = -1;  // the page files' size now; unknown in another box's receipt
  long cold_mb = 0;  // the part of host_mb that filling the file cache takes (start_memory), read at a start
  long boost_mb = 0;  // the kernel's raise of the low watermarks, which lowers host_mb or adds to cold_mb (start_memory)
  long parked_mb = 0;  // free pages in the kernel's lists per CPU, not in host_mb (start_memory)
  bool cpu_lists = false;  // the kernel keeps such lists (Linux): a stage plans for their growth (lists_grow_mb)
  const char* unread = nullptr;  // why the adapter gave no reading (gpu::own_memory), for whoever says the consequence

  // Why a dedicated box cannot hold any stage: a reading is missing or contradicts another, or the segment is below
  // 98,048 MiB. Empty otherwise.
  std::string box_refusal() const {
    // gpu::own_memory reports a total of 0 when the adapter's usage is unreadable.
    if (!dedicated || dedicated_total_mb <= 0 || dedicated_mb < 0 || dedicated_mb > dedicated_total_mb)
      return not_known("the GPU's dedicated memory and its use");
    if (host_mb < 0) return not_known("available host memory");
    if (commit_mb < 0) return not_known("available system commit");
    if (process_commit_mb < 0) return not_known("available process commit");
    if (dedicated_total_mb >= kCarveOutMb) return {};
    return "dedicated GPU memory: the adapter has " + std::to_string(dedicated_total_mb) +
           " MiB and the stage needs at least " + std::to_string(kCarveOutMb) +
           " MiB. Set the dedicated GPU memory to 96 GiB.";
  }

  std::string refusal(size_t planned) const { return refusal(StageNeed{planned}); }

  // Why a stage that takes `need` must not load on this box; empty when it may.
  std::string refusal(const StageNeed& need) const {
    if (!dedicated) {
      const std::string why = refuse_load(host_mb, need.planned, kStartReserveMb, cold_mb, parked_mb);
      if (why.empty() || boost_mb <= 0) return why;
      return why + " The kernel holds " + std::to_string(boost_mb) +
             " MiB of the box back for now (a raised low watermark), until it next reclaims memory. To end that at once, "
             "as root: `sysctl -w vm.watermark_scale_factor=$(sysctl -n vm.watermark_scale_factor)`.";
    }
    if (std::string why = box_refusal(); !why.empty()) return why;
    std::ostringstream o;
    const long free_mb = kDedicatedReserveMb + need.driver_mb;
    if (const int64_t lack = short_by(dedicated_mb, need.planned, free_mb); lack > 0) {
      o << "dedicated GPU memory: the stage plans " << whole_mb(need.planned) << " MiB and must leave " << free_mb
        << " MiB free, but only " << dedicated_mb << " of " << dedicated_total_mb << " MiB is free and other programs hold "
        << dedicated_total_mb - dedicated_mb << " MiB: short by " << lack
        << " MiB, which would spill into shared memory. Close what else uses the GPU.";
      return o.str();
    }
    // The stage's weights are not host memory here, but Windows and the load's staging need this much of it.
    const int64_t host_need = kStartReserveMb + need.pinned_mb + whole_mb(need.host);
    if (host_mb < host_need) {
      o << "host memory: " << host_mb << " MiB is available and the stage needs " << host_need << " MiB: short by "
        << host_need - host_mb << " MiB. Close other programs.";
      return o.str();
    }
    // Windows charges dedicated allocations to the commit as well.
    const size_t bytes = need.planned + need.host;
    if (const int64_t lack = short_by(commit_mb, bytes, kStartReserveMb); lack > 0) {
      o << "system commit: the stage plans " << whole_mb(bytes) << " MiB and must leave " << kStartReserveMb
        << " MiB, but only " << commit_mb << " MiB is available: short by " << lack << " MiB. " << page_file_advice(lack);
      return o.str();
    }
    // The system has the commit and this process does not get it: only a job object's limit does that.
    if (const int64_t lack = short_by(process_commit_mb, bytes, kStartReserveMb); lack > 0) {
      o << "process commit: the stage plans " << whole_mb(bytes) << " MiB and must leave " << kStartReserveMb
        << " MiB, but this process can commit only " << process_commit_mb << " MiB: short by " << lack
        << " MiB. Remove the memory limit of the Windows job that starts it.";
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
  static std::string not_known(const std::string& what) {
    return what + ": not known, and the stage does not load without it. Read this computer's memory again.";
  }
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

// Take a fresh sample for admission or the watchdog using the counters for this platform; `mac_chain`: the reading of
// a Mac in the chain, which counts no memory while the kernel reports pressure. Each program links its own.
StageMemory stage_memory(bool mac_chain);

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
  std::function<void()> refresh_lists{};

  std::string refuse_stage_load(size_t planned, const std::function<void()>& pause = one_second,
                                const std::function<void(long)>& waiting = {}) const {
    if (mac_chain && planned > kMacWiredCeiling) return "stage exceeds the 48 GiB wired ceiling";
    StageMemory memory = sample();
    if (!mac_chain) {
      int waited = 0;
      bool refreshed = false;
      for (; waited < kBoostWaitS && !memory.refusal(planned).empty(); ++waited) {
        const bool boost = memory.boost_may_refuse(planned);
        const bool lists = memory.cpu_lists && memory.host_mb >= 0 && memory.parked_mb > 0 &&
            memory.parked_mb <= LONG_MAX - memory.host_mb &&
            refuse_load(memory.host_mb + memory.parked_mb, planned, kStartReserveMb, memory.cold_mb).empty();
        if (!boost && !lists) break;
        if (lists && !refreshed && refresh_lists) {
          refresh_lists();
          refreshed = true;
        }
        if (waited == 0 && boost && waiting) waiting(memory.boost_mb);
        pause();
        memory = sample();
      }
      std::string why = memory.refusal(planned);
      if (why.empty()) return why;
      if (memory.unread) why += std::string(" (") + memory.unread + ")";
      return waited == 0 ? why : why + " The start waited " + std::to_string(waited) + " s for that.";
    }
    if (memory.host_mb < 0) return "Darwin memory pressure or unavailable memory reading";
    return refuse_load(memory.host_mb, planned, kMacHeadroomMb);
  }

  // The watchdog's reading. An unknown dedicated or commit counter cannot establish headroom during loading.
  long available_mb() const { return available_mb(sample()); }
  static long available_mb(const StageMemory& memory) {
    const long available = memory.available_mb();
    return memory.dedicated && available < 0 ? 0L : available;
  }

  static void one_second() { std::this_thread::sleep_for(std::chrono::seconds(1)); }
};

inline StageMemoryPolicy linux_stage_memory(std::string path = kMeminfo, std::string zoneinfo = kZoneinfo) {
  const bool live = path == kMeminfo && zoneinfo == kZoneinfo;
  return {false, [path = std::move(path), zoneinfo = std::move(zoneinfo)] {
            const StartMemory s = start_memory(path, zoneinfo, page_bytes());
            StageMemory m{s.available_mb};
            m.cold_mb = s.cold_mb;
            m.boost_mb = s.boost_mb;
            m.parked_mb = s.parked_mb;
            m.cpu_lists = true;
            return m;
          }, [live] {
            // A read requests a per-CPU VM update where permitted. Admission still needs a fresh sample.
            if (live) std::ifstream("/proc/sys/vm/stat_refresh").get();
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
  auto policy = darwin_stage_memory(std::getenv("RAGON_ADVISOR_MAC_CHAIN"), [] { return stage_memory(true).host_mb; });
  if (policy.mac_chain) return policy;
#endif
  return {false, [] { return stage_memory(false); }};
}

// From the first weight allocation through serving, sample every period. Linux skips an
// unreadable runtime sample. The Mac chain defers on pressure, a failed read or low headroom.
class MemoryWatchdog {
 public:
  // `unread`: why the adapter gave no reading (StageMemory), or null.
  using OnLow = std::function<void(long avail_mb, const char* unread)>;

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

  // One line on stderr, if somebody reads it, then exit code kLowMemoryExit (last_words.hpp).
  static void exit_low(long avail_mb, const char* unread) {
    last_words("memory guard: MemAvailable " + std::to_string(avail_mb) + " MiB is below the " + std::to_string(kFloorMb) +
                   " MiB floor; the stage exits (code " + std::to_string(kLowMemoryExit) +
                   ") before the box's OOM killer picks another process" +
                   (unread ? std::string(" (") + unread + ")\n" : "\n"),
               kLowMemoryExit);
  }

 private:
  MemoryWatchdog(StageMemoryPolicy policy, long floor_mb, std::chrono::milliseconds period, OnLow on_low)
      : policy_(std::move(policy)), floor_mb_(floor_mb), period_(period), on_low_(std::move(on_low)) {
    thread_ = std::thread([this] { run(); });
  }

  static void exit_mac_low(long available, const char*) {
    last_words(available < 0
                   ? std::string("memory guard: Darwin memory pressure or unavailable memory reading; deferring stage\n")
                   : "memory guard: " + std::to_string(available) + " MiB available, below 16 GiB; deferring stage\n",
               kLowMemoryExit);
  }

  void run() {
    std::unique_lock<std::mutex> l(m_);
    while (!stop_) {
      const StageMemory memory = policy_.sample();
      const long avail = policy_.available_mb(memory);
      if (avail < floor_mb_ && (policy_.mac_chain || avail >= 0)) {
        l.unlock();
        on_low_(avail, memory.unread);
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
