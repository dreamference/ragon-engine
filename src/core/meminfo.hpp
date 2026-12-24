// The host's available memory as Linux reports it: the one reader of /proc/meminfo's MemAvailable, shared by the
// servers' admission (serve/host_memory.hpp) and the advisor stages' memory guard (advisor/memory_guard.hpp).
// Host-only, no GPU headers.
#pragma once

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#ifdef __linux__
#include <unistd.h>
#endif

namespace ragon {

// The counters of one /proc/meminfo-shaped file, taken in one read: figures of two reads belong to two moments.
struct Meminfo {
  long available_mb = -1;  // MemAvailable in MiB (the file's kB / 1024); -1 when it cannot be read
  long file_kb = -1;       // the file cache, Active(file) + Inactive(file); -1 without both
};

inline Meminfo read_meminfo(const std::string& path) {
  Meminfo m;
  long active = -1, inactive = -1;
  std::ifstream f(path);
  std::string line, key;
  while (std::getline(f, line)) {
    std::istringstream l(line);
    long kb = 0;
    if (!(l >> key >> kb)) continue;
    if (key == "MemAvailable:") m.available_mb = kb / 1024;
    if (key == "Active(file):") active = kb;
    if (key == "Inactive(file):") inactive = kb;
  }
  if (active >= 0 && inactive >= 0) m.file_kb = active + inactive;
  return m;
}

inline long mem_available_mb(const std::string& path) { return read_meminfo(path).available_mb; }

// What a start may count on, in MiB.
struct StartMemory {
  long available_mb = -1;  // MemAvailable
  long cold_mb = -1;       // what it still loses while files are read, with no memory taken; -1 when unreadable
  long boost_mb = 0;       // the part of the low watermarks the kernel has added for now; it is in the two above
  long parked_mb = 0;      // what the kernel's free lists per CPU may still take off MemAvailable (ZoneCounters::room)
};

// The kernel counts the file cache as available except min(half of it, the zones' low watermarks). So a box whose cache
// is empty reads higher than the same box with a full one, by up to the low watermarks: 3,515 MiB on a DGX Spark with
// vm.min_free_kbytes 1048576 and vm.watermark_scale_factor 200. A load of 90 GB of files fills the cache. A zone's
// "low" includes its "boost": pages the kernel adds when memory is fragmented, up to 8,964 MiB on the same box, and
// takes back only when it next reclaims memory. An idle box can keep it for hours, so it counts in full.
//
// The kernel also keeps freed pages in lists per CPU, for the next allocation there. They are in no counter: MemFree and
// MemAvailable have lost them. A list holds up to its limit, the zone's low watermark split over the CPUs, 3,497 MiB
// together on the same box, and fills while programs run. A box started a stage with 788 MiB in the lists;
// when the stage had ended it had 1,142 MiB less available than before, and 1,122 more in the lists. So what the lists
// lack of their limits counts as taken. The limit is `high_min`: with little memory free the kernel brings a list's
// changing limit, `high`, back to it. Kernels that print no `high_min` have one limit, `high`.
//
// The zones are another file, and a boost or the lists' pages can come or go between two reads: they are read before and
// after meminfo, and the higher low watermark and the shorter lists count.
struct ZoneCounters {
  long low = -1, boost = 0;  // the zones' "low" together, and the boost in it; -1 when it cannot be read
  long room = 0;             // what the lists per CPU lack of their limits, each list by itself
};

inline ZoneCounters read_zones(const std::string& zoneinfo) {
  ZoneCounters z;
  std::ifstream f(zoneinfo);
  std::string line, key;
  long held = 0, limit = 0;
  const auto end_list = [&] {
    z.room += std::max(limit - held, 0L);
    held = limit = 0;
  };
  while (std::getline(f, line)) {
    std::istringstream l(line);
    long n = 0;
    if (!(l >> key >> n)) continue;
    if (key == "boost") z.boost += n;
    if (key == "low") z.low = std::max(z.low, 0L) + n;
    if (key == "cpu:") end_list();
    if (key == "count:") held = n;
    if (key == "high:" || key == "high_min:") limit = n;  // high_min comes after high
  }
  end_list();
  return z;
}

inline StartMemory start_memory(const std::string& meminfo, const std::string& zoneinfo, long page_bytes) {
  const ZoneCounters before = read_zones(zoneinfo);
  const Meminfo m = read_meminfo(meminfo);
  const ZoneCounters after = read_zones(zoneinfo), w = after.low > before.low ? after : before;
  StartMemory s;
  s.available_mb = m.available_mb;
  if (m.file_kb < 0 || before.low < 0 || after.low < 0) return s;
  const long page_kb = page_bytes / 1024, low_kb = w.low * page_kb;
  s.cold_mb = (low_kb - std::min(m.file_kb / 2, low_kb) + 1023) / 1024;
  s.boost_mb = (w.boost * page_kb + 1023) / 1024;
  s.parked_mb = (std::max(before.room, after.room) * page_kb + 1023) / 1024;
  return s;
}

inline long page_bytes() {
#ifdef __linux__
  return sysconf(_SC_PAGESIZE);
#else
  return 4096;
#endif
}

}  // namespace ragon
