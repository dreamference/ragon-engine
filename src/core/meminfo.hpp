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
  long parked_mb = 0;      // free pages in the kernel's lists per CPU, which MemAvailable leaves out; 0 when not printed
};

// The kernel counts the file cache as available except min(half of it, the zones' low watermarks). So a box whose cache
// is empty reads higher than the same box with a full one, by up to the low watermarks: 3,515 MiB on a DGX Spark with
// vm.min_free_kbytes 1048576 and vm.watermark_scale_factor 200. A load of 90 GB of files fills the cache. A zone's
// "low" includes its "boost": pages the kernel adds when memory is fragmented, up to 8,964 MiB on the same box, and
// takes back only when it next reclaims memory. An idle box can keep it for hours, so it counts in full.
//
// The kernel also keeps freed pages in lists per CPU, for the next allocation there. MemFree and MemAvailable leave them
// out, 788 to 2,800 MiB on the same box, and the lists fill and empty while programs run. A start counts them beside
// MemAvailable, as an estimate for the host as a whole: it says how much is free, not that one request can have it. A
// request cannot use pages that lie in another CPU's list, in a zone or on a node it may not take from, or in smaller
// pieces than it asks for, unless the kernel first moves them back to the common free pages. The kernel does that in some
// cases only: a request that may not wait, that is tried once, or whose search for memory to reclaim finds none can fail
// with these pages still in the lists.
//
// The zones are another file, and a boost or the lists' pages can come or go between two reads: they are read before and
// after meminfo, and the higher low watermark and the lower count of the lists hold.
struct ZoneCounters {
  long low = -1, boost = 0;  // the zones' "low" together, and the boost in it; -1 when it cannot be read
  long parked = 0;           // the pages in the lists of all zones and CPUs
};

inline ZoneCounters read_zones(const std::string& zoneinfo) {
  ZoneCounters z;
  std::ifstream f(zoneinfo);
  std::string line, key;
  while (std::getline(f, line)) {
    std::istringstream l(line);
    long pages = 0;
    if (!(l >> key >> pages)) continue;
    if (key == "boost") z.boost += pages;
    if (key == "low") z.low = std::max(z.low, 0L) + pages;
    if (key == "count:") z.parked += pages;
  }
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
  s.parked_mb = std::min(before.parked, after.parked) * page_kb / 1024;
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
