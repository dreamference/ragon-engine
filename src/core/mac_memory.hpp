// What macOS can hand out, from the kernel's page counters: the one reading behind the Metal server's request guard
// (serve/metal_serve.mm) and the Mac advisor stage's memory guard (advisor/memory_guard.hpp). Host-only.
#pragma once

#include <algorithm>
#include <cstdint>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace ragon {

// The counters of host_statistics64 the reading needs, in pages of `page` bytes; page 0 is a failed read.
struct MacMemory {
  uint64_t page = 0;
  uint64_t free = 0;         // counts the speculative pages too
  uint64_t speculative = 0;  // read ahead from files, so also in `external`
  uint64_t external = 0;     // file-backed
  uint64_t purgeable = 0;    // the owner lets the kernel discard them; also in `internal`
  uint64_t internal = 0;     // anonymous: programs' own memory
};

inline uint64_t mac_available_bytes(const MacMemory& m) {
  return (m.free - std::min(m.free, m.speculative) + m.external + m.purgeable) * m.page;
}
inline uint64_t mac_anonymous_bytes(const MacMemory& m) {
  return (m.internal - std::min(m.internal, m.purgeable)) * m.page;
}

// The MiB macOS can hand out without compressing or swapping: free, file-backed and purgeable pages; -1 for a failed
// read. The kernel's own percentage (kern.memorystatus_level) also counts programs' active and inactive memory:
// 20,500 MiB taken by another program moved it from 92 to 91 % on a 64 GB Mac.
inline long mac_available_mb(const MacMemory& m) { return m.page ? long(mac_available_bytes(m) >> 20) : -1; }

// The MiB a running server's request reserve is judged by. The start accepts a Mac by the kernel's percentage
// (`level_mb`), which counts anonymous memory as available, so what was there once the server was `ready` stays
// counted, and only what programs together take beyond that lowers the reading (what one gives back another can take).
// Without it a 64 GB Mac's default start reads 16,106 MiB with nothing else running, under its 16,384 MiB reserve, and
// refuses its own requests. Never above level_mb, and level_mb itself when the counters could not be read.
inline long mac_request_mb(const MacMemory& now, const MacMemory& ready, long level_mb) {
  if (!now.page || !ready.page) return level_mb;
  const uint64_t accepted = std::min(mac_anonymous_bytes(now), mac_anonymous_bytes(ready));
  const long mb = long((mac_available_bytes(now) + accepted) >> 20);
  return level_mb < 0 ? mb : std::min(level_mb, mb);
}

// The `ready` sample above. It is taken once, so one failed read would leave the server blind to other programs until
// its restart: up to kMacReadyReads reads, kMacReadyPauseMs apart (0.2 s in all), before the first request is accepted.
// Never later: memory other programs took meanwhile would count as there from the start.
inline constexpr int kMacReadyReads = 5, kMacReadyPauseMs = 50;
template <class Read, class Pause>
MacMemory mac_ready_memory(Read read, Pause pause) {
  MacMemory m = read();
  for (int reads = 1; !m.page && reads < kMacReadyReads; ++reads) {
    pause(kMacReadyPauseMs);
    m = read();
  }
  return m;
}

#ifdef __APPLE__
inline MacMemory read_mac_memory() {
  static const host_t host = mach_host_self();  // every call takes another reference on the port
  vm_size_t page = 0;
  vm_statistics64_data_t s{};
  mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
  if (host_page_size(host, &page) != KERN_SUCCESS ||
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&s), &n) != KERN_SUCCESS)
    return {};
  return {page, s.free_count, s.speculative_count, s.external_page_count, s.purgeable_count, s.internal_page_count};
}
#endif

}  // namespace ragon
