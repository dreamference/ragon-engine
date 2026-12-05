// Host memory as both servers read it (admission control, serve/admission.hpp; the Metal server, serve/metal_serve.mm):
// what the kernel can hand out without compressing or swapping, and the refusal a request gets below the reserve.
// Host-only, no GPU headers, so the CUDA and the Metal builds share one rule.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace ragon::serve {

// MemAvailable in MB from a /proc/meminfo-shaped file; -1 when it cannot be read.
inline long mem_available_mb(const std::string& path) {
  std::ifstream f(path);
  std::string key;
  long kb = 0;
  std::string unit;
  while (f >> key >> kb) {
    std::getline(f, unit);
    if (key == "MemAvailable:") return kb / 1024;
  }
  return -1;
}

// macOS has no MemAvailable. Available there is the kernel's own figure, kern.memorystatus_level (the percent of
// memory jetsam counts as available) of hw.memsize. vm_stat's free + file-backed + purgeable pages is not usable while
// memory is being taken: free pages saw-tooth by ~12 GB about once a second (an M2 Ultra under the gate's ballast read
// a median 18.5 GB, a minimum 5.4 GB, while the level held 18-19 % = 24 GB); idle both read ~127 GB of 128 GiB.
inline long level_available_mb(long level_percent, uint64_t memsize) {
  if (level_percent < 0 || level_percent > 100 || !memsize) return -1;
  return long(memsize / 100 * uint64_t(level_percent) >> 20);
}

// This host's available memory in MB; -1 when it cannot be read.
inline long mem_available_mb() {
#ifdef __APPLE__
  int level = -1;
  uint64_t memsize = 0;
  size_t n = sizeof level, m = sizeof memsize;
  if (sysctlbyname("kern.memorystatus_level", &level, &n, nullptr, 0) != 0) return -1;
  if (sysctlbyname("hw.memsize", &memsize, &m, nullptr, 0) != 0) return -1;
  return level_available_mb(level, memsize);
#else
  return mem_available_mb("/proc/meminfo");
#endif
}

inline std::string gb(size_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f GB", bytes / 1e9);
  return b;
}

// What a server start plans to hold: its weights, its sessions and the rest it allocates (scratch); the CUDA plan
// (admission.hpp) adds the KV page pool and the prefix KV store.
struct MemoryPlan {
  size_t weights = 0, per_session = 0, sessions = 0, scratch = 0;
  int session_count = 0;
  // P4b: the KV page pool (its pages and the reserved page 0), and the pages it hands out; 0 without --kv-pages.
  size_t kv_pool = 0;
  long kv_pool_pages = 0;
  // P4f: the prefix KV store's arena with the page pool (allocated before the pool, from the same budget); 0 flat.
  size_t store = 0;
  size_t total() const { return weights + sessions + scratch + kv_pool + store; }
};

// The bytes of the *.safetensors files in a checkpoint directory (what the engine uploads, within a few percent).
inline size_t checkpoint_bytes(const std::string& dir) {
  size_t n = 0;
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return 0;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec))
    if (e.path().extension() == ".safetensors") n += std::filesystem::file_size(e.path(), ec);
  return n;
}

// Why the plan cannot start on a host with `avail_mb` available and `reserve_mb` to keep; empty when it can.
inline std::string refuse_start(const MemoryPlan& p, long avail_mb, long reserve_mb) {
  if (avail_mb < 0) return "";  // no /proc/meminfo: nothing to judge by
  const long need_mb = static_cast<long>(p.total() >> 20);
  if (need_mb + reserve_mb <= avail_mb) return "";
  std::ostringstream o;
  o << "ragon-serve would need " << gb(p.total()) << " (weights " << gb(p.weights) << ", " << p.session_count
    << " sessions x " << gb(p.per_session) << ", scratch " << gb(p.scratch);
  if (p.kv_pool) o << ", KV page pool " << gb(p.kv_pool);
  if (p.store) o << ", prefix KV store " << gb(p.store);
  o << ") and keep " << reserve_mb
    << " MB free, but only " << avail_mb << " MB of host memory is available: short by "
    << (need_mb + reserve_mb - avail_mb) << " MB. Use fewer --sessions, a smaller --max-context, or stop what else "
    << "holds the memory (another model server?).";
  return o.str();
}

// The 503 a generation request gets while the host is below the admission reserve; empty when it may run.
inline std::string refuse_request(long avail_mb, long reserve_mb) {
  if (avail_mb < 0 || avail_mb >= reserve_mb) return "";
  std::ostringstream o;
  o << "host memory low: " << avail_mb << " MB available, below the " << reserve_mb
    << " MB this server keeps free; the request was not started (retry later)";
  return o.str();
}

}  // namespace ragon::serve
