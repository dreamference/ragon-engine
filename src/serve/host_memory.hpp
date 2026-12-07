// Host memory as every server reads it (admission control, serve/admission.hpp; the Metal server,
// serve/metal_serve.mm): the plan a start holds, the reader of what the host can hand out (src/serve/host_memory.cpp)
// and the refusals of a start and of a request. Host-only, no GPU headers, so the CUDA, HIP and Metal builds share one
// rule.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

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

// The host's installed memory in MB (src/serve/host_memory.cpp); -1 when it cannot be read.
long host_total_mb();
// The host's available memory in MB, the figure the request reserve judges by, and the start check, auto-size and the
// KV page pool too unless the GPU has its own memory (memory_budget): MemAvailable on Linux; on Windows the available
// physical memory (free, zeroed and standby pages, the "Available MBytes" counter), which a GPU allocation on a
// unified-memory box takes as well; on macOS level_available_mb of the kernel's level. -1 when it cannot be read
// (src/serve/host_memory.cpp), and then nothing is judged.
long host_available_mb();

inline std::string gb(size_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f GB", bytes / 1e9);
  return b;
}

// What a server start plans to hold: its weights, its sessions and the rest it allocates (scratch, set by each
// server's plan); the CUDA plan (admission.hpp) adds the KV page pool and the prefix KV store.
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

// Why the plan cannot start with `avail_mb` of `memory` available and `reserve_mb` to keep; empty when it can.
// round_up counts a plan's last partial MB as a whole one (the Metal sizing, metal_session_plan).
inline std::string refuse_start(const MemoryPlan& p, long avail_mb, long reserve_mb,
                                const char* memory = "host memory", bool round_up = false) {
  if (avail_mb < 0) return "";  // nothing to judge by
  const long need_mb = static_cast<long>(p.total() >> 20) + (round_up && (p.total() & 0xfffff));
  if (reserve_mb <= avail_mb - need_mb) return "";
  std::ostringstream o;
  o << "ragon-serve would need " << gb(p.total()) << " (weights " << gb(p.weights) << ", " << p.session_count
    << " sessions x " << gb(p.per_session) << ", scratch " << gb(p.scratch);
  if (p.kv_pool) o << ", KV page pool " << gb(p.kv_pool);
  if (p.store) o << ", prefix KV store " << gb(p.store);
  o << ") and keep " << reserve_mb
    << " MB free, but only " << avail_mb << " MB of " << memory << " is available: short by "
    << (uint64_t(need_mb) + uint64_t(reserve_mb) - uint64_t(avail_mb))
    << " MB. Use fewer --sessions, a smaller --max-context, or stop what else "
    << "holds the memory (another model server?).";
  return o.str();
}

// Release context on entry Macs, and the existing four-slot plan on the full Metal tier.
inline constexpr uint64_t kFullMetalTier = uint64_t{128} << 30;
inline int metal_default_context(uint64_t memsize) {
  return memsize >= kFullMetalTier ? 262144 : 196608;
}
inline constexpr long kMetalStartMarginMb = 8192;

// An entry Mac, 64 up to 96 GB: one session at 196,608 tokens leaves it no slack, so it locks every snapshot at start
// (Model::slots_init) and keeps at least 16,384 MB for requests.
inline bool metal_entry_tier(uint64_t memsize) {
  return memsize >= (uint64_t{64} << 30) && memsize < (uint64_t{96} << 30);
}

// Requests are refused below 24,576 MB on a 128 GB Mac, not CUDA's 8,192: macOS defends ~15 % of memory by swapping, so
// with the server's ~95 GB locked on a 128 GB M2 Ultra a ballast aiming at 10 GB swapped 58,888 pages and stalled at
// 19.7 GB; at 22-23.6 GB available it swapped 404 pages in 300 s. A smaller Mac keeps the same share of its memory,
// an entry Mac (64 up to 96 GB) at least 16,384 MB.
inline long metal_admit_reserve_mb(uint64_t memsize) {
  const long proportional = static_cast<long>(24576 * std::min(memsize, kFullMetalTier) / kFullMetalTier);
  return metal_entry_tier(memsize) ? std::max(16384L, proportional) : proportional;
}

// A zero requested count selects the tier default. On smaller hosts try fewer slots at the same context.
// For a manually configured start, --host-reserve-mb sets its own headroom (including 0 to disable).
inline std::string metal_session_plan(MemoryPlan& p, uint64_t memsize, long avail_mb, int requested,
                                      long start_reserve_mb) {
  if (!memsize || avail_mb < 0) return "could not read macOS physical or available memory to size the Metal plan";
  const bool full_tier = memsize >= kFullMetalTier;
  const int cap = full_tier ? 4 : (memsize >= (uint64_t{96} << 30) ? 2 : 1);
  p.session_count = requested ? requested : cap;
  for (;;) {
    p.sessions = size_t(p.session_count) * p.per_session;
    if (requested && start_reserve_mb == 0) return "";
    const auto why = refuse_start(p, avail_mb, start_reserve_mb, "host memory", true);
    if (why.empty() || requested || full_tier || p.session_count == 1) return why;
    --p.session_count;
  }
}

// The Metal start's default wait for memory (--start-wait-seconds, RAGON_START_WAIT_SECONDS).
inline constexpr long kMetalStartWaitSeconds = 120;

// What metal_start_plan reads and does while it waits; injected so the tests run without a Mac or a clock.
struct StartWaitIo {
  std::function<long()> available_mb;          // host_available_mb
  std::function<void()> sleep_second;          // one second
  std::function<void(const std::string&)> log;  // one line, no newline
};

// metal_session_plan, waiting for memory that is coming back. A start refused although its plan and reserve fit
// the Mac's physical memory re-reads available memory once a second for at most wait_s seconds and starts once two
// readings in a row fit: macOS returns a stopped server's locked pages over about a minute (128 GB M2 Ultra: 39,321 MB
// available seconds after a 4 x 262,144 server stopped, 128,450 MB a minute later), so an update or a supervisor
// restart would otherwise be refused. A plan above physical memory, unreadable memory or wait_s 0 refuses at once.
// At the bound a plan that fits the last reading starts; else the reason ends "(after waiting N s)". avail_mb is
// left at the last reading.
inline std::string metal_start_plan(MemoryPlan& p, uint64_t memsize, long& avail_mb, int requested, long start_reserve_mb,
                                    long wait_s, const StartWaitIo& io) {
  std::string why = metal_session_plan(p, memsize, avail_mb, requested, start_reserve_mb);
  if (why.empty() || wait_s <= 0 || avail_mb < 0 || !memsize) return why;
  if (!refuse_start(p, long(memsize >> 20), start_reserve_mb, "host memory", true).empty()) return why;
  const long need_mb = long(p.total() >> 20) + bool(p.total() & 0xfffff) + start_reserve_mb;
  int fit = 0;
  for (long t = 0; t < wait_s; ++t) {
    if (t % 10 == 0)
      io.log("waiting for memory: " + std::to_string(avail_mb) + " MB available, need " + std::to_string(need_mb) +
             " MB, " + std::to_string(wait_s - t) + " s left");
    io.sleep_second();
    avail_mb = io.available_mb();
    why = metal_session_plan(p, memsize, avail_mb, requested, start_reserve_mb);
    fit = why.empty() ? fit + 1 : 0;
    if (fit == 2) {
      io.log("memory available after " + std::to_string(t + 1) + " s: " + std::to_string(avail_mb) + " MB");
      return "";
    }
  }
  return why.empty() ? why : why + " (after waiting " + std::to_string(wait_s) + " s)";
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
