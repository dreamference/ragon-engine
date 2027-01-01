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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/mac_memory.hpp"
#include "core/meminfo.hpp"
#include "core/prompt_image.hpp"

namespace ragon::serve {

using ragon::mem_available_mb;  // core/meminfo.hpp: the one reader of MemAvailable

// macOS has no MemAvailable. A start there is judged by the kernel's own figure, kern.memorystatus_level (the percent of
// memory jetsam counts as available) of hw.memsize. It counts other programs' ordinary memory as available, so the
// running server's request guard reads mac_request_mb (core/mac_memory.hpp) instead.
inline long level_available_mb(long level_percent, uint64_t memsize) {
  if (level_percent < 0 || level_percent > 100 || !memsize) return -1;
  return long(memsize / 100 * uint64_t(level_percent) >> 20);
}

// The Metal server's startup line on its request guard. Counters that could not be read say so and name no held memory:
// "0 MB held" would read as a Mac with no other program.
inline std::string mac_ready_line(const MacMemory& ready, long level_mb) {
  const std::string mb = std::to_string(mac_request_mb(ready, ready, level_mb));
  if (!ready.page)
    return "macOS's memory counters could not be read: ready with " + mb + " MB available for requests by the kernel's "
           "percentage alone, which does not see other programs' ordinary memory";
  return "ready with " + mb + " MB available for requests, " + std::to_string(mac_anonymous_bytes(ready) >> 20) +
         " MB of it held by programs";
}

// The host's installed memory in MB (src/serve/host_memory.cpp); -1 when it cannot be read.
long host_total_mb();
// The host's available memory in MB, the figure the request reserve judges by (the Metal server's: mac_request_mb), and
// the start check, auto-size and the KV page pool too unless the GPU has its own memory (memory_budget): MemAvailable on Linux; on Windows the available
// physical memory (free, zeroed and standby pages, the "Available MBytes" counter), which a GPU allocation on a
// unified-memory box takes as well; on macOS level_available_mb of the kernel's level. -1 when it cannot be read
// (src/serve/host_memory.cpp), and then nothing is judged.
long host_available_mb();

// Whether macOS takes back what this program frees: called first in main, before any thread, by the Mac server and by
// every program that decodes pictures on a Mac. By default the allocator keeps large freed blocks without a limit,
// and macOS goes on charging them: 1,879 MiB for a picture whose decoding never held more than 1,277, 24 GiB after 24
// blocks of growing size, 3,231 for text requests of up to 64 MiB. No call gives them back
// (malloc_zone_pressure_relief does nothing); only MallocLargeCache=0 in the environment a program starts with does,
// so this starts the program again with it, once: the same process, with its arguments, environment, working folder,
// descriptors and ignored signals. Where that fails, or another file is at the program's path by then (an update), the
// program goes on and the answer is false. Apple does not document that setting, so the answer is measured on a block of
// 64 MiB. Always true on other systems.
bool mac_returns_freed_blocks(char** argv);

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
  // Pictures on a Mac (metal_plan_pictures): what one server holds for them, and the patches that wait for the tower. 0 off.
  size_t vision = 0, picture_patches = 0;
  size_t total() const { return weights + sessions + scratch + kv_pool + store + vision + picture_patches; }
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
  if (p.vision) o << ", pictures " << gb(p.vision + p.picture_patches);
  o << ") and keep " << reserve_mb
    << " MB free, but only " << avail_mb << " MB of " << memory << " is available: short by "
    << (uint64_t(need_mb) + uint64_t(reserve_mb) - uint64_t(avail_mb))
    << " MB. Use fewer --sessions, a smaller --max-context, or stop what else "
    << "holds the memory (another model server?).";
  return o.str();
}

// What a Mac that reads pictures holds beyond its weights, once whatever its sessions: pictures pass decoding and the tower
// one at a time. The tower's workspace is the CUDA one's, measured at the largest picture (65,536 patches), until a Mac's is.
inline constexpr size_t kPictureTowerBytes = size_t(1098) << 20;
// Its output for that picture: 16,384 rows of 5,120 BF16 values.
inline constexpr size_t kPictureRowsBytes = size_t(16384) * 5120 * 2;
// The pixels of the largest picture with `pad` more on both sides: of all shapes within the limits, the longest side adds most.
constexpr uint64_t padded_pixels(uint64_t pad) {
  return kMaxImagePixels + pad * (kMaxImageSide + kMaxImagePixels / kMaxImageSide + 1) + pad * pad;
}
// A progressive JPEG: 3 bytes a pixel of RGB and, without chroma subsampling, 6 of coefficients. libjpeg keeps whole blocks
// of 8 pixels, and up to 3 blocks more a side for the sampling factor.
inline constexpr uint64_t kJpegDecodeBytes = 3 * kMaxImagePixels + 6 * padded_pixels(31);
// A lossy WebP with a lossless alpha (libwebp 1.3.2 and 1.6.0) takes 10 bytes a pixel: RGBA, which becomes RGB on white in
// place, two alpha planes (one is never written) and 4 for the alpha's own decoding; two images of 4 bytes for every 4 x 4
// pixels; and the codes: a group for each block that serve/webp_codes.hpp lets pass, of 5,004 table entries of 4 bytes and
// 568 bytes more. The entries count twice: where every table is the largest there is, the last one reaches the end of the
// room for them, and libwebp takes as much again, once.
static_assert(kMaxWebpCodeBlocks >= 1000);  // libwebp may make as many groups for fewer blocks
inline constexpr uint64_t kWebpDecodeBytes = 10 * kMaxImagePixels + padded_pixels(3) / 2 + kMaxWebpCodeBlocks * (2 * 5004 * 4 + 568);
// Decoding the picture that takes the most: one of these, its file, and 16 MiB for the decoder's rows and small tables (8 MB
// measured). A PNG takes less, and so does resizing: the RGB in the up to 4 bytes a pixel it was decoded into, 4.5 of FP32
// rows and the result.
inline constexpr size_t kPictureDecodeBytes = std::max(kJpegDecodeBytes, kWebpDecodeBytes) + kMaxImageFile + (size_t(16) << 20);
inline size_t metal_picture_patches(int context) { return size_t(context) * kImageTokenBytes; }

// Adds pictures to a Mac's plan, for a start that reads them. `copied`: the tower's weights that cannot be read in place, as
// far as their headers tell (metal::check_vision_weights); the others are in p.weights, which is the size of the checkpoint's files. The patches of
// all requests share one room as large as one context (serve/image_input.hpp, ImageRoom), so it does not grow with the
// sessions. `freed_returned`: mac_returns_freed_blocks; without it no room holds, and this throws. No start calls this yet:
// ragon-serve on a Mac has no option that turns pictures on, and only tests do.
inline void metal_plan_pictures(MemoryPlan& p, size_t copied, int context, bool freed_returned) {
  if (!freed_returned)
    throw std::runtime_error("pictures are not read: the server could not verify that macOS releases the memory "
                             "used to decode them, so it cannot guarantee room for pictures");
  p.vision = copied + kPictureTowerBytes + kPictureRowsBytes + kPictureDecodeBytes;
  p.picture_patches = metal_picture_patches(context);
}

// Release context a session: 262,144 tokens from 128 GB, 131,072 on an entry Mac (64 up to 96 GB: two conversations,
// owner ruling 12-08), 196,608 otherwise (metal_tier_sessions plans the slots).
inline constexpr uint64_t kFullMetalTier = uint64_t{128} << 30;
inline int metal_default_context(uint64_t memsize) {
  return memsize >= kFullMetalTier                                              ? 262144
         : memsize >= (uint64_t{64} << 30) && memsize < (uint64_t{96} << 30) ? 131072
                                                                                : 196608;
}

// An entry Mac, 64 up to 96 GB: two sessions at 131,072 tokens leave it little slack (2,983 MB at an M5 Pro's idle), so
// it locks every snapshot at start (Model::slots_init) and keeps at least 16,384 MB for requests.
inline bool metal_entry_tier(uint64_t memsize) {
  return memsize >= (uint64_t{64} << 30) && memsize < (uint64_t{96} << 30);
}

// Requests are refused below 24,576 MB on a 128 GB Mac, not CUDA's 8,192: macOS defends ~15 % of memory by swapping, so
// with the server's ~95 GB locked on a 128 GB M2 Ultra a ballast aiming at 10 GB swapped 58,888 pages and stalled at
// 19.7 GB; at 22-23.6 GB available it swapped 404 pages in 300 s. Every Mac keeps the same share of its memory (6,144 MB
// on 32 GB, 49,152 on 256 GB), an entry Mac (64 up to 96 GB) at least 16,384 MB. A default start keeps the same reserve
// free (owner ruling 12-08: no start margin on top), so an idle 128 GB M5 Max starts all four sessions.
inline long metal_admit_reserve_mb(uint64_t memsize) {
  const long proportional = static_cast<long>(24576 * memsize / kFullMetalTier);
  return metal_entry_tier(memsize) ? std::max(16384L, proportional) : proportional;
}

// A Mac below 64 GB (32, 36, 48 GB) is under the release plan: one 196,608-token session needs ~37 GB.
inline constexpr uint64_t kEntryMetalTier = uint64_t{64} << 30;
inline bool metal_small_mac(uint64_t memsize) { return memsize && memsize < kEntryMetalTier; }
inline constexpr int kMetalSmallMacContexts[] = {196608, 131072, 65536, 32768};

// A default start (no --sessions) on a Mac below 64 GB: one session at the largest of `contexts` (the release
// contexts, or the one --max-context asked for) whose plan fits with start_reserve_mb kept free; when none does it
// starts anyway with the last and returns a warning (owner ruling 12-08: a 32 GB Mac starts with a clear warning, not
// a refusal; requests are still refused while less than the reserve is available). Returns the context (p sized for
// it), or 0 when even that plan is above the Mac's physical memory or above what is available now, or available memory
// cannot be read (`warning` then says why it cannot start). Only a start without --sessions comes here, and it takes
// the reserve it is given (an explicit --host-reserve-mb included) as what should stay free.
inline int metal_small_mac_plan(MemoryPlan& p, uint64_t memsize, long avail_mb, long start_reserve_mb,
                                const std::vector<int>& contexts, const std::function<size_t(int)>& per_session,
                                std::string& warning) {
  warning.clear();
  if (!memsize || contexts.empty()) return 0;
  if (avail_mb < 0) {
    warning = "could not read macOS available memory to size the Metal plan";
    return 0;
  }
  p.session_count = 1;
  int ctx = 0;
  for (const int c : contexts) {
    ctx = c, p.per_session = per_session(c), p.sessions = p.per_session;
    if (p.vision) p.picture_patches = metal_picture_patches(c);
    if (refuse_start(p, avail_mb, start_reserve_mb, "host memory", true).empty()) break;
  }
  const long plan_mb = long(p.total() >> 20) + bool(p.total() & 0xfffff);
  const long gib = long(memsize >> 30);
  std::ostringstream o;
  if (plan_mb > long(memsize >> 20)) {
    o << "one session of " << ctx << " tokens needs " << plan_mb << " MB, more than this " << gib
      << " GB Mac has; use a smaller --max-context";
    warning = o.str();
    return 0;
  }
  if (plan_mb > avail_mb) {  // the plan itself does not fit what is free: starting would swap, not warn
    o << "one session of " << ctx << " tokens needs " << plan_mb << " MB and only " << avail_mb
      << " MB is available; close applications and start again";
    warning = o.str();
    return 0;
  }
  if (plan_mb + start_reserve_mb <= avail_mb) return ctx;
  o << "WARNING: this " << gib << " GB Mac is below the 64 GB Ragon's model is sized for; started anyway with 1 session x "
    << ctx << " tokens (plan " << plan_mb << " MB, " << avail_mb << " MB available, "
    << start_reserve_mb << " MB should stay free): macOS may swap, and requests are refused (503 host_memory_low) "
    << "while less than " << start_reserve_mb << " MB is available; close applications to make room";
  warning = o.str();
  return ctx;
}

// The sessions a default start plans on a Mac of `memsize`: four from 128 GB, two from 64 GB, one below.
inline int metal_tier_sessions(uint64_t memsize) {
  return memsize >= kFullMetalTier ? 4 : memsize >= (uint64_t{64} << 30) ? 2 : 1;
}

// A zero requested count selects the tier default and, on every tier, drops sessions (never context) until the plan
// and its reserve fit the available memory: an idle 128 GB M5 Max reads 124,518 MB (macOS level 95), 6,236 MB more
// than four 262,144-token sessions with 24,576 MB kept free need, and starts four; with applications holding ~6 GB
// more it starts three. An explicit count (--sessions N) drops the same way (owner ruling 12-09: shrink and say so, no
// refusal; metal_sessions_note); a start is refused only when one session does not fit. --host-reserve-mb sets its own
// headroom (with --sessions, 0 disables the check, but not for a plan with pictures: it must fit).
inline std::string metal_session_plan(MemoryPlan& p, uint64_t memsize, long avail_mb, int requested,
                                      long start_reserve_mb) {
  if (!memsize || avail_mb < 0) return "could not read macOS physical or available memory to size the Metal plan";
  p.session_count = requested ? requested : metal_tier_sessions(memsize);
  for (;;) {
    p.sessions = size_t(p.session_count) * p.per_session;
    if (requested && start_reserve_mb == 0 && !p.vision) return "";
    const auto why = refuse_start(p, avail_mb, start_reserve_mb, "host memory", true);
    if (why.empty() || p.session_count == 1) return why;
    --p.session_count;
  }
}

// The MB a plan of `sessions` sessions needs available, its reserve included (the Metal sizing rounds up).
inline long metal_need_mb(const MemoryPlan& p, int sessions, long start_reserve_mb) {
  MemoryPlan q = p;
  q.session_count = sessions, q.sessions = size_t(sessions) * p.per_session;
  return long(q.total() >> 20) + bool(q.total() & 0xfffff) + start_reserve_mb;
}

// What a start that dropped sessions says in its log, on /model_info and (as the two counts) in /metrics; empty when
// it has the full count, its tier's or the one asked for.
inline std::string metal_sessions_note(const MemoryPlan& p, uint64_t memsize, long avail_mb, int requested,
                                       long start_reserve_mb) {
  const int want = requested ? requested : metal_tier_sessions(memsize);
  if (p.session_count >= want) return "";
  std::ostringstream o;
  o << "started with " << p.session_count << " of the " << want;
  if (requested)
    o << " sessions asked for (--sessions " << requested << ")";
  else
    o << " sessions a " << (memsize >> 30) << " GB Mac plans";
  o << ": " << avail_mb << " MB available, " << want << " sessions need " << metal_need_mb(p, want, start_reserve_mb)
    << " MB (" << start_reserve_mb << " MB of it kept free); close applications and restart ragon-serve for all "
    << want;
  return o.str();
}

// The Metal start's default wait for memory (--start-wait-seconds, RAGON_START_WAIT_SECONDS).
inline constexpr long kMetalStartWaitSeconds = 120;

// What metal_start_plan reads and does while it waits; injected so the tests run without a Mac or a clock.
struct StartWaitIo {
  std::function<long()> available_mb;          // host_available_mb
  std::function<void()> sleep_second;          // one second
  std::function<void(const std::string&)> log;  // one line, no newline
};

// Readings in a row that may not rise before a default start takes fewer sessions than its tier's: while macOS
// returns a stopped server's pages the reading rises, so the start waits for all of its sessions; at idle (or with
// applications holding memory) it stays flat and the start goes on with what fits after this many seconds. Measured
// on a 128 GB M5 Max (12-08, twice): after a 4 x 262,144 server exited the readings were 36,700, 89,128, then
// 124,518 MB from the second second on, flat for the next 238 s.
inline constexpr long kMetalSettleSeconds = 5;

// metal_session_plan, waiting for memory that is coming back. A start whose full count (the tier's, or the one asked
// for) does not fit now but fits the Mac's physical memory re-reads available memory once a second for at most wait_s
// seconds and starts with the full count once two readings in a row fit it: macOS returns a stopped server's locked
// pages over about a minute (128 GB M2 Ultra: 39,321 MB available seconds after a 4 x 262,144 server stopped,
// 128,450 MB a minute later), so an update or a supervisor restart would otherwise be refused or
// come up with fewer sessions. A start takes fewer sessions than its full count once the reading has not risen for
// kMetalSettleSeconds readings and they fit; at once when wait_s is 0. A plan above physical memory, unreadable
// memory or wait_s 0 is decided at once. At the bound a plan that fits the last reading starts; else the reason
// ends "(after waiting N s)". avail_mb is left at the last reading.
inline std::string metal_start_plan(MemoryPlan& p, uint64_t memsize, long& avail_mb, int requested, long start_reserve_mb,
                                    long wait_s, const StartWaitIo& io) {
  std::string why = metal_session_plan(p, memsize, avail_mb, requested, start_reserve_mb);
  const int want = requested ? requested : metal_tier_sessions(memsize);
  if ((why.empty() && p.session_count == want) || wait_s <= 0 || avail_mb < 0 || !memsize) return why;
  MemoryPlan full = p;
  full.session_count = want, full.sessions = size_t(want) * p.per_session;
  if (!refuse_start(full, long(memsize >> 20), start_reserve_mb, "host memory", true).empty()) return why;
  const long need_mb = metal_need_mb(p, want, start_reserve_mb);
  int fit = 0, flat = 0;
  for (long t = 0; t < wait_s; ++t) {
    if (t % 10 == 0)
      io.log("waiting for memory: " + std::to_string(avail_mb) + " MB available, need " + std::to_string(need_mb) +
             " MB, " + std::to_string(wait_s - t) + " s left");
    io.sleep_second();
    const long last = avail_mb;
    avail_mb = io.available_mb();
    flat = avail_mb > last ? 0 : flat + 1;
    why = metal_session_plan(p, memsize, avail_mb, requested, start_reserve_mb);
    fit = why.empty() && p.session_count == want ? fit + 1 : 0;
    if (fit == 2) {
      io.log("memory available after " + std::to_string(t + 1) + " s: " + std::to_string(avail_mb) + " MB");
      return "";
    }
    if (why.empty() && flat >= kMetalSettleSeconds) {
      io.log("memory settled after " + std::to_string(t + 1) + " s at " + std::to_string(avail_mb) + " MB: " +
             std::to_string(p.session_count) + " of " + std::to_string(want) + " sessions fit");
      return "";
    }
  }
  return why.empty() ? why : why + " (after waiting " + std::to_string(wait_s) + " s)";
}

// The Metal start: metal_start_plan, then on a Mac below 64 GB a default start (requested 0) that would be refused
// takes metal_small_mac_plan instead: the release contexts largest first, or only `ctx` when --max-context set it
// (context_given). ctx is set to the context started with; warning is set when the start keeps less than its reserve
// free (the log line and /model_info's sessions_note). Returns why it cannot start; empty when it can.
inline std::string metal_start(MemoryPlan& p, uint64_t memsize, long& avail_mb, int requested, long start_reserve_mb,
                               long wait_s, const StartWaitIo& io, int& ctx, bool context_given,
                               const std::function<size_t(int)>& per_session, std::string& warning) {
  warning.clear();
  std::string why = metal_start_plan(p, memsize, avail_mb, requested, start_reserve_mb, wait_s, io);
  if (why.empty() || requested || !metal_small_mac(memsize)) return why;
  const std::vector<int> contexts =
      context_given ? std::vector<int>{ctx}
                    : std::vector<int>(std::begin(kMetalSmallMacContexts), std::end(kMetalSmallMacContexts));
  const int c = metal_small_mac_plan(p, memsize, avail_mb, start_reserve_mb, contexts, per_session, warning);
  if (!c) return std::exchange(warning, std::string());
  ctx = c;
  return "";
}

// The MB a start leaves beyond its plan and its reserve: the room for the Neural Engine split, whose working set
// (ane::working_set_mb) the plan does not hold. The sessions come first: the split runs only in what they leave, so
// the 64 GB default (2 x 131,072 at idle: 2,983 MB) runs without it and the 128 GB default (4 x 262,144 at idle:
// 6,236 MB) keeps the M5 Max's 3584 channels (4,506 MB). Row 35 (12-10) is why: with the split on, two sessions on
// a 64 GB M5 Pro fell to 14,417 MB available, under their 16,384 MB reserve, and refused their own requests.
// Both reserves count: a start with --host-reserve-mb 0 still refuses requests below its admission reserve.
inline long metal_ane_room_mb(const MemoryPlan& p, long avail_mb, long start_reserve_mb, long admit_reserve_mb) {
  if (avail_mb < 0) return 0;
  return std::max(0L, avail_mb - metal_need_mb(p, p.session_count, std::max(start_reserve_mb, admit_reserve_mb)));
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
