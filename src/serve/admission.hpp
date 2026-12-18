// Admission control on host memory (BATCHING §5.6, phase 0; the owner's decisions of 2026-11-04, after ragon-serve
// with eight sessions froze node-b). On GB10 a CUDA allocation is host memory that no cgroup is charged for, so the
// container's --memory and earlyoom do not stop the engine in time; the engine has to refuse work itself.
//
//  - At start, before anything is allocated: the engine's own footprint (weights, the sessions' flat slots at
//    --max-context, the drafter's rings, scratch) must leave --host-reserve-mb of MemAvailable, else ragon-serve
//    refuses to start and says by how much. The prefix KV store already sizes itself from what is left above its own
//    reserve (BACKLOG 35) and is not counted here.
//  - While serving: a generation request that arrives while MemAvailable is below --admit-reserve-mb is answered
//    HTTP 503 (code host_memory_low, Retry-After) before anything is streamed or queued.
//
//  - Sizing at start (auto-size, the owner's decision of 2026-11-04): what the operator does not give of --sessions
//    and --max-context is chosen from the same plan, before the check above: the model's full context and as many
//    sessions as fit (at most kAutoSessionsCap), the context halved only when one session does not fit.
//
// None of it touches a number the engine computes: a request that is admitted runs exactly as before, and a server
// sized automatically computes what the same --sessions, --batch and --max-context given by hand compute.
//
// P4b (--kv-pages, BATCHING §5.3): a session's full-attention KV lives in the engine's page pool, so the plan counts each
// session's fixed part only (state, snap, drafter ring, history) and the pool once. The pool's size is what MemAvailable
// leaves after the rest of the plan, the prefix KV store's budget and --host-reserve-mb, at most what every session at
// --max-context could map; or --kv-pool-mb, refused at start when the plan with it does not fit.
//
// The memory judged (memory_budget): host memory wherever the engine's allocations consume it, as on GB10 and on an
// integrated GPU that borrows host memory; on an integrated GPU with a reserved carve-out (its own memory, sized in
// firmware) that segment, which the GPU's allocations take first, with kDeviceReserveMb kept free. A 96 GiB carve-out
// leaves the host 31.6 GiB, whose 15 GB available cannot hold --host-reserve-mb, so judging the host there refused a
// 32,768 start with a pool of 0 pages while 90 GB of the GPU's own memory stood free.
//
// Memory budget (--memory-budget-gb N, the entry node tier; plan-entry-level-node §1): the plan's total (weights,
// sessions, scratch and the measured terms, the prefix KV store, the page pool) stays within N GB (10^9 bytes) whatever
// MemAvailable says: the pool sized from the plan takes no more than the budget leaves, auto-size judges by it (on its
// own when MemAvailable is unknown, as on Windows), and a start whose model, store and one conversation do not fit is
// refused. Without it nothing here changes. A 128 GB machine run with N = 48 holds the engine state of a 64 GB one.
// It caps the plan on top of the memory judged above (host or the GPU's own), and is not memory_budget().
// Host-only arithmetic, tested in ragon-api-tests, ragon-admission-tests and ragon-kv-pool-tests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/model.hpp"
#include "serve/host_memory.hpp"

namespace ragon::serve {

// The drafter's context ring per session (M4 stage 1): 5 layers x K and V x 8,224 positions x 8 heads x 128 x BF16.
inline constexpr size_t kDraftRingBytes = size_t(5) * 2 * 8224 * 1024 * 2;
// What the engine allocates besides weights and sessions (activations for a 2,048-row chunk and their second set for
// the side prefill, logits, the checkpoint store, graphs), measured on node-b on 2026-11-04: 2.5-3.4 GB at one to
// four sessions; 4 GB with margin. The prefix KV store's arena is its own term (MemoryPlan::store, P4f).
inline constexpr size_t kScratchBytes = size_t(4) << 30;
// P4f: what a start takes beyond the plan's other terms, each measured once (2026-11-08; Qwen3.8-27B NVFP4 with the
// DFlash drafter at block 12, paged KV, the prefix KV store's 4,096 MiB; MemAvailable before the start less its lowest
// through the start and two rounds of N concurrent 800-token requests, less planned_bytes and the store):
// - the engine's fixed part (CUDA context, kernel modules, the side prefill's and the first requests' workspaces,
//   about 0.8 GiB of it at the first request): 2,116 MiB with images off at 4 x 65,536, less the pool's 4,096 pages'
//   own cost below -> kEngineFixedBytes;
// - the page pool beside its pages: its allocation step took 53-55 KiB per page more than the pages (227 MiB at 4,096
//   pages, 657 MiB at 12,288) -> kKvPageOverheadBytes, counted in MemoryPlan::kv_pool;
// - the vision tower beyond the 1,100 MB of tower scratch and the embedding cache the start already plans: images on
//   took 742 MiB more than off at 4 x 65,536 (its device step 955 MiB more; the tower logs 881 MB) -> kVisionTowerBytes;
// - CUDA graphs (--graphs): no term; with them 4 x 65,536 took 189 MiB less than without (the noise is ~200 MiB);
// - per-session state: no term beyond session_bytes; the remainder was 3,146, 2,858 and 3,052 MiB at 1, 4 and 16
//   sessions (images on), flat in the session count.
// Checked with these values: the start with no flags (3 x 262,144) took 0.4 GiB more than planned_bytes, 12 x 65,536
// 1.8 GiB less (two identical starts differed by 2.2 GB, the drift of MemAvailable itself).
inline constexpr size_t kEngineFixedBytes = size_t(1920) << 20;
inline constexpr size_t kVisionTowerBytes = size_t(896) << 20;
inline constexpr size_t kKvPageOverheadBytes = size_t(54) << 10;
// One LoRA GPU slot (Engine::lora_alloc: rank 16 on every site of the 64 layers, about 95 MB), rounded up.
inline constexpr size_t kLoraSlotPlanBytes = size_t(100) << 20;

// The full-attention layers' BF16 K and V of one position.
inline size_t kv_bytes_per_token(const ModelConfig& c) {
  int full = 0;
  for (bool f : c.full_attention) full += f;
  return size_t(full) * 2 * c.kv_heads * c.head_dim * 2;
}
// P4: positions per KV page (kernels::kKvPageTokens) and one page's bytes (4 MiB for Qwen3.8-27B).
inline constexpr int kKvPageTokens = 64;
inline size_t kv_page_bytes(const ModelConfig& c) { return kv_bytes_per_token(c) * kKvPageTokens; }
inline long kv_pages_for(long positions) { return (positions + kKvPageTokens - 1) / kKvPageTokens; }

// One session's flat slot at `max_context` tokens: the full-attention layers' BF16 KV, the DeltaNet and conv state
// and the end-of-prompt copy of both (snap), the drafter's ring when there is a drafter, and the token history.
// kv_pages: the fixed part only (the KV is the pool's, counted once in the plan).
inline size_t session_bytes(const ModelConfig& c, int max_context, bool drafter, bool kv_pages = false) {
  int full = 0;
  for (bool f : c.full_attention) full += f;
  const int lin = c.layers - full;
  const size_t kv = kv_pages ? 0 : kv_bytes_per_token(c) * size_t(max_context);
  const size_t state = size_t(lin) * c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * 4;
  const size_t conv = size_t(lin) * c.lin_conv_channels() * (c.conv_kernel - 1) * 4;
  return kv + 2 * (state + conv) + (drafter ? kDraftRingBytes : 0) + size_t(max_context) * 4;
}

// `scratch` is kScratchBytes plus what else the start allocates beside weights and sessions (the vision tower's).
inline MemoryPlan plan_memory(const ModelConfig& c, size_t weight_bytes, int sessions, int max_context, bool drafter,
                              bool kv_pages = false, size_t scratch = kScratchBytes) {
  MemoryPlan p;
  p.weights = weight_bytes;
  p.scratch = scratch;
  p.per_session = session_bytes(c, max_context, drafter, kv_pages);
  p.session_count = sessions;
  p.sessions = p.per_session * size_t(sessions);
  return p;
}

// P4b: sizes the plan's KV page pool (p from plan_memory with kv_pages). pool_mb >= 0 (--kv-pool-mb): that many MB of
// pages; else what MemAvailable (avail_mb) leaves after the plan, `other_bytes` (the prefix KV store's arena, which
// the engine allocates before the pool; P4f: the plan counts it as `store` from here) and reserve_mb; with nothing to
// judge by (avail_mb < 0, or no reserve) every session's max_context. With a memory budget (`budget` bytes,
// --memory-budget-gb; 0: none) a pool sized from the plan also takes no more than the budget leaves after the rest of
// the plan, whether MemAvailable is known or not. Never more pages than sessions x max_context positions need, never
// fewer than 0. Returns the pages.
inline long plan_kv_pool(MemoryPlan& p, const ModelConfig& c, int max_context, long avail_mb, long reserve_mb,
                         size_t other_bytes, long pool_mb, size_t budget = 0) {
  const size_t page = kv_page_bytes(c), per = page + kKvPageOverheadBytes;
  const long cap = long(p.session_count) * kv_pages_for(max_context);
  p.store = other_bytes;
  long pages = cap;
  if (pool_mb >= 0) {
    pages = static_cast<long>((size_t(pool_mb) << 20) / page);
  } else if (avail_mb >= 0 && reserve_mb > 0) {
    const size_t have = size_t(avail_mb) << 20, keep = p.total() + (size_t(reserve_mb) << 20) + page;
    pages = have > keep ? static_cast<long>((have - keep) / per) : 0;
  }
  if (pool_mb < 0 && budget > 0) {
    const size_t keep = p.total() + page;
    pages = std::min(pages, budget > keep ? static_cast<long>((budget - keep) / per) : 0L);
  }
  pages = std::max(0L, std::min(pages, cap));
  p.kv_pool_pages = pages;
  // With the reserved page 0 and (P4f) each page's own cost beside it.
  p.kv_pool = size_t(pages + 1) * page + size_t(pages) * kKvPageOverheadBytes;
  return pages;
}

// P4b: why a pool sized from the plan is too small to start with (it cannot hold one conversation at max_context and
// the two pages of growth a request is admitted with); empty when it can. An explicit --kv-pool-mb is the operator's
// choice and is not judged here (a request that needs more pages than the pool has is refused when it arrives).
// A pool that holds every session's max_context (sessions x max_context, the most plan_kv_pool gives) is never too
// small: one session needs no growth pages beyond its own context.
inline long kv_pages_one_conversation(const MemoryPlan& p, int max_context) {
  return std::min(kv_pages_for(max_context) + 2, long(p.session_count) * kv_pages_for(max_context));
}
// With a memory budget (`budget` bytes) that sized the pool, the line names the budget instead of the host.
inline std::string refuse_kv_pool(const MemoryPlan& p, int max_context, size_t budget = 0) {
  const long need = kv_pages_one_conversation(p, max_context);
  if (p.kv_pool_pages >= need) return "";
  std::ostringstream o;
  if (budget > 0) {
    o << "the memory budget of " << gb(budget) << " (--memory-budget-gb) does not hold the model and one conversation: "
      << "weights, " << p.session_count << " sessions' fixed part, scratch and the prefix KV store alone need "
      << gb(p.total() - p.kv_pool) << ", so the KV page pool gets " << p.kv_pool_pages << " pages ("
      << p.kv_pool_pages * kKvPageTokens << " positions), fewer than one conversation at --max-context " << max_context
      << " needs (" << need << " pages). Use a smaller --max-context, fewer --sessions, or a larger --memory-budget-gb.";
    return o.str();
  }
  o << "the KV page pool would hold " << p.kv_pool_pages << " pages (" << p.kv_pool_pages * kKvPageTokens
    << " positions), fewer than one conversation at --max-context " << max_context << " needs (" << need
    << " pages). Use a smaller --max-context, fewer --sessions, or stop what else holds the memory.";
  return o.str();
}

// Why the plan does not fit the memory budget (`budget` bytes, --memory-budget-gb); empty when it does or with none.
inline std::string refuse_budget(const MemoryPlan& p, size_t budget) {
  if (budget == 0 || p.total() <= budget) return "";
  std::ostringstream o;
  o << "ragon-serve would need " << gb(p.total()) << " (weights " << gb(p.weights) << ", " << p.session_count
    << " sessions x " << gb(p.per_session) << ", scratch " << gb(p.scratch);
  if (p.kv_pool) o << ", KV page pool " << gb(p.kv_pool);
  if (p.store) o << ", prefix KV store " << gb(p.store);
  o << "), more than its memory budget of " << gb(budget) << " (--memory-budget-gb): short by "
    << ((p.total() - budget) >> 20) << " MB. Use fewer --sessions, a smaller --max-context, or a larger "
    << "--memory-budget-gb.";
  return o.str();
}

// The start line's description of the pool: GB, pages, positions.
inline std::string describe_kv_pool(const MemoryPlan& p) {
  char b[160];
  std::snprintf(b, sizeof b, "%.1f GB, %ld pages, %ld positions", p.kv_pool / 1e9, p.kv_pool_pages,
                p.kv_pool_pages * long(kKvPageTokens));
  return b;
}

// P4d: what the plan needs to know about the KV page pool. `store_bytes` is the prefix KV store's arena, allocated
// before the pool (P4f; 0 when there is no store), `pool_mb` --kv-pool-mb (< 0: sized from the plan).
struct KvPlanInputs {
  bool on = false;
  size_t store_bytes = 0;
  long pool_mb = -1;
};

// The start's plan and why it is refused (empty when it starts), the one computation the start check, auto-size and
// --plan-only share: plan_memory, with --kv-pages the pool (plan_kv_pool) and its floor (refuse_kv_pool, only for a
// pool sized from a known MemAvailable or a memory budget), then refuse_budget and refuse_start. With `reserve_mb` <= 0
// the host is not judged. `budget` (bytes, --memory-budget-gb; 0: none) caps the plan's total whatever the host has:
// the pool sized from the plan takes no more than it leaves, and a plan above it is refused.
struct StartPlan {
  MemoryPlan plan;
  std::string refusal;
};
inline StartPlan start_plan(const ModelConfig& c, size_t weight_bytes, size_t scratch, bool drafter, int sessions,
                            int max_context, long avail_mb, long reserve_mb, const KvPlanInputs& kv = {},
                            const char* memory = "host memory", size_t budget = 0) {
  StartPlan s{plan_memory(c, weight_bytes, sessions, max_context, drafter, kv.on, scratch), {}};
  const bool host = reserve_mb > 0 && avail_mb >= 0;
  if (kv.on) {
    plan_kv_pool(s.plan, c, max_context, reserve_mb > 0 ? avail_mb : -1, reserve_mb, kv.store_bytes, kv.pool_mb, budget);
    if (kv.pool_mb < 0 && (host || budget > 0)) {
      // The budget's wording only when the budget is what keeps the pool short (the host alone would not).
      bool by_budget = budget > 0;
      if (by_budget && host) {
        MemoryPlan h = s.plan;
        plan_kv_pool(h, c, max_context, avail_mb, reserve_mb, kv.store_bytes, kv.pool_mb);
        by_budget = refuse_kv_pool(h, max_context).empty();
      }
      s.refusal = refuse_kv_pool(s.plan, max_context, by_budget ? budget : 0);
    }
  }
  if (s.refusal.empty()) s.refusal = refuse_budget(s.plan, budget);
  if (s.refusal.empty() && reserve_mb > 0) s.refusal = refuse_start(s.plan, avail_mb, reserve_mb, memory);
  return s;
}

// What the GPU's own memory keeps free when the plan judges by it: the plan's undercount measured on a carve-out
// (39.1 GB held against 36.7 GB planned at one session), the desktop's share of the segment, and the driver's headroom.
// 6,144 MB sized amd-box's 32,768 start to 23 sessions and a 50.0 GB pool (95.2 GB planned of 102.9 GB), which the
// driver aborted in 10 of 16 starts; 12,288 sizes it to 21 sessions, and that layout (89.9 GB planned) served every start.
inline constexpr long kDeviceReserveMb = 12288;

// The memory the start check, auto-size and the KV page pool judge by, and what they keep free in it.
struct MemoryBudget {
  long avail_mb = -1, reserve_mb = 0;
  bool device = false;  // the GPU's own memory, else host memory
  const char* name() const { return device ? "the GPU's own memory" : "host memory"; }
};

// One rule: the GPU's own memory (dev_*_mb, a carve-out's dedicated segment, ragon::device_own_memory) when its total
// holds the plan's fixed part (`fixed_bytes`: weights, scratch, the prefix KV store) and kDeviceReserveMb, because the
// GPU's allocations take that segment first and host memory is not what they consume; else host memory with
// --host-reserve-mb, as on GB10 (no own memory) and on a GPU that borrows host memory (512 MB to 2 GB of its own,
// which 23 GB of weights do not fit). The total decides, not what is free, so a carve-out that another process fills
// is refused by its own numbers. With host_reserve_mb <= 0 nothing is judged on either.
inline MemoryBudget memory_budget(size_t fixed_bytes, long dev_free_mb, long dev_total_mb, long host_avail_mb,
                                  long host_reserve_mb) {
  if (host_reserve_mb > 0 && dev_total_mb > 0 && dev_free_mb >= 0 &&
      (size_t(dev_total_mb) << 20) >= fixed_bytes + (size_t(kDeviceReserveMb) << 20))
    return {dev_free_mb, kDeviceReserveMb, true};
  return {host_avail_mb, host_reserve_mb, false};
}


// The smallest start the given configuration can make: one session at one KV page (64 positions) with the plan's fixed
// part (weights, scratch, with --kv-pages the prefix KV store and a one-page pool). No --sessions, --max-context or
// --kv-pool-mb makes a start smaller than this.
inline MemoryPlan smallest_start(const ModelConfig& c, size_t weight_bytes, size_t scratch, bool drafter,
                                 const KvPlanInputs& kv) {
  MemoryPlan p = plan_memory(c, weight_bytes, 1, kKvPageTokens, drafter, kv.on, scratch);
  if (kv.on) plan_kv_pool(p, c, kKvPageTokens, -1, 0, kv.store_bytes, -1);
  return p;
}

inline std::string gib(size_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f GiB", bytes / double(size_t(1) << 30));
  return b;
}

// A refusal a user reads first when no start fits the machine at all: the smallest start (`least`) and the reserve
// exceed the judged memory's installed total (`total_mb`: the carve-out's size, or the host's RAM), so no --sessions,
// --max-context or closed program helps (a smaller prefix store or no drafter lowers the minimum itself). Empty when
// some start could fit the total (the plan's own refusal then says what to change) or nothing is judged. Qwen3.8-27B NVFP4 with its drafter and the 4,096 MiB prefix store needs 32.2 GiB beside the
// 16 GiB host reserve, so a machine with 32 GiB of shared memory is refused here.
inline std::string refuse_machine(const MemoryPlan& least, long total_mb, const MemoryBudget& m,
                                  const std::string& model) {
  if (m.avail_mb < 0 || m.reserve_mb <= 0 || total_mb <= 0) return "";
  if (long(least.total() >> 20) + m.reserve_mb <= total_mb) return "";
  const size_t total = size_t(total_mb) << 20, keep = size_t(m.reserve_mb) << 20;
  std::ostringstream o;
  o << (m.device ? "This GPU has " : "This machine has ") << gib(total)
    << (m.device ? " of its own memory" : " of memory") << " and keeps " << gib(keep)
    << " of it free for the system, which leaves " << gib(total > keep ? total - keep : 0)
    << " for the model; " << (model.empty() ? std::string("this model") : model) << " needs at least "
    << gib(least.total()) << " (weights " << gib(least.weights) << ", working memory "
    << gib(least.scratch + least.store) << ", the smallest context " << gib(least.sessions + least.kv_pool)
    << "). Use a machine with more memory.";
  return o.str();
}

// --plan-only's line (read by Ragon's pre-load check): what runs and the plan's bytes, the page pool and the prefix KV
// store included (P4f; scratch_bytes holds the measured terms beside the weights, sessions, pool and store).
// sessions, batch, max_context and planned_bytes are the contract; the pool's fields and the reserve are additive, and
// memory_budget_bytes is there only with a memory budget (--memory-budget-gb).
// host_planned_bytes, the plan's part in host memory, is written when none of it is (`on_device`: judged by the GPU's
// own memory on Linux, memory_budget), so the pre-load check does not count a carve-out's 46.2 GB against a 62 GB
// host. Without it all of the plan is host memory, and the line is what it was (GB10, Windows).
inline std::string plan_json(int sessions, int batch, int max_context, const MemoryPlan& p, bool kv_pages,
                             long reserve_mb, bool on_device = false, size_t budget = 0) {
  std::ostringstream o;
  o << "{\"sessions\":" << sessions << ",\"batch\":" << std::min(batch, sessions) << ",\"max_context\":" << max_context
    << ",\"planned_bytes\":" << p.total() << ",\"kv_pages\":" << (kv_pages ? "true" : "false")
    << ",\"kv_pool_bytes\":" << p.kv_pool << ",\"kv_pool_pages\":" << p.kv_pool_pages
    << ",\"kv_store_bytes\":" << p.store << ",\"scratch_bytes\":" << p.scratch
    << ",\"host_reserve_bytes\":" << (size_t(std::max(0L, reserve_mb)) << 20);
  if (on_device) o << ",\"host_planned_bytes\":0";
  if (budget > 0) o << ",\"memory_budget_bytes\":" << budget;
  o << "}";
  return o.str();
}

// P4d, auto-size with the page pool (the coordinator's decision of 2026-11-04): n sessions at max_context fit when the pool
// holds one conversation at max_context (as the start check asks) and n x max_context / kPagedFitShare positions, so
// that n conversations at half the context can be resident at once. More than that is not asked: when n sessions
// would need more pages than the pool has, the scheduler requeues (P4c), it does not refuse the start.
// P4e: that share is for sessions the operator gives. Sessions auto-size picks itself ask for the full pool (`share`
// kAutoPagedFitShare): n x max_context positions, as the flat plan's n slots, so that an auto-sized start plans what
// flat did (no flags on node-b: 3 x 262,144, not 4 with the pool filled to the host reserve).
inline constexpr long kPagedFitShare = 2;
inline constexpr long kAutoPagedFitShare = 1;
inline bool paged_sessions_fit(const MemoryPlan& p, int sessions, int max_context, long share = kPagedFitShare) {
  const long need = long(sessions) * kv_pages_for(max_context) / share;
  return p.kv_pool_pages >= std::max(kv_pages_one_conversation(p, max_context), need);
}

// Auto-size (BATCHING §5.6): the most sessions chosen without --sessions (the owner's cap on node-b until a larger
// number is approved; at most the engine's kMaxSeqs), and the shortest context chosen without --max-context. P4e kept
// it at 4 when the page pool became the default: at 32 an auto-sized start planned to the host reserve and left the
// prefix KV store no room (one stream's TTFT +6%). P4f allocates the store before the pool and plans every measured
// term, so the cap is kMaxSeqs: on node-b the starts it picks (12 x 65,536, 23 x 32,768) kept the store and at least
// the reserve free. Without flags the start is still 3 x 262,144: the context is chosen first.
inline constexpr int kAutoSessionsCap = 32;
inline constexpr int kAutoContextFloor = 32768;
// What ragon-serve runs when it does not size itself (--auto-size 0, or MemAvailable unreadable): today's defaults.
inline constexpr int kDefaultSessions = 2;
inline constexpr int kDefaultContext = 65536;
inline constexpr int kDefaultBatch = 2;  // --batch without sizing; with it, --batch follows the chosen sessions

// The model's full context: `max_position_embeddings` of config.json (under `text_config` when there is one, as
// ModelConfig::from_file reads it); 0 when the file or the key is missing.
inline int model_full_context(const std::string& config_json) {
  std::ifstream f(config_json);
  if (!f) return 0;
  const nlohmann::json root = nlohmann::json::parse(f, nullptr, false);
  if (root.is_discarded() || !root.is_object()) return 0;
  const nlohmann::json& t = root.contains("text_config") ? root["text_config"] : root;
  const auto it = t.find("max_position_embeddings");
  return it != t.end() && it->is_number_integer() ? it->get<int>() : 0;
}

struct SizeChoice {
  int sessions = 0, max_context = 0;
  bool sessions_auto = false, context_auto = false;  // chosen here, not given
  bool sized = false;  // false: auto-size off or MemAvailable unknown, so the defaults fill what was not given
};

// The sessions and context ragon-serve starts with: each given value as given, each other one chosen by the start
// check's own plan (start_plan, nothing estimated twice) against `avail_mb` less `reserve_mb`.
// The context first: the full context, halved (to a multiple of 2,048) down to kAutoContextFloor, the first at which
// the given sessions, or one session, fit; then as many sessions as fit at it, up to kAutoSessionsCap. When nothing
// fits, the given values or one session at the floor, which the start check then refuses (exit 3). With `auto_size`
// off, MemAvailable unknown (`avail_mb` < 0) or no reserve to keep (`reserve_mb` <= 0), the defaults fill in.
// With `kv` on (--kv-pages) "fits" is the paged plan's: start_plan does not refuse it and paged_sessions_fit holds, with
// kPagedFitShare for given sessions and the full pool (kAutoPagedFitShare) for sessions chosen here.
// A memory budget (`budget` bytes, --memory-budget-gb) is judged by the same plan, and sizes the start on its own when
// MemAvailable is unknown or there is no reserve.
inline SizeChoice choose_size(const ModelConfig& c, size_t weight_bytes, size_t scratch, bool drafter, long avail_mb,
                              long reserve_mb, int full_context, std::optional<int> sessions,
                              std::optional<int> max_context, bool auto_size = true, const KvPlanInputs& kv = {},
                              size_t budget = 0) {
  SizeChoice s;
  s.sessions_auto = !sessions;
  s.context_auto = !max_context;
  const bool judged = (avail_mb >= 0 && reserve_mb > 0) || budget > 0;
  if (!auto_size || !judged || (sessions && max_context)) {
    s.sessions = sessions.value_or(kDefaultSessions);
    s.max_context = max_context.value_or(kDefaultContext);
    s.sessions_auto = s.context_auto = false;
    s.sized = auto_size && judged;
    return s;
  }
  s.sized = true;
  auto fits = [&](int n, int ctx) {
    const StartPlan p = start_plan(c, weight_bytes, scratch, drafter, n, ctx, avail_mb, reserve_mb, kv, "host memory",
                                   budget);
    return p.refusal.empty() &&
           (!kv.on || paged_sessions_fit(p.plan, n, ctx, sessions ? kPagedFitShare : kAutoPagedFitShare));
  };
  if (full_context <= 0) full_context = kDefaultContext;
  std::vector<int> contexts;
  if (max_context) {
    contexts.push_back(*max_context);
  } else {
    for (int ctx = full_context; ctx >= kAutoContextFloor; ctx = (ctx / 2) - (ctx / 2) % 2048) contexts.push_back(ctx);
    if (contexts.empty()) contexts.push_back(full_context);  // a model shorter than the floor: its own context
  }
  for (int ctx : contexts) {
    if (!fits(sessions.value_or(1), ctx)) continue;
    s.max_context = ctx;
    s.sessions = sessions.value_or(1);
    if (!sessions)
      for (int n = kAutoSessionsCap; n > 1; --n)
        if (fits(n, ctx)) {
          s.sessions = n;
          break;
        }
    return s;
  }
  s.sessions = sessions.value_or(1);
  s.max_context = contexts.back();
  return s;
}

}  // namespace ragon::serve
