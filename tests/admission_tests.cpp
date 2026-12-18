// ragon-admission-tests: the start's memory plan with the KV page pool (serve/admission.hpp, P4d), on the host. The one
// plan the start check, auto-size and --plan-only share (start_plan), the line --plan-only prints (plan_json), and
// auto-size in paged mode (choose_size with KvPlanInputs), the memory they judge by (memory_budget: a carve-out's own
// memory or host memory), and the plain refusal when no start fits the machine (refuse_machine). BATCHING §5.3 and
// §5.6, with §3.5's node-b figures.
// Exits 0 when everything holds.
#include <cstdio>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>

#include "serve/admission.hpp"

using namespace ragon::serve;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

ragon::ModelConfig qwen() {  // Qwen3.8-27B's shapes (MODEL §5)
  ragon::ModelConfig c;
  c.layers = 64;
  c.kv_heads = 4;
  c.head_dim = 256;
  c.lin_k_heads = 16;
  c.lin_v_heads = 48;
  c.lin_k_dim = 128;
  c.lin_v_dim = 128;
  c.conv_kernel = 4;
  for (int i = 0; i < 64; ++i) c.full_attention.push_back(i % 4 == 3);
  return c;
}

// node-b (§3.5): 114.7 GB available, weights 23.47 GB with the drafter, 4 GB of scratch, the 16,384 MiB reserve.
const long kNodeB = static_cast<long>(114.7e9 / (1 << 20)), kReserve = 16384;
const size_t kWeights = size_t(23.47e9);

// --plan-only reports the plan the start runs: with --kv-pages the pool is in planned_bytes and in its own fields.
void plan_only() {
  const ragon::ModelConfig c = qwen();
  const KvPlanInputs paged{true, 0, -1};
  const StartPlan p = start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, paged);
  check(p.refusal.empty(), "paged: four sessions at 262,144 start on node-b");
  check(p.plan.kv_pool > 0 && p.plan.kv_pool_pages > 0, "paged: the plan has a pool");
  const nlohmann::json j = nlohmann::json::parse(plan_json(4, 4, 262144, p.plan, true, kReserve));
  check(j["sessions"] == 4 && j["batch"] == 4 && j["max_context"] == 262144, "what runs");
  check(j["planned_bytes"].get<size_t>() == p.plan.total(), "planned_bytes is the start's plan");
  check(j["kv_pages"] == true && j["kv_pool_bytes"].get<size_t>() == p.plan.kv_pool &&
            j["kv_pool_pages"].get<long>() == p.plan.kv_pool_pages,
        "the pool's fields");
  check(j["planned_bytes"].get<size_t>() >= p.plan.kv_pool + kWeights, "planned_bytes counts the pool");
  check(j["host_reserve_bytes"].get<size_t>() == size_t(kReserve) << 20, "the reserve the pool leaves");
  check(j["kv_store_bytes"] == 0 && j["scratch_bytes"].get<size_t>() == kScratchBytes, "no store; the scratch");
  // P4f: the prefix KV store is allocated before the pool and counted in planned_bytes; the pool takes what remains.
  const KvPlanInputs paged_store{true, size_t(4096) << 20, -1};
  const StartPlan ps = start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, paged_store);
  const nlohmann::json js = nlohmann::json::parse(plan_json(4, 4, 262144, ps.plan, true, kReserve));
  check(js["kv_store_bytes"].get<size_t>() == size_t(4096) << 20, "P4f: the store's field");
  check(js["planned_bytes"].get<size_t>() == ps.plan.total() &&
            ps.plan.total() >= kWeights + ps.plan.kv_pool + (size_t(4096) << 20),
        "P4f: planned_bytes counts the store");
  check(ps.plan.kv_pool_pages < p.plan.kv_pool_pages && p.plan.kv_pool_pages - ps.plan.kv_pool_pages <= 1025,
        "P4f: the pool gives the store its 1,024 pages");
  // The pool takes what the reserve leaves: planned + reserve is MemAvailable within a page (and the reserved page 0).
  const size_t have = size_t(kNodeB) << 20, planned = p.plan.total() + (size_t(kReserve) << 20);
  check(planned <= have && have - planned < 2 * kv_page_bytes(c), "the pool fills what the reserve leaves");
  // Without --kv-pages: the flat plan, no pool, and the same contract fields.
  const StartPlan f = start_plan(c, kWeights, kScratchBytes, true, 2, 65536, kNodeB, kReserve);
  const nlohmann::json g = nlohmann::json::parse(plan_json(2, 2, 65536, f.plan, false, kReserve));
  check(f.refusal.empty() && g["kv_pages"] == false && g["kv_pool_bytes"] == 0 && g["kv_pool_pages"] == 0,
        "flat: no pool");
  check(g["planned_bytes"].get<size_t>() == plan_memory(c, kWeights, 2, 65536, true).total(), "flat: the flat plan");
  check(plan_json(4, 8, 65536, f.plan, false, 0).find("\"batch\":4,") != std::string::npos, "batch never > sessions");
  // The start's refusals, in order: flat four at 262,144 do not fit node-b; a too-small auto pool is refused; an
  // explicit --kv-pool-mb is judged only by refuse_start; with no reserve nothing is judged.
  check(!start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve).refusal.empty(), "flat 4: refused");
  check(start_plan(c, kWeights, kScratchBytes, true, 4, 262144, 50000, kReserve, paged).refusal.find("KV page pool") !=
            std::string::npos,
        "paged on a small host: the pool's refusal");
  check(start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, {true, 0, 8192}).refusal.empty(),
        "--kv-pool-mb 8192 fits");
  check(!start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, {true, 0, 80000}).refusal.empty(),
        "--kv-pool-mb 80000 is refused");
  check(start_plan(c, kWeights, kScratchBytes, true, 8, 262144, 1000, 0, paged).refusal.empty(), "no reserve: no check");
}

// Auto-size with --kv-pages: given sessions fit when the pool holds one conversation at max_context and n x max_context / 2
// positions (kPagedFitShare); sessions chosen here ask for the full pool, n x max_context positions (kAutoPagedFitShare,
// P4e), so an auto-sized paged start picks what flat picks.
void paged_auto_size() {
  const ragon::ModelConfig c = qwen();
  const size_t vis = kScratchBytes + (size_t(1100 + 512) << 20);  // images on, the default 512 MB cache
  const KvPlanInputs paged{true, 0, -1}, paged_store{true, size_t(1024) << 20, -1};
  auto choose = [&](long avail, size_t scratch, const KvPlanInputs& kv, std::optional<int> s = {},
                    std::optional<int> ctx = {}) {
    return choose_size(c, kWeights, scratch, true, avail, kReserve, 262144, s, ctx, true, kv);
  };
  // §3.5's two node-b figures: 114.7 GB available, and 109,423 MiB with nothing else on the GPU (api_tests).
  for (const long avail : {kNodeB, 109423L})
    for (const size_t scratch : {kScratchBytes, vis}) {
      const SizeChoice flat = choose(avail, scratch, {});
      const SizeChoice p = choose(avail, scratch, paged), q = choose(avail, scratch, paged_store);
      const StartPlan sp = start_plan(c, kWeights, scratch, true, p.sessions, p.max_context, avail, kReserve, paged);
      std::printf("avail %ld MiB, images %s: flat %d x %d; paged %d x %d (pool %s); store 1 GB: %d x %d\n", avail,
                  scratch == vis ? "on" : "off", flat.sessions, flat.max_context, p.sessions, p.max_context,
                  describe_kv_pool(sp.plan).c_str(), q.sessions, q.max_context);
      check(flat.max_context == 262144 && flat.sessions == 3, "flat: three sessions at 262,144 on node-b");
      check(p.sized && p.sessions_auto && p.context_auto, "paged: chosen here");
      check(p.sessions == 3 && p.max_context == 262144, "paged: three sessions at 262,144 on node-b, as flat");
      check(q.sessions == 3 && q.max_context == 262144, "paged with a 1 GB store: three at 262,144");
      check(sp.plan.kv_pool_pages == 3L * 4096, "paged: the pool is the three sessions' full context");
      check(sp.refusal.empty(), "paged: the choice starts");
    }
  // P4f: the start's measured terms (the engine's fixed part, the vision tower) and a 4 GiB store: still three at
  // 262,144 with nothing else on the GPU, and the plan leaves the reserve.
  {
    const size_t honest = kScratchBytes + kEngineFixedBytes + (size_t(1100 + 512) << 20) + kVisionTowerBytes;
    const KvPlanInputs store4{true, size_t(4096) << 20, -1};
    const SizeChoice h = choose(109423L, honest, store4);
    const StartPlan hp = start_plan(c, kWeights, honest, true, h.sessions, h.max_context, 109423L, kReserve, store4);
    std::printf("measured terms and a 4 GiB store: %d x %d, planned %s\n", h.sessions, h.max_context,
                gb(hp.plan.total()).c_str());
    check(h.sessions == 3 && h.max_context == 262144, "P4f: three at 262,144 with the measured terms and the store");
    check(hp.refusal.empty() && static_cast<long>(hp.plan.total() >> 20) + kReserve <= 109423L,
          "P4f: and the reserve is left");
  }
  // The rule bites: a host whose pool holds one conversation at 262,144 but not two runs one; four given still start.
  // Pool pages = (avail - weights - n x ~0.5 GB - scratch - reserve) / 4 MiB; 8,192 pages are 32 GiB.
  const long tight = 16384 + 22383 + 4096 + 2048 + 24576;  // reserve, weights, scratch, sessions' fixed, 24 GiB pool
  const SizeChoice t = choose(tight, kScratchBytes, paged);
  const StartPlan tp = start_plan(c, kWeights, kScratchBytes, true, t.sessions, t.max_context, tight, kReserve, paged);
  std::printf("avail %ld MiB: paged %d x %d (pool %s)\n", tight, t.sessions, t.max_context,
              describe_kv_pool(tp.plan).c_str());
  check(t.max_context == 262144 && t.sessions == 1, "a smaller pool: one session at 262,144");
  check(tp.plan.kv_pool_pages >= long(t.sessions) * 4096 / kAutoPagedFitShare, "the chosen sessions satisfy the rule");
  check(!paged_sessions_fit(start_plan(c, kWeights, kScratchBytes, true, 2, 262144, tight, kReserve, paged).plan, 2,
                            262144, kAutoPagedFitShare),
        "two do not fill their full context");
  const SizeChoice tg = choose(tight, kScratchBytes, paged, 4);
  check(tg.sessions == 4 && tg.max_context == 131072, "four given on the smaller pool: 131,072 at half the pool (as before)");
  check(!paged_sessions_fit(start_plan(c, kWeights, kScratchBytes, true, 4, 262144, tight, kReserve, paged).plan, 4,
                            262144),
        "four do not");
  check(start_plan(c, kWeights, kScratchBytes, true, 4, 262144, tight, kReserve, paged).refusal.empty(),
        "but four given at 262,144 still start (the scheduler requeues)");
  // Given values: both given is a check only; given sessions take the longest context they fit at.
  const SizeChoice g = choose(kNodeB, kScratchBytes, paged, 4, 262144);
  check(g.sessions == 4 && g.max_context == 262144 && !g.sessions_auto && !g.context_auto, "both given: as given");
  const SizeChoice eight = choose(kNodeB, kScratchBytes, paged, 8);
  std::printf("eight given on node-b: %d x %d\n", eight.sessions, eight.max_context);
  check(eight.sessions == 8 && eight.max_context == 131072, "eight given: 131,072 (eight halves of 262,144 do not fit the pool)");
  // One session, paged: its pool is capped at its own max_context and is never "too small" for it.
  const SizeChoice one = choose(kNodeB, kScratchBytes, paged, 1);
  const StartPlan op = start_plan(c, kWeights, kScratchBytes, true, 1, 262144, kNodeB, kReserve, paged);
  check(one.sessions == 1 && one.max_context == 262144, "one session given: 262,144");
  check(op.plan.kv_pool_pages == 4096 && op.refusal.empty(), "one session at 262,144 starts with 4,096 pages");
  // Without --kv-pages auto-size is unchanged (the flat plan).
  check(choose(kNodeB, kScratchBytes, {}).sessions == 3, "flat unchanged");
}

// The memory the plan judges by (memory_budget). A carve-out (the GPU's own memory, reserved in firmware) is judged by
// that memory with kDeviceReserveMb kept free; a GPU that borrows host memory, GB10 (no own memory) and a server with
// --host-reserve-mb 0 are judged as before, by host memory with --host-reserve-mb.
void memory_judged() {
  const ragon::ModelConfig c = qwen();
  const size_t scratch = kScratchBytes + kEngineFixedBytes, store = size_t(4096) << 20;
  const size_t fixed = kWeights + scratch + store;
  const KvPlanInputs kv{true, store, -1};
  auto start = [&](const MemoryBudget& m, int n, int ctx) {
    return start_plan(c, kWeights, scratch, true, n, ctx, m.avail_mb, m.reserve_mb, kv, m.name());
  };
  auto size = [&](const MemoryBudget& m, std::optional<int> ctx) {
    return choose_size(c, kWeights, scratch, true, m.avail_mb, m.reserve_mb, 262144, {}, ctx, true, kv);
  };

  // Carve-out, 96 GiB reserved: the host keeps 31.6 GiB, 15.3 GB of it available, below the 16,384 MB reserve.
  const long host96 = 15300;
  const MemoryBudget host_only{host96, kReserve, false};  // the plan before: the host judged
  check(!start(host_only, 1, 32768).refusal.empty() && start(host_only, 1, 32768).plan.kv_pool_pages == 0,
        "carve-out 96 GiB judged by the host: 32,768 refused with 0 pages (the defect)");
  const MemoryBudget own96 = memory_budget(fixed, 98304 - 200, 98304, host96, kReserve);
  check(own96.device && own96.avail_mb == 98104 && own96.reserve_mb == kDeviceReserveMb,
        "carve-out 96 GiB: judged by the GPU's own memory, kDeviceReserveMb kept");
  for (int ctx : {32768, 262144}) {
    const SizeChoice sz = size(own96, ctx);
    const StartPlan p = start(own96, sz.sessions, ctx);
    check(sz.sized && sz.sessions >= 1 && p.refusal.empty() && refuse_kv_pool(p.plan, ctx).empty(),
          "carve-out 96 GiB: 32,768 and 262,144 start with sessions sized");
    check((p.plan.total() >> 20) + kDeviceReserveMb <= 98104, "carve-out 96 GiB: the plan leaves the reserve free");
  }

  // Carve-out, 64 GiB reserved: 65,360 MB dedicated, 180 MB of it the desktop's; the host has 56.5 GB available.
  const MemoryBudget own64 = memory_budget(fixed, 65360 - 180, 65360, 56500, kReserve);
  check(own64.device, "carve-out 64 GiB: judged by the GPU's own memory");
  const StartPlan p64 = start(own64, size(own64, 262144).sessions, 262144);
  check(p64.refusal.empty() && p64.plan.kv_pool_pages >= kv_pages_one_conversation(p64.plan, 262144),
        "carve-out 64 GiB: one conversation at 262,144 fits the pool");

  // Linux on a 128 GB Strix Halo after host setup (amdgpu's VRAM counters: 65,536 MiB, 148 MiB used; 58,000 MB of the
  // host's 62 GB available): Ragon's layout of 3 sessions at 160,064 with a 10,012 MB pool starts by the carve-out,
  // which the host alone refused, and --plan-only says none of the plan is host memory.
  const MemoryBudget strix = memory_budget(fixed, 65536 - 148, 65536, 58000, kReserve);
  const KvPlanInputs layout{true, store, 10012};
  const StartPlan ps = start_plan(c, kWeights, scratch, true, 3, 160064, strix.avail_mb, strix.reserve_mb, layout,
                                  strix.name());
  check(strix.device && ps.refusal.empty(), "Strix Linux: 3 sessions at 160,064 start by the GPU's own memory");
  check(!start_plan(c, kWeights, scratch, true, 3, 160064, 58000, kReserve, layout).refusal.empty(),
        "Strix Linux judged by the host: refused (the defect)");
  const nlohmann::json js = nlohmann::json::parse(plan_json(3, 3, 160064, ps.plan, true, kReserve, strix.device));
  check(js["host_planned_bytes"] == 0 && js["planned_bytes"].get<size_t>() == ps.plan.total(),
        "Strix Linux: --plan-only puts none of the plan in host memory");
  check(plan_json(3, 3, 160064, ps.plan, true, kReserve).find("host_planned_bytes") == std::string::npos,
        "judged by host memory: the line as before");

  // A carve-out another process fills is refused by its own numbers, not by the host's 120 GB; with --kv-pool-mb the
  // refusal names the memory.
  const MemoryBudget busy = memory_budget(fixed, 20000, 98304, 120000, kReserve);
  check(busy.device && !start(busy, 1, 32768).refusal.empty(), "busy carve-out: refused");
  const std::string why =
      start_plan(c, kWeights, scratch, true, 1, 32768, busy.avail_mb, busy.reserve_mb, {true, store, 2048}, busy.name())
          .refusal;
  check(why.find("MB of the GPU's own memory is available") != std::string::npos, "busy carve-out: memory named");

  // Borrowed: 2 GiB of its own does not hold the weights, so the host judges with --host-reserve-mb; the plan and the
  // sizes are the ones the host alone gives (the plan before).
  for (long host : {120000L, kNodeB, 40000L}) {
    const MemoryBudget borrowed = memory_budget(fixed, 1900, 2048, host, kReserve);
    const MemoryBudget before{host, kReserve, false};
    check(!borrowed.device && borrowed.avail_mb == host && borrowed.reserve_mb == kReserve,
          "borrowed 2 GiB: judged by host memory");
    for (std::optional<int> ctx : {std::optional<int>(), std::optional<int>(32768), std::optional<int>(262144)}) {
      const SizeChoice a = size(borrowed, ctx), b = size(before, ctx);
      check(a.sessions == b.sessions && a.max_context == b.max_context && a.sized == b.sized,
            "borrowed: sizes unchanged");
      const StartPlan pa = start(borrowed, a.sessions, a.max_context), pb = start(before, b.sessions, b.max_context);
      check(pa.refusal == pb.refusal && pa.plan.kv_pool_pages == pb.plan.kv_pool_pages &&
                pa.plan.total() == pb.plan.total(),
            "borrowed: plan and refusal unchanged");
    }
  }

  // GB10 (no own memory), a carve-out smaller than the weights, and --host-reserve-mb 0 (nothing judged): host memory.
  check(!memory_budget(fixed, 0, 0, kNodeB, kReserve).device, "GB10: judged by host memory");
  check(!memory_budget(fixed, 16000, 16384, kNodeB, kReserve).device, "16 GiB carve-out under the weights: host");
  const MemoryBudget off = memory_budget(fixed, 98104, 98304, kNodeB, 0);
  check(!off.device && off.reserve_mb == 0, "--host-reserve-mb 0: nothing judged, as before");
}

// The plain refusal when no start fits the machine (refuse_machine): the default model with its drafter and the 4,096
// MiB prefix store needs 34,565,709,088 bytes at one session of 64 positions (--plan-only on amd-box), so a physical
// 32 GiB shared-memory machine is refused in GiB; a machine it fits, or one another process fills, gets no such line.
void machine_refused() {
  const ragon::ModelConfig c = qwen();
  const size_t weights = size_t(21921697280) + size_t(1550153248);  // model + drafter safetensors
  const size_t scratch = kScratchBytes + kEngineFixedBytes, store = size_t(4096) << 20;
  const KvPlanInputs kv{true, store, -1};
  const MemoryPlan least = smallest_start(c, weights, scratch, true, kv);
  check(least.total() == size_t(34565709088), "smallest start: the plan bytes --plan-only gave at 64 positions");
  auto refused = [&](long avail, long total) {  // the start main runs (auto-size, then start_plan) and its two lines
    const MemoryBudget m = memory_budget(weights + scratch + store, 0, 0, avail, kReserve);
    const SizeChoice sz = choose_size(c, weights, scratch, true, m.avail_mb, m.reserve_mb, 262144, {}, {}, true, kv);
    const StartPlan p = start_plan(c, weights, scratch, true, sz.sessions, sz.max_context, m.avail_mb, m.reserve_mb,
                                   kv, m.name());
    return std::make_pair(p.refusal, refuse_machine(least, total, m, "qwen3.8-27b"));
  };

  // Physical 32 GiB, shared with the GPU: 33,184,580 KiB installed, 27.5 GB available.
  const auto [detail32, plain32] = refused(26200, 32406);
  check(!detail32.empty(), "32 GiB: the start is refused (exit 3)");
  check(plain32 ==
            "This machine has 31.6 GiB of memory and keeps 16.0 GiB of it free for the system, which leaves 15.6 GiB "
            "for the model; qwen3.8-27b needs at least 32.2 GiB (weights 21.9 GiB, working memory 9.9 GiB, the "
            "smallest context 0.5 GiB). Use a machine with more memory.",
        "32 GiB: the plain line names the GiB");
  check(refuse_machine(least, 32406, {26200, kReserve, false}, "").find("; this model needs at least 32.2 GiB") !=
            std::string::npos,
        "32 GiB, no --served-model-name: 'this model'");
  // 48 GiB installed is still below 32.2 + 16 GiB; 64 GiB is not.
  check(!refused(40000, 49152).second.empty(), "48 GiB: refused in GiB");

  // node-b, 128 GiB: the start fits, no line.
  const auto [detail128, plain128] = refused(kNodeB, 131072);
  check(detail128.empty() && plain128.empty(), "128 GiB: starts, no plain line");
  // 128 GiB that another server fills: refused by the plan (stop what else holds the memory), not 'more memory'.
  const auto [busy_detail, busy_plain] = refused(20000, 131072);
  check(!busy_detail.empty() && busy_plain.empty(), "128 GiB busy: the plan's refusal only");
  // Installed memory unknown, or --host-reserve-mb 0: nothing judged here.
  check(refused(26200, -1).second.empty(), "total unknown: no plain line");
  check(refuse_machine(least, 32406, {26200, 0, false}, "q").empty(), "no reserve: no plain line");
  // A carve-out is judged by its own size: 96 GiB holds the smallest start beside kDeviceReserveMb.
  check(refuse_machine(least, 98304, memory_budget(weights + scratch + store, 98104, 98304, 26200, kReserve), "q")
            .empty(),
        "carve-out 96 GiB: no plain line");
}

// --memory-budget-gb (the entry node tier): the plan's total stays within the budget whatever MemAvailable says; without
// a budget (0) every number is the one before it.
void budget_cap() {
  const ragon::ModelConfig c = qwen();
  const KvPlanInputs entry{true, size_t(2048) << 20, -1};  // the entry tier's 2 GB prefix KV store
  const size_t scratch = kScratchBytes + kEngineFixedBytes;
  const size_t b48 = size_t(48e9), b30 = size_t(30e9);
  // Windows (MemAvailable unknown): 2 x 131,072 within 48 GB starts, the pool filling what the budget leaves.
  const StartPlan w = start_plan(c, kWeights, scratch, true, 2, 131072, -1, kReserve, entry, "host memory", b48);
  std::printf("budget 48 GB, MemAvailable unknown: 2 x 131072, planned %s, pool %s; %s\n", gb(w.plan.total()).c_str(),
              describe_kv_pool(w.plan).c_str(), w.refusal.c_str());
  check(w.refusal.empty(), "48 GB: two sessions at 131,072 start");
  check(w.plan.total() <= b48 && b48 - w.plan.total() < 2 * kv_page_bytes(c), "48 GB: the pool fills the budget");
  check(w.plan.kv_pool_pages >= kv_pages_one_conversation(w.plan, 131072), "48 GB: one conversation fits");
  check(paged_sessions_fit(w.plan, 2, 131072), "48 GB: the given sessions fit");
  const StartPlan none = start_plan(c, kWeights, scratch, true, 2, 131072, -1, kReserve, entry);
  check(none.plan.kv_pool_pages == 2L * 2048 && w.plan.kv_pool_pages < none.plan.kv_pool_pages,
        "without the budget the pool is every session's context");
  // On a 128 GB box (node-b's MemAvailable) the budget binds; on a host shorter than the budget the host does.
  const StartPlan nb = start_plan(c, kWeights, scratch, true, 2, 131072, kNodeB, kReserve, entry, "host memory", b48);
  check(nb.refusal.empty() && nb.plan.kv_pool_pages == w.plan.kv_pool_pages, "128 GB box with 48 GB: the budget's pool");
  const long short_host = 16384 + 22383 + 6016 + 2048 + 1024 + 9000;  // reserve, weights, scratch, store, fixed, 9 GB
  const StartPlan sh = start_plan(c, kWeights, scratch, true, 2, 131072, short_host, kReserve, entry, "host memory", b48);
  check(sh.plan.kv_pool_pages < w.plan.kv_pool_pages && sh.refusal.empty(), "a host below the budget sizes the pool");
  // 30 GB: the model, the store and the scratch leave no conversation's pages; refused with the budget named.
  const StartPlan r = start_plan(c, kWeights, scratch, true, 2, 131072, -1, kReserve, entry, "host memory", b30);
  std::printf("budget 30 GB: %s\n", r.refusal.c_str());
  check(r.refusal.find("--memory-budget-gb") != std::string::npos && r.refusal.find("30.0 GB") != std::string::npos,
        "30 GB: refused, naming the budget");
  check(start_plan(c, kWeights, scratch, true, 2, 131072, kNodeB, kReserve, entry, "host memory", b30).refusal.find(
            "--memory-budget-gb") != std::string::npos,
        "30 GB on a 128 GB box: the budget's refusal");
  // Host short too: the host's wording when the host alone refuses.
  check(start_plan(c, kWeights, scratch, true, 2, 131072, 40000, kReserve, entry, "host memory", b30).refusal.find(
            "--memory-budget-gb") == std::string::npos,
        "the host's refusal when the host alone is short");
  // An explicit --kv-pool-mb and the flat slots: a plan above the budget is refused.
  check(start_plan(c, kWeights, scratch, true, 2, 131072, -1, kReserve, {true, size_t(2048) << 20, 20000}, "host memory", b48)
                .refusal.find("more than its memory budget") != std::string::npos,
        "--kv-pool-mb above the budget: refused");
  check(start_plan(c, kWeights, scratch, true, 2, 262144, -1, kReserve, {}, "host memory", b48).refusal.find(
            "more than its memory budget") != std::string::npos,
        "flat 2 x 262,144 above 48 GB: refused");
  check(start_plan(c, kWeights, scratch, true, 1, 32768, -1, kReserve, {}, "host memory", b48).refusal.empty(), "flat, small: starts");
  // Auto-size by the budget alone: a start with nothing given is sized (MemAvailable unknown, or no reserve).
  for (long reserve : {kReserve, 0L}) {
    const SizeChoice a = choose_size(c, kWeights, scratch, true, -1, reserve, 262144, std::nullopt, std::nullopt, true,
                                     entry, b48);
    const StartPlan ap = start_plan(c, kWeights, scratch, true, a.sessions, a.max_context, -1, reserve, entry, "host memory", b48);
    std::printf("budget 48 GB, reserve %ld, nothing given: %d x %d, planned %s\n", reserve, a.sessions, a.max_context,
                gb(ap.plan.total()).c_str());
    check(a.sized && ap.refusal.empty() && ap.plan.total() <= b48, "auto-size by the budget: chosen and within it");
  }
  // No budget: the same plan, the same refusal, the same --plan-only line as before (no memory_budget_bytes).
  const KvPlanInputs paged{true, 0, -1};
  const StartPlan a0 = start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, paged);
  const StartPlan a1 = start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, paged, "host memory", 0);
  check(a0.plan.total() == a1.plan.total() && a0.plan.kv_pool_pages == a1.plan.kv_pool_pages, "budget 0: no change");
  check(plan_json(4, 4, 262144, a0.plan, true, kReserve).find("memory_budget") == std::string::npos,
        "no budget: the --plan-only line as before");
  const auto j = nlohmann::json::parse(plan_json(2, 2, 131072, w.plan, true, kReserve, false, b48));
  check(j["memory_budget_bytes"].get<size_t>() == b48 && j["planned_bytes"].get<size_t>() <= b48,
        "--plan-only: the budget and a plan within it");
  // A large budget on node-b changes nothing: the host binds.
  const StartPlan big = start_plan(c, kWeights, kScratchBytes, true, 4, 262144, kNodeB, kReserve, paged, "host memory", size_t(500e9));
  check(big.plan.kv_pool_pages == a0.plan.kv_pool_pages && big.refusal.empty(), "500 GB budget on node-b: the host's pool");
}

}  // namespace

int main() {
  plan_only();
  paged_auto_size();
  memory_judged();
  machine_refused();
  budget_cap();
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("admission tests passed\n");
  return 0;
}
