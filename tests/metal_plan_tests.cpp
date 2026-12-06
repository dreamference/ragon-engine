// ragon-metal-plan-tests: the Metal server's memory plan on the host (no GPU, no weights): a session slot's and a
// snapshot's bytes from the model's shape (backend/metal/slot_plan.hpp), and the start and request refusals the
// Metal server shares with the CUDA one (serve/host_memory.hpp).
// Exits 0 when everything holds.
#include <cstdio>
#include <string>

#include "backend/metal/slot_plan.hpp"
#include "serve/host_memory.hpp"

using namespace ragon::serve;
using ragon::metal::SlotShape;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

SlotShape qwen() {  // Qwen3.8-27B with its DFlash drafter (5 layers, 8 KV heads, window 2,048; chunk 2,048)
  SlotShape s;
  s.full_layers = 16, s.linear_layers = 48, s.kv_heads = 4, s.head_dim = 256;
  s.conv_width = 2 * 16 * 128 + 48 * 128, s.lin_v_heads = 48, s.lin_v_dim = 128, s.lin_k_dim = 128;
  s.vocab = 248320, s.draft_layers = 5, s.draft_kv_heads = 8, s.draft_ring = 2048 + 2 * 16;
  return s;
}

}  // namespace

int main() {
  const SlotShape q = qwen();
  // the sizes ragon-serve logged on the M2 Ultra: "4 session slots of 16.23 GiB, 4 snapshots of 231 MiB a slot"
  check(ragon::metal::snap_bytes(q) == 242338304, "snapshot: 231.1 MiB");
  check(ragon::metal::slot_bytes(q, 262144) == 17422207488ull, "slot at 262,144: 16.23 GiB");
  check(ragon::metal::slot_bytes(q, 65536) == 4537305600ull, "slot at 65,536: 4.23 GiB");
  check(ragon::metal::slot_bytes(q, 65500) == ragon::metal::slot_bytes(q, 65536), "rows round up to 64");
  SlotShape k8 = q;
  k8.kv8 = true;  // int8 K and V plus an f32 scale a row and head: half the K/V bytes and 1/64 of them again
  check(ragon::metal::slot_bytes(k8, 65536) - ragon::metal::snap_bytes(k8) ==
            (ragon::metal::slot_bytes(q, 65536) - ragon::metal::snap_bytes(q)) / 2 * 65 / 64,
        "int8 KV");
  SlotShape plain = q;
  plain.draft_layers = 0;
  check(ragon::metal::snap_bytes(q) - ragon::metal::snap_bytes(plain) == size_t(5) * 2 * 2080 * 8 * 128 * 4,
        "the drafter's ring");
  check(ragon::metal::kept_snap_bytes(q) - ragon::metal::snap_bytes(q) == size_t(248320) * 4, "a kept logits row");
  check(ragon::metal::session_bytes(q, 262144, 4) == 17422207488ull + 4 * (242338304ull + 993280),
        "a session at 262,144 with 4 snapshots: 17.14 GiB");

  // the kernel's level on a 128 GiB M2 Ultra: 97 % idle, 18 % under the gate's ballast
  check(level_available_mb(97, 137438953472ull) == 127139, "macOS available: 97 % of 128 GiB is 127,139 MB");
  check(level_available_mb(18, 137438953472ull) == 23592, "18 % is 23,592 MB");
  check(level_available_mb(-1, 137438953472ull) == -1 && level_available_mb(50, 0) == -1, "unreadable is -1");
#ifdef __APPLE__
  const long here = host_available_mb();
  check(here > 0, "this Mac's available memory reads");
#endif

  // the start refusal: 16 sessions of 262,144 tokens on a 128 GB Mac (P1's pool case)
  MemoryPlan p;
  p.weights = size_t(23.6e9), p.per_session = ragon::metal::session_bytes(q, 262144, 4);
  p.session_count = 16, p.sessions = 16 * p.per_session, p.scratch = size_t(1) << 30;
  const std::string why = refuse_start(p, 127139, 16384);
  check(!why.empty() && why.find("16 sessions x 18.4 GB") != std::string::npos, "16 x 262,144 refused, with the sizes");
  p.session_count = 4, p.sessions = 4 * p.per_session;
  check(refuse_start(p, 127139, 16384).empty(), "production's 4 x 262,144 starts on 127,139 MB");
  check(!refuse_start(p, 127139, 10000000).empty(), "a reserve no machine has is refused");
  check(refuse_request(12287, 12288).find("host memory low: 12287 MB") == 0 && refuse_request(12288, 12288).empty(),
        "a request below the admission reserve is refused");

  // The actual release snapshots (target, draft, sparse head) and the idle availability recorded on each Mac.
  p.weights = 21921697280ull + 1550153248ull + 129892680ull;
  p.scratch = size_t(1) << 30;
  const auto default_plan = [&](int gib, long available) {
    const uint64_t memsize = uint64_t(gib) << 30;
    p.per_session = ragon::metal::session_bytes(q, metal_default_context(memsize), 4);
    return metal_session_plan(p, memsize, available, 0, metal_admit_reserve_mb(memsize) + kMetalStartMarginMb);
  };
  check(metal_default_context(64ull << 30) == 196608 && metal_default_context(96ull << 30) == 196608 &&
            metal_default_context(128ull << 30) == 262144, "release context on entry and full tiers");
  check(metal_admit_reserve_mb(64ull << 30) == 16384 && metal_admit_reserve_mb(96ull << 30) == 18432 &&
            metal_admit_reserve_mb(128ull << 30) == 24576 && metal_admit_reserve_mb(256ull << 30) == 24576,
        "entry admission floor and unchanged larger tiers");
  check(metal_entry_tier(64ull << 30) && !metal_entry_tier(96ull << 30) && !metal_entry_tier(128ull << 30),
        "reserve all snapshot pages before serving the entry tier");
  const long entry_reserve = metal_admit_reserve_mb(64ull << 30);
  check(!refuse_request(16383, entry_reserve).empty() && refuse_request(16384, entry_reserve).empty(),
        "entry admission boundary at 16 GiB");
  check(default_plan(64, 61603).empty() && p.session_count == 1, "64 GiB: one full-context slot at recorded idle");
  check(default_plan(64, 61556).empty() && !default_plan(64, 61555).empty(), "64 GiB: enforce the last partial MiB");
  check(default_plan(96, 92405).empty() && p.session_count == 2, "96 GiB: two full-context slots");
  check(default_plan(96, 77043).empty() && p.session_count == 1, "96 GiB under load: drop a slot, keep context");
  check(default_plan(128, 127139).empty() && p.session_count == 4 && p.sessions == 4 * p.per_session,
        "128 GiB: production's four full-context slots with four snapshots each");
  check(!default_plan(128, 126473).empty() && p.session_count == 4, "refuse an undersized full tier with its plan intact");
  check(!default_plan(64, -1).empty() && !default_plan(0, 61603).empty(), "refuse unreadable host memory");
  const auto requested = metal_session_plan(p, 64ull << 30, 61603, 2, 16384);
  check(!requested.empty() && p.session_count == 2 && requested.find("2 sessions") != std::string::npos,
        "an explicit oversized count is refused as requested");

  if (failures) return 1;
  std::printf("metal plan tests: all passed\n");
  return 0;
}
