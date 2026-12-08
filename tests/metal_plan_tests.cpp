// ragon-metal-plan-tests: the Metal server's memory plan on the host (no GPU, no weights): a session slot's and a
// snapshot's bytes from the model's shape (backend/metal/slot_plan.hpp), and the start and request refusals the
// Metal server shares with the CUDA one (serve/host_memory.hpp).
// Exits 0 when everything holds.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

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
  // The full tier drops sessions like the entry tiers (12-08: an idle M5 Max reads 124,518 MB, level 95, and four
  // sessions need 126,474 MB with 32,768 kept free). What each count needs, from the release snapshots:
  for (int gib : {64, 96, 128}) {
    const uint64_t memsize = uint64_t(gib) << 30;
    p.per_session = ragon::metal::session_bytes(q, metal_default_context(memsize), 4);
    std::printf("%d GB Mac, %d tokens a session, kept free %ld MB: need", gib, metal_default_context(memsize),
                metal_admit_reserve_mb(memsize) + kMetalStartMarginMb);
    for (int n = 1; n <= metal_tier_sessions(memsize); ++n)
      std::printf(" %d:%ld", n, metal_need_mb(p, n, metal_admit_reserve_mb(memsize) + kMetalStartMarginMb));
    std::printf(" MB\n");
  }
  check(metal_tier_sessions(64ull << 30) == 1 && metal_tier_sessions(96ull << 30) == 2 &&
            metal_tier_sessions(128ull << 30) == 4 && metal_tier_sessions(256ull << 30) == 4, "the tiers' session counts");
  check(default_plan(128, 126474).empty() && p.session_count == 4, "128 GiB: four at exactly their need");
  check(default_plan(128, 126473).empty() && p.session_count == 3, "128 GiB one MB short of four: three, not a refusal");
  check(default_plan(128, 124518).empty() && p.session_count == 3 && p.sessions == 3 * p.per_session,
        "128 GiB idle M5 Max (level 95, 124,518 MB): three full-context sessions");
  {
    const long r128 = metal_admit_reserve_mb(128ull << 30) + kMetalStartMarginMb;
    const std::string note = metal_sessions_note(p, 128ull << 30, 124518, 0, r128);
    check(note == "started with 3 of the 4 sessions a 128 GB Mac plans: 124518 MB available, 4 sessions need 126474 MB "
                  "(32768 MB of it kept free); close applications and restart ragon-serve for all 4",
          "the shrunk start says what it started with, and why");
    check(metal_sessions_note(p, 128ull << 30, 124518, 3, r128).empty(), "an asked-for count has no note");
  }
  // 128 GB with applications open: macOS levels 85, 75 and 60 (1,311 MB a level)
  check(default_plan(128, 111411).empty() && p.session_count == 3, "128 GiB, level 85: three");
  check(default_plan(128, 98304).empty() && p.session_count == 2, "128 GiB, level 75: two");
  check(default_plan(128, 78643).empty() && p.session_count == 1, "128 GiB, level 60: one");
  check(!default_plan(128, 60000).empty() && p.session_count == 1 &&
            metal_sessions_note(p, 128ull << 30, 60000, 0, 32768) == "started with 1 of the 4 sessions a 128 GB Mac "
            "plans: 60000 MB available, 4 sessions need 126474 MB (32768 MB of it kept free); close applications and "
            "restart ragon-serve for all 4",
        "128 GiB below one session: refused with the one-session plan");
  check(default_plan(128, 127139).empty() && p.session_count == 4 &&
            metal_sessions_note(p, 128ull << 30, 127139, 0, 32768).empty(), "four sessions: no note");
  // 64 GB: one session, as before (nothing to drop)
  check(default_plan(64, 61603).empty() && p.session_count == 1 &&
            metal_sessions_note(p, 64ull << 30, 61603, 0, 16384 + kMetalStartMarginMb).empty(),
        "64 GiB idle: its one session, no note");
  check(!default_plan(64, 50000).empty() && p.session_count == 1, "64 GiB with applications: refused as before");
  check(!default_plan(64, -1).empty() && !default_plan(0, 61603).empty(), "refuse unreadable host memory");
  const auto requested = metal_session_plan(p, 64ull << 30, 61603, 2, 16384);
  check(!requested.empty() && p.session_count == 2 && requested.find("2 sessions") != std::string::npos,
        "an explicit oversized count is refused as requested");

  // The start's wait for memory a stopped server is still returning (the 128 GB M2 Ultra: 39,321 MB available seconds
  // after a 4 x 262,144 server stopped, 128,450 MB a minute later). Readings come from a list, the clock is a count.
  struct Fake {
    explicit Fake(std::vector<long> r = {}) : readings(std::move(r)) {}
    std::vector<long> readings;
    size_t next = 0;
    int sleeps = 0;
    std::vector<std::string> lines;
    StartWaitIo io() {
      return {[this] { return next < readings.size() ? readings[next++] : readings.back(); }, [this] { ++sleeps; },
              [this](const std::string& l) { lines.push_back(l); }};
    }
  };
  const uint64_t mac128 = 128ull << 30;
  const long reserve128 = metal_admit_reserve_mb(mac128) + kMetalStartMarginMb;
  p.per_session = ragon::metal::session_bytes(q, metal_default_context(mac128), 4);
  {  // rising memory: starts after the second fitting reading, the plan intact
    Fake f;
    for (long mb = 41321; mb < 127139; mb += 2000) f.readings.push_back(mb);
    f.readings.push_back(128450);  // the first fitting reading; the second is the same value again
    long avail = 39321;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io());
    check(why.empty() && p.session_count == 4 && avail == 128450 && f.sleeps == int(f.readings.size()) + 1,
          "rising memory: starts once two readings in a row fit");
    check(!f.lines.empty() && f.lines[0] == "waiting for memory: 39321 MB available, need 126474 MB, 120 s left",
          "the wait's first line names the reading, the need and the bound");
    check(f.lines.size() == 1 + size_t(f.sleeps - 1) / 10 + 1 &&
              f.lines.back().find("memory available after " + std::to_string(f.sleeps) + " s") == 0,
          "one line per 10 s, and one when memory is there");
  }
  {  // flat memory: refused after the bound, with the existing reason and the wait
    Fake f({39321});
    long avail = 39321;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io());
    check(f.sleeps == 120 && f.lines.size() == 12 && f.lines[11].find(", 10 s left") != std::string::npos,
          "flat memory: waits the whole bound, a line every 10 s");
    check(why.find("1 sessions x 18.4 GB") != std::string::npos && p.session_count == 1 &&
              why.find("only 39321 MB of host memory is available: short by " +
                       std::to_string(metal_need_mb(p, 1, reserve128) - 39321) + " MB") != std::string::npos &&
              why.size() > 22 && why.compare(why.size() - 22, 22, " (after waiting 120 s)") == 0,
          "flat memory below one session: refused with the smallest plan, ending (after waiting 120 s)");
  }
  {  // one fitting reading between two short ones does not start
    Fake f({127139, 60000, 127139, 127139});
    long avail = 39321;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && f.sleeps == 4,
          "a single fitting reading is not enough");
  }
  {  // a plan above physical memory (P1's 16 x 262,144) is refused at once
    Fake f({127139});
    long avail = 39321;
    const auto why = metal_start_plan(p, mac128, avail, 16, 16384, 120, f.io());
    check(!why.empty() && why.find("16 sessions") != std::string::npos && f.sleeps == 0 && f.lines.empty() &&
              why.find("after waiting") == std::string::npos,
          "above physical memory: refused at once, no wait");
    check(!metal_start_plan(p, mac128, avail, 0, 10000000, 120, f.io()).empty() && f.sleeps == 0,
          "a reserve no machine has: refused at once");
  }
  {  // bound 0: the old behaviour, the old text
    Fake f({127139});
    long avail = 39321;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 0, f.io());
    MemoryPlan old = p;
    check(why == metal_session_plan(old, mac128, 39321, 0, reserve128) && f.sleeps == 0 && f.lines.empty(),
          "bound 0: refused at once with the old text");
  }
  {  // an idle 128 GB Mac short of four (124,518 MB, flat): three after kMetalSettleSeconds readings, said in the log
    Fake f({124518});
    long avail = 124518;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io());
    check(why.empty() && p.session_count == 3 && f.sleeps == int(kMetalSettleSeconds) && f.lines.size() == 2 &&
              f.lines[0] == "waiting for memory: 124518 MB available, need 126474 MB, 120 s left" &&
              f.lines[1] == "memory settled after 5 s at 124518 MB: 3 of 4 sessions fit",
          "idle and short: three sessions after the settle window, not a refusal");
  }
  {  // applications open (level 85, flat): three; level 75: two
    Fake f({111411});
    long avail = 111411;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && p.session_count == 3 &&
              f.sleeps == int(kMetalSettleSeconds), "applications open, level 85: three");
    Fake g({98304});
    avail = 98304;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, g.io()).empty() && p.session_count == 2,
          "applications open, level 75: two");
  }
  {  // a restart whose memory comes back to below four's need: waits while it rises, then three
    Fake f;
    for (long mb = 41321; mb < 120000; mb += 2000) f.readings.push_back(mb);
    f.readings.push_back(120000);
    const int rising = int(f.readings.size());
    long avail = 39321;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && p.session_count == 3 &&
              avail == 120000 && f.sleeps == rising + int(kMetalSettleSeconds),
          "rising to a plateau: no shrink while rising, three once flat");
  }
  {  // bound 0: no wait, the count that fits now
    Fake f({124518});
    long avail = 124518;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 0, f.io()).empty() && p.session_count == 3 &&
              f.sleeps == 0 && f.lines.empty(), "bound 0: three at once");
  }
  {  // an asked-for count is never dropped: four asked at 124,518 MB flat is refused after the bound
    Fake f({124518});
    long avail = 124518;
    const auto why = metal_start_plan(p, mac128, avail, 4, reserve128, 120, f.io());
    check(!why.empty() && p.session_count == 4 && f.sleeps == 120 && why.find("short by 1956 MB") != std::string::npos,
          "--sessions 4 is kept or refused, never shrunk");
  }
  {  // unreadable memory is refused at once, as before
    Fake f({127139});
    long avail = -1;
    check(!metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && f.sleeps == 0,
          "unreadable memory: refused at once");
  }

  if (failures) return 1;
  std::printf("metal plan tests: all passed\n");
  return 0;
}
