// ragon-metal-plan-tests: the Metal server's memory plan on the host (no GPU, no weights): a session slot's and a
// snapshot's bytes from the model's shape (backend/metal/slot_plan.hpp), and the start and request refusals the
// Metal server shares with the CUDA one (serve/host_memory.hpp).
// Exits 0 when everything holds.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/metal/ane_plan.hpp"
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
    return metal_session_plan(p, memsize, available, 0, metal_admit_reserve_mb(memsize));
  };
  check(metal_default_context(64ull << 30) == 131072 && metal_default_context(96ull << 30) == 196608 &&
            metal_default_context(128ull << 30) == 262144, "release context on entry and full tiers");
  // The start keeps the request reserve free and no more (owner ruling 12-08): 18.75 % of the Mac, uncapped above
  // 128 GB, 16,384 MB at least on an entry Mac.
  check(metal_admit_reserve_mb(32ull << 30) == 6144 && metal_admit_reserve_mb(48ull << 30) == 9216 &&
            metal_admit_reserve_mb(64ull << 30) == 16384 && metal_admit_reserve_mb(96ull << 30) == 18432 &&
            metal_admit_reserve_mb(128ull << 30) == 24576 && metal_admit_reserve_mb(256ull << 30) == 49152,
        "the request reserve on 32, 48, 64, 96, 128 and 256 GB");
  check(metal_entry_tier(64ull << 30) && !metal_entry_tier(96ull << 30) && !metal_entry_tier(128ull << 30),
        "reserve all snapshot pages before serving the entry tier");
  check(metal_small_mac(32ull << 30) && metal_small_mac(48ull << 30) && !metal_small_mac(64ull << 30) &&
            !metal_small_mac(0), "below 64 GB is a small Mac");
  const long entry_reserve = metal_admit_reserve_mb(64ull << 30);
  check(!refuse_request(16383, entry_reserve).empty() && refuse_request(16384, entry_reserve).empty(),
        "entry admission boundary at 16 GiB");
  check(default_plan(64, 61603).empty() && p.session_count == 2, "64 GiB: two 131,072-token sessions at recorded idle");
  check(default_plan(64, 49268).empty() && p.session_count == 1 && !default_plan(64, 49267).empty(), "64 GiB: enforce the last partial MiB");
  check(default_plan(96, 92405).empty() && p.session_count == 2, "96 GiB: two full-context slots");
  check(default_plan(96, 68859).empty() && p.session_count == 1, "96 GiB under load: drop a slot, keep context");
  check(default_plan(128, 127139).empty() && p.session_count == 4 && p.sessions == 4 * p.per_session,
        "128 GiB: production's four full-context slots with four snapshots each");
  // What each count needs, from the release snapshots, with the request reserve kept free:
  for (int gib : {32, 64, 96, 128, 256}) {
    const uint64_t memsize = uint64_t(gib) << 30;
    p.per_session = ragon::metal::session_bytes(q, metal_default_context(memsize), 4);
    std::printf("%d GB Mac, %d tokens a session, kept free %ld MB: need", gib, metal_default_context(memsize),
                metal_admit_reserve_mb(memsize));
    for (int n = 1; n <= metal_tier_sessions(memsize); ++n)
      std::printf(" %d:%ld", n, metal_need_mb(p, n, metal_admit_reserve_mb(memsize)));
    std::printf(" MB\n");
  }
  check(metal_tier_sessions(48ull << 30) == 1 && metal_tier_sessions(64ull << 30) == 2 &&
            metal_tier_sessions(96ull << 30) == 2 &&
            metal_tier_sessions(128ull << 30) == 4 && metal_tier_sessions(256ull << 30) == 4, "the tiers' session counts");
  check(default_plan(128, 118282).empty() && p.session_count == 4, "128 GiB: four at exactly their need");
  check(default_plan(128, 118281).empty() && p.session_count == 3, "128 GiB one MB short of four: three, not a refusal");
  check(default_plan(128, 124518).empty() && p.session_count == 4 && p.sessions == 4 * p.per_session &&
            metal_sessions_note(p, 128ull << 30, 124518, 0, 24576).empty(),
        "128 GiB idle M5 Max (level 95, 124,518 MB): all four full-context sessions, no note");
  // 128 GB with applications open: macOS levels 85, 75 and 60 (1,311 MB a level)
  check(default_plan(128, 111411).empty() && p.session_count == 3, "128 GiB, level 85: three");
  {
    const long r128 = metal_admit_reserve_mb(128ull << 30);
    const std::string note = metal_sessions_note(p, 128ull << 30, 111411, 0, r128);
    check(note == "started with 3 of the 4 sessions a 128 GB Mac plans: 111411 MB available, 4 sessions need 118282 MB "
                  "(24576 MB of it kept free); close applications and restart ragon-serve for all 4",
          "the shrunk start says what it started with, and why");
    check(metal_sessions_note(p, 128ull << 30, 111411, 3, r128).empty(), "an asked-for count has no note");
  }
  check(default_plan(128, 98304).empty() && p.session_count == 2, "128 GiB, level 75: two");
  check(default_plan(128, 78643).empty() && p.session_count == 1, "128 GiB, level 60: one");
  check(!default_plan(128, 60000).empty() && p.session_count == 1, "128 GiB below one session: refused");
  // 64 GB (owner ruling 12-08): two 131,072-token conversations at idle (2,983 MB to spare on an M5 Pro), one by
  // itself when applications hold memory, said in the note
  check(default_plan(64, 61603).empty() && p.session_count == 2 &&
            metal_sessions_note(p, 64ull << 30, 61603, 0, 16384).empty(),
        "64 GiB idle: its two sessions, no note");
  check(default_plan(64, 55000).empty() && p.session_count == 1 &&
            metal_sessions_note(p, 64ull << 30, 55000, 0, 16384) ==
                "started with 1 of the 2 sessions a 64 GB Mac plans: 55000 MB available, 2 sessions need 58620 MB "
                "(16384 MB of it kept free); close applications and restart ragon-serve for all 2",
        "64 GiB with applications: one session, and the note says why");
  check(!default_plan(64, 45000).empty() && p.session_count == 1, "64 GiB below one session: refused");
  check(!default_plan(64, -1).empty() && !default_plan(0, 61603).empty(), "refuse unreadable host memory");
  // An explicit count that does not fit shrinks too and says so (owner ruling 12-09); refused only below one session.
  p.per_session = ragon::metal::session_bytes(q, 196608, 4);
  const auto requested = metal_session_plan(p, 64ull << 30, 61603, 2, 16384);
  check(requested.empty() && p.session_count == 1 &&
            metal_sessions_note(p, 64ull << 30, 61603, 2, 16384) ==
                "started with 1 of the 2 sessions asked for (--sessions 2): 61603 MB available, 2 sessions need "
                "66812 MB (16384 MB of it kept free); close applications and restart ragon-serve for all 2",
        "64 GiB, --sessions 2 at 196,608: one, and the note names the count asked for");
  check(metal_sessions_note(p, 64ull << 30, 61603, 1, 16384).empty(), "the count asked for: no note");
  check(!metal_session_plan(p, 64ull << 30, 40000, 2, 16384).empty() && p.session_count == 1,
        "an explicit count below one session: refused");
  // 256 GB (computed idle, level 95: 249,036 MB): four by default, the recipe's eight asked for fit too
  check(default_plan(256, 249036).empty() && p.session_count == 4, "256 GiB idle: four by default");
  check(metal_session_plan(p, 256ull << 30, 249036, 8, metal_admit_reserve_mb(256ull << 30)).empty() &&
            metal_need_mb(p, 8, 49152) == 213032, "256 GiB: eight asked for fit with 49,152 MB kept free");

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
  const long reserve128 = metal_admit_reserve_mb(mac128);
  p.per_session = ragon::metal::session_bytes(q, metal_default_context(mac128), 4);
  {  // rising memory: starts after the second fitting reading, the plan intact
    Fake f;
    for (long mb = 41321; mb < 118000; mb += 2000) f.readings.push_back(mb);
    f.readings.push_back(128450);  // the first fitting reading; the second is the same value again
    long avail = 39321;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io());
    check(why.empty() && p.session_count == 4 && avail == 128450 && f.sleeps == int(f.readings.size()) + 1,
          "rising memory: starts once two readings in a row fit");
    check(!f.lines.empty() && f.lines[0] == "waiting for memory: 39321 MB available, need 118282 MB, 120 s left",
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
  {  // a count above physical memory (16 x 262,144) shrinks at once to what fits; one session above it is refused
    Fake f({127139});
    long avail = 127139;
    check(metal_start_plan(p, mac128, avail, 16, 16384, 120, f.io()).empty() && p.session_count == 4 &&
              f.sleeps == 0 && f.lines.empty() &&
              metal_sessions_note(p, mac128, 127139, 16, 16384).find("started with 4 of the 16 sessions asked for "
                                                                    "(--sessions 16)") == 0,
          "16 asked on a 128 GB Mac: four at once, no wait, said");
    MemoryPlan huge = p;
    huge.per_session = ragon::metal::session_bytes(q, 2097152, 4);
    const auto why = metal_start_plan(huge, mac128, avail, 1, 16384, 120, f.io());
    check(!why.empty() && why.find("1 sessions") != std::string::npos && f.sleeps == 0 &&
              why.find("after waiting") == std::string::npos,
          "P1's pool larger than the host (1 x 2,097,152): refused at once, no wait");
    avail = 39321;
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
  {  // an idle 128 GB M5 Max (124,518 MB): four at once, no wait
    Fake f({124518});
    long avail = 124518;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && p.session_count == 4 &&
              f.sleeps == 0 && f.lines.empty(), "idle M5 Max: four sessions at once");
  }
  {  // applications holding ~13 GB (111,411 MB, flat): three after kMetalSettleSeconds readings, said in the log
    Fake f({111411});
    long avail = 111411;
    const auto why = metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io());
    check(why.empty() && p.session_count == 3 && f.sleeps == int(kMetalSettleSeconds) && f.lines.size() == 2 &&
              f.lines[0] == "waiting for memory: 111411 MB available, need 118282 MB, 120 s left" &&
              f.lines[1] == "memory settled after 5 s at 111411 MB: 3 of 4 sessions fit",
          "short of four: three sessions after the settle window, not a refusal");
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
    for (long mb = 41321; mb < 112000; mb += 2000) f.readings.push_back(mb);
    f.readings.push_back(112000);
    const int rising = int(f.readings.size());
    long avail = 39321;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && p.session_count == 3 &&
              avail == 112000 && f.sleeps == rising + int(kMetalSettleSeconds),
          "rising to a plateau: no shrink while rising, three once flat");
  }
  {  // bound 0: no wait, the count that fits now
    Fake f({111411});
    long avail = 111411;
    check(metal_start_plan(p, mac128, avail, 0, reserve128, 0, f.io()).empty() && p.session_count == 3 &&
              f.sleeps == 0 && f.lines.empty(), "bound 0: three at once");
  }
  {  // an asked-for count shrinks like the tier's: four asked at 111,411 MB flat: three after the settle window
    Fake f({111411});
    long avail = 111411;
    const auto why = metal_start_plan(p, mac128, avail, 4, reserve128, 120, f.io());
    check(why.empty() && p.session_count == 3 && f.sleeps == int(kMetalSettleSeconds) &&
              f.lines.back() == "memory settled after 5 s at 111411 MB: 3 of 4 sessions fit",
          "--sessions 4 short of memory: three, not a refusal");
    Fake g;
    for (long mb = 41321; mb < 118000; mb += 2000) g.readings.push_back(mb);
    g.readings.push_back(124518);
    avail = 39321;
    check(metal_start_plan(p, mac128, avail, 4, reserve128, 120, g.io()).empty() && p.session_count == 4,
          "--sessions 4 after a restart: waits for memory coming back, then all four");
  }
  {  // unreadable memory is refused at once, as before
    Fake f({127139});
    long avail = -1;
    check(!metal_start_plan(p, mac128, avail, 0, reserve128, 120, f.io()).empty() && f.sleeps == 0,
          "unreadable memory: refused at once");
  }

  // The whole start (metal_start) with the injected reader on each Mac tier, from the release default context.
  const auto per_session = [&](int c) { return ragon::metal::session_bytes(q, c, 4); };
  const auto start = [&](int gib, std::vector<long> readings, int requested, int& ctx, bool context_given,
                         std::string& warning, Fake& f) {
    const uint64_t memsize = uint64_t(gib) << 30;
    if (!context_given) ctx = metal_default_context(memsize);
    p.per_session = per_session(ctx);
    long avail = readings.front();
    f.readings = std::move(readings);
    return metal_start(p, memsize, avail, requested, metal_admit_reserve_mb(memsize), 120, f.io(), ctx, context_given,
                       per_session, warning);
  };
  {  // 32 GB (idle, computed at level 95: 31,129 MB): starts one 32,768-token session with the warning
    Fake f;
    int ctx = 0;
    std::string warning;
    const auto why = start(32, {31129}, 0, ctx, false, warning, f);
    check(why.empty() && ctx == 32768 && p.session_count == 1 && f.sleeps == 0, "32 GiB: starts, 1 x 32,768");
    check(warning == "WARNING: this 32 GB Mac is below the 64 GB Ragon's model is sized for; started anyway with 1 "
                     "session x 32768 tokens (plan 26740 MB, 31129 MB available, 6144 MB should stay free): macOS may "
                     "swap, and requests are refused (503 host_memory_low) while less than 6144 MB is available; close "
                     "applications to make room",
          "32 GiB: the warning says what it started with and what it risks");
    check(!refuse_request(31129 - 26740, metal_admit_reserve_mb(32ull << 30)).empty(),
          "32 GiB: the request guard stays on (computed after-start available is below its reserve)");
    Fake g;
    check(!start(32, {31129}, 1, ctx, false, warning, g).empty(), "32 GiB: an asked-for count is still refused");
    Fake h;
    ctx = 262144;
    const auto above = start(32, {31129}, 0, ctx, true, warning, h);
    check(above.find("more than this 32 GB Mac has") != std::string::npos && warning.empty(),
          "32 GiB: a context above physical memory is refused");
    Fake k;
    ctx = 65536;
    check(start(32, {31129}, 0, ctx, true, warning, k).empty() && ctx == 65536 &&
              warning.find("1 session x 65536 tokens (plan 28788 MB") != std::string::npos,
          "32 GiB: an asked-for context that fits the Mac starts, with the warning");
    Fake m, n;
    ctx = 0;
    const auto busy = start(32, {20000}, 0, ctx, false, warning, m);
    check(busy.find("needs 26740 MB and only 20000 MB is available") != std::string::npos && warning.empty(),
          "32 GiB with applications holding memory: refused, the plan itself does not fit what is free");
    check(!start(32, {-1}, 0, ctx, false, warning, n).empty(), "32 GiB, unreadable memory: refused");
  }
  {  // 36 and 48 GB (idle at level 95): the largest release context that fits with the reserve, no warning
    Fake f, g;
    int ctx = 0;
    std::string warning;
    check(start(36, {35021}, 0, ctx, false, warning, f).empty() && ctx == 32768 && warning.empty(),
          "36 GiB: 1 x 32,768 fits its 6,912 MB reserve");
    check(start(48, {46694}, 0, ctx, false, warning, g).empty() && ctx == 196608 && p.session_count == 1 &&
              warning.empty() && g.sleeps == 0, "48 GiB: 1 x 196,608, no warning");
  }
  {  // 64 GB: two 131,072-token sessions at idle, one with applications open; below one refused (the context
     // fallback is only below 64 GB)
    Fake f, g, h, k;
    int ctx = 0;
    std::string warning;
    check(start(64, {61603}, 0, ctx, false, warning, f).empty() && ctx == 131072 && p.session_count == 2 &&
              warning.empty(), "64 GiB idle: 2 x 131,072");
    check(start(64, {55000}, 0, ctx, false, warning, g).empty() && ctx == 131072 && p.session_count == 1 &&
              g.sleeps == int(kMetalSettleSeconds), "64 GiB with applications: 1 x 131,072 after the settle window");
    check(!start(64, {45000}, 0, ctx, false, warning, h).empty() && ctx == 131072, "64 GiB below one session: refused");
    ctx = 196608;
    check(start(64, {61603}, 2, ctx, true, warning, k).empty() && ctx == 196608 && p.session_count == 1,
          "64 GiB --sessions 2 --max-context 196608: one session, not a refusal");
  }
  {  // 128 GB: four at idle, three with applications open
    Fake f, g;
    int ctx = 0;
    std::string warning;
    check(start(128, {124518}, 0, ctx, false, warning, f).empty() && ctx == 262144 && p.session_count == 4,
          "128 GiB idle: 4 x 262,144");
    check(start(128, {111411}, 0, ctx, false, warning, g).empty() && p.session_count == 3 && warning.empty(),
          "128 GiB with applications: 3 x 262,144");
  }
  {  // 256 GB: four by default with 49,152 MB kept free
    Fake f;
    int ctx = 0;
    std::string warning;
    check(start(256, {249036}, 0, ctx, false, warning, f).empty() && ctx == 262144 && p.session_count == 4,
          "256 GiB idle: 4 x 262,144");
    Fake g;
    check(start(256, {249036}, 16, ctx, true, warning, g).empty() && p.session_count == 10,
          "256 GiB --sessions 16: ten, not a refusal");
  }

  {  // The Neural Engine split runs in the room the sessions leave (row 35, 12-10: with it on, two sessions on a 64 GB
     // M5 Pro fell under their reserve and refused their own requests).
    using ragon::metal::ane::working_set_mb;
    check(working_set_mb(5120) == 6437 && working_set_mb(3584) == 4506 && working_set_mb(0) == 0,
          "split working set: 6,437 MB at 5120 channels (M5 Pro), 4,506 at 3584 (M5 Max), none off");
    check(default_plan(64, 61603).empty() && p.session_count == 2 && metal_ane_room_mb(p, 61603, 16384, 16384) == 2983 &&
              working_set_mb(5120) > 2983 && working_set_mb(2048) <= 2983,
          "64 GiB idle M5 Pro: two 131,072 sessions leave 2,983 MB: the calibrated 5120 split is off");
    check(default_plan(64, 55000).empty() && p.session_count == 1 && metal_ane_room_mb(p, 55000, 16384, 16384) == 5732 &&
              working_set_mb(5120) > 5732,
          "64 GiB with applications: one session, the split still off");
    check(default_plan(128, 124518).empty() && p.session_count == 4 && metal_ane_room_mb(p, 124518, 24576, 24576) == 6236 &&
              working_set_mb(3584) <= 6236 && working_set_mb(5120) > 6236,
          "128 GiB idle M5 Max: four 262,144 sessions leave 6,236 MB: its 3584 split runs, a 5120 one would not");
    check(default_plan(128, 111411).empty() && p.session_count == 3 && metal_ane_room_mb(p, 111411, 24576, 24576) > 6437,
          "128 GiB level 85: three sessions, the split runs (sessions are shed first, then the split)");
    check(metal_ane_room_mb(p, -1, 24576, 24576) == 0 && metal_ane_room_mb(p, 1000, 24576, 24576) == 0,
          "unreadable or short memory: no room");
    check(default_plan(64, 61603).empty() && metal_ane_room_mb(p, 61603, 0, 16384) == 2983 &&
              metal_ane_room_mb(p, 61603, 0, 0) == 19367,
          "--host-reserve-mb 0: the request reserve still bounds the room; only --admit-reserve-mb 0 frees it");
    const uint64_t mac64 = 64ull << 30;
    p.per_session = ragon::metal::session_bytes(q, 196608, 4);
    check(metal_session_plan(p, mac64, 61603, 1, 16384).empty() && metal_ane_room_mb(p, 61603, 16384, 16384) >= 6437,
          "64 GiB --sessions 1 --max-context 196608: the split runs beside one session");
  }

  {  // One picture's decoding: the most a file within the limits (120 megapixels, 65,536 a side, 20 MiB) makes its decoder hold.
    constexpr uint64_t pixels = 120000000, file = 20 << 20;
    // A progressive JPEG without chroma subsampling, sides of 7,497 and 251 blocks and a bit: coefficients and RGB.
    check(kPictureDecodeBytes >= 722590848 + 359999910 + file, "decoding: a progressive JPEG of 59,970 x 2,001");
    // A lossy WebP with a lossless alpha of 16,383 x 7,324: 4 bytes a pixel that the picture is decoded into (RGBA, blended
    // onto white in place), 2 of alpha planes and 4 of the alpha's own decoding; the transforms and the codes beside them.
    check(kPictureDecodeBytes >= uint64_t{10} * 16383 * 7324 + 2 * 4 * 4096 * 1831 + uint64_t{4096} * (2 * 5004 * 4 + 568) + file,
          "decoding: a lossy WebP of 16,383 x 7,324 with a lossless alpha");
    uint64_t most = 0;
    for (uint64_t w = 1; w <= 65536; ++w) {
      const uint64_t h = std::min<uint64_t>(65536, pixels / w), wb = (w + 7) / 8, hb = (h + 7) / 8;
      // libjpeg rounds the blocks of a side up to the sampling factor, 1 to 4; 64 coefficients of 2 bytes, 3 components.
      for (uint64_t s = 1; s <= 4; ++s) most = std::max(most, 3 * w * h + 3 * 128 * ((wb + s - 1) / s * s) * ((hb + s - 1) / s * s));
      // libwebp, at most 16,383 a side: RGBA, two alpha planes and 4 bytes a pixel for a lossless alpha; two images of 4 bytes
      // for every 4 x 4 pixels; 4,096 groups of 5,004 table entries of 4 bytes, those twice, and 568 bytes more.
      if (w <= 16383) {
        const uint64_t v = std::min<uint64_t>(16383, h);
        most = std::max(most, 10 * w * v + 2 * 4 * ((w + 3) / 4) * ((v + 3) / 4) + uint64_t{4096} * (2 * 5004 * 4 + 568));
      }
    }
    check(kPictureDecodeBytes >= most + file, "decoding: the largest of every width, with the file itself");
    check(kPictureDecodeBytes <= most + file + (17 << 20), "decoding: no more than 17 MiB beyond that");
  }

  {  // Pictures: what they take beyond the weights, whose files the plan has counted with the tower in them. Once a server:
     // 1,098 MiB of tower scratch, 160 of its output, 1,396 of one picture's decoding, and 12,288 bytes of patches a token
     // of context.
    const auto with = [&](int gib, long avail, int& ctx, std::string& warning, size_t copied = 0) {
      const uint64_t memsize = uint64_t(gib) << 30;
      ctx = metal_default_context(memsize);
      p.per_session = per_session(ctx);
      metal_plan_pictures(p, copied, ctx, true);
      Fake f({avail});
      return metal_start(p, memsize, avail, 0, metal_admit_reserve_mb(memsize), 0, f.io(), ctx, false, per_session, warning);
    };
    int ctx = 0;
    std::string warning;
    // 64 GB: two sessions need 58,620 MB without pictures, one 49,268 and both some 4,190 more with them.
    check(with(64, 62810, ctx, warning).empty() && p.session_count == 2 && p.picture_patches == size_t(1536) << 20,
          "pictures, 64 GiB: two sessions at exactly their need");
    const size_t once = p.vision;
    check(with(64, 62809, ctx, warning).empty() && p.session_count == 1 && ctx == 131072 &&
              metal_sessions_note(p, 64ull << 30, 62809, 0, 16384).find("started with 1 of the 2 sessions") == 0,
          "pictures, 64 GiB one MB short: one session, said");
    check(with(64, 61603, ctx, warning).empty() && p.session_count == 1, "pictures, 64 GiB idle M5 Pro: one session");
    check(with(64, 53459, ctx, warning).empty() && p.session_count == 1, "pictures, 64 GiB: one session at its need");
    const std::string why = with(64, 53458, ctx, warning);
    check(why.find("scratch 1.1 GB, pictures 4.4 GB) and keep 16384 MB free") != std::string::npos &&
              why.find("short by 1 MB") != std::string::npos, "pictures, 64 GiB one MB below one session: refused, with their size");
    // 128 GB: 118,282 MB without, 5,727 more with them: an idle M5 Max (124,518) has 509 to spare with its four.
    check(with(128, 124009, ctx, warning).empty() && p.session_count == 4 && p.picture_patches == size_t(3072) << 20,
          "pictures, 128 GiB: four sessions at exactly their need");
    check(with(128, 124008, ctx, warning).empty() && p.session_count == 3, "pictures, 128 GiB one MB short: three");
    check(with(128, 124518, ctx, warning).empty() && p.session_count == 4, "pictures, 128 GiB idle M5 Max: four");
    // 32 GB: one session of 32,768 tokens, 26,740 MB without and 3,039 more with them; the patches follow the context.
    check(with(32, 32768, ctx, warning).empty() && ctx == 32768 && p.picture_patches == size_t(384) << 20 &&
              warning.find("plan 29779 MB") != std::string::npos,
          "pictures, 32 GiB with nothing else in memory: the smallest plan still takes some of the reserve, said");
    check(with(32, 29779, ctx, warning).empty() && ctx == 32768 && !warning.empty(), "pictures, 32 GiB: the plan just fits");
    check(with(32, 29778, ctx, warning).find("needs 29779 MB and only 29778 MB is available") != std::string::npos,
          "pictures, 32 GiB one MB below the plan: refused");
    check(with(32, 31129, ctx, warning).empty() && ctx == 32768 && !warning.empty(), "pictures, 32 GiB idle: one session, with the warning");
    // Tensors that cannot be read in place are copied, which their files' bytes do not hold.
    check(with(64, 62810, ctx, warning, size_t(1) << 20).empty() && p.session_count == 1 && p.vision == once + (size_t(1) << 20),
          "pictures, 1 MiB of copied weights: counted");
    // --sessions with --host-reserve-mb 0 starts unchecked, but not with pictures: 30 GiB of weights and a session of 2.
    MemoryPlan q;
    q.weights = size_t(30) << 30, q.per_session = size_t(2) << 30;
    const uint64_t mac32 = 32ull << 30;
    check(metal_session_plan(q, mac32, 32768, 2, 0).empty() && q.session_count == 2, "no pictures, no reserve: unchecked");
    metal_plan_pictures(q, 0, 32768, true);
    check(!metal_session_plan(q, mac32, 32768, 1, 0).empty(), "pictures, no reserve: a plan above the memory is refused");
    const long need = metal_need_mb(q, 1, 0);
    check(metal_session_plan(q, mac32, need, 2, 0).empty() && q.session_count == 1, "pictures, no reserve: what fits starts");
    // Where macOS keeps what the decoders free, the room for them has no bound: no plan with pictures.
    std::string refused;
    const size_t total = q.total();
    try {
      metal_plan_pictures(q, 0, 32768, false);
    } catch (const std::runtime_error& e) {
      refused = e.what();
    }
    check(refused.find("could not verify that macOS releases the memory") != std::string::npos && q.total() == total,
          "pictures, memory release unverified: refused");
    p.vision = p.picture_patches = 0;
  }

  if (failures) return 1;
  std::printf("metal plan tests: all passed\n");
  return 0;
}
