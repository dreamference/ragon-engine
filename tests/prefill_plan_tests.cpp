// Host tests of src/core/prefill_plan.hpp (auto-prefix R4): the rungs a prefill keeps and how a chunk is cut around
// them. No device: the functions are pure, and the simulation below runs a pass's chunk loop as Engine::chunk_begin
// and chunk_end do (bounds are chunk ends; soft points, the message ends with BACKLOG 35's in-pass checkpoints and the
// rungs, are captured inside a pass or at a chunk end that falls on one).
#include "core/prefill_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
#define EXPECT(c)                                                       \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

namespace pp = ragon::prefill_plan;
constexpr int kSpan = 2048;      // the drafter's window
constexpr int kRung = 16384;     // --prefix-rung-tokens' default
constexpr int kLimit = 32768;    // EngineOptions::checkpoint_limit

// Engine::chunk_begin's split before R4 (BACKLOG 35), kept here as the reference: `threw` where it threw.
pp::Chunk legacy_split(int i, int chunk, int L, int snap_at, const std::vector<int>& bounds,
                       const std::vector<int>& soft, bool* threw) {
  *threw = false;
  int end = std::min(i + chunk, L);
  for (int b : bounds)
    if (b > i && b < end) {
      end = b;
      break;
    }
  std::vector<int> caught;
  for (int b : soft)
    if (b > i && b < end) caught.push_back(b);
  if (snap_at > i && snap_at < end && !caught.empty()) {
    end = caught[0];
    caught.clear();
  }
  if (caught.size() > 1) {
    end = caught[1];
    caught.resize(1);
  }
  pp::Chunk c{end, snap_at > i && snap_at < end ? snap_at - i : -1, -1};
  if (c.keep_at < 0 && !caught.empty()) {
    if ((caught[0] - i) % pp::kAlign != 0 || end - i <= pp::kRowsMax) *threw = true;
    c.keep_at = caught[0] - i;
    c.soft_at = caught[0];
  }
  return c;
}

bool has(const std::vector<int>& v, int p) { return std::binary_search(v.begin(), v.end(), p); }

// One pass over prompt[reuse, L) as begin_prefill plans it and chunk_begin / chunk_end run it.
struct Pass {
  pp::Rungs rungs;
  std::vector<int> bounds, soft, rung_soft;
  std::vector<int> ends;           // each chunk's end
  std::map<int, int> kept;         // rung position -> times its state was kept (inside the pass or at a chunk end)
  int chunks = 0;
  bool snap_kept = false;
};

Pass run_pass(int L, int reuse, int chunk, int rung_tokens, int span, int last_candidate,
              const std::vector<int>& legacy_soft, bool with_rungs) {
  Pass p;
  const int snap_at = pp::align_down(L);
  for (int b = chunk; b < std::min(L, kLimit + 1); b += chunk) p.bounds.push_back(b);
  p.soft = legacy_soft;
  std::erase_if(p.soft, [&](int b) { return b <= reuse || b >= L || has(p.bounds, b); });
  if (with_rungs) {
    p.rungs = pp::plan_rungs(L, reuse, rung_tokens, span, last_candidate);
    for (const auto& r : p.rungs.soft)
      if (r.pos > reuse && r.pos < L && !has(p.bounds, r.pos)) p.rung_soft.push_back(r.pos);
  }
  const std::vector<int> all = pp::merge_soft(p.soft, p.rung_soft, {});
  std::vector<int> rung_pos;
  for (const auto& r : p.rungs.soft) rung_pos.push_back(r.pos);
  for (int i = reuse; i < L;) {
    const pp::Chunk c = pp::split_chunk(i, chunk, L, snap_at, p.bounds, all);
    EXPECT(c.end > i && c.end <= std::min(i + chunk, L));
    if (c.soft_at >= 0) {
      EXPECT(c.soft_at > i && c.soft_at < c.end && c.keep_at == c.soft_at - i);
      EXPECT(has(all, c.soft_at));
      EXPECT((c.soft_at - i) % pp::kAlign == 0 && c.end - i > pp::kRowsMax);  // chunk_begin's check never throws
      if (has(rung_pos, c.soft_at)) ++p.kept[c.soft_at];
    } else if (c.keep_at >= 0) {
      EXPECT(i + c.keep_at == snap_at);
      p.snap_kept = true;
    }
    if (snap_at > i && snap_at < c.end) EXPECT(c.keep_at == snap_at - i && c.soft_at < 0);
    if (c.end == snap_at) p.snap_kept = true;
    if (c.end < L && has(rung_pos, c.end)) ++p.kept[c.end];  // chunk_end: a rung at the chunk end
    p.ends.push_back(c.end);
    ++p.chunks;
    i = c.end;
  }
  return p;
}

void plan_basics() {
  // A cold 50K prompt: ladder rungs at 16384, 32768 and 49152, the window candidate at align(50000 - 2048).
  {
    const pp::Rungs r = pp::plan_rungs(50000, 0, kRung, kSpan, -1);
    EXPECT(r.soft.size() == 4 && r.start < 0);
    EXPECT(r.soft[0].pos == 16384 && !r.soft[0].candidate && r.soft[1].pos == 32768 && !r.soft[1].candidate);
    EXPECT(r.soft[2].pos == 47936 && r.soft[2].candidate && r.soft[3].pos == 49152 && !r.soft[3].candidate);
  }
  // A ladder rung at w is the candidate (one rung, not two).
  {
    const pp::Rungs r = pp::plan_rungs(16384 + kSpan + 10, 0, kRung, kSpan, -1);
    EXPECT(r.soft.size() == 1 && r.soft[0].pos == 16384 && r.soft[0].candidate);
  }
  // A pass that starts at or above w copies its start state (3b), unless the last candidate is within 512 below.
  {
    const pp::Rungs r = pp::plan_rungs(50000, 48000, kRung, kSpan, -1);
    EXPECT(r.start == 48000 && r.soft.size() == 1 && r.soft[0].pos == 49152 && !r.soft[0].candidate);
    EXPECT(pp::plan_rungs(50000, 48000, kRung, kSpan, 47936).start < 0);        // 64 below
    EXPECT(pp::plan_rungs(50000, 48000, kRung, kSpan, 47616).start < 0);        // 384 below
    EXPECT(pp::plan_rungs(50000, 48000, kRung, kSpan, 47488).start == 48000);   // exactly 512 below
    EXPECT(pp::plan_rungs(50000, 48000, kRung, kSpan, 47489).start < 0);        // 511 below
    EXPECT(pp::plan_rungs(50000, 48010, kRung, kSpan, -1).start < 0);           // off the grid
    EXPECT(pp::plan_rungs(50000, 49984, kRung, kSpan, -1).start < 0);           // at the snap: nothing to keep
    EXPECT(pp::plan_rungs(50000, 0, kRung, kSpan, -1).start < 0);               // a cold start has no state
  }
  // No drafter: no window candidates and no start copies; no ladder: only the window candidate.
  {
    const pp::Rungs r = pp::plan_rungs(50000, 0, kRung, 0, -1);
    EXPECT(r.soft.size() == 3 && r.soft[2].pos == 49152 && !r.soft[2].candidate && r.start < 0);
    EXPECT(pp::plan_rungs(50000, 48000, kRung, 0, -1).start < 0);
    const pp::Rungs w = pp::plan_rungs(50000, 0, 0, kSpan, -1);
    EXPECT(w.soft.size() == 1 && w.soft[0].pos == 47936 && w.soft[0].candidate);
    EXPECT(pp::plan_rungs(1000, 0, kRung, kSpan, -1).soft.empty());  // shorter than the window
  }
  // Every rung lies strictly between reuse and the snap, on the grid, ascending.
  {
    std::mt19937 rng(7);
    for (int t = 0; t < 20000; ++t) {
      const int L = 1 + static_cast<int>(rng() % 200000);
      const int reuse = static_cast<int>(rng() % L) / (rng() % 2 ? 32 : 1) * (rng() % 2 ? 32 : 1);
      const int R = (rng() % 3 == 0) ? 0 : 64 * (1 + static_cast<int>(rng() % 512));
      const int span = rng() % 3 == 0 ? 0 : kSpan;
      const pp::Rungs r = pp::plan_rungs(L, std::min(reuse, L - 1), R, span, -1);
      for (size_t k = 0; k < r.soft.size(); ++k) {
        EXPECT(r.soft[k].pos > std::min(reuse, L - 1) && r.soft[k].pos < pp::align_down(L));
        EXPECT(r.soft[k].pos % pp::kAlign == 0);
        if (k) EXPECT(r.soft[k].pos > r.soft[k - 1].pos);
      }
    }
  }
}

void split_cases() {
  const auto split = [](int i, int chunk, int L, const std::vector<int>& bounds, const std::vector<int>& soft) {
    return pp::split_chunk(i, chunk, L, pp::align_down(L), bounds, soft);
  };
  // Two rungs in one chunk: it ends at the second and captures the first.
  {
    const pp::Rungs r = pp::plan_rungs(18500, 15360, kRung, kSpan, -1);
    EXPECT(r.soft.size() == 2 && r.soft[0].pos == 16384 && r.soft[1].pos == 16448 && r.soft[1].candidate);
    const pp::Chunk c = split(15360, 2048, 18500, {}, {16384, 16448});
    EXPECT(c.end == 16448 && c.soft_at == 16384 && c.keep_at == 1024);
  }
  // The snap and a rung in one chunk: it ends at the rung (kept at the chunk end), the next captures the snap.
  {
    const pp::Chunk c = split(0, 4096, 3000, {}, {928});
    EXPECT(c.end == 928 && c.keep_at < 0 && c.soft_at < 0);
    const pp::Chunk d = split(928, 4096, 3000, {}, {928});
    EXPECT(d.end == 3000 && d.keep_at == 2976 - 928 && d.soft_at < 0);
  }
  // A soft point the pass cannot capture ends the chunk: off the grid from an unaligned start (a branch point's chunk
  // end; chunk_begin threw there). (A chunk of at most kRowsMax rows cannot hold a soft point on the grid from its
  // start, so the rows-path half of the check never decides alone.)
  {
    const pp::Chunk c = split(1000, 2048, 8000, {}, {1600});
    EXPECT(c.end == 1600 && c.keep_at < 0 && c.soft_at < 0);
    const pp::Chunk d = split(0, 2048, 8000, {48}, {32});
    EXPECT(d.end == 48 && d.soft_at == 32 && d.keep_at == 32);
    const pp::Chunk e = split(1024, 2048, 8000, {}, {1600});
    EXPECT(e.end == 3072 && e.soft_at == 1600 && e.keep_at == 576);
  }
  // merge_soft and window_rung.
  {
    EXPECT((pp::merge_soft({1, 5, 9}, {5, 7}, {9}) == std::vector<int>{1, 5, 7}));
    EXPECT((pp::merge_soft({}, {}, {}).empty()));
    const std::vector<int> cands = {8000, 9984, 10432};
    EXPECT(pp::window_rung(cands, 12500, kSpan) == 2);  // 10432 <= 10452
    EXPECT(pp::window_rung(cands, 12032, kSpan) == 1);  // 9984 <= 9984
    EXPECT(pp::window_rung(cands, 12000, kSpan) == 0);  // 9984 > 9952: 8000
    EXPECT(pp::window_rung(cands, 9000, kSpan) == -1);
    EXPECT(pp::window_rung({}, 50000, kSpan) == -1);
  }
}

// The split with no rungs is the legacy rule wherever that did not throw; random passes with rungs keep every rung
// once, never throw, and cost at most one chunk per rung over the same pass without them.
void simulated_passes() {
  std::mt19937 rng(2026);
  int max_extra = 0, max_extra_default = 0, legacy_throws = 0;
  long rung_count = 0;
  for (int t = 0; t < 30000; ++t) {
    const int L = 1 + static_cast<int>(rng() % 120000);
    int reuse = static_cast<int>(rng() % L);
    if (rng() % 2) reuse = pp::align_down(reuse);
    if (rng() % 4 == 0) reuse = 0;
    const int chunk = (rng() % 4 == 0 ? 4096 : 2048) / (rng() % 5 == 0 ? 64 : 1);
    const int R = rng() % 4 == 0 ? 0 : (rng() % 2 ? kRung : 64 * (1 + static_cast<int>(rng() % 128)));
    const int span = rng() % 4 == 0 ? 0 : kSpan;
    std::vector<int> legacy;
    for (int k = static_cast<int>(rng() % 4); k > 0; --k) legacy.push_back(pp::align_down(static_cast<int>(rng() % L)));
    std::sort(legacy.begin(), legacy.end());
    legacy.erase(std::unique(legacy.begin(), legacy.end()), legacy.end());
    std::erase(legacy, 0);
    const int last = rng() % 2 ? -1 : pp::align_down(static_cast<int>(rng() % (reuse + 1)));
    // Legacy equivalence (no rungs).
    {
      const Pass p = run_pass(L, reuse, chunk, 0, 0, -1, legacy, false);
      const int snap_at = pp::align_down(L);
      int i = reuse;
      bool threw = false;
      std::vector<int> ends;
      while (i < L && !threw) {
        const pp::Chunk c = legacy_split(i, chunk, L, snap_at, p.bounds, p.soft, &threw);
        ends.push_back(c.end);
        i = c.end;
      }
      if (threw) ++legacy_throws;
      else EXPECT(ends == p.ends);
    }
    const Pass without = run_pass(L, reuse, chunk, R, span, last, legacy, false);
    const Pass with = run_pass(L, reuse, chunk, R, span, last, legacy, true);
    EXPECT(with.snap_kept == (pp::align_down(L) > reuse));
    for (const auto& r : with.rungs.soft) {
      EXPECT(with.kept.count(r.pos) && with.kept.at(r.pos) == 1);
      ++rung_count;
    }
    EXPECT(with.kept.size() == with.rungs.soft.size());
    const int extra = with.chunks - without.chunks;
    EXPECT(extra <= static_cast<int>(with.rungs.soft.size()));
    max_extra = std::max(max_extra, extra);
    if (R == kRung && chunk >= 2048) max_extra_default = std::max(max_extra_default, extra);
  }
  // The defaults: a ladder rung past checkpoint_limit or the window candidate costs a chunk only where it meets another
  // soft point (a message end) or the snap in one chunk; the random passes see at most three.
  EXPECT(max_extra_default <= 3);
  std::printf("simulated passes: 30000, %ld rungs kept, at most %d extra chunks (%d with the default rungs and "
              "chunks), %d legacy throws now chunk ends\n",
              rung_count, max_extra, max_extra_default, legacy_throws);
}

// A conversation of turns, each resuming at the previous snap (an own-session resume), short ones mostly. Its kept
// states are the ladder rungs and the window and start candidates (the end rungs left out: a conversation's earlier
// snaps are not kept). A later return to any of its turn ends at Lr resumes from the deepest of them at or below
// Lr - span, and re-prefills at most kCandidateSkip + span + kAlign - 1 + span tokens (2.2: 4,639 with the defaults):
// consecutive candidates lie less than kCandidateSkip + span + kAlign apart wherever a turn end can fall between them.
void conversations() {
  std::mt19937 rng(31337);
  const int bound = pp::kCandidateSkip + kSpan + pp::kAlign - 1 + kSpan;
  int worst = 0, fails = 0;
  long returns = 0;
  for (int conv = 0; conv < 3000; ++conv) {
    std::set<int> kept;
    std::vector<int> candidates, turn_ends;
    int L = 0;
    const int turns = 1 + static_cast<int>(rng() % 80);
    const int short_max = rng() % 2 ? 700 : 3000;
    for (int t = 0; t < turns; ++t) {
      const int grow = rng() % 8 == 0 ? 1 + static_cast<int>(rng() % 30000) : 1 + static_cast<int>(rng() % short_max);
      const int Lt = L + grow;
      const int reuse = pp::align_down(L);
      int last = -1;
      for (int c : candidates)
        if (c <= reuse) last = c;
      const pp::Rungs r = pp::plan_rungs(Lt, reuse, kRung, kSpan, last);
      for (const auto& a : r.soft) {
        kept.insert(a.pos);
        if (a.candidate) candidates.push_back(a.pos);
      }
      if (r.start >= 0) {
        EXPECT(r.start == reuse);
        kept.insert(r.start);
        candidates.push_back(r.start);
      }
      std::sort(candidates.begin(), candidates.end());
      L = Lt;
      turn_ends.push_back(L);
    }
    for (int Lr : turn_ends) {
      int r = 0;
      for (int p : kept)
        if (p <= Lr - kSpan) r = p;
      const int re = Lr - r;
      ++returns;
      worst = std::max(worst, re);
      if (re > bound && fails++ < 5) std::printf("  conversation %d: a return at %d re-prefills %d\n", conv, Lr, re);
    }
  }
  EXPECT(fails == 0);
  std::printf("conversations: 3000, %ld returns, worst re-prefill %d tokens (bound %d)\n", returns, worst, bound);
}
}  // namespace

int main() {
  plan_basics();
  split_cases();
  simulated_passes();
  conversations();
  if (failures) {
    std::printf("prefill_plan: %d failures\n", failures);
    return 1;
  }
  std::printf("prefill_plan: all ok\n");
  return 0;
}
