// The admission microbenchmark (automatic prefix sharing, row R1b): the host-side cost of matching one prompt on
// admission, Engine::plan_resume's work (core/engine.cpp) done the same way over the same data structures, without a
// GPU. Target: under 2 ms per admission for 10 resident sessions of 128K tokens plus 50 parked paths in the prefix KV
// store (paged mode). Steps timed per admission:
//   hash    the prompt's prefix hashes (plan_resume computes them whenever the checkpoint store is in use);
//   scan    best_in over every resident session (its longest common prefix with the prompt) and the 8 checkpoints;
//   tree    PrefixKvTree::match, best_state up to the drafter's window, and pages() for that resume (kv_restore's map);
//   branch  the branch point: the longest common prefix with every session and checkpoint.
// The tree is a real PrefixKvTree in paged mode; its Ops hand out page ids and fake state pointers, nothing on a
// device. Parked paths are what park (design 2.4) will leave: the run of a former session with a rung every
// --prefix-rung-tokens (16384), a window rung at align_down(L - 2048, 32) and an end rung at align_down(L, 32); their
// arena budget is large enough to keep every rung (the longest best_state walk).
//
// Cases (the prompt is always 128K tokens: a parked path's run plus a new turn):
//   return  a parked 120K conversation returns; the 10 sessions share only the 16K beginning with it;
//   forked  the worst scan: all 10 sessions are forks of the prompt's first 126K tokens, and the parked path the
//           prompt matches carries 9 forks of its own (a deeper tree, branch nodes on the matched path);
//   miss    a new conversation: the shared 16K beginning only.
// Usage: ragon-admission-bench [iterations=200] [target_ms=2]. Exit 1 when a case's p99 is over the target.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "core/kv_pool.hpp"
#include "core/prefix_kv.hpp"

namespace {

using ragon::KvPool;
using ragon::PrefixKvTree;

constexpr int kSessions = 10, kParked = 50, kCtx = 131072, kBeginning = 16384, kRung = 16384, kWindow = 2048;
constexpr int kAlign = 32, kCheckpoints = 8;
constexpr size_t kStateBytes = 157ull << 20;

// engine.cpp's prefix hash.
constexpr uint64_t kFnvBasis = 1469598103934665603ull, kFnvPrime = 1099511628211ull;
uint64_t fnv_step(uint64_t h, int token) {
  for (int b = 0; b < 4; ++b) h = (h ^ ((static_cast<uint32_t>(token) >> (8 * b)) & 0xff)) * kFnvPrime;
  return h;
}

struct Session {
  std::vector<int> history;
  int snap_pos = 0;
  uint64_t scope = 0;
};
struct Checkpoint {
  int pos;
  uint64_t hash;
  std::vector<int> tokens;
  uint64_t scope = 0;
};

struct World {
  std::mt19937 rng{1234};
  std::vector<int> beginning;
  std::vector<std::vector<int>> parked;  // each parked path's tokens
  std::vector<Session> sessions;
  std::vector<Checkpoint> ckpts;
  int next_page = 1;
  uintptr_t next_state = 4096;
  PrefixKvTree tree;

  World()
      : tree(size_t(kParked + 16) * 12 * kStateBytes, 0, kStateBytes, ops()) {}

  PrefixKvTree::Ops ops() {
    PrefixKvTree::Ops o;
    o.alloc = [this](size_t) { return reinterpret_cast<void*>(next_state += 4096); };  // never dereferenced
    o.release = [](void*) {};
    o.hold = [this](int, int from, int to) {
      std::vector<int> ids;
      for (int i = KvPool::index_of(from); i <= KvPool::index_of(to - 1); ++i) ids.push_back(next_page++);
      return ids;
    };
    o.retain = [](int) {};
    o.drop = [](int) {};
    return o;
  }
  std::vector<int> fresh(int n) {
    std::uniform_int_distribution<int> d(0, 151000);
    std::vector<int> t(n);
    for (int& x : t) x = d(rng);
    return t;
  }
  static std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  }
  // Inserts a parked path as park would leave it: rungs every kRung, a window rung, an end rung.
  void park(const std::vector<int>& t, uint64_t epoch) {
    const int L = static_cast<int>(t.size());
    std::vector<int> cuts;
    for (int r = kRung; r < L; r += kRung) cuts.push_back(r);
    const int w = (L - kWindow) / kAlign * kAlign, e = L / kAlign * kAlign;
    if (w > 0) cuts.push_back(w);
    cuts.push_back(e);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    for (const auto& [node, pos] : tree.insert(t, e, cuts, epoch, 0)) {
      (void)pos;
      tree.add_state(node, epoch);
    }
    parked.push_back(t);
  }
};

struct Times {
  std::vector<double> hash, scan, tree, branch, total;
};

double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}

volatile uint64_t g_sink;

// One admission, plan_resume's order and loops (draft on: window = L - 2048, every session the same drafter).
void admit(const World& w, const std::vector<int>& prompt, Times& t) {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const int L = static_cast<int>(prompt.size());
  const int window = std::max(0, L - kWindow);
  const uint64_t scope = 0;
  std::vector<uint64_t> prefix_hash(L + 1);
  prefix_hash[0] = kFnvBasis;
  for (int i = 0; i < L; ++i) prefix_hash[i + 1] = fnv_step(prefix_hash[i], prompt[i]);
  const auto t1 = clk::now();
  auto ckpt_match = [&](const Checkpoint& k) {
    if (k.scope != scope || k.pos > L || prefix_hash[k.pos] != k.hash) return false;
    return std::equal(k.tokens.begin(), k.tokens.end(), prompt.begin());
  };
  int best = 0;
  for (const Session& s : w.sessions) {
    if (s.scope != scope) continue;
    const int n = std::min(static_cast<int>(s.history.size()), L);
    int lcp = 0;
    while (lcp < n && s.history[lcp] == prompt[lcp]) ++lcp;
    auto usable = [&](int p) { return p <= lcp && p < L && p <= window; };
    int r = 0;
    if (s.snap_pos > 0 && usable(s.snap_pos)) r = s.snap_pos;
    for (const Checkpoint& k : w.ckpts)
      if (k.pos > r && usable(k.pos) && ckpt_match(k)) r = k.pos;
    best = std::max(best, r);
  }
  const auto t2 = clk::now();
  const PrefixKvTree::Match m = w.tree.match(prompt, scope);
  const int lim = std::min({m.len, window, L - 1});
  const void* state = nullptr;
  int kv_reuse = w.tree.best_state(m, lim, &state);
  for (const Checkpoint& k : w.ckpts)
    if (k.pos > kv_reuse && k.pos <= lim && ckpt_match(k)) kv_reuse = k.pos;
  const std::vector<int> pages = kv_reuse > best ? w.tree.pages(m, kv_reuse) : std::vector<int>{};
  const auto t3 = clk::now();
  int branch_at = 0;
  auto lcp_of = [&](const std::vector<int>& h) {
    const size_t n = std::min(h.size(), prompt.size());
    size_t i = 0;
    while (i < n && h[i] == prompt[i]) ++i;
    return static_cast<int>(i);
  };
  for (const Session& s : w.sessions)
    if (!s.history.empty() && s.scope == scope) branch_at = std::max(branch_at, lcp_of(s.history));
  for (const Checkpoint& k : w.ckpts)
    if (k.scope == scope) branch_at = std::max(branch_at, lcp_of(k.tokens));
  branch_at = std::max(branch_at, m.len);
  branch_at -= branch_at % kAlign;
  const auto t4 = clk::now();
  g_sink = g_sink + best + kv_reuse + branch_at + pages.size() + prefix_hash[L];
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  t.hash.push_back(ms(t0, t1));
  t.scan.push_back(ms(t1, t2));
  t.tree.push_back(ms(t2, t3));
  t.branch.push_back(ms(t3, t4));
  t.total.push_back(ms(t0, t4));
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  const double target = argc > 2 ? std::atof(argv[2]) : 2.0;
  World w;
  w.beginning = w.fresh(kBeginning);
  uint64_t epoch = 1;
  // 50 parked paths of 32K..128K, all on the shared beginning; path 0 is the 120K conversation that returns.
  w.park(World::cat(w.beginning, w.fresh(120000 - kBeginning)), epoch++);
  for (int i = 1; i < kParked - 9; ++i) {
    const int len = 32768 + static_cast<int>(w.rng() % (kCtx - 4096 - 32768));
    w.park(World::cat(w.beginning, w.fresh(len - kBeginning)), epoch++);
  }
  // The forked case's base: 126K tokens, parked with 9 forks of it (they branch at 40K..120K).
  const std::vector<int> base = World::cat(w.beginning, w.fresh(126000 - kBeginning));
  w.park(base, epoch++);
  for (int f = 0; f < 8; ++f) {
    const int at = 40000 + 10000 * f;
    w.park(World::cat(std::vector<int>(base.begin(), base.begin() + at), w.fresh(126000 - at)), epoch++);
  }
  // Checkpoints: 8, as the store holds (two on the beginning, the rest on parked paths).
  for (int k = 0; k < kCheckpoints; ++k) {
    const std::vector<int>& src = w.parked[k * 5];
    const int pos = (k < 2 ? 8192 * (k + 1) : 20000 + 3000 * k) / kAlign * kAlign;
    uint64_t h = kFnvBasis;
    for (int i = 0; i < pos; ++i) h = fnv_step(h, src[i]);
    w.ckpts.push_back({pos, h, std::vector<int>(src.begin(), src.begin() + pos), 0});
  }
  std::printf("tree: %d nodes, %d states, %d page refs; %d sessions of %dK, %zu parked paths\n", w.tree.nodes(),
              w.tree.states(), w.tree.pages_held(), kSessions, kCtx / 1024, w.parked.size());

  struct Case {
    const char* name;
    std::vector<int> prompt;
    std::vector<std::vector<int>> histories;
  };
  std::vector<Case> cases;
  {
    Case c{"return", World::cat(w.parked[0], w.fresh(kCtx - 120000)), {}};
    for (int s = 0; s < kSessions; ++s) c.histories.push_back(World::cat(w.beginning, w.fresh(kCtx - kBeginning)));
    cases.push_back(std::move(c));
  }
  {
    Case c{"forked", World::cat(base, w.fresh(kCtx - 126000)), {}};
    for (int s = 0; s < kSessions; ++s) c.histories.push_back(World::cat(base, w.fresh(kCtx - 126000)));
    cases.push_back(std::move(c));
  }
  {
    Case c{"miss", World::cat(w.beginning, w.fresh(kCtx - kBeginning)), {}};
    for (int s = 0; s < kSessions; ++s) c.histories.push_back(World::cat(w.beginning, w.fresh(kCtx - kBeginning)));
    cases.push_back(std::move(c));
  }

  bool ok = true;
  for (Case& c : cases) {
    w.sessions.clear();
    for (auto& h : c.histories) {
      Session s;
      s.history = h;
      s.snap_pos = static_cast<int>(h.size()) / kAlign * kAlign;
      w.sessions.push_back(std::move(s));
    }
    Times t;
    for (int i = 0; i < 5; ++i) admit(w, c.prompt, t);  // warm the caches
    t = Times{};
    for (int i = 0; i < iters; ++i) admit(w, c.prompt, t);
    const PrefixKvTree::Match m = w.tree.match(c.prompt, 0);
    const double p50 = pct(t.total, 0.5), p99 = pct(t.total, 0.99), mx = pct(t.total, 1.0);
    const bool pass = p99 < target;
    ok = ok && pass;
    std::printf("%-7s match %6d  total ms p50 %.3f p99 %.3f max %.3f | p50 hash %.3f scan %.3f tree %.3f branch %.3f  %s\n",
                c.name, m.len, p50, p99, mx, pct(t.hash, 0.5), pct(t.scan, 0.5), pct(t.tree, 0.5), pct(t.branch, 0.5),
                pass ? "under target" : "OVER target");
    std::printf("{\"case\":\"%s\",\"match\":%d,\"p50_ms\":%.4f,\"p99_ms\":%.4f,\"max_ms\":%.4f,\"target_ms\":%.2f,"
                "\"iterations\":%d}\n",
                c.name, m.len, p50, p99, mx, target, iters);
  }
  return ok ? 0 : 1;
}
