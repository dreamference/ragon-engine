// R1a of automatic prefix sharing (specs/DREAMFERENCE_RAGON_ENGINE_BATCHING.md §5.3; the design's §2.8 invariants):
// a randomized host stress test of the KV sharing machinery as the engine drives it: KvPool (page references,
// copy-on-write, deferred frees), PrefixKvTree in paged mode (the prefix KV store) and the scheduler's reclaim policy
// (serve/kv_policy.hpp kv_reclaim). Conversations in a few sessions and two share scopes are admitted (resuming from
// their own session, another session of their scope, or the tree), forked from another session, decoded, rewound,
// parked (stored in the tree, then evicted) and reattached, while the pool runs short and the tree's leaves and idle
// sessions are evicted for pages; the deferred frees retire at random step boundaries.
//
// After every operation: KvPool::audit (P1, P2, P5, P6, and the P3/P4 checks made inside the pool) over every page
// table and the tree's node listings, and PrefixKvTree::audit with T2 at 32 (the tree's shape, T4, pages, bytes).
// Writer tags check what no count can (T3, F1): every position of every page carries the hash of the tokens [0, pos]
// that wrote it and whether a prefill or a decode step did; a session reads only positions whose tag is its own
// token at that position (so a write into a shared page, a missed copy, or a restore that maps another prompt's page
// below the resume point shows), and the tree's runs hold their own tokens' tags. A shadow of the reference counts
// checks P3 from outside (a page released since the last retire is not mapped again, and its contents do not change
// before the retire), and every write checks P4 (the page is the writer's alone).
//
// R2 (auto mode): the same mix on seeds of its own with a small state arena, parks through PrefixKvTree::park, T1
// in every audit, and T6 checked from outside the tree after every insert and park (t6_violation: each drop took
// the lowest-kept eligible state; RAGON_T6_DEBUG=1 prints the views around a violation). The runs of the fixed seeds
// are unchanged by it.
//
// Seeds: the fixed list below, then RAGON_STRESS_SEED from the environment (a seed drawn from the clock when unset;
// printed, so a failure is reproduced with RAGON_STRESS_SEED=<seed>). RAGON_STRESS_OPS sets the operations per seed.
// Built and run under ASan and UBSan by scripts/host_sanitize_tests.sh; a plain build runs it as the ctest kv_share.
#include "core/kv_pool.hpp"
#include "core/prefix_kv.hpp"
#include "core/session_park.hpp"
#include "serve/kv_policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using ragon::KvAudit;
using ragon::KvPool;
using ragon::PrefixKvTree;
namespace session_park = ragon::session_park;
using ragon::serve::KvEvictNext;

constexpr int PT = KvPool::kPageTokens;
constexpr int kAlign = 32;  // Engine::kResumeAlign: prefill states sit at multiples of it (T2)
constexpr int kMaxFailures = 20;

int failures = 0;
uint64_t g_seed = 0;
long g_op = 0;
const char* g_what = "";

void fail(const std::string& what) {
  ++failures;
  if (failures <= kMaxFailures)
    std::fprintf(stderr, "FAIL seed %llu op %ld (%s): %s\n", static_cast<unsigned long long>(g_seed), g_op, g_what,
                 what.c_str());
}
#define CHECK(c, msg)        \
  do {                       \
    if (!(c)) fail(msg);     \
  } while (0)

// A writer tag: the hash of the tokens [0, pos] (so the token and its position), shifted, and the writer's kind.
enum Kind : uint64_t { kPrefill = 0, kDecode = 1 };
constexpr uint64_t kHashMask = ~0ull >> 1;
uint64_t tag(uint64_t prefix_hash, uint64_t kind) { return ((prefix_hash & kHashMask) << 1) | kind; }
bool same_tokens(uint64_t t, uint64_t prefix_hash) { return (t >> 1) == (prefix_hash & kHashMask); }

constexpr uint64_t kHashSeed = 1469598103934665603ull;
uint64_t next_hash(uint64_t x, int token) {
  x ^= static_cast<uint64_t>(static_cast<uint32_t>(token)) + 0x9e3779b97f4a7c15ull;
  return x * 1099511628211ull;
}
std::vector<uint64_t> prefix_hashes(const std::vector<int>& tokens) {
  std::vector<uint64_t> h(tokens.size());
  uint64_t x = kHashSeed;
  for (size_t i = 0; i < tokens.size(); ++i) h[i] = x = next_hash(x, tokens[i]);
  return h;
}

int align_down(int p) { return p - p % kAlign; }

struct Session {
  std::vector<int> table;     // KvPool page ids by page index
  std::vector<int> tokens;    // the tokens [0, valid) whose KV the table holds
  std::vector<uint64_t> ph;   // their prefix hashes
  std::vector<uint64_t> kinds;
  std::set<int> states;       // positions with a recurrent state: prefill cuts (multiples of 32) and the snap
  uint64_t scope = 0;
  long used = 0;
  int conv = -1;              // the conversation it runs, -1: none (free)
  struct HeldRung {
    void* buf = nullptr;
  };
  std::vector<HeldRung> held;  // F6: rung buffers a cancelled prefill reserved (the engine's Session::held_rungs)
  int valid() const { return static_cast<int>(tokens.size()); }
};

struct Conversation {
  std::vector<int> history;  // every token so far (prompts and outputs)
  uint64_t scope = 0;
  int session = -1;          // resident in, or -1 (parked or new)
};

struct Stats {
  long admits = 0, own = 0, donor = 0, tree = 0, cold = 0, forks = 0, decodes = 0, waits = 0, copies = 0;
  long session_evictions = 0, parks = 0, leaf_evictions = 0, retires = 0, rewinds = 0, tree_decode_positions = 0;
  long audits = 0, max_shared = 0;
  long state_drops = 0;  // R2 auto mode
  long reserve_attached = 0, reserve_aborts = 0;  // R4: rung states reserved before a pass
  long cancelled = 0, held_released = 0, reattaches = 0;  // F6 and R3
  long class_evictions[3] = {};  // R5: segments evicted for pages, classes 1 (tails), 3 (heads), 4 (shared)
  long broken_promises = 0;      // R5: a reclaim the gate said was enough that its holders could not deliver
  long rings_kept = 0;           // R6: drafter rings kept at park (each a little more than a state)
};

// T6 from outside the tree, a pure function of the tree's view before one op (an insert or a park with its states),
// the view after it and the drops it logged. During the op the nodes it does not stamp only lose kids and end rungs
// below (drops and trims), so their tier at each drop is at least the tier before; a state the op stamped is not
// eligible. A survivor (a state before and after, at the same run) eligible after the op (used < epoch, and for a
// leaf every node its trim would free too) shows a wrong order if its tier before is above the dropped one's, or the
// same with a stamp (after, the latest it can have) older than the dropped state's. Where the view after cannot
// tell (a node above the survivor stamped by the op), the survivor is left out: the check errs towards silence.
using View = PrefixKvTree::View;
int view_tier(const std::vector<View>& v, const std::map<int, size_t>& at, const View& n) {
  if (n.kids >= 2 || n.hits >= 2) return 1;
  using K = PrefixKvTree::StateKind;
  if (n.kind == K::End || n.kind == K::Window) return 2;
  if (n.kind == K::Candidate) return 3;
  for (const View& x : v)  // an end rung strictly below n
    if (x.state && x.kind == K::End)
      for (int p = x.parent; p > 0; p = at.count(p) ? v[at.at(p)].parent : 0)
        if (p == n.node) return 4;
  return 5;
}
std::string t6_violation(const std::vector<View>& before, const std::vector<View>& after,
                         const std::vector<PrefixKvTree::Drop>& drops, uint64_t epoch) {
  std::map<int, size_t> bi, ai;
  for (size_t i = 0; i < before.size(); ++i) bi[before[i].node] = i;
  for (size_t i = 0; i < after.size(); ++i) ai[after[i].node] = i;
  auto eligible_after = [&](const View& n) {
    if (!n.state || n.used >= epoch) return false;
    if (n.kids > 0) return true;
    for (int p = n.parent; p > 0 && ai.count(p); p = after[ai[p]].parent) {
      const View& x = after[ai[p]];
      // A node the op stamped may have had no state at the drop (it gains one on the op's path): then it was in the
      // trim, which made the survivor ineligible.
      if (x.used >= epoch) return false;
      if (x.state || x.kids != 1) break;  // kids only fall during the op: at the drop it had as many or more
    }
    return true;
  };
  for (const PrefixKvTree::Drop& d : drops) {
    if (d.used >= epoch) return "a state stamped by the op itself was dropped (node " + std::to_string(d.node) + ")";
    if (d.tier < d.floor) return "a drop below its floor";
    for (const View& b : before) {
      if (!b.state || !ai.count(b.node)) continue;
      const View& a = after[ai[b.node]];
      if (a.start != b.start || a.end != b.end || !eligible_after(a)) continue;
      const int tb = view_tier(before, bi, b);
      if (tb < d.floor) continue;
      if (tb > d.tier || (tb == d.tier && a.used < d.used))
        return "dropped a tier-" + std::to_string(d.tier) + " state (stamp " + std::to_string(d.used) +
               ") while the state at " + std::to_string(b.end) + " (tier " + std::to_string(tb) + ", stamp " +
               std::to_string(a.used) + ") was eligible";
    }
  }
  return "";
}

class Sim {
 public:
  Sim(uint64_t seed, long ops, bool auto_mode = false) : rng_(seed), ops_(ops), auto_(auto_mode) {
    pages_ = 48 + static_cast<int>(rng_() % 120);
    nsessions_ = 3 + static_cast<int>(rng_() % 4);
    pool_ = std::make_unique<KvPool>(pages_ + 1);
    PrefixKvTree::Ops o;
    o.alloc = [](size_t n) { return std::malloc(n); };
    o.release = [](void* p) { std::free(p); };
    o.store = [](void*, int, int, int, int) {};
    o.hold = [this](int, int from, int to) {
      std::vector<int> out;
      for (int i = KvPool::index_of(from); i <= KvPool::index_of(to - 1); ++i) {
        const int pg = i < static_cast<int>(active_->size()) ? (*active_)[i] : 0;
        if (pg) pool_->retain(pg);
        out.push_back(pg);
      }
      return out;
    };
    o.retain = [this](int pg) { pool_->retain(pg); };
    o.drop = [this](int pg) { pool_->release(pg); };
    const size_t state_bytes = 64;
    tree_ = std::make_unique<PrefixKvTree>(state_bytes * (6 + rng_() % 24), 0, state_bytes, o);
    if (auto_) {  // R2: a small arena, so the tiers decide often
      tree_ = std::make_unique<PrefixKvTree>(state_bytes * (2 + rng_() % 7), 0, state_bytes, o);
      tree_->set_auto(true);
    }
    sessions_.resize(nsessions_);
    snap_.assign(pages_ + 1, 0);
    // System prompts: two in scope 0, one in scope 1 with the same tokens as scope 0's first (scopes never share).
    for (int k = 0; k < 2; ++k) system_.push_back(random_tokens(64 + static_cast<int>(rng_() % 256)));
  }
  ~Sim() {
    for (Session& s : sessions_) pool_->truncate(s.table, 0);
    tree_.reset();
  }

  void run() {
    g_what = "the fork, auto-match and partial eviction mix";
    mix();
    for (g_op = 1; g_op <= ops_ && failures < kMaxFailures; ++g_op) {
      const int r = static_cast<int>(rng_() % 100);
      if (r < 28) continue_conversation(false);
      else if (r < 38) new_conversation();
      else if (r < 44) continue_conversation(true);
      else if (r < 52) fork();
      else if (r < 64) decode_some();
      else if (r < 72) evict_session(rng_() % 2 == 0);
      else if (r < 80) evict_leaf();
      else if (r < 90) retire();
      else probe();
      after_op();
    }
  }
  const Stats& stats() const { return st_; }
  const PrefixKvTree& tree() const { return *tree_; }
  int pages() const { return pages_; }
  int sessions() const { return nsessions_; }

 private:
  struct Plan {
    int reuse = 0;
    int kind = 0;  // 0 cold, 1 own session, 2 another session, 3 the tree
    int donor = -1;
    PrefixKvTree::Match m;
    std::vector<int> tree_pages;
  };

  std::vector<int> random_tokens(int n) {
    std::vector<int> t(n);
    for (int& x : t) x = 1 + static_cast<int>(rng_() % 4000);
    return t;
  }

  // ---- the shadow checks ----
  const std::array<uint64_t, PT>& contents(int pg) const {
    static const std::array<uint64_t, PT> kNever{};
    const auto it = mem_.find(pg);
    return it == mem_.end() ? kNever : it->second;
  }
  // P3 from outside: the reference counts since the last look; a page whose last reference went is pending until the
  // next retire, must not be mapped again before it, and keeps its contents (a reader on another stream may still
  // read it).
  void observe() {
    for (int p = 1; p <= pages_; ++p) {
      const int now = pool_->refs(p);
      if (snap_[p] > 0 && now == 0) released_[p] = contents(p);
      if (snap_[p] == 0 && now > 0 && released_.count(p))
        fail("P3: page " + std::to_string(p) + " mapped again before a retire");
      snap_[p] = now;
    }
  }
  void retire() {
    g_what = "retire";
    observe();
    for (const auto& [p, c] : released_)
      CHECK(contents(p) == c, "P3: pending page " + std::to_string(p) + " was written before its retire");
    released_.clear();
    pool_->retire();
    ++st_.retires;
  }
  void audit() {
    observe();
    ++st_.audits;
    KvPool::Refs holders;
    for (const Session& s : sessions_) holders.push_back(&s.table);
    const std::vector<std::vector<int>> lists = tree_->page_lists();
    for (const std::vector<int>& l : lists) holders.push_back(&l);
    KvAudit a = pool_->audit(holders);
    PrefixKvTree::AuditOptions o;
    o.state_align = kAlign;
    o.leaves_end_at_states = auto_;  // T1
    a.merge(tree_->audit(o));
    if (!a.ok())
      for (const std::string& n : a.notes) fail("audit: " + n);
    long shared = 0;
    for (int p = 1; p <= pages_; ++p) shared += pool_->refs(p) >= 2;
    st_.max_shared = std::max(st_.max_shared, shared);
  }
  void write(Session& s, int pos, uint64_t kind) {
    const int pg = s.table.at(KvPool::index_of(pos));
    CHECK(pg != 0 && pool_->refs(pg) == 1, "P4: a write into page " + std::to_string(pg) + " with refs " +
                                               std::to_string(pg ? pool_->refs(pg) : 0));
    mem_[pg][pos % PT] = tag(s.ph[pos], kind);
  }
  void apply(const std::vector<KvPool::Copy>& copies) {
    for (const KvPool::Copy& c : copies) mem_[c.dst] = contents(c.src);
    st_.copies += static_cast<long>(copies.size());
  }
  // F1/T3 for a session: every position it holds reads as its own token, written as recorded.
  void check_session(const Session& s) {
    for (int pos = 0; pos < s.valid(); ++pos) {
      const int i = KvPool::index_of(pos);
      const int pg = i < static_cast<int>(s.table.size()) ? s.table[i] : 0;
      if (pg == 0) {
        fail("a session holds position " + std::to_string(pos) + " unmapped");
        return;
      }
      if (contents(pg)[pos % PT] != tag(s.ph[pos], s.kinds[pos])) {
        fail("T3/F1: session position " + std::to_string(pos) + " (page " + std::to_string(pg) +
             ") reads another writer's KV");
        return;
      }
    }
  }
  // T3 for the tree: a restore of the longest match maps only its own tokens' KV below the match length.
  void check_tree(const std::vector<int>& prompt, uint64_t scope) {
    const PrefixKvTree::Match m = tree_->match(prompt, scope);
    if (m.len == 0) return;
    const std::vector<int> pg = tree_->pages(m, m.len);
    const std::vector<uint64_t> ph = prefix_hashes(prompt);
    for (int pos = 0; pos < m.len; ++pos) {
      const uint64_t t = contents(pg.at(KvPool::index_of(pos)))[pos % PT];
      if (!same_tokens(t, ph[pos])) {
        fail("T3: the tree maps another prompt's KV at position " + std::to_string(pos) + " (match " +
             std::to_string(m.len) + ")");
        return;
      }
    }
  }
  void after_op() {
    audit();
    for (const Session& s : sessions_)
      if (s.conv >= 0) check_session(s);
  }
  void probe() {
    g_what = "probe";
    for (int k = 0; k < 3 && !convs_.empty(); ++k) {
      const Conversation& c = convs_[rng_() % convs_.size()];
      check_tree(c.history, c.scope);
    }
    for (uint64_t scope = 0; scope < 2; ++scope) check_tree(system_[0], scope);
  }

  // ---- holders going ----
  void free_session(int s) {
    Session& S = sessions_[s];
    pool_->truncate(S.table, 0);
    S.table.clear();
    if (S.conv >= 0) convs_[S.conv].session = -1;
    S = Session{};
  }
  // Insert a session's prompt prefix into the tree, cut at its prefill states (kv_insert), with those states.
  void insert(Session& S, int q) {
    std::vector<int> cuts;
    for (int p : S.states)
      if (p > 0 && p <= q && p % kAlign == 0) cuts.push_back(p);
    active_ = &S.table;
    const std::vector<PrefixKvTree::View> before = t6_begin();
    // R4: some cuts' states were captured by the pass into buffers reserved before it (soft points), and some passes
    // abort (their buffers go back); the rest come from add_state as before.
    std::map<int, void*> held;
    if (auto_ && rng_() % 3 == 0)
      for (int p : cuts)
        if (rng_() % 2 == 0)
          if (void* b = tree_->reserve_state(epoch_, rng_() % 2 ? PrefixKvTree::StateKind::Candidate
                                                                 : PrefixKvTree::StateKind::Middle))
            held[p] = b;
    const bool aborted = !held.empty() && rng_() % 8 == 0;
    if (aborted) {
      for (const auto& [p, b] : held) tree_->release_reserved(b);
      held.clear();
      ++st_.reserve_aborts;
    }
    // F6: a prefill cancelled after it reserved its rungs: the buffers stay with the session (Session::held_rungs)
    // until its next prefill, its eviction or the slot's hand-out takes them back; nothing is inserted.
    if (!held.empty() && rng_() % 4 == 0) {
      for (const auto& [p, b] : held) S.held.push_back({b});
      ++st_.cancelled;
      t6_end(before);
      active_ = nullptr;
      return;
    }
    const std::vector<std::pair<int, int>> want = tree_->insert(S.tokens, q, cuts, epoch_, S.scope);
    int deepest = 0;
    for (const auto& [node, pos] : want) deepest = std::max(deepest, pos);
    for (const auto& [node, pos] : want)
      if (S.states.count(pos)) {
        if (!auto_) {
          tree_->add_state(node, epoch_);
          continue;
        }
        if (const auto h = held.find(pos); h != held.end() && pos != deepest) {
          if (tree_->attach_state(node, h->second, epoch_, PrefixKvTree::StateKind::Candidate)) ++st_.reserve_attached;
          held.erase(h);
          continue;
        }
        static const PrefixKvTree::StateKind kinds[] = {PrefixKvTree::StateKind::Middle, PrefixKvTree::StateKind::Middle,
                                                        PrefixKvTree::StateKind::Candidate,
                                                        PrefixKvTree::StateKind::Window};
        tree_->add_state(node, epoch_, pos == deepest ? PrefixKvTree::StateKind::End : kinds[rng_() % 4]);
      }
    for (const auto& [p, b] : held) tree_->release_reserved(b);  // no node wanted it (it holds a state already)
    if (tree_->reserved() != held_count()) fail("R4: a reserved state buffer outlived its pass");
    if (auto_) tree_->settle();
    t6_end(before);
    active_ = nullptr;
  }
  // T6, checked from outside the tree: every drop of the op took the lowest-kept eligible state (see t6_violation).
  std::vector<PrefixKvTree::View> t6_begin() {
    if (!auto_) return {};
    tree_->clear_drop_log();
    return tree_->view();
  }
  void t6_end(const std::vector<PrefixKvTree::View>& before) {
    if (!auto_) return;
    const std::string v = t6_violation(before, tree_->view(), tree_->drop_log(), epoch_);
    if (!v.empty()) {
      fail("T6: " + v);
      if (std::getenv("RAGON_T6_DEBUG")) {
        for (const auto& d : tree_->drop_log())
          std::fprintf(stderr, "  drop node %d pos %d tier %d floor %d used %llu\n", d.node, d.pos, d.tier, d.floor,
                       (unsigned long long)d.used);
        const std::vector<View> now = tree_->view();
        for (const std::vector<View>* vv : {&before, &now}) {
          std::fprintf(stderr, " view (epoch %llu):\n", (unsigned long long)epoch_);
          for (const View& x : *vv)
            std::fprintf(stderr, "  n%d p%d [%d,%d) kids %d hits %d st %d kind %d used %llu\n", x.node, x.parent,
                         x.start, x.end, x.kids, x.hits, x.state, (int)x.kind, (unsigned long long)x.used);
        }
      }
    }
    st_.state_drops += static_cast<long>(tree_->drop_log().size());
  }
  // Idle session eviction (the pool's second reclaim; with `park`, its prefix stored in the tree first).
  bool evict_idle(int not_a, int not_b, bool park = false) {
    int victim = -1;
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv >= 0 && s != not_a && s != not_b &&
          (victim < 0 || sessions_[s].used < sessions_[victim].used))
        victim = s;
    if (victim < 0) return false;
    if (!auto_ && park && sessions_[victim].valid() > 0) {  // R1: the prefix goes in by kv_insert
      ++st_.parks;
      ++epoch_;
      insert(sessions_[victim], sessions_[victim].valid());
    }
    if (auto_) {
      ++epoch_;
      if (leave(victim, park)) ++st_.parks;
    } else {
      free_session(victim);
    }
    ++st_.session_evictions;
    return true;
  }
  int held_count() const {
    int n = 0;
    for (const Session& S : sessions_) n += static_cast<int>(S.held.size());
    return n;
  }
  // R3 + F6: the session leaves its slot by the engine's sequence (session_park::leave): its held rung buffers back
  // to the store, the prefix parked up to the snap (the deepest aligned state, the session's states as cuts) when
  // `park`, then its pages released. True when parked.
  bool leave(int s, bool park) {
    Session& S = sessions_[s];
    int snap = 0;
    std::vector<int> cuts;
    for (int p : S.states)
      if (p > 0 && p <= S.valid() && p % kAlign == 0) {
        cuts.push_back(p);
        snap = std::max(snap, p);
      }
    const int others = held_count() - static_cast<int>(S.held.size());
    st_.held_released += static_cast<long>(S.held.size());
    active_ = &S.table;
    const std::vector<PrefixKvTree::View> before = t6_begin();
    const session_park::Left left = session_park::leave(
        tree_.get(), auto_ && park, S.conv >= 0, S.tokens, snap, cuts, S.scope, s, epoch_, S.held,
        [](void*) {}, [&] { free_session(s); });
    t6_end(before);
    active_ = nullptr;
    if (left.parked) CHECK(tree_->tier(left.at.node) <= 2, "park: the end rung is tier 2 or kept higher");
    // R6: the ring with it, as the engine does (two drafters; an odd session's ring starts at the snap and is not
    // kept). A ring takes only other rings' room, never a state's.
    const int states = tree_->states();
    if (session_park::keep_ring(tree_.get(), left, snap, s % 2 ? snap : 0, s % 2, 64 + 8, epoch_, [](void*) {})) {
      ++st_.rings_kept;
      CHECK(tree_->ring(left.at.node).buf && s % 2 == 0, "R6: a ring kept with nothing before the snap or elsewhere");
    }
    CHECK(tree_->states() == states, "R6: keeping a ring dropped a state");
    CHECK(S.held.empty(), "F6: the leave left held rungs on the slot");
    CHECK(tree_->reserved() == others, "F6: a cancelled prefill's reserved rungs outlived its session's eviction");
    return left.parked;
  }
  bool tree_evict(const std::vector<int>& keep) {
    if (!tree_->evict_lru_leaf(keep)) return false;
    ++st_.leaf_evictions;
    return true;
  }
  // R5 (auto mode): a segment of leaf class `cls` holding a page no session maps (Engine::kv_store_evict).
  bool tree_evict_class(const std::vector<int>& keep, int cls) {
    std::vector<char> mapped(static_cast<size_t>(pages_) + 1, 0);
    for (const Session& S : sessions_)
      for (int pg : S.table)
        if (pg > 0) mapped[pg] = 1;
    const long tails = tree_->tail_evictions();
    if (!tree_->evict_segment(cls, keep, [&](int pg) { return !mapped[pg]; })) return false;
    CHECK(tree_->tail_evictions() == tails + (cls == 1), "R5: a tail eviction counted for a class 1 segment only");
    ++st_.leaf_evictions;
    ++st_.class_evictions[cls == 1 ? 0 : cls == 3 ? 1 : 2];
    return true;
  }
  // The reclaim order (serve/kv_policy.hpp): with auto prefix tail-first (kv_tail_first, idle sessions parked as
  // Engine::kv_evict parks them), else a store leaf before an idle session, as before.
  std::vector<KvEvictNext> reclaim_order(const std::vector<int>& keep, int not_a, int not_b) {
    if (!auto_)
      return {[this, keep] { return tree_evict(keep); }, [this, not_a, not_b] { return evict_idle(not_a, not_b); }};
    return ragon::serve::kv_tail_first({[this, keep] { return tree_evict_class(keep, 1); },
                                        [this, not_a, not_b] { return evict_idle(not_a, not_b, true); },
                                        [this, keep] { return tree_evict_class(keep, 3); },
                                        [this, keep] { return tree_evict_class(keep, 4); }});
  }
  void idle_refs(int not_a, int not_b, KvPool::Refs& refs) const {
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv >= 0 && s != not_a && s != not_b) refs.push_back(&sessions_[s].table);
  }

  // ---- admission ----
  Plan plan(int s, const std::vector<int>& prompt, uint64_t scope, int forced) const {
    Plan p;
    const int L = static_cast<int>(prompt.size()), limit = L - 1;
    auto lcp = [&](const Session& o) {
      int n = 0;
      while (n < o.valid() && n < L && o.tokens[n] == prompt[n]) ++n;
      return n;
    };
    auto best = [&](const Session& o) {
      const int cap = std::min(lcp(o), limit);
      int r = 0;
      for (int st : o.states)
        if (st <= cap) r = std::max(r, st);
      return r;
    };
    const Session& own = sessions_[s];
    if (forced < 0 && own.conv >= 0 && own.scope == scope) {
      const int r = best(own);
      if (r > p.reuse) p = Plan{r, 1, -1, {}, {}};
    }
    for (int d = 0; d < nsessions_; ++d) {
      if (d == s || sessions_[d].conv < 0 || sessions_[d].scope != scope || (forced >= 0 && d != forced)) continue;
      const int r = best(sessions_[d]);
      if (r > p.reuse) p = Plan{r, 2, d, {}, {}};
    }
    if (forced < 0) {
      PrefixKvTree::Match m = tree_->match(prompt, scope);
      const void* st = nullptr;
      const int r = tree_->best_state(m, limit, &st);
      if (r > p.reuse) {
        p = Plan{r, 3, -1, m, tree_->pages(m, r)};
      }
    }
    return p;
  }
  const std::vector<int>* donor_of(const Plan& p) const {
    if (p.kind == 2) return &sessions_[p.donor].table;
    if (p.kind == 3) return &p.tree_pages;
    return nullptr;
  }

  // A slot for conversation c: its own session, a free one, or the least recently used idle one evicted (parked).
  int slot_for(int c, int keep) {
    if (convs_[c].session >= 0) return convs_[c].session;
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv < 0) return s;
    if (!evict_idle(keep, -1, rng_() % 2 == 0)) return -1;
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv < 0) return s;
    return -1;
  }

  // Admits `prompt` for conversation c (begin_prefill's sequence), prefills it, maybe stores it in the tree and
  // decodes a few tokens. `forced`: a fork from that session.
  bool admit(int c, const std::vector<int>& prompt, int forced) {
    const int L = static_cast<int>(prompt.size());
    const int pages = KvPool::pages_for(L);
    if (L < 2 || pages > pages_ / 2) return false;
    const uint64_t scope = convs_[c].scope;
    const int s = slot_for(c, forced);
    if (s < 0) return false;
    ++epoch_;
    // Reclaim (kv_reclaim): the tree's leaves other than the source path, then idle sessions other than the source;
    // the source itself only when that is not enough and the need from scratch fits (or `must`).
    Plan p = plan(s, prompt, scope, forced);
    const std::vector<int> keep = p.kind == 3 ? p.m.path : std::vector<int>{};
    const int donor = p.kind == 2 ? p.donor : -1;
    if (p.kind == 3) tree_->touch(p.m, epoch_);
    auto need = [&] {
      const Plan q = plan(s, prompt, scope, forced >= 0 && sessions_[forced].conv >= 0 ? forced : -1);
      return pool_->resume_need(sessions_[s].table, q.reuse, pages, donor_of(q));
    };
    auto have = [&] { return pool_->free_pages() + pool_->pending_pages(); };
    if (need() > have()) {
      KvPool::Refs gone_kept;
      idle_refs(s, donor, gone_kept);
      const std::vector<std::vector<int>> tree_kept = tree_->page_lists(keep);
      for (const auto& l : tree_kept) gone_kept.push_back(&l);
      KvPool::Refs gone_all;
      idle_refs(s, -1, gone_all);
      const std::vector<std::vector<int>> tree_all = tree_->page_lists();
      for (const auto& l : tree_all) gone_all.push_back(&l);
      const int need_kept = pool_->resume_need(sessions_[s].table, p.reuse, pages, donor_of(p), &gone_kept);
      const int reach_kept = have() + pool_->reclaimable(gone_kept);
      const int need_all = pool_->resume_need(sessions_[s].table, 0, pages, nullptr, &gone_all);
      const int reach_all = have() + pool_->reclaimable(gone_all);
      const std::vector<KvEvictNext> kept = reclaim_order(keep, s, donor), source = reclaim_order({}, s, -1);
      const bool must = rng_() % 4 == 0;
      const bool room = ragon::serve::kv_reclaim(need, have, kept, need_kept, reach_kept, source, need_all, reach_all,
                                                 must);
      // The gate's promise: what reach_kept counted, the holders deliver (a skipped segment must not stall it).
      if (auto_ && !room && need_kept <= reach_kept) {
        ++st_.broken_promises;
        fail("R5: the reclaim gate counted pages its holders could not free");
      }
      if (!room) {
        ++st_.waits;
        observe();
        return false;
      }
    }
    if (sessions_[s].conv >= 0 && sessions_[s].conv != c) return false;  // (the slot never changes hands here)
    p = plan(s, prompt, scope, forced >= 0 && sessions_[forced].conv >= 0 ? forced : -1);
    if (p.kind == 3) tree_->touch(p.m, epoch_);
    observe();
    Session& S = sessions_[s];
    // begin_prefill's kv_release_rungs: a cancelled prefill's rungs go back before this one reserves its own.
    for (const Session::HeldRung& h : S.held) tree_->release_reserved(h.buf);
    st_.held_released += static_cast<long>(S.held.size());
    S.held.clear();
    // R3: a resume at an end rung is a reattach (a parked conversation, or one sharing its prefix, picked up there).
    if (p.kind == 3)
      for (const PrefixKvTree::Rung& r : tree_->rungs(p.m))
        if (r.pos == p.reuse && r.kind == PrefixKvTree::StateKind::End) {
          ++st_.reattaches;
          break;
        }
    S.conv = c;
    S.scope = scope;
    convs_[c].session = s;
    // begin_prefill: map the source's pages for [0, reuse), give back the pages past the prompt, drop the shared ones
    // past the resume point, then map the rest (a private copy of the shared page the resume point falls in).
    const std::vector<int>* src = donor_of(p);
    if (src) pool_->share(S.table, *src, p.reuse);
    pool_->truncate(S.table, pages * PT);
    pool_->unshare(S.table, p.reuse);
    std::vector<KvPool::Copy> copies;
    if (!pool_->ensure(S.table, p.reuse, L, &copies)) {
      retire();  // the releases above are pending: resume_need counts them as free (Engine: retire, synchronize)
      CHECK(pool_->ensure(S.table, p.reuse, L, &copies), "resume_need was short: ensure failed after the reclaim");
    }
    apply(copies);
    // What the restore reads: [0, reuse) must be the prompt's own tokens (T3; F1 for a fork), as each source wrote it.
    const std::vector<uint64_t> ph = prefix_hashes(prompt);
    std::vector<uint64_t> kinds(L, kPrefill);
    for (int pos = 0; pos < p.reuse; ++pos) {
      const uint64_t t = contents(S.table.at(KvPool::index_of(pos)))[pos % PT];
      if (!same_tokens(t, ph[pos])) {
        fail("T3/F1: the restore (source " + std::to_string(p.kind) + ") maps another prompt's KV at " +
             std::to_string(pos) + " below the resume point " + std::to_string(p.reuse));
        break;
      }
      kinds[pos] = t & 1;
      if (p.kind == 3 && (t & 1)) ++st_.tree_decode_positions;
    }
    std::set<int> states;
    const Session* from = p.kind == 2 ? &sessions_[p.donor] : p.kind == 1 ? &S : nullptr;
    if (from)
      for (int st : from->states)
        if (st <= p.reuse) states.insert(st);
    if (p.reuse > 0) states.insert(p.reuse);
    S.tokens = prompt;
    S.ph = ph;
    S.kinds = kinds;
    for (int pos = p.reuse; pos < L; ++pos) write(S, pos, kPrefill);
    // The prefill's checkpoints: the first message's end and the prompt's end, aligned, and maybe a branch point.
    const int sys = static_cast<int>(system_[0].size());
    for (int cut : {align_down(sys), align_down(L), align_down(p.reuse + static_cast<int>(rng_() % (L - p.reuse + 1)))})
      if (cut > p.reuse && cut <= L) states.insert(cut);
    S.states = states;
    S.used = ++clock_;
    ++st_.admits;
    (p.kind == 0 ? st_.cold : p.kind == 1 ? st_.own : p.kind == 2 ? st_.donor : st_.tree) += 1;
    if (rng_() % 10 < 7) insert(S, L);
    convs_[c].history = S.tokens;
    observe();
    decode(s, static_cast<int>(rng_() % 96));
    return true;
  }

  // Decode steps: one token each, the pages mapped first (reclaiming from the tree, then idle sessions; a step that
  // cannot get its page waits).
  void decode(int s, int tokens) {
    Session& S = sessions_[s];
    for (int k = 0; k < tokens; ++k) {
      const int at = S.valid();
      auto need = [&] { return pool_->needed(S.table, at, at + 1); };
      if (need() > pool_->free_pages()) {
        auto have = [&] { return pool_->free_pages() + pool_->pending_pages(); };
        KvPool::Refs gone;
        idle_refs(s, -1, gone);
        const std::vector<std::vector<int>> lists = tree_->page_lists();
        for (const auto& l : lists) gone.push_back(&l);
        const int need_kept = pool_->needed(S.table, at, at + 1, &gone);
        const int reach = have() + pool_->reclaimable(gone);
        const std::vector<KvEvictNext> kept = reclaim_order({}, s, -1);
        const bool room = ragon::serve::kv_reclaim(need, have, kept, need_kept, reach, {}, need_kept, reach, false);
        if (auto_ && !room && need_kept <= reach) {
          ++st_.broken_promises;
          fail("R5: the reclaim gate counted pages its holders could not free");
        }
        if (!room) {
          ++st_.waits;
          break;
        }
        if (need() > pool_->free_pages()) retire();
      }
      std::vector<KvPool::Copy> copies;
      if (!pool_->ensure(S.table, at, at + 1, &copies)) {
        fail("decode: ensure failed with the pages reclaimed");
        break;
      }
      apply(copies);
      S.tokens.push_back(1 + static_cast<int>(rng_() % 4000));
      S.ph.push_back(next_hash(S.ph.empty() ? kHashSeed : S.ph.back(), S.tokens.back()));
      S.kinds.push_back(kDecode);
      write(S, at, kDecode);
      ++st_.decodes;
    }
    if (S.valid() > 0) S.states.insert(S.valid());  // the snap: the state after the last token
    S.used = ++clock_;
    if (S.conv >= 0) convs_[S.conv].history = S.tokens;
  }

  // ---- the operations ----
  void new_conversation() {
    g_what = "new conversation";
    Conversation c;
    c.scope = rng_() % 2;
    const std::vector<int>& sys = system_[c.scope == 0 ? rng_() % 2 : 0];
    std::vector<int> prompt = sys;
    const std::vector<int> user = random_tokens(16 + static_cast<int>(rng_() % 200));
    prompt.insert(prompt.end(), user.begin(), user.end());
    convs_.push_back(c);
    admit(static_cast<int>(convs_.size()) - 1, prompt, -1);
  }
  // The next turn of a conversation (resident or parked: a reattach), or with `rewind` an edit of an earlier turn.
  void continue_conversation(bool rewind) {
    g_what = rewind ? "rewind" : "next turn";
    if (convs_.empty()) return new_conversation();
    const int c = static_cast<int>(rng_() % convs_.size());
    std::vector<int> prompt = convs_[c].history;
    if (rewind && prompt.size() > 2) {
      prompt.resize(1 + rng_() % (prompt.size() - 1));
      ++st_.rewinds;
    }
    const std::vector<int> user = random_tokens(8 + static_cast<int>(rng_() % 160));
    prompt.insert(prompt.end(), user.begin(), user.end());
    if (static_cast<int>(prompt.size()) > PT * pages_ / 2) {  // too long for this pool: the conversation ends
      if (convs_[c].session >= 0) leave(convs_[c].session, false);
      convs_[c].history.clear();
      return;
    }
    admit(c, prompt, -1);
  }
  // A true fork: a new conversation from a resident one's state (its snap or a prefill cut), admitted in another
  // session with that session as the donor (fork_session), then a new user turn.
  void fork() {
    g_what = "fork";
    std::vector<int> resident;
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv >= 0 && !sessions_[s].states.empty()) resident.push_back(s);
    if (resident.empty()) return;
    const int from = resident[rng_() % resident.size()];
    const Session& P = sessions_[from];
    std::vector<int> st(P.states.begin(), P.states.end());
    const int at = rng_() % 2 ? st.back() : st[rng_() % st.size()];
    Conversation c;
    c.scope = P.scope;
    std::vector<int> prompt(P.tokens.begin(), P.tokens.begin() + at);
    const std::vector<int> user = random_tokens(8 + static_cast<int>(rng_() % 120));
    prompt.insert(prompt.end(), user.begin(), user.end());
    convs_.push_back(c);
    if (admit(static_cast<int>(convs_.size()) - 1, prompt, from)) ++st_.forks;
  }
  void decode_some() {
    g_what = "decode";
    std::vector<int> resident;
    for (int s = 0; s < nsessions_; ++s)
      if (sessions_[s].conv >= 0) resident.push_back(s);
    if (resident.empty()) return;
    decode(resident[rng_() % resident.size()], 1 + static_cast<int>(rng_() % 64));
  }
  void evict_session(bool park) {
    g_what = park ? "park" : "evict a session";
    evict_idle(-1, -1, park);
  }
  void evict_leaf() {
    g_what = "evict a tree leaf";
    const int n = 1 + static_cast<int>(rng_() % 3);
    for (int k = 0; k < n; ++k) tree_evict({});
  }

  // The owner's mix (OWNER-RULING): a fork that is also matched automatically, then partly evicted. A conversation,
  // a fork of it stored in the tree, a third conversation of the same scope that matches the fork's prompt
  // automatically (from the tree or the fork's session), the tree's leaves evicted one by one while all three hold
  // pages, a reattach of the fork's prompt.
  void mix() {
    Conversation a;
    a.scope = 0;
    convs_.push_back(a);
    std::vector<int> prompt = system_[0];
    const std::vector<int> u1 = random_tokens(150);
    prompt.insert(prompt.end(), u1.begin(), u1.end());
    if (!admit(0, prompt, -1)) return;
    after_op();
    const int parent = convs_[0].session;
    const Session& P = sessions_[parent];
    const int at = *P.states.rbegin();
    std::vector<int> fp(P.tokens.begin(), P.tokens.begin() + at);
    const std::vector<int> u2 = random_tokens(90);
    fp.insert(fp.end(), u2.begin(), u2.end());
    Conversation f;
    f.scope = 0;
    convs_.push_back(f);
    if (admit(1, fp, parent)) ++st_.forks;
    after_op();
    const std::vector<int> fork_prompt = fp;
    std::vector<int> tp = fork_prompt;
    const std::vector<int> u3 = random_tokens(40);
    tp.insert(tp.end(), u3.begin(), u3.end());
    Conversation t;
    t.scope = 0;
    convs_.push_back(t);
    admit(2, tp, -1);
    after_op();
    for (int k = 0; k < 4; ++k) {
      tree_evict({});
      after_op();
      check_tree(fork_prompt, 0);
      check_tree(tp, 0);
    }
    retire();
    after_op();
    std::vector<int> again = fork_prompt;
    again.push_back(7);
    Conversation r;
    r.scope = 0;
    convs_.push_back(r);
    admit(3, again, -1);
    after_op();
  }

  std::mt19937_64 rng_;
  long ops_;
  int pages_ = 0, nsessions_ = 0;
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<PrefixKvTree> tree_;
  std::vector<Session> sessions_;
  std::vector<Conversation> convs_;
  std::vector<std::vector<int>> system_;
  std::map<int, std::array<uint64_t, PT>> mem_;  // page -> the writer tag of each of its positions
  std::vector<int> snap_;                         // refs at the last observe()
  std::map<int, std::array<uint64_t, PT>> released_;
  std::vector<int>* active_ = nullptr;
  uint64_t epoch_ = 0;
  long clock_ = 0;
  Stats st_;
  bool auto_ = false;
};

// The audits must see what they are for: a holder left out or listed twice is P1; a state off the 32 grid is T2; a
// leaf without a state is T1 when asked for.
bool noted(const KvAudit& a, const char* rule) {
  for (const std::string& n : a.notes)
    if (n.find(rule) != std::string::npos) return true;
  return false;
}

}  // namespace

// The states no sequence of the pool's or the tree's calls reaches (retain and release refuse a dead page), made by
// hand so the audit's P2, P3, P6, T4 and bytes rules are seen to fire (eng-ap-rv1: they had no negative check).
namespace ragon {

struct KvAuditTestPeer {
  static void ref_pending(KvPool& p, int page) { ++p.refs_[page]; }
  static void unref(KvPool& p, int page) { --p.refs_[page]; }
  static void assert_once(KvPool& p) { p.assert_fail("P3: a test's", 1); }
  static int child_node(const PrefixKvTree& t) {
    for (size_t i = 1; i < t.nodes_.size(); ++i)
      if (t.nodes_[i].live && t.nodes_[i].parent != 0) return static_cast<int>(i);
    return -1;
  }
  static uint64_t& scope(PrefixKvTree& t, int node) { return t.nodes_[node].scope; }
  static size_t& bytes(PrefixKvTree& t) { return t.bytes_; }
};

}  // namespace ragon

namespace {

using ragon::KvAuditTestPeer;

void negative_checks() {
  g_seed = 0;
  g_op = 0;
  g_what = "negative checks";
  KvPool pool(17);
  std::vector<int> a, b;
  std::vector<KvPool::Copy> copies;
  CHECK(pool.ensure(a, 0, 130, &copies), "ensure");
  pool.share(b, a, 100);
  CHECK(pool.audit({&a, &b}).ok(), "a healthy pool audits clean");
  const KvAudit omit = pool.audit({&a});
  CHECK(!omit.ok() && !omit.notes.empty() && omit.notes[0].rfind("P1", 0) == 0, "a holder left out is P1");
  const KvAudit twice = pool.audit({&a, &b, &b});
  CHECK(!twice.ok() && twice.notes[0].rfind("P1", 0) == 0, "a holder listed twice is P1");
  std::vector<int> bad = {0, 99};
  const KvAudit range = pool.audit({&a, &b, &bad});
  CHECK(!range.ok() && range.notes[0].rfind("P5", 0) == 0, "a page id out of range is P5");
  CHECK(pool.asserted() == 0, "no in-pool check failed");
  {
    KvPool hp(9);
    std::vector<int> h;
    CHECK(hp.ensure(h, 0, 130, &copies), "ensure");
    const int last = h.back();
    hp.release(last);  // pending now
    h.pop_back();
    CHECK(hp.audit({&h}).ok(), "a released page on the pending list audits clean");
    KvAuditTestPeer::ref_pending(hp, last);
    const KvAudit p2 = hp.audit({&h});
    CHECK(!p2.ok() && noted(p2, "P2:") && noted(p2, "P6:"), "a pending page with a reference is P2 and P6");
    KvAuditTestPeer::unref(hp, last);
    CHECK(hp.audit({&h}).ok(), "and clean again without it");
    KvAuditTestPeer::assert_once(hp);
    const KvAudit p3 = hp.audit({&h});
    CHECK(!p3.ok() && hp.asserted() == 1 && noted(p3, "P3:"), "an in-pool check that failed is reported");
  }

  KvPool tp(33);
  std::vector<int> table;
  PrefixKvTree::Ops o;
  o.alloc = [](size_t n) { return std::malloc(n); };
  o.release = [](void* p) { std::free(p); };
  o.hold = [&](int, int from, int to) {
    std::vector<int> out;
    for (int i = KvPool::index_of(from); i <= KvPool::index_of(to - 1); ++i) {
      tp.retain(table[i]);
      out.push_back(table[i]);
    }
    return out;
  };
  o.retain = [&](int pg) { tp.retain(pg); };
  o.drop = [&](int pg) { tp.release(pg); };
  {
    PrefixKvTree tree(1 << 20, 0, 64, o);
    std::vector<int> prompt(200);
    for (int i = 0; i < 200; ++i) prompt[i] = 10 + i;
    CHECK(tp.ensure(table, 0, 200, &copies), "ensure");
    const auto want = tree.insert(prompt, 200, {33, 96}, 1);
    for (const auto& [node, pos] : want) tree.add_state(node, 1);
    PrefixKvTree::AuditOptions t2;
    t2.state_align = 32;
    const KvAudit at2 = tree.audit(t2);
    CHECK(!at2.ok() && at2.notes[0].rfind("T2", 0) == 0, "a state at 33 is T2");
    // T6's predicate: a middle rung (tier 5) left while an end rung (tier 2) went is a wrong order; the other way
    // round is right; at one tier the newer going first is wrong.
    using K = PrefixKvTree::StateKind;
    const std::vector<View> before = {{1, 0, 0, 64, 0, 1, true, K::Middle, 3}, {2, 0, 64, 128, 0, 1, true, K::End, 2},
                                      {3, 0, 128, 192, 0, 1, true, K::End, 1}};
    const std::vector<View> after_bad = {before[0], before[2]}, after_good = {before[1], before[2]};
    CHECK(!t6_violation(before, after_bad, {{2, 128, 2, 2, 2}}, 9).empty(), "T6 sees a tier-2 drop before a tier-5");
    CHECK(t6_violation(before, after_good, {{1, 64, 5, 2, 3}}, 9).empty(), "T6 passes a tier-5 drop first");
    CHECK(!t6_violation(before, {before[0], before[2]}, {{2, 128, 2, 2, 2}}, 9).empty() &&
              !t6_violation({before[1], before[2]}, {before[2]}, {{2, 128, 2, 2, 2}}, 9).empty(),
          "T6 sees the newer of one tier dropped first");
    CHECK(t6_violation({before[1], before[2]}, {before[1]}, {{3, 192, 2, 2, 1}}, 9).empty(),
          "T6 passes the older of one tier first");
    CHECK(tree.audit().ok(), "the shape audits clean");
    const int child = KvAuditTestPeer::child_node(tree);
    CHECK(child > 0, "the tree has a node below another");
    if (child > 0) {
      KvAuditTestPeer::scope(tree, child) = 7;
      const KvAudit t4 = tree.audit();
      CHECK(!t4.ok() && noted(t4, "T4:"), "a node of another scope than its parent's is T4");
      KvAuditTestPeer::scope(tree, child) = 0;
    }
    KvAuditTestPeer::bytes(tree) += 1;
    const KvAudit tb = tree.audit();
    CHECK(!tb.ok() && noted(tb, "tree: bytes"), "bytes that are not the states' and buffers' sum are seen");
    KvAuditTestPeer::bytes(tree) -= 1;
    CHECK(tree.audit().ok(), "the shape audits clean again");
    PrefixKvTree::AuditOptions t1;
    t1.leaves_end_at_states = true;
    const KvAudit at1 = tree.audit(t1);
    CHECK(!at1.ok() && at1.notes[0].rfind("T1", 0) == 0, "a leaf at 200 without a state is T1");
    const std::vector<std::vector<int>> lists = tree.page_lists();
    KvPool::Refs holders = {&table};
    for (const auto& l : lists) holders.push_back(&l);
    CHECK(tp.audit(holders).ok(), "the tree's pages audit clean (the straddling pages counted per node)");
  }
  {
    // F6 and R3 through session_park::leave: a cancelled prefill's reserved rungs go back to the store on the
    // session's eviction (the check the stress run makes would see them otherwise), and a conversation with a snap is
    // parked with an end rung at the snap; without the switch, a snap or an owner it is dropped.
    PrefixKvTree tree(1 << 20, 0, 64, o);
    tree.set_auto(true);
    std::vector<int> hist(200);
    for (int i = 0; i < 200; ++i) hist[i] = 300 + i;
    std::vector<KvPool::Copy> cp;
    std::vector<int> own;
    CHECK(tp.ensure(own, 0, 200, &cp), "ensure");
    std::swap(table, own);
    struct H {
      void* buf;
    };
    auto reserve = [&] {
      std::vector<H> held;
      for (int k = 0; k < 2; ++k) held.push_back({tree.reserve_state(1, PrefixKvTree::StateKind::Candidate)});
      CHECK(held[0].buf && held[1].buf && tree.reserved() == 2, "two rungs reserved");
      return held;
    };
    std::vector<H> held = reserve();
    const std::vector<H> forgotten = held;  // the bug F6 fixes: the slot drops its held rungs without giving them back
    held.clear();
    CHECK(tree.reserved() == 2, "F6: forgotten held rungs stay reserved (what the stress run's check catches)");
    for (const H& h : forgotten) tree.release_reserved(h.buf);
    held = reserve();
    int copied = 0, released = 0;
    session_park::Left l = session_park::leave(&tree, false, true, hist, 128, {}, 0, 0, 2, held,
                                               [&](void*) { ++copied; }, [&] { ++released; });
    CHECK(!l.parked && copied == 0 && released == 1 && held.empty() && tree.reserved() == 0,
          "F6: auto prefix off, the leave still gives the held rungs back (and drops the conversation)");
    held = reserve();
    l = session_park::leave(&tree, true, true, hist, 0, {}, 0, 0, 2, held, [&](void*) { ++copied; },
                            [&] { ++released; });
    CHECK(!l.parked && tree.reserved() == 0 && released == 2, "R3: no snap, no park");
    l = session_park::leave(&tree, true, false, hist, 128, {}, 0, 0, 2, held, [&](void*) { ++copied; },
                            [&] { ++released; });
    CHECK(!l.parked && released == 3, "R3: a slot no conversation owns is not parked");
    CHECK(!session_park::eligible(true, true, 201, hist.size()), "R3: a snap past the history is not parked");
    held = reserve();
    l = session_park::leave(&tree, true, true, hist, 128, {}, 0, 0, 2, held, [&](void*) { ++copied; },
                            [&] { ++released; });
    CHECK(l.parked && copied == 1 && released == 4 && tree.reserved() == 0, "R3: parked at the snap, F6 rungs back");
    const PrefixKvTree::Match m = tree.match(hist, 0);
    bool end = false;
    for (const PrefixKvTree::Rung& r : tree.rungs(m)) end |= r.pos == 128 && r.kind == PrefixKvTree::StateKind::End;
    CHECK(end, "R3: the parked path ends in an end rung at the snap");
    std::swap(table, own);
    tp.truncate(own, 0);
  }
  tp.truncate(table, 0);
}

}  // namespace

int main() {
  long ops = 3000;
  if (const char* e = std::getenv("RAGON_STRESS_OPS")) ops = std::atol(e);
  std::vector<uint64_t> seeds = {1, 2, 3, 5, 8, 13, 21, 34, 55, 89};
  uint64_t env_seed = 0;
  if (const char* e = std::getenv("RAGON_STRESS_SEED"); e && *e) {
    env_seed = std::strtoull(e, nullptr, 0);
  } else {
    env_seed = static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  }
  seeds.push_back(env_seed);
  std::printf("kv_share stress: %zu seeds x %ld operations; the environment's seed %llu (RAGON_STRESS_SEED=%llu "
              "reproduces it)\n",
              seeds.size(), ops, static_cast<unsigned long long>(env_seed),
              static_cast<unsigned long long>(env_seed));
  negative_checks();
  for (uint64_t seed : seeds) {
    if (failures >= kMaxFailures) break;
    g_seed = seed;
    const int before = failures;
    Sim sim(seed, ops);
    sim.run();
    const Stats& s = sim.stats();
    std::printf("seed %llu: %d pages, %d sessions: %ld admits (own %ld, donor %ld, tree %ld, cold %ld), %ld forks, "
                "%ld decodes, %ld copies, %ld waits, %ld session evictions (%ld parks), %ld leaf evictions, "
                "%ld rewinds, "
                "%ld retires, %ld audits, at most %ld shared pages, %ld decode-written positions restored from the "
                "tree: %s\n",
                static_cast<unsigned long long>(seed), sim.pages(), sim.sessions(), s.admits, s.own, s.donor, s.tree,
                s.cold, s.forks, s.decodes, s.copies, s.waits, s.session_evictions, s.parks, s.leaf_evictions,
                s.rewinds, s.retires, s.audits, s.max_shared, s.tree_decode_positions,
                failures == before ? "ok" : "FAILED");
  }
  // R2: auto mode (tiers, park, trims) on seeds of its own, so the runs above keep theirs.
  for (uint64_t seed : {101ull, 202ull, 303ull, 404ull, 505ull, static_cast<unsigned long long>(env_seed ^ 0xa5a5)}) {
    if (failures >= kMaxFailures) break;
    g_seed = seed;
    const int before = failures;
    Sim sim(seed, ops, true);
    sim.run();
    const Stats& s = sim.stats();
    const PrefixKvTree& t = sim.tree();
    std::printf("auto seed %llu: %d pages, %d sessions: %ld admits (tree %ld), %ld parks, %ld state drops (tiers "
                "1-5: %ld %ld %ld %ld %ld), %ld trims (%ld tokens), %ld segment evictions (classes 1/3/4: %ld %ld %ld), %ld "
                "broken reclaim promises, %ld rings kept (%ld dropped), %ld reserved attached, %ld "
                "reserving passes aborted, %ld cancelled prefills (%ld held rungs given back), %ld end-rung resumes, %ld "
                "audits: %s\n",
                static_cast<unsigned long long>(seed), sim.pages(), sim.sessions(), s.admits, s.tree, s.parks,
                s.state_drops, t.state_drops(1), t.state_drops(2), t.state_drops(3), t.state_drops(4),
                t.state_drops(5), t.tail_evictions(), t.tail_evicted_tokens(), s.leaf_evictions, s.class_evictions[0],
                s.class_evictions[1], s.class_evictions[2], s.broken_promises, s.rings_kept, t.state_drops(6),
                s.reserve_attached,
                s.reserve_aborts, s.cancelled, s.held_released, s.reattaches, s.audits,
                failures == before ? "ok" : "FAILED");
  }
  if (failures) {
    std::printf("kv_share stress: %d failures (reproduce one seed with RAGON_STRESS_SEED)\n", failures);
    return 1;
  }
  std::printf("kv_share stress: all ok\n");
  return 0;
}
