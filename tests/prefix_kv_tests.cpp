// ragon-prefix-kv-tests: the prefix KV store's tree on the host (BACKLOG 35): match, insert, splits at cuts and at a
// match inside a run, the segments a restore copies, states, the budget's leaf-first LRU eviction (never what the
// current prefill stamped) and the release of a buffer only when its last node goes. Buffers are host memory filled
// by `store` with each position's own id, so a restore's segments are checked position by position. Paged mode (P4c):
// the tree's page references against a real KvPool, splits that share the straddling page, eviction, share scopes,
// a failed hold, and random sessions whose every restored position is checked against its own prompt.
#include "core/prefix_kv.hpp"
#include "core/session_park.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace {

int failures = 0;
#define EXPECT(c)                                                       \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

constexpr size_t kTok = 4;  // bytes per token: one int, the position's tag
constexpr size_t kState = 64;

struct Host {
  std::set<void*> live;
  std::vector<int> session;  // the active session's KV: position p holds session[p]
  ragon::PrefixKvTree::Ops ops() {
    ragon::PrefixKvTree::Ops o;
    o.alloc = [this](size_t n) {
      void* p = std::malloc(n);
      live.insert(p);
      return p;
    };
    o.release = [this](void* p) {
      EXPECT(live.count(p) == 1);
      live.erase(p);
      std::free(p);
    };
    o.store = [this](void* buf, int buf_start, int buf_len, int from, int to) {
      EXPECT(from >= buf_start && to <= buf_start + buf_len);
      int* b = static_cast<int*>(buf);
      for (int p = from; p < to; ++p) b[p - buf_start] = session[p];
    };
    return o;
  }
};

std::vector<int> prompt(std::vector<int> head, int tail_tag, int n) {
  for (int i = 0; i < n; ++i) head.push_back(tail_tag * 1000 + i);
  return head;
}

// The KV a restore of [0, n) would read, position by position.
std::vector<int> restored(const ragon::PrefixKvTree& t, const ragon::PrefixKvTree::Match& m, int n) {
  std::vector<int> out(n, -1);
  for (const auto& s : t.segments(m, n))
    for (int p = s.from; p < s.to; ++p) out[p] = static_cast<const int*>(s.buf)[p - s.buf_start];
  return out;
}


// Paged mode (P4c): a real KvPool, and each page's contents on the host: the KV at a position is a hash of the whole
// prompt up to it (the KV depends on every earlier token), so a restore mapping a page another prompt wrote is caught.
constexpr int PT = ragon::KvPool::kPageTokens;

std::vector<int> sys_prefix(int n) {
  std::vector<int> v;
  for (int i = 0; i < n; ++i) v.push_back(i);
  return v;
}

uint64_t kv_at(const std::vector<int>& prompt, int pos) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 0; i <= pos; ++i) h = (h ^ static_cast<uint64_t>(prompt[i] + 7)) * 1099511628211ull;
  return h;
}

struct Paged {
  ragon::KvPool pool{400};
  std::map<int, std::vector<uint64_t>> mem;  // page id -> its PT positions
  std::vector<int> table;                    // the active session's page table
  ragon::PrefixKvTree::Ops ops() {
    ragon::PrefixKvTree::Ops o;
    o.alloc = [](size_t n) { return std::malloc(n); };
    o.release = [](void* p) { std::free(p); };
    o.hold = [this](int, int from, int to) {
      std::vector<int> out;
      for (int i = ragon::KvPool::index_of(from); i <= ragon::KvPool::index_of(to - 1); ++i) {
        const int pg = i < static_cast<int>(table.size()) ? table[i] : 0;
        if (pg) pool.retain(pg);
        out.push_back(pg);
      }
      return out;
    };
    o.retain = [this](int pg) { pool.retain(pg); };
    o.drop = [this](int pg) { pool.release(pg); };
    return o;
  }
  // A session that runs `prompt`: maps the store's pages for [0, n), copies the page n falls in when shared, writes
  // [n, L) into private pages only.
  void run(const std::vector<int>& prompt, const std::vector<int>& from_store, int n) {
    for (int pg : table)
      if (pg) pool.release(pg);
    table.clear();
    for (int i = 0; i < static_cast<int>(from_store.size()); ++i) {
      pool.retain(from_store[i]);
      table.push_back(from_store[i]);
    }
    std::vector<ragon::KvPool::Copy> copies;
    const int L = static_cast<int>(prompt.size());
    if (!pool.ensure(table, n, L, &copies)) {
      EXPECT(false);
      return;
    }
    for (const auto& c : copies) mem[c.dst] = mem[c.src];
    for (int pos = n; pos < L; ++pos) {
      const int pg = table[ragon::KvPool::index_of(pos)];
      EXPECT(pool.refs(pg) == 1);  // a shared page is never written
      std::vector<uint64_t>& m = mem[pg];
      m.resize(PT, 0);
      m[pos % PT] = kv_at(prompt, pos);
    }
  }
  void end_session() {
    for (int pg : table)
      if (pg) pool.release(pg);
    table.clear();
  }
  int live_pages() const {
    int n = 0;
    for (int pg = 1; pg <= pool.capacity(); ++pg) n += pool.refs(pg) > 0;
    return n;
  }
};

void paged_tests() {
  using ragon::KvPool;
  using ragon::PrefixKvTree;
  // A fan-out: many sessions adopt one stored prefix at once. They share its pages, a fork's first write into the
  // straddling page copies only that page, and each still reads the stored positions.
  {
    constexpr int kForks = 8, kL = 150;
    Paged h;
    PrefixKvTree t(2 * kState, 0, kState, h.ops());
    const std::vector<int> a = prompt({}, 1, kL);
    h.run(a, {}, 0);
    t.insert(a, kL, {}, 1);
    h.end_session();
    const auto m = t.match(a);
    const std::vector<int> store = t.pages(m, kL);
    std::vector<std::vector<int>> forks(kForks);
    for (std::vector<int>& f : forks) {
      f = store;
      for (int pg : f) h.pool.retain(pg);
    }
    for (int pg : store) EXPECT(h.pool.refs(pg) == kForks + 1);
    for (int i = 0; i < kForks; ++i) {
      std::vector<ragon::KvPool::Copy> copies;
      const int L = kL + PT;
      EXPECT(h.pool.ensure(forks[i], kL, L, &copies));
      EXPECT(copies.size() == 1 && copies[0].src == store[2]);
      for (const auto& c : copies) h.mem[c.dst] = h.mem[c.src];
      const std::vector<int> own = prompt(a, 100 + i, L);
      for (int pos = kL; pos < L; ++pos) {
        const int pg = forks[i][KvPool::index_of(pos)];
        EXPECT(h.pool.refs(pg) == 1);
        h.mem[pg].resize(PT, 0);
        h.mem[pg][pos % PT] = kv_at(own, pos);
      }
    }
    for (int i = 0; i < kForks; ++i) {
      const std::vector<int> own = prompt(a, 100 + i, kL + PT);
      for (int pos = 0; pos < kL + PT; ++pos)
        EXPECT(h.mem.at(forks[i][KvPool::index_of(pos)])[pos % PT] == kv_at(own, pos));
    }
    for (int pos = 0; pos < kL; ++pos) EXPECT(h.mem.at(store[KvPool::index_of(pos)])[pos % PT] == kv_at(a, pos));
    for (std::vector<int>& f : forks)
      for (int pg : f) h.pool.release(pg);
    for (int pg : store) EXPECT(h.pool.refs(pg) == 1);
  }
  // Insert, then pages() is the session's own table.
  {
    Paged h;
    PrefixKvTree t(2 * kState, 0, kState, h.ops());
    EXPECT(t.paged());
    std::vector<int> a = prompt({}, 1, 150);
    h.run(a, {}, 0);
    const std::vector<int> ta = h.table;
    t.insert(a, 150, {}, 1);
    EXPECT(t.nodes() == 1 && t.pages_held() == 3 && t.bytes() == 0 && t.buffers() == 0);
    const auto m = t.match(a);
    EXPECT(m.len == 150 && t.pages(m, 150) == ta && t.pages(m, 64) == std::vector<int>{ta[0]});
    EXPECT(t.segments(m, 150).empty());
    for (int pg : ta) EXPECT(h.pool.refs(pg) == 2);
    // A split mid-page (a cut at 90): the straddling page 1 is held by both halves.
    t.insert(a, 150, {90}, 2);
    EXPECT(t.nodes() == 2 && h.pool.refs(ta[1]) == 3 && h.pool.refs(ta[0]) == 2 && h.pool.refs(ta[2]) == 2);
    EXPECT(t.pages(t.match(a), 150) == ta);
    // A split on a page boundary (128) shares no page.
    t.insert(a, 150, {128}, 3);
    EXPECT(t.nodes() == 3 && h.pool.refs(ta[1]) == 3 && h.pool.refs(ta[2]) == 2 && t.pages_held() == 4);
    // Evicting leaves gives back exactly their references.
    EXPECT(t.evict_lru_leaf());  // [128, 150)
    EXPECT(t.nodes() == 2 && h.pool.refs(ta[2]) == 1);
    EXPECT(t.evict_lru_leaf() && t.evict_lru_leaf() && !t.evict_lru_leaf());
    for (int pg : ta) EXPECT(h.pool.refs(pg) == 1);
    EXPECT(t.pages_held() == 0 && t.nodes() == 0);
    h.end_session();
    EXPECT(h.live_pages() == 0);
  }
  // Two prompts that diverge mid-page: each restore gets its own copy of the straddling page.
  {
    Paged h;
    PrefixKvTree t(0, 0, kState, h.ops());
    std::vector<int> a = prompt(sys_prefix(100), 1, 60), b = prompt(sys_prefix(100), 2, 60);
    h.run(a, {}, 0);
    t.insert(a, 160, {}, 1);
    const auto mb = t.match(b);
    EXPECT(mb.len == 100);
    h.run(b, t.pages(mb, 100), 100);  // shares page 0, copies page 1
    t.insert(b, 160, {}, 2);
    EXPECT(t.nodes() == 3);
    for (const auto& pr : {a, b}) {
      const auto m = t.match(pr);
      EXPECT(m.len == 160);
      const std::vector<int> pg = t.pages(m, 160);
      for (int pos = 0; pos < 160; ++pos) EXPECT(h.mem[pg[pos / PT]][pos % PT] == kv_at(pr, pos));
    }
    EXPECT(t.pages(t.match(a), 160)[1] != t.pages(t.match(b), 160)[1]);
    EXPECT(t.pages(t.match(a), 160)[0] == t.pages(t.match(b), 160)[0]);
    h.end_session();
    t.clear();
    EXPECT(h.live_pages() == 0 && t.pages_held() == 0);
  }
  // The budget holds states only: a long run costs nothing, the third state does not fit.
  {
    Paged h;
    PrefixKvTree t(2 * kState, 0, kState, h.ops());
    std::vector<int> a = prompt({}, 3, 300);
    h.run(a, {}, 0);
    const auto want = t.insert(a, 300, {100, 200, 300}, 1);
    EXPECT(t.nodes() == 3 && t.bytes() == 0 && want.size() == 3);
    EXPECT(t.add_state(want[0].first, 1) && t.add_state(want[1].first, 1) && !t.add_state(want[2].first, 1));
    EXPECT(t.bytes() == 2 * kState);
    h.end_session();
  }
  // Scopes: the same tokens under two scopes are two runs, never matched across.
  {
    Paged h;
    PrefixKvTree t(0, 0, kState, h.ops());
    std::vector<int> a = prompt({}, 4, 100);
    h.run(a, {}, 0);
    t.insert(a, 100, {}, 1, 1);
    EXPECT(t.match(a, 1).len == 100 && t.match(a, 2).len == 0 && t.match(a).len == 0);
    t.insert(a, 100, {50}, 2, 2);
    EXPECT(t.nodes() == 3 && t.match(a, 2).len == 100 && t.match(a, 1).path.size() == 1);
    EXPECT(t.match(a, 2).path.size() == 2);
    h.end_session();
    t.clear();
    EXPECT(h.live_pages() == 0);
  }
  // A hold that fails (an unmapped page) stores nothing past it and leaks no reference.
  {
    Paged h;
    PrefixKvTree t(0, 0, kState, h.ops());
    std::vector<int> a = prompt({}, 5, 200);
    h.run(a, {}, 0);
    h.pool.release(h.table[2]);
    h.table[2] = 0;
    t.insert(a, 200, {64}, 1);
    EXPECT(t.nodes() == 1 && t.match(a).len == 64 && h.pool.refs(h.table[1]) == 1);
    h.end_session();
    t.clear();
    EXPECT(h.live_pages() == 0);
  }
  // evict_lru_leaf takes the oldest leaf first, whatever its stamp.
  {
    Paged h;
    PrefixKvTree t(0, 0, kState, h.ops());
    std::vector<int> a = prompt({}, 6, 70), b = prompt({}, 7, 70);
    h.run(a, {}, 0);
    t.insert(a, 70, {}, 5);
    h.run(b, {}, 0);
    t.insert(b, 70, {}, 9);
    EXPECT(t.evict_lru_leaf() && t.match(a).len == 0 && t.match(b).len == 70);
    h.end_session();
  }
  // Random sessions over a family of prompts with shared prefixes and two scopes: every restore reads exactly the
  // KV of its own prompt, no shared page is written, and the references all come back.
  {
    Paged h;
    PrefixKvTree t(64 * kState, 0, kState, h.ops());
    std::mt19937 rng(5);
    std::vector<std::vector<int>> family;
    for (int f = 0; f < 6; ++f) family.push_back(prompt(sys_prefix(37 + 41 * f), 10 + f, 400));
    int restored_positions = 0;
    for (uint64_t epoch = 1; epoch <= 600; ++epoch) {
      // The pool's first reclaim: the store's leaves (the engine's kv_make_room), then the step boundary.
      while (h.pool.free_pages() + h.pool.pending_pages() < 24 && t.evict_lru_leaf()) {
      }
      h.pool.retire();
      std::vector<int> p = family[rng() % family.size()];
      p.resize(1 + rng() % p.size());
      if (rng() % 3 == 0)
        for (int i = static_cast<int>(rng() % p.size()); i < static_cast<int>(p.size()); ++i) p[i] = 90000 + static_cast<int>(rng() % 50);
      const uint64_t scope = rng() % 2;
      const auto m = t.match(p, scope);
      int n = std::min<int>(m.len, static_cast<int>(p.size()) - 1);
      if (rng() % 4 == 0) n = n / 2;
      n = std::max(n, 0);
      const std::vector<int> pg = t.pages(m, n);
      for (int pos = 0; pos < n; ++pos) EXPECT(h.mem[pg[pos / PT]][pos % PT] == kv_at(p, pos));
      restored_positions += n;
      h.run(p, pg, n);
      std::vector<int> cuts;
      for (int k = 0; k < 3; ++k) cuts.push_back(1 + static_cast<int>(rng() % p.size()));
      std::sort(cuts.begin(), cuts.end());
      for (const auto& [node, at] : t.insert(p, static_cast<int>(p.size()), cuts, epoch, scope)) t.add_state(node, epoch);
      if (rng() % 5 == 0) t.evict_lru_leaf();
      if (rng() % 7 == 0) h.end_session();
    }
    EXPECT(restored_positions > 20000);
    h.end_session();
    EXPECT(h.live_pages() > 0 && t.pages_held() > 0);
    t.clear();
    EXPECT(h.live_pages() == 0);
  }
}

// R2, auto mode: the drop order by tier, the trim of a leaf whose end state goes (T6), the floor a state's own tier
// sets, park, reserved states, key-free hits and the leaf classes.
int node_at(const ragon::PrefixKvTree& t, const std::vector<int>& p, int pos) {
  const auto m = t.match(p);
  for (const auto& v : t.view())
    for (int k : m.path)
      if (k == v.node && v.end == pos) return k;
  return -1;
}

void auto_tests() {
  using ragon::PrefixKvTree;
  using K = PrefixKvTree::StateKind;
  // Stores `p` to its last cut with a state of `kinds[i]` at cuts[i]; settle() after, as the engine does.
  auto store = [](Paged& h, PrefixKvTree& t, const std::vector<int>& p, const std::vector<int>& cuts,
                  const std::vector<K>& kinds, uint64_t epoch) {
    h.run(p, {}, 0);
    std::vector<void*> got;
    t.insert(p, static_cast<int>(p.size()), cuts, epoch);
    for (size_t i = 0; i < cuts.size(); ++i) {
      const int n = node_at(t, p, cuts[i]);
      got.push_back(n > 0 ? t.add_state(n, epoch, kinds[i]) : nullptr);
    }
    t.settle();
    h.end_session();
    return got;
  };
  // The tiers, and the drops in their order: tier 5 first, then 4, 3, 2; within a tier the oldest.
  {
    Paged h;
    PrefixKvTree t(5 * kState, 0, kState, h.ops());
    t.set_auto(true);
    EXPECT(t.auto_mode());
    const std::vector<int> a = prompt({}, 1, 512), b = prompt({}, 2, 256);
    store(h, t, a, {128, 256, 384, 512}, {K::Middle, K::Candidate, K::Window, K::End}, 1);
    store(h, t, b, {256}, {K::Middle}, 2);
    EXPECT(t.states() == 5 && t.bytes() == 5 * kState);
    EXPECT(t.tier(node_at(t, a, 128)) == 4 && t.tier(node_at(t, a, 256)) == 3);
    EXPECT(t.tier(node_at(t, a, 384)) == 2 && t.tier(node_at(t, a, 512)) == 2 && t.tier(node_at(t, b, 256)) == 5);
    EXPECT(t.audit().ok());
    // c's middle rung (floor 5) takes b's: b's leaf is trimmed with it (T6), nothing of b is left.
    const std::vector<int> c = prompt({}, 3, 128);
    EXPECT(store(h, t, c, {128}, {K::Middle}, 10)[0] != nullptr);
    EXPECT(t.state_drops(5) == 1 && t.tail_evictions() == 1 && t.tail_evicted_tokens() == 256);
    EXPECT(t.match(b).len == 0 && t.audit().ok());
    // An end rung (floor 2) at 11: the oldest tier-5 state first (c's, stamped 10).
    const std::vector<int> d = prompt({}, 4, 128);
    EXPECT(store(h, t, d, {128}, {K::End}, 11)[0] != nullptr);
    EXPECT(t.state_drops(5) == 2 && t.match(c).len == 0);
    // Then tier 4 (a's middle rung, not a leaf: no trim), then tier 3.
    EXPECT(store(h, t, prompt({}, 5, 128), {128}, {K::End}, 12)[0] != nullptr);
    EXPECT(t.state_drops(4) == 1 && t.match(a).len == 512 && t.tail_evictions() == 2);
    EXPECT(store(h, t, prompt({}, 6, 128), {128}, {K::End}, 13)[0] != nullptr);
    EXPECT(t.state_drops(3) == 1);
    // Tier 2: the oldest of them, one of a's (stamped 1).
    EXPECT(store(h, t, prompt({}, 7, 128), {128}, {K::End}, 14)[0] != nullptr);
    EXPECT(t.state_drops(2) == 1 && t.drop_log().back().tier == 2 && t.drop_log().back().used == 1);
    // A middle rung's floor is 5: with no tier-5 state left nothing goes and it is refused; its leaf is settled away.
    const size_t logged = t.drop_log().size();
    const std::vector<int> e = prompt({}, 8, 128);
    EXPECT(store(h, t, e, {128}, {K::Middle}, 15)[0] == nullptr);
    EXPECT(t.drop_log().size() == logged && t.states() == 5 && t.match(e).len == 0);
    // Nothing stamped at the current epoch goes: a second end rung at 14 cannot take the one stored at 14.
    for (const auto& x : t.drop_log()) EXPECT(x.used < 15 && x.tier >= x.floor);
    EXPECT(t.audit().ok());
    t.clear();
    EXPECT(h.live_pages() == 0);
  }
  // A drop whose trim would free a node the current prefill stamped is not taken.
  {
    Paged h;
    PrefixKvTree t(2 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt(sys_prefix(256), 1, 128), b = prompt(sys_prefix(256), 2, 128);
    store(h, t, a, {384}, {K::Middle}, 1);
    store(h, t, b, {384}, {K::Middle}, 2);
    // A lookup at 3 stamps a's whole path: a's leaf is out of reach, b's goes.
    t.touch(t.match(a), 3);
    EXPECT(store(h, t, prompt({}, 3, 128), {128}, {K::Middle}, 3)[0] != nullptr);
    EXPECT(t.match(a).len == 384 && t.match(b).len == 256 && t.audit().ok());
  }
  // park: the end rung at snap_pos with the cuts on the way; again at the same point it keeps the state there.
  {
    Paged h;
    PrefixKvTree t(8 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt(sys_prefix(256), 1, 200);
    h.run(a, {}, 0);
    const auto pk = t.park(a, 416, {256, 600}, 1, 0, 0);
    EXPECT(pk.node > 0 && pk.state != nullptr && t.tier(pk.node) == 2 && t.match(a).len == 416);
    EXPECT(t.states() == 1 && t.audit().ok());
    const auto again = t.park(a, 416, {256}, 2, 0, 0);
    EXPECT(again.node == pk.node && again.state == nullptr && t.states() == 1);
    // A middle rung below it is tier 4 (an end lies beneath it).
    EXPECT(t.add_state(node_at(t, a, 256), 3, K::Middle) != nullptr && t.tier(node_at(t, a, 256)) == 4);
    h.end_session();
    EXPECT(t.audit().ok());
  }
  // Reserved states: in the budget and the audit while held, attached to a node or released.
  {
    Paged h;
    PrefixKvTree t(3 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt({}, 1, 256);
    void* r1 = t.reserve_state(1, K::Candidate);
    void* r2 = t.reserve_state(1, K::Window);
    EXPECT(r1 && r2 && t.reserved() == 2 && t.bytes() == 2 * kState && t.audit().ok());
    h.run(a, {}, 0);
    t.insert(a, 256, {128, 256}, 1);
    EXPECT(t.attached() == 0 && t.attach_state(node_at(t, a, 128), r1, 1, K::Candidate) && t.attached() == 1);
    EXPECT(!t.attach_state(node_at(t, a, 128), r2, 1, K::Window));  // it has one: r2 is released
    EXPECT(t.reserved() == 0 && t.bytes() == kState && t.states() == 1);
    EXPECT(!t.attach_state(node_at(t, a, 128), r2, 1, K::Window));  // not reserved any more
    EXPECT(t.attached() == 1);  // only an attach that gave a node its state counts (Engine::kv_store_rungs_attached)
    void* r3 = t.reserve_state(2, K::End);
    t.release_reserved(r3);
    EXPECT(t.reserved() == 0 && t.bytes() == kState);
    EXPECT(t.add_state(node_at(t, a, 256), 2, K::End) != nullptr);
    t.set_kind(node_at(t, a, 128), K::Window);
    const auto rs = t.rungs(t.match(a));
    EXPECT(rs.size() == 2 && rs[0].pos == 128 && rs[0].kind == K::Window && rs[1].kind == K::End);
    // R4: a reserved buffer is never dropped for room (the budget holds two states and one reserve: the next reserve
    // drops a state at or below its tier, the next the other, the one after finds only reserved bytes and fails), and clear() takes back what is still held;
    // a stale attach or release after it is a no-op.
    void* r4 = t.reserve_state(3, K::Candidate);
    EXPECT(r4 && t.reserved() == 1 && t.bytes() == 3 * kState);
    void* r5 = t.reserve_state(3, K::End);
    EXPECT(r5 && t.reserved() == 2 && t.states() == 1 && t.bytes() == 3 * kState);
    void* r6 = t.reserve_state(3, K::End);
    void* r7 = r6 ? t.reserve_state(3, K::End) : nullptr;
    EXPECT(r6 && !r7 && t.reserved() == 3 && t.states() == 0 && t.bytes() == 3 * kState && t.audit().ok());
    t.release_reserved(r6);
    h.end_session();
    t.clear();
    EXPECT(t.reserved() == 0 && t.bytes() == 0 && t.states() == 0);
    t.release_reserved(r4);
    h.run(a, {}, 0);
    t.insert(a, 256, {128, 256}, 4);
    EXPECT(!t.attach_state(node_at(t, a, 128), r5, 4, K::Candidate) && t.states() == 0 && t.bytes() == 0);
    EXPECT(t.attached() == 1);
    EXPECT(t.add_state(node_at(t, a, 256), 4, K::End) != nullptr && t.bytes() == kState);
    h.end_session();
    EXPECT(t.audit().ok());
  }
  // Hits count other conversations only: a divergence below a node counts on it; the same prompt again (another
  // slot reattaching, a re-match) or an extension past a leaf does not; a split copies the count.
  {
    Paged h;
    PrefixKvTree t(16 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> base = sys_prefix(256);
    const std::vector<int> a = prompt(base, 1, 128);
    store(h, t, a, {256, 384}, {K::Middle, K::End}, 1);
    const int trunk = node_at(t, a, 256), leaf = node_at(t, a, 384);
    for (uint64_t e = 2; e < 6; ++e) {
      const auto m = t.match(a);
      EXPECT(!m.diverged);
      t.touch(m, e);
    }
    std::vector<int> longer = a;
    longer.push_back(-3);
    EXPECT(!t.match(longer).diverged);
    t.touch(t.match(longer), 6);
    EXPECT(t.hits(trunk) == 1 && t.hits(leaf) == 1 && !t.shared(trunk));
    // a park at the same end from another slot: no hit
    t.park(a, 384, {256}, 7, 0, 1);
    EXPECT(t.hits(trunk) == 1 && t.hits(leaf) == 1);
    const std::vector<int> b = prompt(base, 2, 64);
    const auto mb = t.match(b);
    EXPECT(mb.diverged && mb.len == 256);
    t.touch(mb, 8);
    EXPECT(t.hits(trunk) == 2 && t.shared(trunk) && t.tier(trunk) == 1 && t.hits(leaf) == 1);
    // inside a run: only the nodes it covers whole
    std::vector<int> c(a.begin(), a.begin() + 300);
    c.push_back(-9);
    const auto mc = t.match(c);
    EXPECT(mc.diverged && mc.len == 300);
    t.touch(mc, 9);
    EXPECT(t.hits(trunk) == 3 && t.hits(leaf) == 1);
    // a split at 128 inside the trunk: both halves keep its count
    std::vector<int> d(base.begin(), base.begin() + 128);
    for (int i = 0; i < 128; ++i) d.push_back(70000 + i);
    store(h, t, d, {128, 256}, {K::Middle, K::End}, 10);
    EXPECT(t.hits(node_at(t, a, 128)) == 3 && t.hits(node_at(t, a, 256)) == 3);
    EXPECT(t.audit().ok());
  }
  // Leaf classes and segment eviction: 3 a head segment (its nearest rung-holding ancestor is shared or the root),
  // 1 a tail segment, 4 a shared leaf; the segment goes with its stateless parents, the node left takes the stamp.
  {
    Paged h;
    PrefixKvTree t(16 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> base = sys_prefix(256);
    const std::vector<int> p1 = prompt(base, 1, 128), p2 = prompt(base, 2, 128);
    store(h, t, p1, {256, 384}, {K::Middle, K::End}, 1);
    store(h, t, p2, {384}, {K::End}, 2);
    const int trunk = node_at(t, p1, 256);
    t.touch(t.match(prompt(base, 3, 64)), 3);  // a third conversation diverges at 256
    const std::vector<int> q = prompt({}, 9, 256);
    store(h, t, q, {128, 256}, {K::Middle, K::End}, 4);
    EXPECT(t.leaf_class(node_at(t, p1, 384)) == 3 && t.leaf_class(node_at(t, p2, 384)) == 3);
    EXPECT(t.leaf_class(node_at(t, q, 256)) == 1 && t.leaf_class(trunk) == 0);
    EXPECT(t.evict_segment(1) && t.match(q).len == 128 && t.leaf_class(node_at(t, q, 128)) == 3);
    for (const auto& v : t.view())
      if (v.node == node_at(t, q, 128)) EXPECT(v.used == 4);
    EXPECT(t.evict_segment(3) && t.match(p1).len == 256 && t.match(p2).len == 384);  // p1's leaf, the older
    EXPECT(t.evict_segment(3, {node_at(t, q, 128)}) && t.match(p2).len == 256);
    EXPECT(t.leaf_class(trunk) == 4 && !t.evict_segment(3, {node_at(t, q, 128)}) && !t.evict_segment(1));
    EXPECT(t.evict_segment(4) && t.match(p1).len == 0);
    EXPECT(t.evict_lru_leaf() && t.match(q).len == 0 && t.nodes() == 0);
    EXPECT(t.audit().ok());
  }
  // R5: reclaim by class with `unmapped` (a page no session maps). A resident session's stored prompt, older than the
  // parked path, keeps its rungs: trimming it frees nothing. The parked path loses its tails (tail evictions, their
  // positions) before its head; a head is not a tail eviction. Once the resident session is gone (parked), its path
  // still has its segments and loses its tail first. A 32-position tail inside its parent's last page is taken too.
  {
    Paged h;
    PrefixKvTree t(16 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> r = prompt({}, 1, 384), p = prompt({}, 2, 384), x = prompt({}, 3, 320);
    h.run(r, {}, 0);
    t.insert(r, 384, {128, 256, 384}, 1);
    for (int c : {128, 256}) EXPECT(t.add_state(node_at(t, r, c), 1, K::Middle) != nullptr);
    EXPECT(t.add_state(node_at(t, r, 384), 1, K::End) != nullptr);
    std::vector<int> resident = h.table;  // the resident session keeps mapping its pages
    for (int pg : resident) h.pool.retain(pg);
    h.end_session();
    store(h, t, p, {128, 256, 384}, {K::Middle, K::Middle, K::End}, 2);
    store(h, t, x, {256, 288}, {K::Middle, K::End}, 3);
    auto unmapped = [&](int pg) { return std::find(resident.begin(), resident.end(), pg) == resident.end(); };
    EXPECT(t.leaf_class(node_at(t, r, 384)) == 1 && t.leaf_class(node_at(t, p, 384)) == 1);
    EXPECT(t.evict_segment(1, {}, unmapped) && t.match(p).len == 256 && t.match(r).len == 384);
    EXPECT(t.tail_evictions() == 1 && t.tail_evicted_tokens() == 128);
    EXPECT(t.evict_segment(1, {}, unmapped) && t.match(p).len == 128);
    EXPECT(t.evict_segment(1, {}, unmapped) && t.match(x).len == 256 && t.tail_evicted_tokens() == 128 + 128 + 32);
    EXPECT(!t.evict_segment(1, {}, unmapped) && t.match(r).len == 384 && t.rungs(t.match(r)).size() == 3);
    EXPECT(t.evict_segment(3, {}, unmapped) && t.match(p).len == 0 && t.tail_evictions() == 3);
    EXPECT(t.evict_segment(3, {}, unmapped) && t.match(x).len == 0 && !t.evict_segment(3, {}, unmapped));
    for (int pg : resident) h.pool.release(pg);  // the session leaves (parked: its path is already stored)
    resident.clear();
    EXPECT(t.evict_segment(1, {}, unmapped) && t.match(r).len == 256 && t.tail_evictions() == 4);
    EXPECT(t.audit().ok());
  }
  // A segment through a kept node is not cut below it: kept, nothing goes; unkept, the whole segment.
  {
    Paged h;
    PrefixKvTree t(4 * kState, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt({}, 1, 384);
    h.run(a, {}, 0);
    t.insert(a, 384, {256, 384}, 1);
    EXPECT(t.add_state(node_at(t, a, 384), 1, K::End) != nullptr);
    h.end_session();
    EXPECT(t.nodes() == 2 && t.audit().ok());
    EXPECT(!t.evict_segment(0, {node_at(t, a, 256)}) && t.nodes() == 2);
    EXPECT(t.evict_segment(0) && t.nodes() == 0 && t.audit().ok());
  }
  // R6: a parked conversation's drafter ring kept at its end rung (tier 6).
  namespace sp = ragon::session_park;
  {
    // The 27B drafter's ring (5 layers, 8224 positions, 8 KV heads of 128): 168.4 MB per parked conversation.
    const size_t rb = sp::ring_bytes(5, 8224, 8, 128);
    EXPECT(rb == 168427520 && rb > 168.4e6 * 0.99 && rb < 168.4e6 * 1.01);
    // Kept when it holds anything before the snap; a return of L' tokens uses it when it starts at or before L' - 2048
    // (the drafter window). A regenerate (the decode tail D dropped, one new token) does for D <= 8224 - 2048 - 32 + 1;
    // past that it resumes at the window rung. A return that keeps the tail and adds a turn always does.
    auto from = [](int snap, int tail) { return sp::ring_from(0, snap + tail, 8224, 32); };
    auto regenerate = [&](int snap, int tail) {
      return sp::ring_keeps(from(snap, tail), snap) && from(snap, tail) <= snap + 1 - 2048;
    };
    EXPECT(regenerate(10000, 6100) && regenerate(10000, 6145) && !regenerate(10000, 6146) && !regenerate(10000, 6200));
    EXPECT(regenerate(100000, 6100) && !regenerate(100000, 6200));
    EXPECT(from(10000, 6200) <= 10000 + 6200 + 100 - 2048);  // the tail kept plus a 100-token turn
    // The ring a prefill leaves starts at its prompt's window (L - 2048), above snap - 2048 (the snap is L aligned
    // down): still kept, and any return that extends the prompt reaches it.
    EXPECT(sp::ring_keeps(sp::ring_from(12345 - 2048, 12345 + 300, 8224, 32), 12288));
    EXPECT(sp::ring_from(12345 - 2048, 12345 + 300, 8224, 32) <= 12345 + 300 + 50 - 2048);
    EXPECT(sp::ring_keeps(0, 1500) && !sp::ring_keeps(1500, 1500) && !sp::ring_keeps(from(1000, 8200), 1000));
    EXPECT(sp::ring_from(5000, 9000, 8224, 32) == 5000 && sp::ring_from(0, 9000, 8224, 32) == 808);
  }
  auto park = [](Paged& h, PrefixKvTree& t, const std::vector<int>& p, int snap, uint64_t epoch) {
    h.run(p, {}, 0);
    sp::Left l;
    l.at = t.park(p, snap, {}, epoch, 0, 0);
    l.parked = l.at.node > 0;
    h.end_session();
    return l;
  };
  // Byte-exact round trip, the lookup a return makes (its drafter, the window it needs), tier-6-first drops, a ring
  // never taking a state's room, and a park that keeps no ring.
  {
    Paged h;
    const size_t kRing = 3 * kState + 8;
    PrefixKvTree t(10 * kState + 16, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt({}, 1, 320), b = prompt({}, 2, 320), c = prompt({}, 3, 320);
    const sp::Left la = park(h, t, a, 256, 1);
    EXPECT(la.parked && la.at.state);
    std::vector<unsigned char> ring(kRing);
    for (size_t i = 0; i < kRing; ++i) ring[i] = static_cast<unsigned char>(i * 131 + 7);
    EXPECT(sp::keep_ring(&t, la, 256, 0, 3, kRing, 1, [&](void* buf) { std::memcpy(buf, ring.data(), kRing); }));
    const PrefixKvTree::Ring got = t.ring(la.at.node);
    EXPECT(got.buf && got.drafter == 3 && got.from == 0 && std::memcmp(got.buf, ring.data(), kRing) == 0);
    EXPECT(t.rings() == 1 && t.bytes() == kState + kRing && t.audit().ok());
    std::vector<unsigned char> back(kRing);
    std::memcpy(back.data(), got.buf, kRing);  // the restore's copy
    EXPECT(back == ring);
    const void* st = nullptr;
    PrefixKvTree::Ring r;
    EXPECT(t.ring_state(t.match(a), 319, 3, 0, &st, &r) == 256 && st == la.at.state && r.buf == got.buf);
    EXPECT(t.ring_state(t.match(a), 319, 4, 0, &st, &r) == 0 && !r.buf && !st);  // another drafter's
    EXPECT(t.ring_state(t.match(a), 255, 3, 0, &st, &r) == 0);                   // the end rung past the limit
    const sp::Left lb = park(h, t, b, 256, 2);
    EXPECT(!sp::keep_ring(&t, lb, 256, 256, 3, kRing, 2, [](void*) {}));  // nothing before the snap
    EXPECT(sp::keep_ring(&t, lb, 256, 40, 3, kRing, 2, [](void*) {}));
    EXPECT(t.ring_state(t.match(b), 319, 3, 39, &st, &r) == 0 && t.ring_state(t.match(b), 319, 3, 40, &st, &r) == 256);
    EXPECT(t.rings() == 2 && t.bytes() == 2 * kState + 2 * kRing && t.audit().ok());
    // Two more states fill the arena; the next one drops a ring first, the least recently used (a's).
    for (int i = 0; i < 3; ++i) EXPECT(store(h, t, prompt({}, 10 + i, 128), {128}, {K::Middle}, 3 + i)[0] != nullptr);
    EXPECT(t.state_drops(6) == 1 && !t.ring(la.at.node).buf && t.ring(lb.at.node).buf && t.states() == 5);
    EXPECT(t.drop_log().back().tier == 6 && t.audit().ok());
    // c's ring takes b's room (rings drop only rings); with no ring left to drop, a park keeps no ring and no state
    // goes for one.
    const sp::Left lc = park(h, t, c, 256, 6);
    EXPECT(lc.parked && sp::keep_ring(&t, lc, 256, 0, 3, kRing, 6, [](void*) {}));
    EXPECT(t.state_drops(6) == 2 && !t.ring(lb.at.node).buf && t.rings() == 1);
    EXPECT(store(h, t, prompt({}, 20, 128), {128}, {K::Middle}, 7)[0] != nullptr && t.rings() == 1);
    EXPECT(store(h, t, prompt({}, 21, 128), {128}, {K::Middle}, 8)[0] != nullptr && t.rings() == 0);
    const int before = t.states();
    const sp::Left ld = park(h, t, prompt({}, 4, 320), 256, 9);
    EXPECT(ld.parked && t.states() == before + 1);
    EXPECT(!sp::keep_ring(&t, ld, 256, 0, 3, kRing, 9, [](void*) {}) && t.states() == before + 1);
    EXPECT(t.state_drops(6) == 3 && t.audit().ok());
  }
  // The ring stays with its end rung: through a split above it; dropped with the end rung's kind, its state or node.
  {
    Paged h;
    PrefixKvTree t(1 << 20, 0, kState, h.ops());
    t.set_auto(true);
    const std::vector<int> a = prompt({}, 1, 320), b = prompt(std::vector<int>(a.begin(), a.begin() + 128), 2, 320);
    const sp::Left la = park(h, t, a, 256, 1);
    EXPECT(sp::keep_ring(&t, la, 256, 0, 1, 100, 1, [](void* p) { std::memset(p, 7, 100); }));
    EXPECT(store(h, t, std::vector<int>(b.begin(), b.begin() + 256), {256}, {K::Middle}, 2)[0]);  // splits a's run
    const int end = node_at(t, a, 256);
    EXPECT(end > 0 && t.ring(end).buf && static_cast<const unsigned char*>(t.ring(end).buf)[99] == 7);
    EXPECT(node_at(t, a, 128) > 0 && !t.ring(node_at(t, a, 128)).buf && t.audit().ok());
    t.set_kind(end, K::Window);
    EXPECT(t.rings() == 0 && t.bytes() == 2 * kState && t.audit().ok());
    const sp::Left la2 = park(h, t, a, 256, 3);  // the end rung again (a rung there already)
    EXPECT(la2.parked && la2.at.node == end && sp::keep_ring(&t, la2, 256, 0, 1, 100, 3, [](void*) {}));
    EXPECT(!sp::keep_ring(&t, la2, 256, 0, 1, 100, 3, [](void*) {}));  // one ring per end rung
    while (t.nodes() > 0 && t.evict_lru_leaf()) {
    }
    EXPECT(t.rings() == 0 && t.bytes() == 0 && t.audit().ok());
    const sp::Left la3 = park(h, t, a, 256, 4);
    EXPECT(sp::keep_ring(&t, la3, 256, 0, 1, 100, 4, [](void*) {}));
    t.clear();
    EXPECT(t.rings() == 0 && t.bytes() == 0 && t.audit().ok());
  }
  // The default arena in MB (4096, states of 157, rings of 168): 26 states fill it; a ring sits only in the room
  // fewer states leave (25 states and one ring: 4093), and the 26th state drops it.
  {
    Paged h;
    PrefixKvTree t(4096, 0, 157, h.ops());
    t.set_auto(true);
    for (int i = 0; i < 24; ++i) EXPECT(store(h, t, prompt({}, 100 + i, 64), {64}, {K::Middle}, 1 + i)[0] != nullptr);
    const sp::Left la = park(h, t, prompt({}, 1, 128), 64, 30);
    EXPECT(la.parked && sp::keep_ring(&t, la, 64, 0, 0, 168, 30, [](void*) {}) && t.bytes() == 25 * 157 + 168);
    EXPECT(store(h, t, prompt({}, 200, 64), {64}, {K::Middle}, 31)[0] != nullptr);
    EXPECT(t.states() == 26 && t.rings() == 0 && t.state_drops(6) == 1 && t.bytes() == 26 * 157);
    const sp::Left lb = park(h, t, prompt({}, 2, 128), 64, 32);
    EXPECT(lb.parked && !sp::keep_ring(&t, lb, 64, 0, 0, 168, 32, [](void*) {}) && t.states() == 26);
    EXPECT(t.audit().ok());
  }
}

}  // namespace

int main() {
  std::vector<int> sys;
  for (int i = 0; i < 100; ++i) sys.push_back(i);
  {
    Host h;
    ragon::PrefixKvTree t(1 << 20, kTok, kState, h.ops());
    // A: the shared 100 tokens, then its own 50; stored to 120 with a cut at 100.
    const std::vector<int> a = prompt(sys, 1, 50);
    h.session = a;
    auto want = t.insert(a, 120, {100, 120}, 1);
    EXPECT(want.size() == 2 && want[0].second == 100 && want[1].second == 120);
    for (auto [node, pos] : want) EXPECT(t.add_state(node, 1) != nullptr);
    EXPECT(t.nodes() == 2 && t.states() == 2 && t.buffers() == 1);
    EXPECT(t.bytes() == 120 * kTok + 2 * kState);
    // B shares the 100 and diverges: it matches 100, resumes from the state at 100, and its restore reads A's KV.
    const std::vector<int> b = prompt(sys, 2, 60);
    auto m = t.match(b);
    EXPECT(m.len == 100);
    const void* st = nullptr;
    EXPECT(t.best_state(m, 1 << 30, &st) == 100 && st != nullptr);
    EXPECT(t.best_state(m, 99, &st) == 0);  // the limit (the drafter's window) keeps it out
    EXPECT(restored(t, m, 100) == std::vector<int>(sys.begin(), sys.end()));
    // B stored to 130 with a cut at 90 (inside A's run: a split) and 100.
    h.session = b;
    want = t.insert(b, 130, {90, 100}, 2);
    EXPECT(want.size() == 1 && want[0].second == 90);
    EXPECT(t.buffers() == 2 && t.nodes() == 4);  // [0,90) [90,100) [100,120) and B's [100,130)
    m = t.match(b);
    EXPECT(m.len == 130);
    const std::vector<int> rb = restored(t, m, 130);
    EXPECT(std::vector<int>(rb.begin(), rb.end()) == std::vector<int>(b.begin(), b.begin() + 130));
    // A again: still all there, its state at 120 the deepest.
    m = t.match(a);
    EXPECT(m.len == 120 && t.best_state(m, 1 << 30, &st) == 120);
    EXPECT(restored(t, m, 120) == std::vector<int>(a.begin(), a.begin() + 120));
    // A match that ends inside a run: C shares 110 tokens of A.
    std::vector<int> c(a.begin(), a.begin() + 110);
    c.push_back(-7);
    m = t.match(c);
    EXPECT(m.len == 110 && t.best_state(m, 1 << 30, &st) == 100);
    h.session = c;
    want = t.insert(c, 111, {110}, 3);  // the split at 110 and one new token
    EXPECT(want.size() == 1 && want[0].second == 110);
    m = t.match(c);
    EXPECT(m.len == 111 && restored(t, m, 111) == c);
    EXPECT(restored(t, t.match(a), 120) == std::vector<int>(a.begin(), a.begin() + 120));
  }
  {
    // The budget: three branches of 50 tokens each beyond a shared 100, room for the trunk and two branches.
    Host h;
    const size_t budget = (100 + 50 + 50) * kTok + 0;
    ragon::PrefixKvTree t(budget, kTok, kState, h.ops());
    std::vector<std::vector<int>> p;
    for (int k = 0; k < 3; ++k) p.push_back(prompt(sys, 10 + k, 60));
    h.session = p[0];
    t.insert(p[0], 150, {100}, 1);
    h.session = p[1];
    t.insert(p[1], 150, {100}, 2);
    EXPECT(t.bytes() == budget);
    EXPECT(t.match(p[0]).len == 150 && t.match(p[1]).len == 150);
    // p[0] used again (a lookup stamps it), then p[2] needs room: p[1]'s leaf goes, the trunk (shared) stays.
    t.touch(t.match(p[0]), 3);
    h.session = p[2];
    t.insert(p[2], 150, {100}, 4);
    EXPECT(t.match(p[2]).len == 150 && t.match(p[0]).len == 150 && t.match(p[1]).len == 100);
    EXPECT(t.bytes() <= budget);
    // Nothing stamped by the current prefill is evicted: a fourth branch stamped with everything else at epoch 9.
    t.touch(t.match(p[0]), 9);
    t.touch(t.match(p[2]), 9);
    auto p3 = prompt(sys, 20, 60);
    h.session = p3;
    t.insert(p3, 150, {100}, 9);
    EXPECT(t.match(p3).len == 100);  // no room: it keeps the shared trunk only
    EXPECT(t.match(p[0]).len == 150 && t.match(p[2]).len == 150);
    // States count in the budget too: none fits now.
    EXPECT(t.add_state(1, 9) == nullptr || t.bytes() <= budget);
    // A buffer goes only with its last node: p[0]'s run is one buffer split by the trunk's cut at 100 (the trunk
    // node holds positions [0,100) of the same buffer), so evicting p[0]'s leaf keeps the buffer.
    const size_t before = h.live.size();
    t.touch(t.match(p[2]), 10);
    h.session = prompt(sys, 30, 60);
    t.insert(h.session, 150, {100}, 11);  // evicts p[0]'s leaf (oldest unstamped), the trunk's buffer stays
    EXPECT(t.match(sys).len == 100);
    EXPECT(h.live.size() <= before + 1);
  }
  {
    // The arena: first fit, alignment, merging on release, refusal when no range is large enough.
    ragon::ArenaAlloc a(100, 10);
    size_t x, y, z, w;
    EXPECT(a.alloc(25, &x) && x == 0);  // 30 with the alignment
    EXPECT(a.alloc(30, &y) && y == 30);
    EXPECT(a.alloc(40, &z) && z == 60);
    EXPECT(!a.alloc(10, &w));           // full
    a.release(y);
    EXPECT(!a.alloc(40, &w));           // 30 free in one piece
    a.release(x);                       // merges with y's range: 60 from 0
    EXPECT(a.alloc(60, &w) && w == 0);
    a.release(w);
    a.release(z);
    EXPECT(a.in_use() == 0 && a.alloc(100, &w) && w == 0);
  }
  paged_tests();
  auto_tests();
  std::printf(failures ? "prefix kv tests: %d FAILED\n" : "all prefix kv tests passed\n", failures);
  return failures ? 1 : 0;
}
