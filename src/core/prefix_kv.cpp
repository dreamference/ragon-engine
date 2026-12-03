// The prefix KV store's tree (prefix_kv.hpp).
#include "core/prefix_kv.hpp"

#include <algorithm>
#include <iterator>
#include <set>
#include <string>
#include <utility>

namespace ragon {

ArenaAlloc::ArenaAlloc(size_t size, size_t align) : size_(size - size % align), align_(align) {
  if (size_ > 0) free_[0] = size_;
}

bool ArenaAlloc::alloc(size_t bytes, size_t* offset) {
  bytes = (bytes + align_ - 1) / align_ * align_;
  for (auto it = free_.begin(); it != free_.end(); ++it)
    if (it->second >= bytes) {
      const size_t at = it->first, len = it->second;
      free_.erase(it);
      if (len > bytes) free_[at + bytes] = len - bytes;
      used_[at] = bytes;
      in_use_ += bytes;
      *offset = at;
      return true;
    }
  return false;
}

void ArenaAlloc::release(size_t offset) {
  auto u = used_.find(offset);
  if (u == used_.end()) return;
  size_t at = u->first, len = u->second;
  used_.erase(u);
  in_use_ -= len;
  auto next = free_.lower_bound(at);
  if (next != free_.end() && at + len == next->first) {
    len += next->second;
    next = free_.erase(next);
  }
  if (next != free_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == at) {
      prev->second += len;
      return;
    }
  }
  free_[at] = len;
}

PrefixKvTree::PrefixKvTree(size_t budget_bytes, size_t bytes_per_token, size_t state_bytes, Ops ops)
    : budget_(budget_bytes), per_token_(bytes_per_token), state_bytes_(state_bytes), ops_(std::move(ops)),
      paged_(static_cast<bool>(ops_.hold)) {
  nodes_.emplace_back();
  nodes_[0].live = true;
}

PrefixKvTree::~PrefixKvTree() { clear(); }

void PrefixKvTree::clear() {
  for (Node& n : nodes_) {
    if (n.live && n.state) ops_.release(n.state);
    if (n.live && n.ring) ops_.release(n.ring);
    if (n.live)
      for (int pg : n.pages) ops_.drop(pg);
  }
  for (Buffer& b : bufs_)
    if (b.refs > 0 && b.ptr) ops_.release(b.ptr);
  for (void* r : reserved_) ops_.release(r);
  reserved_.clear();
  nodes_.assign(1, Node{});
  nodes_[0].live = true;
  bufs_.clear();
  free_nodes_.clear();
  bytes_ = 0;
}

int PrefixKvTree::new_node() {
  if (!free_nodes_.empty()) {
    const int i = free_nodes_.back();
    free_nodes_.pop_back();
    nodes_[i] = Node{};
    nodes_[i].live = true;
    return i;
  }
  nodes_.emplace_back();
  nodes_.back().live = true;
  return static_cast<int>(nodes_.size()) - 1;
}

PrefixKvTree::Match PrefixKvTree::match(const std::vector<int>& prompt, uint64_t scope) const {
  Match m;
  int n = 0, pos = 0;
  const int L = static_cast<int>(prompt.size());
  while (pos < L) {
    int next = -1;
    for (int k : nodes_[n].kids)
      if (nodes_[k].tokens[0] == prompt[pos] && (n != 0 || nodes_[k].scope == scope)) {
        next = k;
        break;
      }
    if (next < 0) {
      // At a node end whose kids all differ: another conversation (past a leaf's end: an extension of its own).
      m.diverged = n != 0 && !nodes_[n].kids.empty();
      break;
    }
    const Node& c = nodes_[next];
    const int len = c.end - c.start;
    int j = 0;
    while (j < len && pos + j < L && c.tokens[j] == prompt[pos + j]) ++j;
    m.path.push_back(next);
    pos += j;
    if (j < len) {
      m.diverged = pos < L;  // a different token inside the run
      break;
    }
    n = next;
  }
  m.len = pos;
  return m;
}

int PrefixKvTree::best_state(const Match& m, int limit, const void** state) const {
  int best = 0;
  *state = nullptr;
  for (int k : m.path) {
    const Node& c = nodes_[k];
    if (c.end > m.len || c.end > limit) break;
    if (c.state) {
      best = c.end;
      *state = c.state;
    }
  }
  return best;
}

std::vector<PrefixKvTree::Segment> PrefixKvTree::segments(const Match& m, int n) const {
  std::vector<Segment> out;
  if (paged_) return out;
  for (int k : m.path) {
    const Node& c = nodes_[k];
    if (c.start >= n) break;
    const Buffer& b = bufs_[c.buf];
    const int to = std::min(c.end, n);
    if (!out.empty() && out.back().buf == b.ptr && out.back().to == c.start) out.back().to = to;  // one run, split
    else out.push_back({b.ptr, b.start, b.len, c.start, to});
  }
  return out;
}

std::vector<int> PrefixKvTree::pages(const Match& m, int n) const {
  const int count = KvPool::pages_for(n);
  std::vector<int> out(count, 0);
  // Path order is shallow to deep, so a deeper node's page overwrites a shallower one's at the index they share.
  for (int k : m.path) {
    const Node& c = nodes_[k];
    if (c.start >= n) break;
    const int first = KvPool::index_of(c.start);
    const int last = std::min(KvPool::index_of(c.end - 1), count - 1);
    for (int i = first; i <= last; ++i) out[i] = c.pages[i - first];
  }
  return out;
}

void PrefixKvTree::touch(const Match& m, uint64_t epoch) {
  for (int k : m.path) {
    nodes_[k].used = std::max(nodes_[k].used, epoch);
    if (auto_ && m.diverged && nodes_[k].end <= m.len) ++nodes_[k].hits;  // the nodes it covers whole
  }
}

int PrefixKvTree::split(int node, int at) {
  const int b = new_node();  // may move nodes_: index from here on
  Node& a = nodes_[node];
  Node& nb = nodes_[b];
  nb.parent = node;
  nb.start = at;
  nb.end = a.end;
  nb.tokens.assign(a.tokens.begin() + (at - a.start), a.tokens.end());
  nb.buf = a.buf;
  if (a.buf >= 0) bufs_[a.buf].refs += 1;
  if (paged_) {
    // The child takes the pages of [at, end); the parent keeps those of [start, at). A page straddling `at` is in
    // both, one more reference.
    const int first = KvPool::index_of(a.start);
    nb.pages.assign(a.pages.begin() + (KvPool::index_of(at) - first), a.pages.end());
    a.pages.resize(KvPool::index_of(at - 1) - first + 1);
    if (at % KvPool::kPageTokens != 0) ops_.retain(nb.pages.front());
  }
  nb.scope = a.scope;
  nb.state = a.state;
  nb.kind = a.kind;
  nb.ring = a.ring;  // R6: the ring belongs to the end rung, which stays at the run's end
  nb.ring_bytes = a.ring_bytes;
  nb.ring_drafter = a.ring_drafter;
  nb.ring_from = a.ring_from;
  nb.hits = a.hits;  // both halves were matched by whoever matched the run
  nb.used = a.used;
  nb.kids = std::move(a.kids);
  for (int k : nb.kids) nodes_[k].parent = b;
  a.tokens.resize(at - a.start);
  a.end = at;
  a.state = nullptr;
  a.kind = StateKind::Middle;
  a.ring = nullptr;
  a.ring_bytes = 0;
  a.kids = {b};
  return b;
}

void PrefixKvTree::evict(int leaf) {
  Node& n = nodes_[leaf];
  std::vector<int>& kids = nodes_[n.parent].kids;
  kids.erase(std::find(kids.begin(), kids.end(), leaf));
  if (n.state) {
    ops_.release(n.state);
    bytes_ -= state_bytes_;
  }
  drop_ring(leaf);
  for (int pg : n.pages) ops_.drop(pg);
  if (n.buf >= 0) {
    Buffer& b = bufs_[n.buf];
    if (--b.refs == 0) {
      ops_.release(b.ptr);
      b.ptr = nullptr;
      bytes_ -= b.bytes;
    }
  }
  n = Node{};
  free_nodes_.push_back(leaf);
}

bool PrefixKvTree::make_room(size_t need, uint64_t epoch) {
  while (bytes_ + need > budget_) {
    int victim = -1;
    for (size_t i = 1; i < nodes_.size(); ++i) {
      const Node& n = nodes_[i];
      if (!n.live || !n.kids.empty() || n.used >= epoch) continue;
      if (victim < 0 || n.used < nodes_[victim].used) victim = static_cast<int>(i);
    }
    if (victim < 0) return false;
    evict(victim);
  }
  return true;
}

bool PrefixKvTree::evict_lru_leaf(const std::vector<int>& keep) {
  if (auto_) return evict_segment(0, keep);
  int victim = -1;
  for (size_t i = 1; i < nodes_.size(); ++i) {
    const Node& n = nodes_[i];
    if (!n.live || !n.kids.empty() || std::find(keep.begin(), keep.end(), static_cast<int>(i)) != keep.end()) continue;
    if (victim < 0 || n.used < nodes_[victim].used) victim = static_cast<int>(i);
  }
  if (victim < 0) return false;
  evict(victim);
  return true;
}

std::vector<std::pair<int, int>> PrefixKvTree::insert(const std::vector<int>& prompt, int q,
                                                      const std::vector<int>& cuts, uint64_t epoch, uint64_t scope,
                                                      int session) {
  q = std::min(q, static_cast<int>(prompt.size()));
  if (auto_) {  // nothing past the last rung is held (class 0)
    int deepest = 0;
    for (int c : cuts)
      if (c <= q) deepest = std::max(deepest, c);
    q = deepest;
  }
  if (q <= 0) return {};
  const std::vector<int> head(prompt.begin(), prompt.begin() + q);
  Match m = match(head, scope);
  // A match that ends inside a run, and every cut inside a matched run, become node ends.
  if (!m.path.empty() && nodes_[m.path.back()].end > m.len) split(m.path.back(), m.len);
  for (int c : cuts) {
    if (c <= 0 || c >= m.len) continue;
    for (int k : match(head, scope).path)
      if (nodes_[k].start < c && c < nodes_[k].end) {
        split(k, c);
        break;
      }
  }
  m = match(head, scope);
  for (int k : m.path) nodes_[k].used = std::max(nodes_[k].used, epoch);  // a stamp, no hit (its branch shows it)
  if (paged_ && m.len < q) {
    // The KV stays in the session's pages: each new node holds those overlapping its run, nothing is charged.
    int parent = m.path.empty() ? 0 : m.path.back();
    std::vector<int> ends;
    for (int c : cuts)
      if (c > m.len && c < q) ends.push_back(c);
    ends.push_back(q);
    int start = m.len;
    for (int e : ends) {
      if (e <= start) continue;  // a repeated cut
      std::vector<int> held = ops_.hold(session, start, e);
      const size_t want = static_cast<size_t>(KvPool::index_of(e - 1) - KvPool::index_of(start) + 1);
      if (held.size() != want || std::find(held.begin(), held.end(), 0) != held.end()) {
        for (int pg : held)
          if (pg != 0) ops_.drop(pg);
        break;
      }
      const int k = new_node();
      Node& n = nodes_[k];
      n.parent = parent;
      n.start = start;
      n.end = e;
      n.tokens.assign(head.begin() + start, head.begin() + e);
      n.pages = std::move(held);
      n.scope = scope;
      n.used = epoch;
      nodes_[parent].kids.push_back(k);
      parent = k;
      start = e;
    }
    m = match(head, scope);
  } else if (m.len < q && make_room(static_cast<size_t>(q - m.len) * per_token_, epoch)) {
    const size_t bytes = static_cast<size_t>(q - m.len) * per_token_;
    if (void* p = ops_.alloc(bytes)) {
      ops_.store(p, m.len, q - m.len, m.len, q);
      bufs_.push_back({p, m.len, q - m.len, bytes, 0});
      const int buf = static_cast<int>(bufs_.size()) - 1;
      bytes_ += bytes;
      int parent = m.path.empty() ? 0 : m.path.back();
      std::vector<int> ends;
      for (int c : cuts)
        if (c > m.len && c < q) ends.push_back(c);
      ends.push_back(q);
      int start = m.len;
      for (int e : ends) {
        const int k = new_node();
        Node& n = nodes_[k];
        n.parent = parent;
        n.start = start;
        n.end = e;
        n.tokens.assign(head.begin() + start, head.begin() + e);
        n.buf = buf;
        n.scope = scope;
        n.used = epoch;
        bufs_[buf].refs += 1;
        nodes_[parent].kids.push_back(k);
        parent = k;
        start = e;
      }
      m = match(head, scope);
    }
  }
  std::vector<std::pair<int, int>> want;
  for (int c : cuts)
    for (int k : m.path)
      if (nodes_[k].end == c && c <= m.len) {
        if (!nodes_[k].state) want.push_back({k, c});
        break;
      }
  return want;
}

void* PrefixKvTree::add_state(int node, uint64_t epoch, StateKind kind) {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || nodes_[node].state) return nullptr;
  void* p = auto_ ? alloc_room(state_bytes_, epoch, tier_of(node, kind, end_below(node)))
                  : make_room(state_bytes_, epoch) ? ops_.alloc(state_bytes_) : nullptr;
  if (!p) return nullptr;
  nodes_[node].state = p;
  nodes_[node].kind = kind;
  nodes_[node].used = std::max(nodes_[node].used, epoch);
  bytes_ += state_bytes_;
  return p;
}

int PrefixKvTree::nodes() const {
  int n = 0;
  for (size_t i = 1; i < nodes_.size(); ++i) n += nodes_[i].live;
  return n;
}

int PrefixKvTree::states() const {
  int n = 0;
  for (size_t i = 1; i < nodes_.size(); ++i) n += nodes_[i].live && nodes_[i].state;
  return n;
}

int PrefixKvTree::pages_held() const {
  int n = 0;
  for (size_t i = 1; i < nodes_.size(); ++i)
    if (nodes_[i].live) n += static_cast<int>(nodes_[i].pages.size());
  return n;
}

std::vector<std::vector<int>> PrefixKvTree::page_lists(const std::vector<int>& skip) const {
  std::vector<std::vector<int>> out;
  for (size_t i = 1; i < nodes_.size(); ++i)
    if (nodes_[i].live && !nodes_[i].pages.empty() &&
        std::find(skip.begin(), skip.end(), static_cast<int>(i)) == skip.end())
      out.push_back(nodes_[i].pages);
  return out;
}

int PrefixKvTree::buffers() const {
  int n = 0;
  for (const Buffer& b : bufs_) n += b.refs > 0;
  return n;
}

KvAudit PrefixKvTree::audit() const {
  AuditOptions o;
  o.leaves_end_at_states = auto_;
  return audit(o);
}

KvAudit PrefixKvTree::audit(const AuditOptions& opts) const {
  KvAudit a;
  auto node = [](size_t i) { return "node " + std::to_string(i); };
  const size_t count = nodes_.size();
  if (count == 0 || !nodes_[0].live || nodes_[0].parent != -1 || nodes_[0].start != 0 || nodes_[0].end != 0 ||
      !nodes_[0].tokens.empty() || nodes_[0].state || !nodes_[0].pages.empty()) {
    a.fail("tree: the root is not a live, empty node");
    if (count == 0) return a;
  }
  // Each live node listed once, among its parent's kids only.
  std::vector<int> listed(count, 0);
  for (size_t i = 0; i < count; ++i) {
    if (!nodes_[i].live) continue;
    for (int k : nodes_[i].kids) {
      if (k <= 0 || static_cast<size_t>(k) >= count || !nodes_[k].live) {
        a.fail("tree: " + node(i) + " lists kid " + std::to_string(k) + ", not a live node");
        continue;
      }
      ++listed[k];
      if (nodes_[k].parent != static_cast<int>(i))
        a.fail("tree: " + node(k) + " is a kid of " + node(i) + " but names parent " + std::to_string(nodes_[k].parent));
    }
  }
  std::set<const void*> states;
  int live_states = 0;
  for (size_t i = 1; i < count; ++i) {
    const Node& n = nodes_[i];
    if (!n.live) continue;
    if (listed[i] != 1) a.fail("tree: " + node(i) + " is listed " + std::to_string(listed[i]) + " times as a kid");
    if (n.parent < 0 || static_cast<size_t>(n.parent) >= count || !nodes_[n.parent].live) {
      a.fail("tree: " + node(i) + " has no live parent");
      continue;
    }
    const Node& p = nodes_[n.parent];
    if (n.start != p.end || n.end <= n.start)
      a.fail("tree: " + node(i) + " runs [" + std::to_string(n.start) + ", " + std::to_string(n.end) + ") below a parent ending at " +
             std::to_string(p.end));
    if (static_cast<int>(n.tokens.size()) != n.end - n.start)
      a.fail("tree: " + node(i) + " holds " + std::to_string(n.tokens.size()) + " tokens for a run of " +
             std::to_string(n.end - n.start));
    // T4
    if (n.parent != 0 && n.scope != p.scope) a.fail("T4: " + node(i) + "'s scope differs from its parent's");
    // Pages or buffer.
    if (n.end > n.start) {
      if (paged_) {
        const size_t want = static_cast<size_t>(KvPool::index_of(n.end - 1) - KvPool::index_of(n.start) + 1);
        if (n.pages.size() != want)
          a.fail("tree: " + node(i) + " lists " + std::to_string(n.pages.size()) + " pages for " + std::to_string(want) +
                 " page indices");
        if (std::find(n.pages.begin(), n.pages.end(), 0) != n.pages.end()) a.fail("P5: " + node(i) + " lists page 0");
        if (n.buf != -1) a.fail("tree: paged " + node(i) + " names a buffer");
      } else {
        if (!n.pages.empty()) a.fail("tree: " + node(i) + " lists pages in buffer mode");
        if (n.buf < 0 || static_cast<size_t>(n.buf) >= bufs_.size()) {
          a.fail("tree: " + node(i) + " names no buffer");
        } else {
          const Buffer& b = bufs_[n.buf];
          if (!b.ptr || n.start < b.start || n.end > b.start + b.len)
            a.fail("tree: " + node(i) + "'s run lies outside its buffer");
        }
      }
    }
    // States: T1, T2.
    if (n.state) {
      ++live_states;
      if (!states.insert(n.state).second) a.fail("tree: " + node(i) + "'s state is held by another node too");
      if (opts.state_align > 0 && n.end % opts.state_align != 0)
        a.fail("T2: " + node(i) + " holds a state at " + std::to_string(n.end) + ", not a multiple of " +
               std::to_string(opts.state_align));
    }
    if (opts.leaves_end_at_states && n.kids.empty() && !n.state)
      a.fail("T1: leaf " + node(i) + " ends at " + std::to_string(n.end) + " without a state");
  }
  // Siblings start with different tokens (at the root, within a scope).
  for (size_t i = 0; i < count; ++i) {
    if (!nodes_[i].live) continue;
    const std::vector<int>& kids = nodes_[i].kids;
    for (size_t x = 0; x < kids.size(); ++x)
      for (size_t y = x + 1; y < kids.size(); ++y) {
        const int kx = kids[x], ky = kids[y];
        if (kx <= 0 || ky <= 0 || static_cast<size_t>(kx) >= count || static_cast<size_t>(ky) >= count) continue;
        const Node &nx = nodes_[kx], &ny = nodes_[ky];
        if (nx.tokens.empty() || ny.tokens.empty()) continue;
        if (nx.tokens[0] == ny.tokens[0] && (i != 0 || nx.scope == ny.scope))
          a.fail("tree: " + node(kx) + " and " + node(ky) + " under " + node(i) + " start with the same token");
      }
  }
  // Free nodes.
  std::vector<char> freed(count, 0);
  for (int f : free_nodes_) {
    if (f <= 0 || static_cast<size_t>(f) >= count) {
      a.fail("tree: the free list holds " + std::to_string(f));
      continue;
    }
    if (freed[f]) a.fail("tree: " + node(f) + " is on the free list twice");
    freed[f] = 1;
    const Node& n = nodes_[f];
    if (n.live || n.state || !n.pages.empty() || n.buf != -1 || !n.kids.empty())
      a.fail("tree: free " + node(f) + " is live or holds something");
  }
  for (size_t i = 1; i < count; ++i)
    if (!nodes_[i].live && !freed[i]) a.fail("tree: " + node(i) + " is neither live nor on the free list");
  // Buffers: refs count the live nodes on each.
  size_t buffer_bytes = 0;
  if (!paged_) {
    std::vector<int> on(bufs_.size(), 0);
    for (size_t i = 1; i < count; ++i)
      if (nodes_[i].live && nodes_[i].buf >= 0 && static_cast<size_t>(nodes_[i].buf) < bufs_.size()) ++on[nodes_[i].buf];
    for (size_t b = 0; b < bufs_.size(); ++b) {
      if (bufs_[b].refs != on[b])
        a.fail("tree: buffer " + std::to_string(b) + " has refs " + std::to_string(bufs_[b].refs) + ", " +
               std::to_string(on[b]) + " nodes on it");
      if (bufs_[b].refs > 0) buffer_bytes += bufs_[b].bytes;
      if (bufs_[b].refs == 0 && bufs_[b].ptr) a.fail("tree: buffer " + std::to_string(b) + " has no node but memory");
    }
  }
  for (const void* r : reserved_)
    if (!r || !states.insert(r).second) a.fail("tree: a reserved state buffer is null, held by a node or reserved twice");
  size_t ring_bytes = 0;  // R6: a ring sits at a live node's end rung
  for (size_t i = 1; i < count; ++i) {
    const Node& n = nodes_[i];
    if (!n.ring) continue;
    ring_bytes += n.ring_bytes;
    if (!n.live || !n.state || n.kind != StateKind::End || n.ring_bytes == 0 || !states.insert(n.ring).second)
      a.fail("tree: " + node(i) + " holds a ring without its end rung, of no size, or a buffer held twice");
  }
  const size_t want_bytes =
      (static_cast<size_t>(live_states) + reserved_.size()) * state_bytes_ + buffer_bytes + ring_bytes;
  if (bytes_ != want_bytes)
    a.fail("tree: bytes " + std::to_string(bytes_) + ", the states, reserved states, buffers and rings held make " +
           std::to_string(want_bytes));
  if (auto_ && !paged_) a.fail("tree: auto mode without pages");
  if (bytes_ > budget_) a.fail("tree: bytes " + std::to_string(bytes_) + " over the budget " + std::to_string(budget_));
  return a;
}

// ---- auto mode (R2) ----

void PrefixKvTree::set_auto(bool on) { auto_ = on && paged_; }

bool PrefixKvTree::shared(int node) const {
  const Node& n = nodes_[node];
  return n.kids.size() >= 2 || n.hits >= 2;
}

namespace {
int kind_floor(PrefixKvTree::StateKind kind) {
  switch (kind) {
    case PrefixKvTree::StateKind::End:
    case PrefixKvTree::StateKind::Window: return 2;
    case PrefixKvTree::StateKind::Candidate: return 3;
    default: return 5;
  }
}
}  // namespace

int PrefixKvTree::tier_of(int node, StateKind kind, bool has_end_below) const {
  if (shared(node)) return 1;
  if (kind != StateKind::Middle) return kind_floor(kind);
  return has_end_below ? 4 : 5;
}

bool PrefixKvTree::end_below(int node) const {
  std::vector<int> stack = {node};
  while (!stack.empty()) {
    const int k = stack.back();
    stack.pop_back();
    if (k != node && nodes_[k].state && nodes_[k].kind == StateKind::End) return true;
    for (int c : nodes_[k].kids) stack.push_back(c);
  }
  return false;
}

std::vector<int> PrefixKvTree::tiers() const {
  const size_t count = nodes_.size();
  std::vector<int> order;
  order.reserve(count);
  std::vector<int> stack = {0};
  while (!stack.empty()) {
    const int k = stack.back();
    stack.pop_back();
    order.push_back(k);
    for (int c : nodes_[k].kids) stack.push_back(c);
  }
  // below[k]: an end rung strictly below k; own[k]: k's own state is one.
  std::vector<char> below(count, 0);
  for (auto it = order.rbegin(); it != order.rend(); ++it)
    for (int c : nodes_[*it].kids)
      if (below[c] || (nodes_[c].state && nodes_[c].kind == StateKind::End)) below[*it] = 1;
  std::vector<int> t(count, 0);
  for (int k : order)
    if (k != 0 && nodes_[k].state) t[k] = tier_of(k, nodes_[k].kind, below[k]);
  return t;
}

int PrefixKvTree::tier(int node) const {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || !nodes_[node].state) return 0;
  return tier_of(node, nodes_[node].kind, end_below(node));
}

std::vector<int> PrefixKvTree::trim_chain(int leaf) const {
  std::vector<int> out = {leaf};
  for (int p = nodes_[leaf].parent; p > 0; p = nodes_[p].parent) {
    const Node& x = nodes_[p];
    if (x.state || x.kids.size() != 1) break;
    out.push_back(p);
  }
  return out;
}

int PrefixKvTree::trim_up(int leaf) {
  const std::vector<int> chain = trim_chain(leaf);
  uint64_t stamp = 0;
  int tokens = 0;
  for (int k : chain) {
    stamp = std::max(stamp, nodes_[k].used);
    tokens += nodes_[k].end - nodes_[k].start;
  }
  const int left = nodes_[chain.back()].parent;
  for (int k : chain) evict(k);  // leaf first: each is a leaf when its turn comes
  if (left > 0 && nodes_[left].kids.empty()) nodes_[left].used = std::max(nodes_[left].used, stamp);
  return tokens;
}

bool PrefixKvTree::make_room(size_t need, uint64_t epoch, int floor) {
  while (bytes_ + need > budget_)
    if (!drop_one(epoch, floor)) return false;
  return true;
}

bool PrefixKvTree::drop_one(uint64_t epoch, int floor) {
  const std::vector<int> t = tiers();
  int victim = -1, vt = 0;  // vt: the victim's tier (6: its ring)
  for (size_t i = 1; i < nodes_.size(); ++i) {
    const Node& x = nodes_[i];
    if (!x.live || x.used >= epoch) continue;
    int ti = 0;
    if (x.ring) ti = kTiers;  // a ring goes before any state
    else if (x.state && t[i] >= floor) ti = t[i];
    else continue;
    if (!x.ring && x.kids.empty()) {  // its drop trims: nothing the trim frees may belong to this prefill
      bool stamped = false;
      for (int k : trim_chain(static_cast<int>(i))) stamped = stamped || nodes_[k].used >= epoch;
      if (stamped) continue;
    }
    if (victim < 0 || ti > vt || (ti == vt && x.used < nodes_[victim].used)) {
      victim = static_cast<int>(i);
      vt = ti;
    }
  }
  if (victim < 0) return false;
  Node& v = nodes_[victim];
  if (drop_log_.size() >= 4096) drop_log_.erase(drop_log_.begin(), drop_log_.begin() + 2048);
  drop_log_.push_back({victim, v.end, vt, floor, v.used});
  ++drops_[vt - 1];
  if (vt == kTiers) {
    drop_ring(victim);
    return true;
  }
  ops_.release(v.state);
  v.state = nullptr;
  v.kind = StateKind::Middle;
  bytes_ -= state_bytes_;
  if (v.ring) {  // its end rung gone, its ring can serve no reattach
    drop_ring(victim);
    ++drops_[kTiers - 1];
  }
  if (v.kids.empty()) {  // T6: the leaf is trimmed back to its deepest rung in the same step (T1)
    tail_tokens_ += trim_up(victim);
    ++tail_evictions_;
  }
  return true;
}

void* PrefixKvTree::alloc_room(size_t bytes, uint64_t epoch, int floor) {
  // The arena holds states and rings of two sizes, so a free byte count can still leave no range long enough:
  // drop on in the same order until the allocation fits.
  if (!make_room(bytes, epoch, floor)) return nullptr;
  for (;;) {
    if (void* p = ops_.alloc(bytes)) return p;
    if (!drop_one(epoch, floor)) return nullptr;
  }
}

void PrefixKvTree::drop_ring(int node) {
  Node& n = nodes_[node];
  if (!n.ring) return;
  ops_.release(n.ring);
  bytes_ -= n.ring_bytes;
  n.ring = nullptr;
  n.ring_bytes = 0;
  n.ring_drafter = -1;
  n.ring_from = 0;
}

void* PrefixKvTree::add_ring(int node, size_t bytes, int drafter, int from, uint64_t epoch) {
  if (!auto_ || bytes == 0 || node <= 0 || node >= static_cast<int>(nodes_.size())) return nullptr;
  Node& n = nodes_[node];
  if (!n.live || !n.state || n.kind != StateKind::End || n.ring) return nullptr;
  // Stamped at `epoch` first: the drops that make its room never take its own end rung.
  n.used = std::max(n.used, epoch);
  void* p = alloc_room(bytes, epoch, kTiers);
  if (!p) return nullptr;
  Node& m = nodes_[node];
  m.ring = p;
  m.ring_bytes = bytes;
  m.ring_drafter = drafter;
  m.ring_from = from;
  bytes_ += bytes;
  return p;
}

PrefixKvTree::Ring PrefixKvTree::ring(int node) const {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || !nodes_[node].ring) return {};
  return {nodes_[node].ring, nodes_[node].ring_drafter, nodes_[node].ring_from};
}

int PrefixKvTree::ring_state(const Match& m, int limit, int drafter, int from_max, const void** state,
                             Ring* ring) const {
  int best = 0;
  *state = nullptr;
  *ring = {};
  for (int k : m.path) {
    const Node& c = nodes_[k];
    if (c.end > m.len || c.end > limit) break;
    if (c.state && c.kind == StateKind::End && c.ring && c.ring_drafter == drafter && c.ring_from <= from_max) {
      best = c.end;
      *state = c.state;
      *ring = {c.ring, c.ring_drafter, c.ring_from};
    }
  }
  return best;
}

int PrefixKvTree::rings() const {
  int r = 0;
  for (size_t i = 1; i < nodes_.size(); ++i) r += nodes_[i].live && nodes_[i].ring;
  return r;
}

void* PrefixKvTree::reserve_state(uint64_t epoch, StateKind kind) {
  if (!paged_) return nullptr;
  void* p = auto_ ? alloc_room(state_bytes_, epoch, kind_floor(kind))
                  : make_room(state_bytes_, epoch) ? ops_.alloc(state_bytes_) : nullptr;
  if (!p) return nullptr;
  reserved_.push_back(p);
  bytes_ += state_bytes_;
  return p;
}

bool PrefixKvTree::attach_state(int node, void* buf, uint64_t epoch, StateKind kind) {
  const auto it = std::find(reserved_.begin(), reserved_.end(), buf);
  if (!buf || it == reserved_.end()) return false;
  reserved_.erase(it);
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || nodes_[node].state) {
    ops_.release(buf);
    bytes_ -= state_bytes_;
    return false;
  }
  Node& n = nodes_[node];
  n.state = buf;
  n.kind = kind;
  n.used = std::max(n.used, epoch);
  ++attached_;
  return true;
}

void PrefixKvTree::release_reserved(void* buf) {
  const auto it = std::find(reserved_.begin(), reserved_.end(), buf);
  if (!buf || it == reserved_.end()) return;
  reserved_.erase(it);
  ops_.release(buf);
  bytes_ -= state_bytes_;
}

void PrefixKvTree::set_kind(int node, StateKind kind) {
  if (node > 0 && node < static_cast<int>(nodes_.size()) && nodes_[node].live && nodes_[node].state) {
    nodes_[node].kind = kind;
    if (kind != StateKind::End) drop_ring(node);  // a ring serves its end rung only
  }
}

std::vector<PrefixKvTree::Rung> PrefixKvTree::rungs(const Match& m) const {
  std::vector<Rung> out;
  for (int k : m.path)
    if (nodes_[k].state && nodes_[k].end <= m.len) out.push_back({k, nodes_[k].end, nodes_[k].kind});
  return out;
}

int PrefixKvTree::settle() {
  int tokens = 0;
  for (bool again = true; again;) {
    again = false;
    for (size_t i = 1; i < nodes_.size(); ++i)
      if (nodes_[i].live && nodes_[i].kids.empty() && !nodes_[i].state) {
        tokens += trim_up(static_cast<int>(i));
        again = true;
      }
  }
  return tokens;
}

PrefixKvTree::Parked PrefixKvTree::park(const std::vector<int>& history, int snap_pos, const std::vector<int>& cuts,
                                        uint64_t epoch, uint64_t scope, int session) {
  Parked out;
  snap_pos = std::min(snap_pos, static_cast<int>(history.size()));
  if (snap_pos <= 0) return out;
  std::vector<int> c;
  for (int x : cuts)
    if (x > 0 && x < snap_pos) c.push_back(x);
  c.push_back(snap_pos);
  std::sort(c.begin(), c.end());
  c.erase(std::unique(c.begin(), c.end()), c.end());
  insert(history, snap_pos, c, epoch, scope, session);
  const Match m = match(std::vector<int>(history.begin(), history.begin() + snap_pos), scope);
  int node = -1;
  if (m.len == snap_pos)
    for (int k : m.path)
      if (nodes_[k].end == snap_pos) node = k;
  if (node > 0) {
    if (nodes_[node].state) nodes_[node].kind = StateKind::End;  // a rung there already: it is the end rung
    else out.state = add_state(node, epoch, StateKind::End);
  }
  settle();
  if (node > 0 && nodes_[node].live && nodes_[node].end == snap_pos && nodes_[node].state) out.node = node;
  else out.state = nullptr;
  return out;
}

int PrefixKvTree::leaf_class(int node) const {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || !nodes_[node].kids.empty())
    return 0;
  if (shared(node)) return 4;
  for (int p = nodes_[node].parent; p > 0 && !shared(p); p = nodes_[p].parent)
    if (nodes_[p].state) return 1;
  return 3;
}

bool PrefixKvTree::evict_segment(int cls, const std::vector<int>& keep, const std::function<bool(int page)>& unmapped) {
  auto kept = [&](int k) { return std::find(keep.begin(), keep.end(), k) != keep.end(); };
  auto frees = [&](const std::vector<int>& chain) {
    if (!unmapped) return true;
    for (int k : chain)
      for (int pg : nodes_[k].pages)
        if (unmapped(pg)) return true;
    return false;
  };
  int victim = -1;
  for (size_t i = 1; i < nodes_.size(); ++i) {
    const Node& n = nodes_[i];
    if (!n.live || !n.kids.empty() || kept(static_cast<int>(i))) continue;
    if (cls != 0 && leaf_class(static_cast<int>(i)) != cls) continue;
    if (victim >= 0 && n.used >= nodes_[victim].used) continue;
    // A segment through a kept node is left whole: cut below it, the kept node would be a leaf without a state (T1).
    const std::vector<int> chain = trim_chain(static_cast<int>(i));
    if (std::any_of(chain.begin(), chain.end(), kept) || !frees(chain)) continue;
    victim = static_cast<int>(i);
  }
  if (victim < 0) return false;
  const bool tail = leaf_class(victim) == 1;
  const int tokens = trim_up(victim);
  if (tail) {
    ++tail_evictions_;
    tail_tokens_ += tokens;
  }
  return true;
}

std::vector<PrefixKvTree::View> PrefixKvTree::view() const {
  std::vector<View> out;
  for (size_t i = 1; i < nodes_.size(); ++i) {
    const Node& n = nodes_[i];
    if (!n.live) continue;
    out.push_back({static_cast<int>(i), n.parent, n.start, n.end, static_cast<int>(n.kids.size()), n.hits,
                   n.state != nullptr, n.kind, n.used, n.ring != nullptr});
  }
  return out;
}

}  // namespace ragon
