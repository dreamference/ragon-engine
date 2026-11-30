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
    if (n.live)
      for (int pg : n.pages) ops_.drop(pg);
  }
  for (Buffer& b : bufs_)
    if (b.refs > 0 && b.ptr) ops_.release(b.ptr);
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
    if (next < 0) break;
    const Node& c = nodes_[next];
    const int len = c.end - c.start;
    int j = 0;
    while (j < len && pos + j < L && c.tokens[j] == prompt[pos + j]) ++j;
    m.path.push_back(next);
    pos += j;
    if (j < len) break;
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
  for (int k : m.path) nodes_[k].used = std::max(nodes_[k].used, epoch);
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
  nb.used = a.used;
  nb.kids = std::move(a.kids);
  for (int k : nb.kids) nodes_[k].parent = b;
  a.tokens.resize(at - a.start);
  a.end = at;
  a.state = nullptr;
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
  touch(m, epoch);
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

void* PrefixKvTree::add_state(int node, uint64_t epoch, StateKind) {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || nodes_[node].state) return nullptr;
  if (!make_room(state_bytes_, epoch)) return nullptr;
  void* p = ops_.alloc(state_bytes_);
  if (!p) return nullptr;
  nodes_[node].state = p;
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

KvAudit PrefixKvTree::audit() const { return audit(AuditOptions{}); }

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
  const size_t want_bytes = static_cast<size_t>(live_states) * state_bytes_ + buffer_bytes;
  if (bytes_ != want_bytes)
    a.fail("tree: bytes " + std::to_string(bytes_) + ", the states and buffers held make " + std::to_string(want_bytes));
  if (bytes_ > budget_) a.fail("tree: bytes " + std::to_string(bytes_) + " over the budget " + std::to_string(budget_));
  return a;
}

}  // namespace ragon
