// The prefix KV store's tree (prefix_kv.hpp).
#include "core/prefix_kv.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace ragon {

ArenaAlloc::ArenaAlloc(size_t size, size_t align) : size_(size - size % align), align_(align) {
  if (size_ > 0) free_[0] = size_;
}

bool ArenaAlloc::alloc(size_t bytes, size_t* offset, bool from_end) {
  if (bytes == 0 || bytes > size_) return false;
  bytes = (bytes - 1) / align_ * align_ + align_;
  const auto fits = [bytes](const auto& range) { return range.second >= bytes; };
  auto it = free_.end();
  if (from_end) {
    auto high = std::find_if(free_.rbegin(), free_.rend(), fits);
    if (high != free_.rend()) it = std::prev(high.base());
  } else {
    it = std::find_if(free_.begin(), free_.end(), fits);
  }
  if (it == free_.end()) return false;
  const size_t at = it->first + (from_end ? it->second - bytes : 0);
  if (it->second == bytes) {
    used_.insert(free_.extract(it));
  } else {
    used_.emplace(at, bytes);  // allocate before changing the free range
    auto rest = free_.extract(it);
    if (!from_end) rest.key() += bytes;
    rest.mapped() -= bytes;
    free_.insert(std::move(rest));
  }
  in_use_ += bytes;
  *offset = at;
  return true;
}

void ArenaAlloc::release(size_t offset) noexcept {
  auto range = used_.extract(offset);
  if (range.empty()) return;
  const size_t at = range.key();
  size_t len = range.mapped();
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
  range.mapped() = len;
  free_.insert(std::move(range));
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
    if (b.ptr) ops_.release(b.ptr);
  nodes_.resize(1);
  nodes_[0] = Node{};
  nodes_[0].live = true;
  bufs_.clear();
  free_nodes_.clear();
  free_bufs_.clear();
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
    if (c.buf < 0) continue;  // no per-position bytes: nothing to copy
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
      bytes_ -= b.bytes;
      b = Buffer{};
      free_bufs_.push_back(n.buf);
    }
  }
  n = Node{};
  free_nodes_.push_back(leaf);
}

bool PrefixKvTree::make_room(size_t need, uint64_t epoch) {
  while (need > budget_ - bytes_) {
    if (!evict_older(epoch)) return false;
  }
  return true;
}

bool PrefixKvTree::evict_older(uint64_t epoch) {
  int victim = -1;
  for (size_t i = 1; i < nodes_.size(); ++i) {
    const Node& n = nodes_[i];
    if (!n.live || !n.kids.empty() || n.used >= epoch) continue;
    if (victim < 0 || n.used < nodes_[victim].used) victim = static_cast<int>(i);
  }
  if (victim < 0) return false;
  evict(victim);
  return true;
}

void* PrefixKvTree::allocate(size_t bytes, uint64_t epoch, bool state) {
  const auto& alloc = state && ops_.alloc_state ? ops_.alloc_state : ops_.alloc;
  void* p = alloc(bytes);
  // A fixed arena needs a contiguous range even when the byte budget has room.
  while (!p && ops_.alloc_state && evict_older(epoch)) p = alloc(bytes);
  return p;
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
                                                      const std::vector<int>& cuts, uint64_t epoch, uint64_t scope) {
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
      std::vector<int> held = ops_.hold(start, e);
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
    void* p = bytes ? allocate(bytes, epoch, false) : nullptr;
    if (p || bytes == 0) {
      int buf = -1;  // no per-position bytes: the runs hold no buffer
      if (p) {
        try {
          ops_.store(p, m.len, q - m.len, m.len, q);
          if (free_bufs_.empty()) bufs_.emplace_back();
        } catch (...) {
          ops_.release(p);
          throw;
        }
        if (free_bufs_.empty()) {
          buf = static_cast<int>(bufs_.size()) - 1;
        } else {
          buf = free_bufs_.back();
          free_bufs_.pop_back();
        }
        bufs_[buf] = {p, m.len, q - m.len, bytes, 0};
        bytes_ += bytes;
      }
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
        if (buf >= 0) bufs_[buf].refs += 1;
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

void* PrefixKvTree::add_state(int node, uint64_t epoch) { return add_state(node, epoch, nullptr); }

void* PrefixKvTree::add_state(int node, uint64_t epoch, const std::function<void(void*)>& fill) {
  if (node <= 0 || node >= static_cast<int>(nodes_.size()) || !nodes_[node].live || nodes_[node].state) return nullptr;
  if (!make_room(state_bytes_, epoch)) {
    drop_empty(node);
    return nullptr;
  }
  void* p = allocate(state_bytes_, epoch, true);
  if (!p) {
    drop_empty(node);
    return nullptr;
  }
  if (fill) {
    try {
      fill(p);
    } catch (...) {
      ops_.release(p);
      drop_empty(node);
      throw;
    }
  }
  nodes_[node].state = p;
  nodes_[node].used = std::max(nodes_[node].used, epoch);
  bytes_ += state_bytes_;
  return p;
}

void PrefixKvTree::drop_empty(int node) {
  while (node > 0 && nodes_[node].live && nodes_[node].kids.empty() && !nodes_[node].state && nodes_[node].buf < 0 &&
         nodes_[node].pages.empty()) {
    const int parent = nodes_[node].parent;
    evict(node);
    node = parent;
  }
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

}  // namespace ragon
