#include "core/kv_pool.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace ragon {

template <int PT>
KvPoolOf<PT>::KvPoolOf(int pages) : refs_(std::max(pages, 1), 0) {
  // Handed out from the back: the lowest ids first.
  for (int p = pages - 1; p >= 1; --p) free_.push_back(p);
}

template <int PT>
int KvPoolOf<PT>::take() {
  if (free_.empty()) throw std::logic_error("KvPool: no free page (needed() was not checked)");
  const int p = free_.back();
  free_.pop_back();
  refs_[p] = 1;
  return p;
}

namespace {
// The references `gone` lists, per page.
std::unordered_map<int, int> listed_refs(const std::vector<const std::vector<int>*>* gone) {
  std::unordered_map<int, int> listed;
  if (gone)
    for (const std::vector<int>* r : *gone)
      if (r)
        for (int p : *r)
          if (p > 0) ++listed[p];
  return listed;
}
}  // namespace

template <int PT>
int KvPoolOf<PT>::needed(const std::vector<int>& table, int from, int to, const Refs* gone) const {
  const std::unordered_map<int, int> listed = listed_refs(gone);
  auto refs = [&](int p) {
    const auto it = listed.find(p);
    return refs_[p] - (it == listed.end() ? 0 : it->second);
  };
  const int n = pages_for(to), w0 = index_of(from);
  int need = 0;
  for (int i = 0; i < n; ++i) {
    const int p = i < static_cast<int>(table.size()) ? table[i] : 0;
    if (p == 0 || (i >= w0 && from < to && refs(p) > 1)) ++need;
  }
  return need;
}

template <int PT>
int KvPoolOf<PT>::net_need(const std::vector<int>& table, int pages) {
  int need = 0;
  const int n = std::max(pages, static_cast<int>(table.size()));
  for (int i = 0; i < n; ++i) {
    const bool mapped = i < static_cast<int>(table.size()) && table[i] != 0;
    if (i < pages) need += !mapped;
    else need -= mapped;
  }
  return std::max(need, 0);
}

template <int PT>
bool KvPoolOf<PT>::ensure(std::vector<int>& table, int from, int to, std::vector<Copy>* copies) {
  if (from < 0 || to < from) throw std::invalid_argument("KvPool::ensure: bad range");
  if (needed(table, from, to) > free_pages()) return false;
  const int n = pages_for(to), w0 = index_of(from);
  if (static_cast<int>(table.size()) < n) table.resize(n, 0);
  for (int i = 0; i < n; ++i) {
    int& p = table[i];
    if (p == 0) {
      p = take();
    } else if (i >= w0 && from < to && refs_[p] > 1) {
      const int fresh = take();
      if (copies) copies->push_back({p, fresh});
      release(p);
      p = fresh;
    }
  }
  return true;
}

template <int PT>
void KvPoolOf<PT>::share(std::vector<int>& dst, const std::vector<int>& src, int n) {
  const int np = pages_for(n);
  if (np > static_cast<int>(src.size())) throw std::invalid_argument("KvPool::share: src does not hold [0, n)");
  if (static_cast<int>(dst.size()) < np) dst.resize(np, 0);
  for (int i = 0; i < np; ++i) {
    if (src[i] == 0) throw std::invalid_argument("KvPool::share: src has an unmapped page below n");
    if (dst[i] == src[i]) continue;
    retain(src[i]);
    if (dst[i] != 0) release(dst[i]);
    dst[i] = src[i];
  }
}

template <int PT>
void KvPoolOf<PT>::truncate(std::vector<int>& table, int n) {
  for (int i = pages_for(std::max(n, 0)); i < static_cast<int>(table.size()); ++i)
    if (table[i] != 0) {
      release(table[i]);
      table[i] = 0;
    }
}

template <int PT>
void KvPoolOf<PT>::unshare(std::vector<int>& table, int n) {
  for (int i = pages_for(std::max(n, 0)); i < static_cast<int>(table.size()); ++i)
    if (table[i] != 0 && refs_[table[i]] > 1) {
      release(table[i]);
      table[i] = 0;
    }
}

template <int PT>
int KvPoolOf<PT>::resume_need(const std::vector<int>& table, int reuse, int pages, const std::vector<int>* donor,
                        const Refs* gone) const {
  // The sequence of calls replayed on a copy of the table, with the reference changes it makes kept aside (the
  // references `gone` lists released before it).
  std::unordered_map<int, int> delta = listed_refs(gone);
  for (auto& [p, k] : delta) k = -k;
  auto refs = [&](int p) {
    const auto it = delta.find(p);
    return refs_.at(p) + (it == delta.end() ? 0 : it->second);
  };
  int take = 0, freed = 0;
  auto drop = [&](int p) {
    if (refs(p) == 1) ++freed;
    --delta[p];
  };
  std::vector<int> t = table;
  const int pr = pages_for(std::max(reuse, 0));
  if (donor) {  // share()
    if (pr > static_cast<int>(donor->size())) throw std::invalid_argument("KvPool::resume_need: donor does not hold [0, reuse)");
    if (static_cast<int>(t.size()) < pr) t.resize(pr, 0);
    for (int i = 0; i < pr; ++i) {
      const int q = (*donor)[i];
      if (q == 0) throw std::invalid_argument("KvPool::resume_need: donor has an unmapped page below reuse");
      if (t[i] == q) continue;
      ++delta[q];
      if (t[i] != 0) drop(t[i]);
      t[i] = q;
    }
  }
  for (int i = pages; i < static_cast<int>(t.size()); ++i)  // truncate()
    if (t[i] != 0) {
      drop(t[i]);
      t[i] = 0;
    }
  for (int i = pr; i < static_cast<int>(t.size()); ++i)  // unshare()
    if (t[i] != 0 && refs(t[i]) > 1) {
      drop(t[i]);
      t[i] = 0;
    }
  const int w0 = index_of(std::max(reuse, 0));
  for (int i = 0; i < pages; ++i) {  // ensure(reuse, end), end past reuse
    const int p = i < static_cast<int>(t.size()) ? t[i] : 0;
    if (p == 0) {
      ++take;
    } else if (i >= w0 && refs(p) > 1) {
      ++take;
      drop(p);
    }
  }
  return std::max(take - freed, 0);
}

template <int PT>
int KvPoolOf<PT>::reclaimable(const Refs& refs) const {
  const std::unordered_map<int, int> listed = listed_refs(&refs);
  int n = 0;
  for (const auto& [p, k] : listed) n += k >= refs_.at(p);
  return n;
}

template <int PT>
void KvPoolOf<PT>::retain(int page) {
  if (page <= 0 || page >= static_cast<int>(refs_.size()) || refs_[page] <= 0)
    throw std::logic_error("KvPool::retain: not a live page");
  ++refs_[page];
}

template <int PT>
void KvPoolOf<PT>::release(int page) {
  if (page <= 0 || page >= static_cast<int>(refs_.size()) || refs_[page] <= 0)
    throw std::logic_error("KvPool::release: not a live page");
  if (--refs_[page] == 0) pending_.push_back({page, open_});
}

template <int PT>
void KvPoolOf<PT>::complete(uint64_t serial) {
  uint64_t seen = done_.load(std::memory_order_relaxed);
  while (seen < serial && !done_.compare_exchange_weak(seen, serial, std::memory_order_release)) {
  }
}

template <int PT>
void KvPoolOf<PT>::retire() {
  const uint64_t done = tracked_ ? done_.load(std::memory_order_acquire) : UINT64_MAX;
  std::vector<Pending> held;
  for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
    if (it->stamp <= done) free_.push_back(it->page);
    else held.push_back(*it);
  }
  pending_.assign(held.rbegin(), held.rend());
}

template class KvPoolOf<64>;
template class KvPoolOf<128>;

}  // namespace ragon
