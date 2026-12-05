#include "core/kv_pool.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace ragon {

KvPool::KvPool(int pages) : refs_(std::max(pages, 1), 0) {
  // Handed out from the back: the lowest ids first.
  for (int p = pages - 1; p >= 1; --p) free_.push_back(p);
}

int KvPool::take() {
  if (free_.empty()) throw std::logic_error("KvPool: no free page (needed() was not checked)");
  const int p = free_.back();
  free_.pop_back();
  refs_[p] = 1;
  return p;
}

namespace {
// The references `gone` lists, per page.
std::unordered_map<int, int> listed_refs(const KvPool::Refs* gone) {
  std::unordered_map<int, int> listed;
  if (gone)
    for (const std::vector<int>* r : *gone)
      if (r)
        for (int p : *r)
          if (p > 0) ++listed[p];
  return listed;
}
}  // namespace

int KvPool::needed(const std::vector<int>& table, int from, int to, const Refs* gone) const {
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

int KvPool::net_need(const std::vector<int>& table, int pages) {
  int need = 0;
  const int n = std::max(pages, static_cast<int>(table.size()));
  for (int i = 0; i < n; ++i) {
    const bool mapped = i < static_cast<int>(table.size()) && table[i] != 0;
    if (i < pages) need += !mapped;
    else need -= mapped;
  }
  return std::max(need, 0);
}

bool KvPool::ensure(std::vector<int>& table, int from, int to, std::vector<Copy>* copies) {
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

void KvPool::share(std::vector<int>& dst, const std::vector<int>& src, int n) {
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

void KvPool::truncate(std::vector<int>& table, int n) {
  for (int i = pages_for(std::max(n, 0)); i < static_cast<int>(table.size()); ++i)
    if (table[i] != 0) {
      release(table[i]);
      table[i] = 0;
    }
}

void KvPool::unshare(std::vector<int>& table, int n) {
  for (int i = pages_for(std::max(n, 0)); i < static_cast<int>(table.size()); ++i)
    if (table[i] != 0 && refs_[table[i]] > 1) {
      release(table[i]);
      table[i] = 0;
    }
}

int KvPool::resume_need(const std::vector<int>& table, std::initializer_list<Resume> steps, const Refs* gone) const {
  // Forecast on the destination's page table. A new private page has no external references, so its
  // physical id is immaterial even when the next step replaces it with a different donor's page.
  constexpr int fresh = -1;
  std::vector<int> mapped = table;
  std::unordered_map<int, int> delta = listed_refs(gone);
  for (auto& [p, k] : delta) k = -k;
  auto refs = [&](int p) {
    if (p == fresh) return 1;
    const auto it = delta.find(p);
    return refs_.at(p) + (it == delta.end() ? 0 : it->second);
  };
  int draw = 0, peak = 0;
  auto drop = [&](int p) {
    if (refs(p) == 1) --draw;
    if (p != fresh) --delta[p];
  };
  for (const Resume& step : steps) {
    if (step.reuse < 0 || step.end < step.reuse) throw std::invalid_argument("KvPool::resume_need: bad range");
    const int pages = pages_for(step.end);
    for (size_t i = pages; i < mapped.size(); ++i)
      if (mapped[i]) drop(mapped[i]);
    mapped.resize(pages, 0);
    if (step.donor) {
      for (int i = 0; i < pages_for(step.reuse); ++i) {
        const int q = step.donor->at(i);
        if (!q) throw std::invalid_argument("KvPool::resume_need: unmapped donor page");
        if (mapped[i] == q) continue;
        ++delta[q];
        if (mapped[i]) drop(mapped[i]);
        mapped[i] = q;
      }
    }
    // A shared page touched by the write is unshared or copied; both need one private page.
    for (int i = 0; i < pages; ++i) {
      int& p = mapped[i];
      const bool copy = p && step.reuse < step.end && i >= index_of(step.reuse) && refs(p) > 1;
      if (p && !copy) continue;
      if (p) drop(p);
      p = fresh;
      ++draw;
    }
    peak = std::max(peak, draw + step.reserve);
  }
  return peak;
}

int KvPool::reclaimable(const Refs& refs) const {
  const std::unordered_map<int, int> listed = listed_refs(&refs);
  int n = 0;
  for (const auto& [p, k] : listed) n += k >= refs_.at(p);
  return n;
}

void KvPool::retain(int page) {
  if (page <= 0 || page >= static_cast<int>(refs_.size()) || refs_[page] <= 0)
    throw std::logic_error("KvPool::retain: not a live page");
  ++refs_[page];
}

void KvPool::release(int page) {
  if (page <= 0 || page >= static_cast<int>(refs_.size()) || refs_[page] <= 0)
    throw std::logic_error("KvPool::release: not a live page");
  if (--refs_[page] == 0) pending_.push_back(page);
}

void KvPool::retire() {
  free_.insert(free_.end(), pending_.rbegin(), pending_.rend());
  pending_.clear();
}

}  // namespace ragon
