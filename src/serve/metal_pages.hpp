// The Metal server's session slots over the paged KV (eng-metal-paged S2), host only so that
// tests/metal_pages_tests.cpp runs the policy the server runs without a GPU: which slot a request runs in and where it
// resumes (eng-metal-sessions-1/2), what its admission takes from the pool, and what is evicted to make room
// (scratch/reports/eng-metal-paged-design.md sections 5-6). The model (backend/metal) binds the tables and moves the
// bytes; nothing here touches a buffer.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/kv_pool.hpp"
#include "serve/kv_policy.hpp"

namespace ragon::serve {

// A session slot: the sequence in the model's slot (prompt and the tokens fed after it), the positions of its
// snapshots (-1: none) and when each was used. `stale`: the slot's KV past its last snapshot was given back (reclaim,
// first tier), so its own state no longer continues `fed`: only a snapshot resumes it.
struct MetalSlot {
  std::vector<uint32_t> fed;
  std::vector<int> snap_pos;
  std::vector<long> snap_used;
  long used = 0;
  bool stale = false;
};

// Where a request runs: bs the slot whose sequence it reuses (-1: none), bk that slot's snapshot (-1: the slot's own
// sequence, extended), ts the slot it runs in (ts != bs: a fork into ts), reuse the positions kept.
struct SlotChoice {
  int bs = -1, bk = -1, ts = -1;
  size_t reuse = 0;
};

// The slot whose sequence the prompt extends, or the latest snapshot at or below the longest common prefix with any
// slot (restored in place, or into another slot: a fork), or a new sequence; the prompt always feeds at least one
// token. A slot another running request holds is never extended or taken: its rows below its kept prefix and its
// snapshots there stay valid, so it can still be the source of a fork. ts < 0: every slot is busy.
inline SlotChoice choose_slot(const std::vector<MetalSlot>& sl, const std::vector<char>& busy,
                              const std::vector<uint32_t>& ids) {
  SlotChoice c;
  for (size_t s = 0; s < sl.size(); ++s) {
    const std::vector<uint32_t>& f = sl[s].fed;
    size_t L = 0;
    const size_t lim = std::min(f.size(), ids.size() - 1);
    while (L < lim && f[L] == ids[L]) ++L;
    if (!busy[s] && !sl[s].stale && !f.empty() && L == f.size() && (L > c.reuse || (L == c.reuse && c.bk >= 0)))
      c.bs = int(s), c.bk = -1, c.reuse = L;
    for (size_t k = 0; k < sl[s].snap_pos.size(); ++k) {
      const int p = sl[s].snap_pos[k];
      if (p > 0 && size_t(p) <= L && size_t(p) > c.reuse) c.bs = int(s), c.bk = int(k), c.reuse = size_t(p);
    }
  }
  c.ts = c.bs;
  if (c.bs < 0 || c.bk >= 0) {  // a new sequence or a snapshot: an empty free slot, else the free one used longest ago
    c.ts = -1;
    for (size_t s = 0; s < sl.size() && c.ts < 0; ++s)
      if (!busy[s] && sl[s].fed.empty() &&
          std::all_of(sl[s].snap_pos.begin(), sl[s].snap_pos.end(), [](int p) { return p < 0; }))
        c.ts = int(s);
    if (c.ts < 0)
      for (size_t s = 0; s < sl.size(); ++s)
        if (!busy[s] && (c.ts < 0 || sl[s].used < sl[size_t(c.ts)].used)) c.ts = int(s);
  }
  return c;
}

// The last snapshot position of a slot (0: none): its KV below that position is what a later request can resume.
inline int last_snap(const MetalSlot& s) {
  int p = 0;
  for (int q : s.snap_pos) p = std::max(p, q);
  return p;
}

// The slots' pages: one table a slot (table(s)), all in one pool.
class SlotPages {
 public:
  using Pool = KvPool128;
  SlotPages(Pool& pool, std::function<std::vector<int>&(int)> table) : pool_(pool), table_(std::move(table)) {}

  // An admission maps the prompt and the first decode position; later decode pages are taken step by step.
  static int admit_pages(int prompt) { return Pool::pages_for(prompt + 1); }

  // What running a prompt of P positions in slot ts takes from the pool, net, when it keeps positions [0, reuse) of
  // slot donor (a fork: donor >= 0) or of its own sequence (donor < 0). With `gone`, as if the tables it lists were
  // given back first. KvPool::resume_need, for the calls admit() makes.
  int admit_need(int ts, int reuse, int P, int donor, const Pool::Refs* gone = nullptr) const {
    return pool_.resume_need(table_(ts), reuse, admit_pages(P), donor >= 0 ? &table_(donor) : nullptr, gone);
  }
  // Those calls: the donor's pages below reuse, the slot's pages past the prompt given back, its shared pages from
  // reuse on dropped (rewritten); the model's kv_room(reuse, P + 1) then maps the rest and copies the shared page
  // reuse falls in.
  void admit(int ts, int reuse, int P, int donor) {
    std::vector<int>& t = table_(ts);
    if (donor >= 0) pool_.share(t, table_(donor), reuse);
    pool_.truncate(t, admit_pages(P) * Pool::kPageTokens);
    pool_.unshare(t, reuse);
  }

  // Makes need(gone) pages free or pending (pending ones are free after the model's kv_drain) by evicting parked
  // slots: not busy, not listed in `keep`, least recently used first. First tier: the KV past each one's last snapshot
  // (positions a resume recomputes anyway: the snapshot is where the prompt ended); second: whole slots. Nothing is
  // evicted unless that makes enough. evicted(s, whole) reports each eviction (the server then forgets the slot's
  // sequence, or marks it stale). Returns need() <= free + pending at the end.
  bool reclaim(const std::function<int(const Pool::Refs*)>& need, const std::vector<MetalSlot>& sl,
               const std::vector<char>& busy, const std::vector<int>& keep,
               const std::function<void(int, bool)>& evicted) {
    std::vector<int> cand;
    for (size_t s = 0; s < sl.size(); ++s)
      if (!busy[s] && std::find(keep.begin(), keep.end(), int(s)) == keep.end() && holds(int(s))) cand.push_back(int(s));
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return sl[size_t(a)].used < sl[size_t(b)].used; });
    Pool::Refs refs;
    for (int s : cand) refs.push_back(&table_(s));
    const int reach = have() + pool_.reclaimable(refs), need_all = need(&refs);
    size_t i1 = 0, i2 = 0;
    KvEvictNext tail = [&] {
      for (; i1 < cand.size(); ++i1) {
        const int s = cand[i1], keep_pos = last_snap(sl[size_t(s)]);
        std::vector<int>& t = table_(s);
        bool past = false;
        for (size_t i = size_t(Pool::pages_for(keep_pos)); i < t.size() && !past; ++i) past = t[i] != 0;
        if (!past) continue;
        pool_.truncate(t, keep_pos);
        evicted(s, keep_pos == 0);
        ++i1;
        return true;
      }
      return false;
    };
    KvEvictNext whole = [&] {
      for (; i2 < cand.size(); ++i2) {
        const int s = cand[i2];
        if (!holds(s)) continue;
        pool_.truncate(table_(s), 0);
        evicted(s, true);
        ++i2;
        return true;
      }
      return false;
    };
    return kv_reclaim([&] { return need(nullptr); }, [&] { return have(); }, {tail, whole}, need_all, reach, {},
                      need_all, reach, false);
  }

  int have() const { return pool_.free_pages() + pool_.pending_pages(); }
  bool holds(int s) const {
    const std::vector<int>& t = table_(s);
    return std::any_of(t.begin(), t.end(), [](int p) { return p != 0; });
  }

 private:
  Pool& pool_;
  std::function<std::vector<int>&(int)> table_;
};

}  // namespace ragon::serve
