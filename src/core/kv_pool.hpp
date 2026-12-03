// P4b (specs/DREAMFERENCE_RAGON_ENGINE_BATCHING.md §5.3): the KV page pool's bookkeeping. The pool is one device
// allocation of fixed-size pages made at engine start; this class only decides which page holds what: a free list, a
// reference count per page, and the page tables of the holders (sessions, the prefix KV store), each a vector of page
// ids indexed by position / kKvPageTokens with 0 for "unmapped" (page 0 is never handed out: an address formed for a
// masked key lands there). The engine turns ids into device offsets and makes the copies this class asks for, so the
// whole policy is tested on the host (tests/kv_pool_tests.cpp).
//
// Rules that keep the KV exact:
//  - a page shared by more than one holder is never written: ensure() gives the writer a private copy first
//    (copy-on-write), and returns the copy for the engine to make before the write is launched;
//  - a released page is not handed out again until retire() (the step boundary, after every stream that could still
//    read it has joined): a reader on another stream never sees it rewritten.
// A backend that encodes ahead of the device (Metal: command buffers queued while the host plans the next step) names
// the buffers: track_buffers() once, seal() at every commit, complete(k) from the buffer's completion handler (any thread). A page released
// while buffer k was being encoded is handed out again only once buffer k has completed, never at a host step boundary.
// The GB10 engine uses none of them: retire() frees every release.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ragon {

// PageTokens: positions a page; 64 on GB10 (kernels::kKvPageTokens, the `KvPool` below), 128 on Metal (one page
// tensor serves two 64-key flash blocks there: 64-token pages cost +6.3 % of 32K prefill attention on an M2 Ultra).
template <int PageTokens>
class KvPoolOf {
 public:
  static constexpr int kPageTokens = PageTokens;
  struct Copy {
    int src, dst;  // a whole page, src into dst, before the write that needed it
  };

  // `pages` ids, 1 .. pages - 1 usable (id 0 reserved).
  explicit KvPoolOf(int pages);
  // Copies are what-if replays of the bookkeeping (tests): the completion mark is copied by value.
  KvPoolOf(const KvPoolOf& o)
      : refs_(o.refs_), free_(o.free_), pending_(o.pending_), tracked_(o.tracked_), open_(o.open_), done_(o.done_.load()) {}
  KvPoolOf& operator=(const KvPoolOf& o) {
    refs_ = o.refs_, free_ = o.free_, pending_ = o.pending_, tracked_ = o.tracked_, open_ = o.open_, done_.store(o.done_.load());
    return *this;
  }

  int capacity() const { return static_cast<int>(refs_.size()) - 1; }
  int free_pages() const { return static_cast<int>(free_.size()); }
  int pending_pages() const { return static_cast<int>(pending_.size()); }
  int refs(int page) const { return refs_.at(page); }

  // References listed by holder (each entry of each table one reference, 0 ignored).
  using Refs = std::vector<const std::vector<int>*>;

  static int index_of(int pos) { return pos / kPageTokens; }
  static int pages_for(int positions) { return (positions + kPageTokens - 1) / kPageTokens; }

  // The pages ensure(table, from, to) would take from the free list (new pages and copies). P4c: with `gone`, as if
  // the references it lists were released first (what a unit needs once the holders evicted for it are gone: a page
  // they shared with it is its own then, and is written without a copy).
  int needed(const std::vector<int>& table, int from, int to, const Refs* gone = nullptr) const;
  // What a holder that keeps its pages below index `pages` (rewriting them), maps the missing ones and gives back the
  // ones at or past it draws from the pool, net: the unmapped indices below `pages` less the mapped ones past it, at
  // least 0 (P4b: a new prompt in a session, Engine::kv_admit_need; no page is shared there).
  static int net_need(const std::vector<int>& table, int pages);
  // Before a pass writes positions [from, to) of the holder of `table` (from <= to): maps a page for every index below
  // pages_for(to) that has none, and gives every index the write touches whose page is shared a private copy (appended
  // to *copies). All or nothing: false, with nothing changed, when the free list is short (see needed()).
  bool ensure(std::vector<int>& table, int from, int to, std::vector<Copy>* copies);
  // `dst` maps the pages that hold src's positions [0, n) (a reference each), releasing what it mapped there before.
  // The last of them may be only partly inside [0, n): a later write by either holder copies it first.
  void share(std::vector<int>& dst, const std::vector<int>& src, int n);
  // Releases the pages wholly at or past position n (the holder keeps positions [0, n)).
  void truncate(std::vector<int>& table, int n);
  // P4c: drops the holder's shared pages (refs > 1) at page indices pages_for(n) and up, leaving those indices
  // unmapped: a pass that rewrites every position there maps fresh pages instead of copying pages it overwrites.
  void unshare(std::vector<int>& table, int n);
  // P4c: what a prefill draws from the free list, net, when it resumes at position `reuse` and maps every page index
  // below `pages` (Engine::begin_prefill, in this order): the holder maps `donor`'s pages for [0, reuse) instead of its
  // own when `donor` is given (another session's table, or the prefix KV store's pages for that run; share()), gives
  // back its pages at or past `pages` (truncate), drops its shared pages from pages_for(reuse) on (unshare), and
  // ensure(reuse, end) takes a page for every unmapped index and a private copy of the shared page `reuse` falls in.
  // Pages the holder's releases make free count as free (they are once retired); at least 0. Exact for that sequence.
  // With `gone`, as if the references it lists were released first (needed()).
  int resume_need(const std::vector<int>& table, int reuse, int pages, const std::vector<int>* donor,
                  const Refs* gone = nullptr) const;
  // P4c: the pages that become free once every reference listed in `refs` is released (each entry of each list one
  // reference, 0 ignored: a holder's table, or the prefix KV store's references): a page counts when every reference
  // to it is listed. What evicting those holders reclaims.
  int reclaimable(const Refs& refs) const;
  void retain(int page);
  void release(int page);
  // Switches retire() to the command-buffer rule below (before the first release).
  void track_buffers() { tracked_ = true; }
  // The command buffer being encoded is committed: returns its serial (1, 2, ...) and opens the next one.
  uint64_t seal() { return open_++; }
  uint64_t open_serial() const { return open_; }    // the serial the buffer being encoded will get
  uint64_t completed() const { return done_.load(); }  // the last serial complete() reported
  // Command buffer `serial` and every earlier one have finished on the device. Thread safe, the only member that is.
  void complete(uint64_t serial);
  // Pages released since the last call become free once the buffers that could read them have completed (all of
  // them, when seal() is never used: the GB10 step boundary).
  void retire();

 private:
  int take();
  std::vector<int> refs_;
  struct Pending {
    int page;
    uint64_t stamp;  // the serial of the command buffer open when the last reference went
  };
  std::vector<int> free_;
  std::vector<Pending> pending_;
  bool tracked_ = false;
  uint64_t open_ = 1;
  std::atomic<uint64_t> done_{0};
};

using KvPool = KvPoolOf<64>;
using KvPool128 = KvPoolOf<128>;

}  // namespace ragon
