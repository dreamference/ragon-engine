// P4b (specs/DREAMFERENCE_RAGON_ENGINE_BATCHING.md §5.3, "A full pool"): what ragon-serve's scheduler does when a request
// wants KV pages, as arithmetic on page counts, so the policy is tested on the host (tests/kv_pool_tests.cpp) apart
// from the engine and the HTTP server.
//
//  1. Admission: a request's prompt pages plus two of growth (Engine::kv_admit_need) are taken when it is admitted, and
//     only while the running requests' reserve stays free besides (their next 512 tokens each, ragon-serve's
//     run_reserve); a request that does not fit waits in the queue, and one behind it goes ahead only when its own
//     admission adds at most kOvertakePages pages (a follow-up's append, a conversation up to 64K tokens), so a long
//     prompt waits for no later long prompt.
//     A prompt the whole pool could never hold is refused at once with the reason (HTTP 400,
//     context_length_exceeded); HTTP 503 stays the host-memory rule.
//  2. Reclaim, cheapest first: the prefix KV store's entries, then idle sessions, least recently used first, the
//     pool's need overriding --session-protect-seconds; an admission's own source (the store entries and the session
//     it resumes from) last, and only when the rest is not enough (kv_reclaim). P4c: pages are shared (between
//     sessions, and with the store), so what evicting frees is counted jointly (a page goes when its last holder
//     does) and the unit's need is planned again after each eviction. Nothing is evicted unless that makes enough
//     pages, except for an admission while nothing runs, whose prompt always fits once everything else is gone.
//  3. Decode growth: a running request's step that needs a page takes it from the reserve rule 1 keeps; past its
//     reserve it waits while the others run.
//  4. The last resort: when every running request waits for a page and nothing is pending or reclaimable, the request
//     admitted last is stopped with an error that says why (code kv_pool_exhausted; a stream ends with finish_reason
//     "error", never a silent "length") and its pages are freed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <vector>

namespace ragon::serve {

// The pool as the scheduler sees it, in pages: free now; released but free only once the streams that could read
// them have passed the release (the next step boundary); freed by evicting every idle session (no request running in
// it) and the prefix KV store's entries (P4c: counted jointly, a page shared by two of them counted once).
struct KvPoolView {
  int free = 0, pending = 0, idle = 0;
};

enum class KvVerdict {
  Go,       // the pages are free: admit, or step
  Retire,   // they will be after the deferred frees retire: wait a step (or synchronize when nothing runs)
  Reclaim,  // evicting store entries and idle sessions, least recently used first, makes enough: evict, then as Retire
  Wait,     // not even that: wait for a running request to end
};

inline KvVerdict kv_verdict(int need, const KvPoolView& v) {
  if (need <= v.free) return KvVerdict::Go;
  if (need <= v.free + v.pending) return KvVerdict::Retire;
  if (need <= v.free + v.pending + v.idle) return KvVerdict::Reclaim;
  return KvVerdict::Wait;
}

// The running requests' reserve (rule 1): a running request keeps room for its next kRunReserveTokens of output (fewer
// when its limit is nearer) and one verify block; an admission is planned as its own need plus the pages the running
// requests still have to map for that. 512 tokens: 8 pages a request, 64 of the default 8,192-page pool at --batch 8.
inline constexpr int kRunReserveTokens = 512;
// Rule 1: while a queued job waits for pages, a job behind it is admitted only when its admission adds at most this
// many pages (65,536 tokens: a follow-up's append, or a conversation of up to 64K tokens read again), so a long
// prompt is not overtaken by the long prompts behind it, and the short conversations' turns go on meanwhile. At 128
// pages (eng-paged-long-starve f123-r1) a 30K turn read again from the start waited behind a 180K prompt, its idle
// state was evicted for it, and the next turn read again too: 30K later turns 118 s at the median, 6.4 s before.
inline constexpr int kOvertakePages = 1024;
// Whether a queued job whose admission adds `need` pages may be admitted while a job ahead of it waits for pages.
inline bool kv_may_overtake(bool ahead_waits, int need) { return !ahead_waits || need <= kOvertakePages; }
inline int kv_reserve_tokens(int limit, int produced, int block) {
  return std::min(std::max(0, limit - produced), kRunReserveTokens) + block;
}

// Whether a request's next step drafts, which decides its price: every row the verify may write (16 at --draft-block
// 12), else one. A speculative turn whose drafter guard is off (Engine::drafter_off) takes a plain step, and priced as a
// verify it would wait, evict an idle session or be stopped for a page it never writes at 15 of a page's 64 positions.
inline bool kv_step_drafts(bool spec_turn, bool drafter_off) { return spec_turn && !drafter_off; }
// The price of an admission, a fork's included (rule 1): the pages it maps itself, planned again after each eviction,
// and the running requests' reserve, which it leaves free.
inline int kv_admission_pages(int own_need, int running_reserve) { return own_need + running_reserve; }

// One kind of holder to evict, least recently used first (prefix KV store leaves, idle sessions): evicts the next one
// and returns true, or false when none is left.
using KvEvictNext = std::function<bool()>;

// P4c: makes room for a unit (an admission, a decode step) by evicting holders, with pages shared between them.
// need(): the unit's need planned now (it changes as holders go: a page the unit shares with an evicted holder becomes
// its own, an evicted source makes it resume earlier); have(): the free and pending pages now. `kept`: the holders
// that may go without changing where the unit resumes from, in eviction order; `need_kept` the unit's need once all of
// them are gone and `reach_kept` have() then (pages counted jointly). `source`: the unit's own source (its store path,
// its donor); `need_all` the most the unit can need once those are gone too (a prefill from scratch, a step) and
// `reach_all` have() then. Evicts along `kept` while need() > have() when that is enough (need_kept <= reach_kept),
// else along `kept` then `source` when that is (need_all <= reach_all) or `must` (nothing else will free pages: evict
// until it fits or nothing is left); otherwise nothing. Returns need() <= have() at the end.
inline bool kv_reclaim(const std::function<int()>& need, const std::function<int()>& have,
                       const std::vector<KvEvictNext>& kept, int need_kept, int reach_kept,
                       const std::vector<KvEvictNext>& source, int need_all, int reach_all, bool must) {
  if (need() <= have()) return true;
  std::vector<const KvEvictNext*> order;
  for (const KvEvictNext& e : kept) order.push_back(&e);
  if (need_kept > reach_kept) {
    if (!must && need_all > reach_all) return false;
    for (const KvEvictNext& e : source) order.push_back(&e);
  }
  for (const KvEvictNext* e : order)
    while (need() > have() && (*e)()) {
    }
  return need() <= have();
}

// A running request as the last resort sees it: when it was admitted (a counter), whether its next unit waits for
// KV pages (a decode step whose pages are not there), and the pages that step needs.
struct KvRunner {
  long admitted = 0;
  bool waiting = false;
  int need = 0;
};

// The index of the request to end (finish_reason "length"), or -1: only when every running request waits for pages
// and none of them could get its pages from the free, pending or idle ones.
inline int kv_last_resort(const std::vector<KvRunner>& running, const KvPoolView& v) {
  if (running.empty()) return -1;
  int last = -1;
  for (size_t i = 0; i < running.size(); ++i) {
    const KvRunner& r = running[i];
    if (!r.waiting || kv_verdict(r.need, v) != KvVerdict::Wait) return -1;
    if (last < 0 || r.admitted > running[last].admitted) last = static_cast<int>(i);
  }
  return last;
}

}  // namespace ragon::serve
