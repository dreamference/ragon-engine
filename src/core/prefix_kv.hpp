// The prefix KV store (BACKLOG 35): the full-attention KV of prompt prefixes kept beyond the resident sessions, in a
// radix tree of token runs, with DeltaNet and conv states at some of its nodes' ends, bounded by a byte budget.
//
// A node holds the tokens [start, end) after its parent's; its KV lives in a buffer, possibly shared with the nodes a
// split made of one run (the buffer's positions [buf_start, buf_start + buf_len)), and may hold a state: the
// recurrent state after exactly the tokens [0, end). A prompt resumes from the tree at a node end with a state, its
// KV for [0, end) copied out of the buffers along the path; a stored KV run also lets a state from the checkpoint
// store at any position up to the matched length be used. Leaves are evicted least recently used first, never one
// stamped by the current prefill. This class holds the tree and its accounting only; the engine supplies the device
// side (allocation, copies) through Ops, so the tree is tested on the host (tests/prefix_kv_tests.cpp).
//
// Paged mode (P4c, specs/DREAMFERENCE_RAGON_ENGINE_BATCHING.md §5.3, "Sharing and copy-on-write"), chosen by giving
// Ops::hold: a node holds a reference to each KV page that overlaps its run (KvPool's page ids, kPageTokens positions
// each) instead of a copy in a buffer, so the page straddling a boundary between two nodes is held by both, once each.
// The arena and the budget (--prefix-kv-mb) then hold the states only: the KV's bytes are the page pool's and are
// not charged here (bytes_per_token is ignored; the engine passes 0), `store` and segments() are unused, and a restore
// maps pages(). The store's pages are the pool's first reclaimable memory: evict_lru_leaf() gives them back. Without
// `hold` the tree keeps the buffer mode above, unchanged (an engine run without --kv-pages).
//
// Share scopes: a root child carries a scope and every node below it inherits it; a match or insert follows only the
// root children of its own scope, so prefixes are reused across conversations only within one scope (two scopes with
// the same prompt hold separate runs).
//
// Auto mode (R2, scratch design "automatic prefix sharing" 2.2-2.5; paged mode only, set_auto): the tree also holds
// parked conversations and the state ladder, so every leaf ends at a rung (a node end holding a state, T1) and the
// arena keeps states in tiers, dropping from the lowest tier first (T6):
//   1  states of shared nodes: two or more kids, or matched by two or more conversations (`hits`, below)
//   2  window and end rungs (StateKind::Window, StateKind::End)
//   3  waiting window candidates (StateKind::Candidate)
//   4  middle rungs of parked paths: a StateKind::Middle state with an end rung at or below its node
//   5  middle rungs of resident sessions: the other Middle states
//   6  drafter rings kept at park (R6: add_ring, at a node holding an end rung; they go first, and with their rung)
// Tier 4 against 5 by "an end rung at or below" is this file's reading of "parked path" (the tree does not know which
// sessions are resident), and so is the floor: a state wanted at tier t drops only states of tier t or later.
// A conversation is not keyed: a match counts a hit on the nodes it covers whole only when it diverges from the tree
// below them (inside a run, or at a node end whose kids all differ), so a parked conversation that returns in any
// session slot extends its own path and counts nothing, and a second conversation sharing a beginning counts once
// per divergence. The node a new prompt creates starts at one hit.
// Dropping a state never frees KV by itself: a state dropped at a leaf trims the leaf's run back to the deepest rung
// left on its path in the same step (a tail eviction), and a drop is eligible only when nothing that
// trim frees is stamped at or after the epoch. Pool reclaim evicts segments (a leaf's run back to the previous rung)
// by leaf class: 1 a tail segment (another rung lies between the leaf and the nearest shared node or the root),
// 3 a head segment (none does), 4 a shared leaf.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "core/kv_pool.hpp"

namespace ragon {

// First-fit offsets in one region allocated once (the prefix KV store's arena: its footprint is fixed when the engine
// starts and never grows while serving), freed ranges merged with their neighbours. Host bookkeeping only.
class ArenaAlloc {
 public:
  ArenaAlloc(size_t size, size_t align);
  bool alloc(size_t bytes, size_t* offset);  // false: no free range is large enough
  void release(size_t offset);
  size_t size() const { return size_; }
  size_t in_use() const { return in_use_; }

 private:
  size_t size_, align_, in_use_ = 0;
  std::map<size_t, size_t> free_;  // offset -> length
  std::map<size_t, size_t> used_;  // offset -> length
};

class PrefixKvTree {
 public:
  struct Ops {
    std::function<void*(size_t bytes)> alloc;  // a device allocation, or nullptr (the insert then stops)
    std::function<void(void* p)> release;
    // Copies the active session's KV for positions [from, to) into `buf` (a buffer of buf_len positions whose first
    // position is buf_start).
    std::function<void(void* buf, int buf_start, int buf_len, int from, int to)> store;
    // Paged mode (set all three, or none). `hold` returns the active session's page ids for the page indices
    // KvPool::index_of(from) .. KvPool::index_of(to - 1), a reference taken on each (from < to); a result of another
    // length, or with an unmapped id (0), is a failure: the tree drops the ids it got and stops the insert there,
    // keeping the nodes already made. `retain` and `drop` take and give back one reference to a page.
    // `session`: whose pages (R2; -1 the active session, as before; park passes the parked session).
    std::function<std::vector<int>(int session, int from, int to)> hold;
    std::function<void(int page)> retain;
    std::function<void(int page)> drop;
  };
  // One piece of a restore: the KV for positions [from, to) is in `buf` (buf_len positions from buf_start).
  struct Segment {
    const void* buf;
    int buf_start, buf_len, from, to;
  };
  struct Match {
    int len = 0;             // the prompt's leading tokens the tree holds the KV of
    std::vector<int> path;   // the nodes from the root's first child to the one holding position len - 1
    // R2: the prompt goes on past len with a token the tree does not hold there, below a node it covers whole or
    // inside a run (not a mere extension past a leaf's end): another conversation, for the hit count.
    bool diverged = false;
  };
  // R2: what a state is for (auto mode: it decides the state's tier, see the top of this file).
  enum class StateKind : uint8_t { Middle, Window, Candidate, End };
  static constexpr int kTiers = 6;
  // R2: one state the arena dropped (make_room), in drop order: the node, its end, the tier it had, the tier of
  // the state the room was made for (`floor`), and its stamp. The stress test checks T6 against its own model.
  struct Drop {
    int node, pos, tier, floor;
    uint64_t used;
  };
  // R2: park(): the node at snap_pos (-1: nothing stored) and, when it got a new state, the buffer to copy the snap
  // into (nullptr: it already held one, or the arena had no room and the path was trimmed back, T1).
  struct Parked {
    int node = -1;
    void* state = nullptr;
  };
  // R2: a rung on a match's path, shallow to deep.
  struct Rung {
    int node, pos;
    StateKind kind;
  };
  // R2: one live node as the tests see it (independent checks of tiers, classes and T6).
  struct View {
    int node, parent, start, end, kids, hits;
    bool state;
    StateKind kind;
    uint64_t used;
    bool ring = false;  // R6: a drafter ring kept at the end rung
  };

  PrefixKvTree(size_t budget_bytes, size_t bytes_per_token, size_t state_bytes, Ops ops);
  ~PrefixKvTree();
  PrefixKvTree(const PrefixKvTree&) = delete;
  PrefixKvTree& operator=(const PrefixKvTree&) = delete;

  // The longest run of the prompt's leading tokens the tree holds within share scope `scope`.
  Match match(const std::vector<int>& prompt, uint64_t scope = 0) const;
  // The deepest node end on the match's path that holds a state, at most `limit`: its position (0: none) and state.
  int best_state(const Match& m, int limit, const void** state) const;
  // The buffers holding the KV of [0, n) along the path (n <= m.len). Buffer mode only (empty in paged mode).
  std::vector<Segment> segments(const Match& m, int n) const;
  // Paged mode: the page ids a restore of [0, n) maps (n <= m.len), one per page index below KvPool::pages_for(n),
  // none 0. Index i gets the page of the deepest node on the path whose run overlaps [64 i, min(64 i + 64, n)). That
  // node's page was written by a prompt that matched every shallower node through its end and this node through its
  // own tokens up to n (the tokens from the root to a node's start never change, splits only cut them into more
  // nodes), so it is right for every position below n inside the page; a shallower node's copy of the same index may
  // hold another prompt's tokens past its own end. Positions at or past n are rewritten by the restoring session
  // before it reads them, and the engine copies the partly used last page before that write (copy-on-write).
  std::vector<int> pages(const Match& m, int n) const;
  // Stamps the matched path as used at `epoch` (so the eviction of this prefill's inserts spares it).
  // Auto mode: a diverged match also counts a hit on each node it covers whole (R2).
  void touch(const Match& m, uint64_t epoch);
  // Stores the KV of prompt[0, q) (the active session holds it), splitting runs so that each position in `cuts`
  // (sorted, in (0, q]) is a node end. Returns the cut nodes still without a state: (node, position) pairs for
  // set_state. Nothing is evicted that was stamped at or after `epoch`; when the budget cannot make room the insert
  // keeps what it has stored.
  // In paged mode each new node [start, e) holds the session's pages for its run (Ops::hold), and the KV needs no
  // room in the budget. `scope` is the share scope the prompt is stored under (see match()); `session` is passed to
  // Ops::hold (-1: the active session).
  // Auto mode: q is first cut back to the deepest cut at or below it (KV past the last rung is never held, class 0),
  // and after the caller has given the wanted cuts their states it calls settle(), so T1 holds again.
  std::vector<std::pair<int, int>> insert(const std::vector<int>& prompt, int q, const std::vector<int>& cuts,
                                          uint64_t epoch, uint64_t scope = 0, int session = -1);
  // Gives node `node` a state buffer of state_bytes (allocated here, accounted in the budget); returns it, or nullptr.
  // Auto mode: the room comes from make_room's tiered drops for a state of `kind` at that node.
  void* add_state(int node, uint64_t epoch, StateKind kind = StateKind::Middle);

  // ---- auto mode (R2) ----
  void set_auto(bool on);  // paged mode only (ignored in buffer mode); off: everything above exactly as before
  bool auto_mode() const { return auto_; }
  // A state buffer taken before a pass for a rung the pass captures (R4's soft points): accounted in the budget
  // from now on, exempt from make_room, given a node by attach_state (no copy) or back by release_reserved (an
  // aborted pass). nullptr: no room after make_room's drops for a state of `kind` (the pass then makes no rung).
  void* reserve_state(uint64_t epoch, StateKind kind);
  // Attaches a reserved buffer to `node` as its state; false when the node is not live or already holds a state
  // (the buffer is then released). Either way the reservation ends.
  bool attach_state(int node, void* buf, uint64_t epoch, StateKind kind);
  void release_reserved(void* buf);
  int reserved() const { return static_cast<int>(reserved_.size()); }
  long attached() const { return attached_; }  // reserved buffers attach_state gave a node, so far
  // ---- R6: drafter rings kept at park ----
  // A parked conversation's drafter context ring (its sliding window of drafter KV), kept at its end rung so a return
  // that reattaches there resumes past L - window like an own-session resume. Taken from the arena as tier 6 (it
  // drops only other rings, the least recently used first); a ring goes with its node's end rung and with the node.
  // `drafter` is the drafter that wrote it (another one cannot read it), `from` the first position it holds. nullptr:
  // no end rung at the node, a ring there already, or no room among the rings.
  void* add_ring(int node, size_t bytes, int drafter, int from, uint64_t epoch);
  struct Ring {
    const void* buf = nullptr;
    int drafter = -1, from = 0;
  };
  Ring ring(int node) const;
  int rings() const;
  // The deepest end rung on m's path at or before `limit` whose ring `drafter` wrote and holds every position from
  // `from_max` on: its position (0: none), with its state and its ring.
  int ring_state(const Match& m, int limit, int drafter, int from_max, const void** state, Ring* ring) const;
  // Re-labels a node's state (R4: the window rung moves deeper as a conversation grows; candidates below it become
  // middle rungs). No-op on a node without a state.
  void set_kind(int node, StateKind kind);
  std::vector<Rung> rungs(const Match& m) const;
  // Park-shaped insert (2.4): stores history[0, snap_pos) under `scope` from `session`'s pages (Ops::hold), cut at
  // `cuts` and at snap_pos, and gives the node at snap_pos an end rung (StateKind::End, tier 2). The caller copies the
  // session's snap into Parked::state. The path's other cut nodes keep the states they have (none is added). With
  // no room for the end rung the path is trimmed back to its deepest rung (T1), as settle() does.
  Parked park(const std::vector<int>& history, int snap_pos, const std::vector<int>& cuts, uint64_t epoch,
              uint64_t scope, int session);
  // T1 trim: evicts every leaf without a state, then its parent if that became one; returns the tokens trimmed.
  int settle();
  // The tier of a node's state (1..5, see the top of this file; 0: no state). Auto mode's reading.
  int tier(int node) const;
  bool shared(int node) const;  // two or more kids, or two or more hits
  // A leaf's reclaim class: 1 a tail segment, 3 a head segment, 4 a shared leaf (0: not a live leaf).
  int leaf_class(int node) const;
  // Evicts the least recently used leaf of class `cls` (0: any class) with its segment: the leaf, then each parent
  // left a leaf without a state, until a rung, a branch or the root. A leaf whose segment holds a node in `keep` is
  // not taken (cut below the kept node, that node would be a leaf without a state). With `unmapped` (R5), a segment
  // is taken only when one of its pages passes it (a page no session maps): the tree cannot tell a parked path from
  // a resident session's stored prompt, and trimming the latter frees nothing and costs its rungs (the session's own
  // pages hold the KV). The node left takes the evicted segment's latest stamp. A class 1 segment counts as a tail
  // eviction. false: no such leaf.
  bool evict_segment(int cls, const std::vector<int>& keep = {},
                     const std::function<bool(int page)>& unmapped = nullptr);
  long state_drops(int tier) const { return tier >= 1 && tier <= kTiers ? drops_[tier - 1] : 0; }
  // Tail trims: a state dropped at a leaf (T6) and a class 1 segment evicted for pages (R5), and their positions.
  long tail_evictions() const { return tail_evictions_; }
  long tail_evicted_tokens() const { return tail_tokens_; }
  const std::vector<Drop>& drop_log() const { return drop_log_; }  // since the last clear_drop_log()
  void clear_drop_log() { drop_log_.clear(); }
  std::vector<View> view() const;
  int hits(int node) const { return nodes_[node].hits; }

  // Evicts the least recently used live leaf whatever its stamp (the engine's reclaim of pool pages before idle
  // sessions, §5.3 "A full pool"), never one of the nodes in `keep` (P4c: the path an admitted prompt resumes from);
  // false when no leaf is left to evict. Auto mode: evict_segment(0, keep).
  bool evict_lru_leaf(const std::vector<int>& keep = {});

  void clear();  // everything released, every page dropped (a cold engine)
  size_t bytes() const { return bytes_; }
  size_t budget() const { return budget_; }
  int nodes() const;     // live nodes, the root excluded
  int states() const;
  int buffers() const;
  bool paged() const { return paged_; }
  int pages_held() const;  // the page references the tree holds, a page counted once per node holding it
  // Paged mode: each live node's page ids (its references; KvPool::reclaimable counts what evicting them frees), the
  // nodes in `skip` left out.
  std::vector<std::vector<int>> page_lists(const std::vector<int>& skip = {}) const;

  // R1a: what audit() checks beyond the shape of the tree.
  struct AuditOptions {
    // T2: every state sits at a node end that is a multiple of `state_align` (0: not checked; the engine passes
    // Engine::kResumeAlign, 32).
    int state_align = 0;
    // T1: every leaf ends at a rung, a node end holding a state (off by default: today's insert leaves the prompt's
    // last run without a state; audit() without options turns it on in auto mode, R2).
    bool leaves_end_at_states = false;
  };
  // R1a: recomputes the tree's invariants from scratch (the pages' reference counts are KvPool::audit's, with
  // page_lists() among its holders):
  //  shape: the root is live, empty and parentless; every live node is listed once among its parent's kids and only
  //    there, runs are non-empty and continue their parent's end, its tokens are [start, end), siblings start with
  //    different tokens (at the root, within a scope); free nodes hold nothing and are listed once;
  //  T4: a node's scope equals its parent's below the root;
  //  pages (paged mode): a node lists one non-zero id per page index of its run and has no buffer; buffers (buffer
  //    mode): a node's run lies inside its buffer, and a buffer's refs count the live nodes on it;
  //  bytes: bytes() = (states + reserved) x state_bytes (+ the live buffers' bytes) <= budget(); no state pointer is
  //    held twice, none both held and reserved;
  //  T1 and T2 per `opts`.
  // T6 is a property of each drop: drop_log() records them and tests/kv_share_stress_tests.cpp checks the order with
  // its own model; T3 needs writer tags (the same test).
  KvAudit audit(const AuditOptions& opts) const;
  KvAudit audit() const;  // with the default AuditOptions (T1 on in auto mode)

 private:
  friend struct KvAuditTestPeer;  // tests/kv_share_stress_tests.cpp: states the API cannot reach, for the audit
  struct Node {
    int parent = -1;
    int start = 0, end = 0;
    std::vector<int> tokens;  // [start, end)
    int buf = -1;             // buffer mode
    std::vector<int> pages;   // paged mode: the page ids for indices index_of(start) .. index_of(end - 1)
    uint64_t scope = 0;       // the share scope (a root child's, inherited below it)
    void* state = nullptr;
    StateKind kind = StateKind::Middle;  // auto mode: what the state is for
    void* ring = nullptr;                // R6: a drafter ring kept with an end rung (ring_bytes long)
    size_t ring_bytes = 0;
    int ring_drafter = -1, ring_from = 0;
    int hits = 1;                        // auto mode: conversations that matched it (see the top of this file)
    uint64_t used = 0;
    std::vector<int> kids;
    bool live = false;
  };
  struct Buffer {
    void* ptr = nullptr;
    int start = 0, len = 0;
    size_t bytes = 0;
    int refs = 0;
  };
  int split(int node, int at);  // node becomes [start, at); returns the new node [at, end), its child
  bool make_room(size_t need, uint64_t epoch);
  bool make_room(size_t need, uint64_t epoch, int floor);  // auto mode: tiered state drops (T6)
  bool drop_one(uint64_t epoch, int floor);                // auto mode: the next state or ring in tier order
  void* alloc_room(size_t bytes, uint64_t epoch, int floor);  // auto mode: make_room, then drops until alloc fits
  void drop_ring(int node);                                // R6: releases a node's ring (no count)
  std::vector<int> tiers() const;                           // auto mode: each node's tier (0: no state)
  int tier_of(int node, StateKind kind, bool has_end_below) const;
  bool end_below(int node) const;                           // an end rung strictly below node
  std::vector<int> trim_chain(int leaf) const;  // the leaf and each parent a trim would free with it
  int trim_up(int leaf);                        // evicts trim_chain(leaf); returns the tokens freed
  void evict(int leaf);
  int new_node();

  size_t budget_, per_token_, state_bytes_, bytes_ = 0;
  Ops ops_;
  bool paged_;
  bool auto_ = false;
  std::vector<void*> reserved_;
  long drops_[kTiers] = {};
  long tail_evictions_ = 0, tail_tokens_ = 0;
  long attached_ = 0;
  std::vector<Drop> drop_log_;
  std::vector<Node> nodes_;  // nodes_[0] is the root (the empty prefix)
  std::vector<Buffer> bufs_;
  std::vector<int> free_nodes_;
};

}  // namespace ragon
