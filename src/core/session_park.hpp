// A conversation leaving its session slot (automatic prefix sharing R3; the auto-prefix design §2.4): the slot is
// handed to another conversation (free_session's slot reuse) or the pool takes its pages back (kv_evict). With auto
// prefix on, a conversation with a valid snap is parked instead of dropped: its prefix up to the snap goes into the
// prefix KV store with the snap as the path's end rung, so the conversation (or another one sharing that prefix)
// resumes there later. Without a snap, or with auto prefix off, it is dropped as before.
//
// One sequence for the engine and the host stress test (tests/kv_share_stress_tests.cpp), so the test runs the code
// the engine runs. The device work (the snap's copy) and the page release are the caller's callbacks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/prefix_kv.hpp"

namespace ragon::session_park {

// Whether a leaving conversation is parked: auto prefix on, the slot owned by a conversation, and a snap whose
// tokens the history still holds (the state after history[0, snap_pos) and their KV: what the conversation's own
// resume would read).
inline bool eligible(bool auto_prefix, bool owned, int snap_pos, size_t history) {
  return auto_prefix && owned && snap_pos > 0 && static_cast<size_t>(snap_pos) <= history;
}

struct Left {
  bool parked = false;  // the end rung (or, with no arena room, its path trimmed to a deeper rung: T1) is in the store
  PrefixKvTree::Parked at;
};

// The leave sequence, in order:
//  1. F6: rung buffers a cancelled prefill still holds go back to the store (reserved, they count in the arena's
//     bytes and are exempt from its drops); first, so the end rung below may take their room.
//  2. Park when eligible: the store inserts history[0, snap_pos) under `scope` with a cut at snap_pos, the pages
//     held from session `session` (Ops::hold), also cut at `cuts` (the engine passes none: its prefill cuts are in
//     the store from kv_insert already), and an End state at the cut; copy_snap(state) fills it. No room for
//     the state: the path is trimmed back to its deepest rung (T1), and the conversation counts as dropped.
//  3. release_pages(): the session's page references go. Pages wholly past snap_pos (decode-written) have no other
//     holder and free (class 0); the page holding snap_pos stays with the store (T3: its positions at or past snap_pos
//     are rewritten before they are read).
// `Held` has a `void* buf` (the engine's Session::HeldRung); `held` is emptied.
template <class Held, class CopySnap, class ReleasePages>
Left leave(PrefixKvTree* tree, bool auto_prefix, bool owned, const std::vector<int>& history, int snap_pos,
           const std::vector<int>& cuts, uint64_t scope, int session, uint64_t epoch, std::vector<Held>& held, CopySnap&& copy_snap,
           ReleasePages&& release_pages) {
  if (tree)
    for (const Held& h : held)
      if (h.buf) tree->release_reserved(h.buf);
  held.clear();
  Left out;
  if (tree && eligible(auto_prefix, owned, snap_pos, history.size())) {
    out.at = tree->park(history, snap_pos, cuts, epoch, scope, session);
    if (out.at.state) copy_snap(out.at.state);
    out.parked = out.at.node > 0;
  }
  release_pages();
  return out;
}

// R6: a drafter ring's bytes (every drafter layer's K and V rings of `ring` positions, BF16): 2 x 5 x 8224 x 8 x 128
// x 2 = 168.4 MB for the 27B model's drafter, about 1.07 of its 157 MB states.
constexpr size_t ring_bytes(size_t layers, size_t ring, size_t kv_heads, size_t head_dim) {
  return 2 * layers * ring * kv_heads * head_dim * 2;
}

// The first position a ring of `ring` positions still holds for a history of `history` positions written from `lo` on:
// once it wrapped, the oldest `rows` (a commit's rows written past the history) may be overwritten.
inline int ring_from(int lo, int history, int ring, int rows) {
  return history - ring > lo ? history - ring + rows : lo;
}

// R6: a parked conversation's drafter ring is kept with its end rung when it holds positions before the snap (`from`,
// the first one it holds, below snap_pos). A return of L' tokens that resumes at the snap uses it when it holds the
// drafter window, from <= L' - window (Engine::plan_resume); otherwise the return resumes at the window rung as without
// it. A return that extends the conversation (the decode tail and a new turn after the snap) always can; one that drops
// the tail (a regenerate) can while the tail is at most ring - window - commit rows (6144 for the 27B drafter).
inline bool ring_keeps(int from, int snap_pos) { return from < snap_pos; }

// After leave() parked the conversation: its ring goes into the store at the end rung (tier 6) when ring_keeps, and
// copy_ring(buf) fills it. False: not kept (no park, nothing before the snap, or no room among the other rings).
template <class CopyRing>
bool keep_ring(PrefixKvTree* tree, const Left& left, int snap_pos, int from, int drafter, size_t bytes, uint64_t epoch,
               CopyRing&& copy_ring) {
  if (!tree || !left.parked || !ring_keeps(from, snap_pos)) return false;
  void* buf = tree->add_ring(left.at.node, bytes, drafter, from, epoch);
  if (buf) copy_ring(buf);
  return buf != nullptr;
}

}  // namespace ragon::session_park
