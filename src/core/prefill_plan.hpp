#pragma once
// Auto-prefix R4 (scratch design "automatic prefix sharing" 2.2): where a prefill keeps the states of its rungs, and
// how a chunk is cut around them, as pure functions of positions. The engine calls them (begin_prefill, chunk_begin,
// kv_insert); tests/prefill_plan_tests.cpp runs them on the host, with no device.
//
// Rungs come from the pass itself (2.2 items 2 and 3):
//   - ladder rungs at every multiple of --prefix-rung-tokens (16384 by default; 0: none);
//   - the window candidate (3a): w = align_down(L - span) when the pass starts below w, span being the drafter's
//     window (a tree resume starts at or below L_return - span, plan_resume's `window`);
//   - the start-state candidate (3b): a pass that starts at or above w copies its start state (the state at `reuse`,
//     the end of the previous prompt for an own-session resume) before it runs, unless the conversation's last
//     candidate lies within kCandidateSkip below that start. Without it a run of short turns would leave the window
//     rung further behind every turn; with it two kept candidates lie less than kCandidateSkip + span + kAlign apart.
// Every rung sits on the kAlign grid strictly between `reuse` and the snap (align_down(L), the end rung at park).
// The ladder and window rungs are soft points: captured inside the pass that crosses them (no shortened chunk), or
// at a chunk end that falls on one; the start candidate is a copy made before the first chunk.
#include <algorithm>
#include <iterator>
#include <vector>

namespace ragon::prefill_plan {

inline constexpr int kAlign = 32;          // Engine::kResumeAlign: every kept state sits on this grid
inline constexpr int kCandidateSkip = 512;  // 3b: no start-state candidate this close above the last candidate
inline constexpr int kRowsMax = 32;         // Engine::kRowsMax: a chunk of at most this many rows has no capture

inline int align_down(int p) { return p - p % kAlign; }  // p >= 0

struct Rungs {
  struct At {
    int pos;
    bool candidate;  // a window candidate (3a) rather than a ladder rung; a ladder rung at w is the candidate
  };
  std::vector<At> soft;  // ascending; captured by the pass
  int start = -1;        // 3b: the state at this position (`reuse`) is copied before the pass (-1: none)
};

// The rungs a pass over prompt[reuse, L) keeps. span: the drafter's window (0: no drafter, so no window candidates:
// any rung meets a return and the end rung is the deepest). last_candidate: the deepest window candidate the
// conversation already holds at or below reuse (-1: none).
inline Rungs plan_rungs(int L, int reuse, int rung_tokens, int span, int last_candidate) {
  Rungs r;
  const int snap_at = align_down(L);
  const int w = span > 0 && L - span > 0 ? align_down(L - span) : -1;
  if (rung_tokens > 0)
    for (int p = (reuse / rung_tokens + 1) * rung_tokens; p < snap_at; p += rung_tokens)
      if (p % kAlign == 0) r.soft.push_back({p, p == w});
  if (w > reuse && w < snap_at) {
    if (std::none_of(r.soft.begin(), r.soft.end(), [&](const Rungs::At& a) { return a.pos == w; })) {
      r.soft.push_back({w, true});
      std::sort(r.soft.begin(), r.soft.end(), [](const Rungs::At& a, const Rungs::At& b) { return a.pos < b.pos; });
    }
  } else if (span > 0 && reuse > 0 && reuse % kAlign == 0 && reuse < snap_at &&
             (last_candidate < 0 || reuse - last_candidate >= kCandidateSkip)) {
    r.start = reuse;
  }
  return r;
}

// One chunk of a pass that starts at i (a chunk of `chunk` tokens, a multiple of kAlign): where it ends, and the one
// state it captures inside the pass. bounds: positions where a chunk must end (sorted); soft: positions captured
// inside a pass (sorted, none in bounds). The snap takes precedence over a soft point: a chunk holding both ends at
// the soft point (its state is then the pass's last one). A chunk holding two soft points ends at the second and
// captures the first. Engine::chunk_begin's rule since BACKLOG 35, moved here, with one change: a soft point the pass
// cannot capture (off the kAlign grid from the chunk's start, or in a chunk of at most kRowsMax rows, which runs on the
// rows path) ends the chunk instead; chunk_begin threw there before.
struct Chunk {
  int end;
  int keep_at;  // the captured state's row in the chunk (-1: none)
  int soft_at;  // the soft point captured (-1: none, or keep_at is the snap)
};
inline Chunk split_chunk(int i, int chunk, int L, int snap_at, const std::vector<int>& bounds,
                         const std::vector<int>& soft) {
  int end = std::min(i + chunk, L);
  for (int b : bounds)
    if (b > i && b < end) {
      end = b;
      break;
    }
  std::vector<int> caught;
  for (int b : soft)
    if (b > i && b < end) caught.push_back(b);
  if (snap_at > i && snap_at < end && !caught.empty()) {
    end = caught[0];
    caught.clear();
  }
  if (caught.size() > 1) {
    end = caught[1];
    caught.resize(1);
  }
  if (!caught.empty() && ((caught[0] - i) % kAlign != 0 || end - i <= kRowsMax) &&
      !(snap_at > i && snap_at < end)) {
    end = caught[0];
    caught.clear();
  }
  Chunk c{end, snap_at > i && snap_at < end ? snap_at - i : -1, -1};
  if (c.keep_at < 0 && !caught.empty()) {
    c.keep_at = caught[0] - i;
    c.soft_at = caught[0];
  }
  return c;
}

// The sorted union of two sorted position lists, less the positions in `drop` (sorted).
inline std::vector<int> merge_soft(const std::vector<int>& a, const std::vector<int>& b, const std::vector<int>& drop) {
  std::vector<int> out;
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  out.erase(std::unique(out.begin(), out.end()), out.end());
  std::erase_if(out, [&](int p) { return std::binary_search(drop.begin(), drop.end(), p); });
  return out;
}

// 2.2 item 3: the conversation's window rung among its candidates' positions (ascending) for a prompt of length L:
// the deepest at or below L - span. Returns its index (-1: none). Candidates above it wait (tier 3); those below it
// become middle rungs (tier 4 when parked).
inline int window_rung(const std::vector<int>& candidates, int L, int span) {
  int k = -1;
  for (int i = 0; i < static_cast<int>(candidates.size()); ++i)
    if (candidates[i] <= L - span) k = i;
  return k;
}

}  // namespace ragon::prefill_plan
