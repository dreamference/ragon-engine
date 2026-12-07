// Where the next joint-prefill chunk ends (Engine::joint_chunk_end): the chunk's length, cut at the first chunk bound and
// at the first soft point inside it. An ordinary joint pass captures no soft state (the in-pass capture has a single
// slot; a shared pass of fork siblings, joint_shared_rows, captures their one branch point), so a soft point ends the
// chunk and chunk_end saves the state there, as chunk_begin does; every cut sits on the resume grid,
// so the bits are those of the serial chunks. Host only, so a test needs no weights.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ragon {

// `next`: the first position not yet processed; `len`: the prompt's length; `chunk`: tokens per pass (a multiple of the
// resume grid); `bounds` and `soft`: sorted cut positions. last_only (RAGON_JOINT_LAST=1, the rule of before): the last
// chunk only, with no soft point inside, -1 otherwise. Returns the chunk's end, always > next while next < len.
inline int joint_cut_end(int next, int len, int chunk, const std::vector<int>& bounds, const std::vector<int>& soft,
                         bool last_only) {
  int end = std::min(next + chunk, len);
  for (int b : bounds)
    if (b > next && b < end) {
      end = b;
      break;
    }
  for (int b : soft)  // sorted
    if (b > next && b < end) {
      if (last_only) return -1;
      end = b;
      break;
    }
  if (last_only && end < len) return -1;
  return end;
}

// Whether a fork sibling's whole suffix [next, len) may run in one shared joint pass (Engine::prefill_joint): the
// branch point `pos` lies inside it as a soft point or a chunk bound, and no other soft point does. The pass captures
// the state at `pos` for every sibling. A chunk bound elsewhere inside does not cut the suffix: before `pos` the branch
// checkpoint supersedes it, and past `pos` only this prompt's own re-prefill would resume there, which its
// end-of-prompt snap covers. Without this, a suffix that crosses a chunk multiple (an 8K or 10K history sits next to
// 8192 or 10240) runs in two or three passes instead of one: 10K x8 on GB10, first token 0.63-0.78 s instead of 0.43 s.
inline bool joint_shared_suffix(int next, int len, int pos, const std::vector<int>& bounds, const std::vector<int>& soft) {
  if (pos <= next || pos >= len) return false;
  if (!std::binary_search(soft.begin(), soft.end(), pos) && !std::binary_search(bounds.begin(), bounds.end(), pos))
    return false;
  for (auto it = std::upper_bound(soft.begin(), soft.end(), next); it != soft.end() && *it < len; ++it)
    if (*it != pos) return false;
  return true;
}

// A fork sibling as the shared-pass rule sees it (Engine::prefill_joint): its prompt and cursor, its branch point, its
// share scope, and its checkpoint plan's chunk bounds and in-pass captures (CheckpointPlan::bounds, ::soft).
struct JointSibling {
  const std::vector<int>* prompt = nullptr;
  int next = 0, branch_at = 0;
  uint64_t scope = 0;
  const std::vector<int>* bounds = nullptr;
  const std::vector<int>* soft = nullptr;
};

// The rows of one shared joint pass that runs every sibling's whole suffix, or -1 when the batch keeps the ordinary
// chunk plan. Shared only with in-pass checkpoints (the pass captures the branch state inside it), for two or more
// siblings with the same cursor, branch point, scope and tokens up to the branch point, each suffix
// joint_shared_suffix, and all suffixes together within `chunk` rows (one pass). 8k x4 forks on GB10: one 286 ms
// pass instead of three cut passes of 534 ms together.
inline int joint_shared_rows(std::span<const JointSibling> sibs, int chunk, bool inpass) {
  if (!inpass || sibs.size() < 2) return -1;
  const JointSibling& first = sibs[0];
  const int pos = first.branch_at;
  int rows = 0;
  for (const JointSibling& s : sibs) {
    const int len = static_cast<int>(s.prompt->size());
    if (s.next != first.next || s.branch_at != pos || s.scope != first.scope || len - s.next > chunk - rows ||
        !joint_shared_suffix(s.next, len, pos, *s.bounds, *s.soft) ||
        !std::equal(s.prompt->begin(), s.prompt->begin() + pos, first.prompt->begin()))
      return -1;
    rows += len - s.next;
  }
  return rows;
}

}  // namespace ragon
