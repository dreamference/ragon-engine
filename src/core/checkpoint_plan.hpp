// Where a prefill keeps states for later prompts (Engine::begin_prefill): the chunk ends that save a checkpoint and the
// soft points (message ends, the branch point) whose states a pass captures. Host only, so tests/checkpoint_plan_tests.cpp
// checks it without weights.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ragon {

struct CheckpointPlan {
  std::vector<int> bounds;  // chunk ends where checkpoints are saved, sorted
  std::vector<int> soft;    // positions whose states are captured inside a pass and saved, sorted
  std::vector<int> points;  // the message ends and the branch point, sorted
  // Whether the state kept at `pos` is saved as a soft entry (Engine::save_checkpoint: one per conversation past the
  // limit, and it may replace a chunk multiple in a full store): a message end or the branch point, however its state
  // is captured. With in-pass capture off they are chunk ends, and a branch point past the limit was saved as a chunk
  // multiple: a full store of this prompt's entries dropped it, a store with room kept every one of them.
  bool soft_at(int pos) const { return std::binary_search(points.begin(), points.end(), pos); }
};

// The plan for `prompt` resumed at `reuse`: the ends of its first two messages (`boundary` tokens) before `limit`, the
// chunk multiples up to `limit`, and the branch point `branch_at` anywhere, every one at a multiple of `align`. With
// `inpass` the message ends and the branch point are captured inside the pass that crosses them, else they end a
// chunk. `trim` (RAGON_CKPT_TRIM=1): no chunk multiple past both the branch point and the message ends.
inline CheckpointPlan checkpoint_plan(const std::vector<int>& prompt, int boundary, int limit, int chunk, int align,
                                      int reuse, int branch_at, bool inpass, bool trim) {
  CheckpointPlan out;
  const int L = static_cast<int>(prompt.size());
  auto down = [&](int p) { return p - p % align; };
  int messages = 0;
  for (int i = 0; i < L && i < limit && messages < 2; ++i)
    if (prompt[i] == boundary) {
      if (down(i + 1) > 0) out.points.push_back(down(i + 1));
      ++messages;
    }
  if (branch_at > reuse && branch_at < L) out.points.push_back(branch_at);
  std::sort(out.points.begin(), out.points.end());
  out.points.erase(std::unique(out.points.begin(), out.points.end()), out.points.end());
  std::vector<int>& at = inpass ? out.soft : out.bounds;
  at.insert(at.end(), out.points.begin(), out.points.end());
  // `limit` may be any int (--checkpoint-limit takes INT_MAX): compared, never offset.
  for (int b = chunk; b < L && b <= limit; b += chunk) out.bounds.push_back(b);
  if (trim) {
    int keep_to = branch_at;
    for (int i = 0, m = 0; i < L && i < limit && m < 2; ++i)
      if (prompt[i] == boundary) {
        keep_to = std::max(keep_to, down(i + 1));
        ++m;
      }
    std::erase_if(out.bounds, [&](int b) { return b > keep_to && b % chunk == 0; });
  }
  std::sort(out.bounds.begin(), out.bounds.end());
  out.bounds.erase(std::unique(out.bounds.begin(), out.bounds.end()), out.bounds.end());
  // A soft point that is also a chunk end needs no capture; the others stay sorted and unique.
  std::erase_if(out.soft, [&](int b) {
    return b <= reuse || b >= L || std::binary_search(out.bounds.begin(), out.bounds.end(), b);
  });
  std::sort(out.soft.begin(), out.soft.end());
  out.soft.erase(std::unique(out.soft.begin(), out.soft.end()), out.soft.end());
  return out;
}

// The checkpoints Engine::chunk_end saves when a chunk ending at `end` of an L-token prompt is done (-1: none): the
// soft state the pass captured inside it (`captured`, soft), the branch state a shared joint pass captured for its
// siblings (`branch`, soft), and the chunk's end when it is a chunk bound or a soft point short of the prompt's end
// (the end-of-prompt snap covers the end itself). A shared pass runs a sibling's whole suffix, so a chunk bound
// inside it saves nothing: the branch entry covers the positions before it.
struct ChunkEndSaves {
  int captured = -1, branch = -1, end = -1;
  bool end_soft = false;
};
inline ChunkEndSaves chunk_end_saves(const CheckpointPlan& plan, int end, int L, int captured, int branch) {
  ChunkEndSaves out;
  out.captured = captured > 0 ? captured : -1;
  out.branch = branch > 0 ? branch : -1;
  if (end < L && (plan.soft_at(end) || std::binary_search(plan.bounds.begin(), plan.bounds.end(), end))) {
    out.end = end;
    out.end_soft = plan.soft_at(end);
  }
  return out;
}

// One entry of the checkpoint store as Engine::save_checkpoint's choice of a slot sees it.
struct CheckpointEntry {
  int pos = 0;
  bool soft = false;  // a message end, a branch point or a resumed snap (CheckpointPlan::soft_at)
  bool own = false;   // on the saving prompt's prefix, in its share scope
  uint64_t used = 0;  // the store's clock when it was last saved or used
};
constexpr int kCheckpointFree = -1;  // checkpoint_victim: an unused slot takes the new entry
constexpr int kCheckpointDrop = -2;  // checkpoint_victim: the new entry is not saved

// Which entry a new one at `pos` replaces (its index), kCheckpointFree or kCheckpointDrop. An unused slot first: an
// entry only gives way to a new one in a full store, since a branch point that other conversations resume from is
// worth its slot while there is room (a sibling diverging at a 100K branch point re-reads 67K tokens without it).
// Full: past `limit` a soft entry replaces this conversation's earlier soft one there (one per conversation, so a long
// conversation does not walk its turn ends through the store and evict what other prompts resume from); else the
// least recently used entry not stamped at or after `epoch` (entries on this prompt's own prefix stay: a prompt longer
// than the store keeps its earliest positions); else, for a soft entry, the furthest chunk multiple.
inline int checkpoint_victim(const std::vector<CheckpointEntry>& e, bool full, int pos, bool soft, int limit,
                             uint64_t epoch) {
  if (!full) return kCheckpointFree;
  if (soft && pos > limit)
    for (size_t i = 0; i < e.size(); ++i)
      if (e[i].soft && e[i].own && e[i].pos > limit && e[i].pos < pos) return static_cast<int>(i);
  int victim = -1;
  for (size_t i = 0; i < e.size(); ++i)
    if (e[i].used < epoch && (victim < 0 || e[i].used < e[victim].used)) victim = static_cast<int>(i);
  if (victim < 0 && soft)
    for (size_t i = 0; i < e.size(); ++i)
      if (!e[i].soft && (victim < 0 || e[i].pos > e[victim].pos)) victim = static_cast<int>(i);
  return victim < 0 ? kCheckpointDrop : victim;
}

}  // namespace ragon
