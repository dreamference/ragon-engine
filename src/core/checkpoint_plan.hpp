// Where a prefill keeps states for later prompts (Engine::begin_prefill): the chunk ends that save a checkpoint and the
// soft points (message ends, the branch point) whose states a pass captures. Host only, so tests/checkpoint_plan_tests.cpp
// checks it without weights.
#pragma once

#include <algorithm>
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

}  // namespace ragon
