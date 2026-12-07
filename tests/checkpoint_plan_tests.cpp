// Host-side checks of where a prefill keeps states (core/checkpoint_plan.hpp, Engine::begin_prefill), no GPU.
#include <climits>
#include <cstdio>
#include <vector>

#include "core/checkpoint_plan.hpp"

namespace {

using ragon::checkpoint_plan;
using ragon::CheckpointEntry;
using ragon::CheckpointPlan;
using ragon::checkpoint_victim;
using ragon::kCheckpointDrop;
using ragon::kCheckpointFree;
int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

constexpr int kBoundary = 7, kChunk = 2048, kAlign = 32;

// A prompt of n tokens whose message boundaries sit at the given positions.
std::vector<int> prompt_of(int n, const std::vector<int>& ends = {}) {
  std::vector<int> p(n, 1);
  for (int e : ends) p[e] = kBoundary;
  return p;
}

void chunk_multiples() {
  // Chunk multiples up to the limit, inclusive, and short of the prompt's end.
  CheckpointPlan p = checkpoint_plan(prompt_of(40000), kBoundary, 32768, kChunk, kAlign, 0, 0, true, false);
  expect(p.bounds.size() == 16 && p.bounds.front() == 2048 && p.bounds.back() == 32768, "multiples to the limit");
  p = checkpoint_plan(prompt_of(4096), kBoundary, 32768, kChunk, kAlign, 0, 0, true, false);
  expect(p.bounds == std::vector<int>{2048}, "none at the prompt's end");
  // The largest limit the flag accepts: a 4,096-token prompt keeps its 2,048 checkpoint.
  p = checkpoint_plan(prompt_of(4096), kBoundary, INT_MAX, kChunk, kAlign, 0, 0, true, false);
  expect(p.bounds == std::vector<int>{2048}, "the largest limit keeps the chunk multiples");
  p = checkpoint_plan(prompt_of(4096), kBoundary, 0, kChunk, kAlign, 0, 0, true, false);
  expect(p.bounds.empty(), "a zero limit keeps none");
}

void soft_points() {
  // Message ends at 100 and 5000, the branch point at 2976: captured inside a pass with in-pass capture, chunk ends
  // without it; aligned to the resume grid.
  const std::vector<int> pr = prompt_of(9000, {100, 5000});
  CheckpointPlan p = checkpoint_plan(pr, kBoundary, 32768, kChunk, kAlign, 0, 2976, true, false);
  expect((p.soft == std::vector<int>{96, 2976, 4992}), "in-pass: message ends and the branch point are soft");
  expect((p.bounds == std::vector<int>{2048, 4096, 6144, 8192}), "in-pass: chunk multiples only");
  p = checkpoint_plan(pr, kBoundary, 32768, kChunk, kAlign, 0, 2976, false, false);
  expect(p.soft.empty(), "no in-pass capture: nothing is captured inside a pass");
  expect((p.bounds == std::vector<int>{96, 2048, 2976, 4096, 4992, 6144, 8192}), "no in-pass capture: all chunk ends");
  // A message end and the branch point are soft entries however their states are captured: the branch point of a
  // long conversation past the limit too, and a message end that is also a chunk multiple.
  const std::vector<int> long_pr = prompt_of(120000, {100, 2047});
  for (bool inpass : {true, false}) {
    p = checkpoint_plan(long_pr, kBoundary, 32768, kChunk, kAlign, 0, 100000, inpass, false);
    expect(p.soft_at(96) && p.soft_at(2048) && p.soft_at(100000), "message ends and the branch point are soft");
    expect(!p.soft_at(4096), "a chunk multiple is not");
  }
  // A branch point at or before the resume point is not kept again.
  p = checkpoint_plan(pr, kBoundary, 32768, kChunk, kAlign, 4000, 2976, true, false);
  expect((p.soft == std::vector<int>{4992}), "resumed past the branch point");
}

void store_slots() {
  const int limit = 32768;
  // A conversation's 100K branch point, which its siblings resume from, and two entries of other prompts. The owner's
  // next turn saves its snap at 102,400 on the same prefix.
  const std::vector<CheckpointEntry> store = {{2048, false, false, 5}, {4096, false, false, 6}, {100000, true, true, 7}};
  expect(checkpoint_victim(store, false, 102400, true, limit, 10) == kCheckpointFree,
         "a free slot: the branch point stays and the snap takes the free slot");
  expect(checkpoint_victim(store, true, 102400, true, limit, 10) == 2, "a full store: the conversation's earlier one goes");
  // Full, a chunk multiple: the least recently used entry not stamped by this prompt.
  expect(checkpoint_victim(store, true, 6144, false, limit, 6) == 0, "least recently used first");
  // Full of this prompt's own entries: a chunk multiple is dropped, a soft entry replaces the furthest chunk multiple.
  expect(checkpoint_victim(store, true, 6144, false, limit, 5) == kCheckpointDrop, "own entries stay");
  expect(checkpoint_victim(store, true, 30000, true, limit, 5) == 1, "a soft entry takes the furthest chunk multiple");
}

// What Engine::chunk_end saves at a chunk's end: the in-pass capture and a shared pass's branch state as soft
// entries, the chunk's end when it is a chunk multiple (hard) or a message end or branch point (soft), nothing at the
// prompt's end.
void chunk_end_saves() {
  using ragon::chunk_end_saves;
  // Message ends at 640 and 4096 (a chunk multiple), a branch point at 6208, resumed from 0.
  const std::vector<int> prompt = prompt_of(9000, {639, 4095});
  const CheckpointPlan p = checkpoint_plan(prompt, kBoundary, 32768, kChunk, kAlign, 0, 6208, true, false);
  auto s = chunk_end_saves(p, 2048, 9000, -1, -1);
  expect(s.end == 2048 && !s.end_soft && s.captured < 0 && s.branch < 0, "a chunk multiple: hard");
  s = chunk_end_saves(p, 4096, 9000, -1, -1);
  expect(s.end == 4096 && s.end_soft, "a chunk multiple that is a message end: soft");
  s = chunk_end_saves(p, 6208, 9000, -1, -1);
  expect(s.end == 6208 && s.end_soft, "a cut at the branch point: soft");
  s = chunk_end_saves(p, 3000, 9000, -1, -1);
  expect(s.end < 0, "a cut that is neither: nothing");
  s = chunk_end_saves(p, 9000, 9000, -1, -1);
  expect(s.end < 0, "the prompt's end: the snap covers it");
  s = chunk_end_saves(p, 2048, 9000, 640, -1);
  expect(s.captured == 640 && s.end == 2048, "an in-pass capture and the chunk end");
  s = chunk_end_saves(p, 9000, 9000, -1, 6208);
  expect(s.branch == 6208 && s.end < 0 && s.captured < 0, "a shared pass: the branch state only");
}

}  // namespace

int main() {
  chunk_multiples();
  soft_points();
  store_slots();
  chunk_end_saves();
  if (failures == 0) std::printf("checkpoint plan tests: all passed\n");
  return failures == 0 ? 0 : 1;
}
