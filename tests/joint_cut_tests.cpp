// Host-side checks of the joint-prefill cut rule (core/joint_cut.hpp, Engine::joint_chunk_end), no GPU: a chunk is
// kResumeAlign-aligned tokens long, ends at the first bound or soft point inside it, never at one at or before the
// cursor, and the rule of before (RAGON_JOINT_LAST) takes only a last chunk with no soft point inside.
#include <cstdio>
#include <utility>
#include <vector>

#include "core/checkpoint_plan.hpp"
#include "core/joint_cut.hpp"

namespace {

using ragon::joint_cut_end;
int failures = 0;

void expect(int got, int want, const char* what) {
  if (got != want) {
    std::printf("FAILED: %s: got %d, want %d\n", what, got, want);
    ++failures;
  }
}

// Fork siblings of one conversation as Engine::begin_prefill plans them: a shared history of `pos` tokens (message
// ends at 96 and 608, as a system prompt and a first user turn) followed by each sibling's own suffix up to `len`,
// resumed at `next` (the source's snap), with the plan checkpoint_plan gives at the engine's defaults (chunk 2048,
// align 32, limit 32768). `boundary_at`: an extra message boundary inside every suffix (-1: none).
constexpr int kBoundary = 7, kChunk = 2048, kAlign = 32, kLimit = 32768;
struct Fork {
  std::vector<int> prompt;
  ragon::CheckpointPlan plan;
  int next = 0, branch_at = 0;
  uint64_t scope = 0;
};
std::vector<Fork> forks(int n, int next, int pos, int len, bool inpass, bool trim, int boundary_at = -1) {
  std::vector<Fork> out(n);
  for (int k = 0; k < n; ++k) {
    Fork& f = out[k];
    f.prompt.assign(len, 1);
    f.prompt[96] = f.prompt[608] = kBoundary;
    for (int i = pos; i < len; ++i) f.prompt[i] = 100 + k;  // the siblings part at the branch point
    if (boundary_at >= 0) f.prompt[boundary_at] = kBoundary;
    f.next = next;
    f.branch_at = pos;
    f.plan = ragon::checkpoint_plan(f.prompt, kBoundary, kLimit, kChunk, kAlign, next, pos, inpass, trim);
  }
  return out;
}
int shared_rows(const std::vector<Fork>& fs, bool inpass) {
  std::vector<ragon::JointSibling> sibs;
  for (const Fork& f : fs) sibs.push_back({&f.prompt, f.next, f.branch_at, f.scope, &f.plan.bounds, &f.plan.soft});
  return ragon::joint_shared_rows(sibs, kChunk, inpass);
}
// The checkpoints one sibling's prefill saves (position, soft), and its passes: one shared pass over the whole suffix,
// or the ordinary joint cuts (joint_cut_end, no capture inside a pass), each saving what Engine::chunk_end saves.
std::vector<std::pair<int, bool>> saves_of(const Fork& f, bool shared, int* passes) {
  std::vector<std::pair<int, bool>> out;
  const int L = static_cast<int>(f.prompt.size());
  *passes = 0;
  for (int i = f.next; i < L; ++(*passes)) {
    const int end = shared ? L : joint_cut_end(i, L, kChunk, f.plan.bounds, f.plan.soft, false);
    const ragon::ChunkEndSaves s = ragon::chunk_end_saves(f.plan, end, L, -1, shared ? f.branch_at : -1);
    if (s.branch > 0) out.push_back({s.branch, true});
    if (s.end > 0) out.push_back({s.end, s.end_soft});
    i = end;
  }
  return out;
}

}  // namespace

int main() {
  const std::vector<int> none;
  // No cut points: a full chunk, or the prompt's end when fewer tokens are left.
  expect(joint_cut_end(0, 5000, 2048, none, none, false), 2048, "full chunk");
  expect(joint_cut_end(4096, 5000, 2048, none, none, false), 5000, "short last chunk");
  expect(joint_cut_end(4992, 5000, 2048, none, none, false), 5000, "eight tokens left");
  // A chunk bound inside the chunk ends it; one at the cursor or at the chunk's end does not.
  expect(joint_cut_end(0, 5000, 2048, {1024}, none, false), 1024, "bound inside");
  expect(joint_cut_end(1024, 5000, 2048, {1024}, none, false), 3072, "bound at the cursor");
  expect(joint_cut_end(0, 5000, 2048, {2048}, none, false), 2048, "bound at the chunk end");
  expect(joint_cut_end(0, 5000, 2048, {2080}, none, false), 2048, "bound past the chunk");
  // A soft point (a branch point, a message end) inside the chunk ends it, so the state is saved there.
  expect(joint_cut_end(0, 5000, 2048, none, {1536}, false), 1536, "soft inside");
  expect(joint_cut_end(1536, 5000, 2048, none, {1536}, false), 3584, "soft at the cursor");
  expect(joint_cut_end(0, 5000, 2048, none, {5000}, false), 2048, "soft at the prompt end");
  expect(joint_cut_end(4096, 5000, 2048, none, {4992}, false), 4992, "soft inside the last chunk");
  // Several points: the first one after the cursor wins, bound or soft alike.
  expect(joint_cut_end(0, 5000, 2048, {1800}, {1536, 1700}, false), 1536, "soft before bound");
  expect(joint_cut_end(0, 5000, 2048, {1024}, {1536}, false), 1024, "bound before soft");
  expect(joint_cut_end(0, 5000, 2048, {100, 900}, {50, 1536}, false), 50, "soft 50 before bound 100");
  expect(joint_cut_end(100, 5000, 2048, {100, 900}, {50, 1536}, false), 900, "points at or before the cursor are skipped");
  // The chain of cuts from 0 covers the prompt: each end > the cursor, the last = the length, every cut a listed point.
  {
    const std::vector<int> bounds = {2048, 4096}, soft = {1000, 3000, 4999};
    int at = 0, steps = 0;
    while (at < 5000 && steps < 20) {
      const int e = joint_cut_end(at, 5000, 2048, bounds, soft, false);
      if (e <= at) { std::printf("FAILED: no progress at %d\n", at); ++failures; break; }
      at = e;
      ++steps;
    }
    expect(at, 5000, "chain reaches the prompt end");
    expect(steps, 6, "chain length (1000, 2048, 3000, 4096, 4999, 5000)");
  }
  // The rule of before: only the last chunk, and only with no soft point inside it.
  expect(joint_cut_end(0, 5000, 2048, none, none, true), -1, "last-only, not the last chunk");
  expect(joint_cut_end(4096, 5000, 2048, none, none, true), 5000, "last-only, last chunk");
  expect(joint_cut_end(4096, 5000, 2048, none, {4992}, true), -1, "last-only, soft inside the last chunk");
  expect(joint_cut_end(4096, 5000, 2048, {4608}, none, true), -1, "last-only, a bound makes it not the last chunk");
  // A fork sibling's whole suffix in one shared pass: the branch point inside it (soft or a chunk bound), no other soft
  // point inside; a chunk bound before or past the branch point does not stop it.
  using ragon::joint_shared_suffix;
  expect(joint_shared_suffix(10144, 10250, 10208, none, {10208}), 1, "branch point soft, nothing else inside");
  expect(joint_shared_suffix(10144, 10250, 10208, {10240}, {10208}), 1, "chunk bound past the branch point");
  expect(joint_shared_suffix(10208, 10312, 10272, {10240}, {10272}), 1, "chunk bound before the branch point");
  expect(joint_shared_suffix(10176, 10270, 10240, {10240}, none), 1, "branch point on a chunk bound");
  expect(joint_shared_suffix(10144, 10250, 10208, none, {10208, 10224}), 0, "a second soft point inside");
  expect(joint_shared_suffix(10144, 10250, 10208, none, {10176}), 0, "branch point neither soft nor a bound");
  expect(joint_shared_suffix(10208, 10250, 10208, none, {10208}), 0, "branch point at the cursor");
  expect(joint_shared_suffix(10144, 10208, 10208, none, {10208}), 0, "branch point at the prompt end");
  expect(joint_shared_suffix(100, 5000, 1536, none, {64, 1536, 5000}), 1, "soft points outside the suffix do not count");

  // The shared pass on the plans begin_prefill makes. The 10K anchor: x8 forks of a 10,208-token history resumed at
  // 10,144, each suffix crossing the chunk multiple 10,240: one pass of all eight suffixes, with or without trim.
  for (bool trim : {false, true}) {
    const auto fs = forks(8, 10144, 10208, 10250, true, trim);
    expect(shared_rows(fs, true), 8 * 106, trim ? "10K x8 anchor, trim: one pass" : "10K x8 anchor: one pass");
    int passes = 0;
    const auto shared = saves_of(fs[0], true, &passes);
    expect(passes, 1, "10K anchor: one pass");
    // It saves the branch point as a soft entry and nothing at 10,240, which the branch entry supersedes before it and
    // the end-of-prompt snap after it; the cut plan saves both in three passes (two with trim, which drops 10,240).
    expect(shared == std::vector<std::pair<int, bool>>{{10208, true}}, 1, "10K anchor: only the branch saved");
    const auto cut = saves_of(fs[0], false, &passes);
    expect(passes, trim ? 2 : 3, "10K anchor, cut plan: passes");
    using Saves = std::vector<std::pair<int, bool>>;
    const Saves want = trim ? Saves{{10208, true}} : Saves{{10208, true}, {10240, false}};
    expect(cut == want, 1, "10K anchor, cut plan saves");
  }
  // An 8K history (8,640 + a 32-token build turn) x4 crosses no chunk multiple: shared.
  expect(shared_rows(forks(4, 8640, 8672, 8720, true, false), true), 4 * 80, "8K x4: one shared pass");
  expect(shared_rows(forks(2, 8640, 8672, 8720, true, false), true), 2 * 80, "8K x2: one shared pass");
  // The branch point on a chunk multiple is a bound, not an in-pass capture: still shared, saved once as soft.
  {
    const auto fs = forks(4, 10176, 10240, 10270, true, false);
    expect(shared_rows(fs, true), 4 * 94, "branch point on 10,240: shared");
    int passes = 0;
    const auto saved = saves_of(fs[0], true, &passes);
    expect(saved.size() == 1 && saved[0] == std::pair<int, bool>{10240, true}, 1, "branch point on 10,240: saved soft");
  }
  // Not shared: a second soft point inside the suffix (a message end at 10,272, a first-two-messages history), the
  // in-pass capture off, a different cursor, scope or history, more rows than a pass, one sibling.
  {
    auto fs = forks(2, 10144, 10208, 10330, true, false, 10290);
    fs[0].prompt[608] = fs[1].prompt[608] = 1;  // the suffix's boundary is the second message end
    for (Fork& f : fs)
      f.plan = ragon::checkpoint_plan(f.prompt, kBoundary, kLimit, kChunk, kAlign, f.next, f.branch_at, true, false);
    expect(shared_rows(fs, true), -1, "a second soft point inside the suffix");
  }
  expect(shared_rows(forks(4, 10144, 10208, 10250, false, false), false), -1, "in-pass capture off");
  {
    auto fs = forks(2, 10144, 10208, 10250, true, false);
    fs[1].next = 10112;
    expect(shared_rows(fs, true), -1, "different cursors");
    fs = forks(2, 10144, 10208, 10250, true, false);
    fs[1].scope = 5;
    expect(shared_rows(fs, true), -1, "different share scopes");
    fs = forks(2, 10144, 10208, 10250, true, false);
    fs[1].prompt[5000] = 9;
    expect(shared_rows(fs, true), -1, "different histories before the branch point");
  }
  expect(shared_rows(forks(8, 10144, 10208, 10464, true, false), true), -1, "eight 320-token suffixes: over one pass");
  expect(shared_rows(forks(6, 10144, 10208, 10464, true, false), true), 6 * 320, "six 320-token suffixes: one pass");
  expect(shared_rows(forks(1, 10144, 10208, 10250, true, false), true), -1, "one sibling");
  if (failures) return 1;
  std::printf("joint cut tests passed\n");
  return 0;
}
