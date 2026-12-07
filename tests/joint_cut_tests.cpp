// Host-side checks of the joint-prefill cut rule (core/joint_cut.hpp, Engine::joint_chunk_end), no GPU: a chunk is
// kResumeAlign-aligned tokens long, ends at the first bound or soft point inside it, never at one at or before the
// cursor, and the rule of before (RAGON_JOINT_LAST) takes only a last chunk with no soft point inside.
#include <cstdio>
#include <vector>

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
  if (failures) return 1;
  std::printf("joint cut tests passed\n");
  return 0;
}
