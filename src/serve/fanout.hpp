// The wide regime's block (BATCHING §5.8 stage 11, eng-parallel-streams-gb10): how many rows each drafting request
// verifies once a pass at the startup block no longer holds them all.
//
// A batched speculative pass verifies at most `rows` rows (kernels::kMaxStreamRows, 64). Above rows / base drafting
// requests (5 at --draft-block 12) the startup block splits them over two passes or, above the plain threshold, gave
// way to plain steps (one token a pass each: 7 streams wrote 7 tokens in a 96 ms pass on GB10). The wide regime takes
// over there, and its block is the largest that keeps every drafting request in one pass: rows / drafting, at least 2
// and at most the startup block (the drafter's buffers are sized for it). 6 drafting -> 10, 8 -> 8, 16 -> 4, 32 -> 2
// (stage 11's fixed block, kept where it was measured). A pass costs about 90 ms plus 1 ms a row on GB10, so a full
// verify writes the most tokens per ms. Greedy output is unchanged by the block; a sampled one keeps its distribution.
// Host only: tests/fanout_tests.cpp checks it without a GPU.
#pragma once

#include <algorithm>

namespace ragon::serve {

// Above this many drafting requests the wide regime holds: the startup block no longer fits them in one pass.
inline int fanout_wide_above(int base_block, int rows) { return std::max(1, rows / std::max(1, base_block)); }

// The block for `drafting` requests in the wide regime.
inline int fanout_wide_block(int drafting, int base_block, int rows) {
  return std::clamp(rows / std::max(1, drafting), std::min(2, base_block), base_block);
}

}  // namespace ragon::serve
