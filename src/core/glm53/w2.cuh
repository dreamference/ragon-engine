// A draft step's token without reading the whole head (w2.hpp has the 2-bit form). Rule: the 2-bit copy scores the
// vocabulary, its best 32 are scored again by the full head's own rows, with the bits the full pass gives them, and the
// best of those is the draft: the full head's own best token whenever that is among the 32. A draft is a proposal, the
// target's pass decides, so the copy can cost an accepted draft and never changes an answer.
#pragma once
#include <cstddef>
#include <cstdint>

#include "backend/device.hpp"
#include "core/glm53/w2.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53 {

constexpr size_t w2_words(int64_t N, int64_t K) { return size_t(N) * size_t(K / kW2Group); }
constexpr size_t w2_bytes(int64_t N, int64_t K) { return w2_words(N, K) * (sizeof(W2Word) + 1); }

// The pack in two passes on the stream: the bits of the head's largest group scale into *top (device), which the caller
// reads back and gives to w2_factor; then the levels and scales for that factor.
void w2_top(const gpu::bf16* w, int64_t N, int64_t K, uint32_t* top, gpu::Stream s);
void w2_pack(const gpu::bf16* w, int64_t N, int64_t K, float factor, W2Word* q, uint8_t* scales, gpu::Stream s);

// y [N] F32 = the 2-bit rows times x [K] BF16.
void w2_scores(const gpu::bf16* x, const W2& w, int N, int K, float* y, gpu::Stream s);

// The step on the stream: x [K] is the draft layer's output, `full` the head as the stage holds it, scores [N] and
// work [draft_work_floats()] scratch. Returns where in `work` the step's result lies; the host needs its `pick` only.
size_t draft_work_floats();
const DraftStep* draft_step(const gpu::bf16* x, const W2& low, const gpu::bf16* full, int N, int K, float* scores,
                            float* work, gpu::Stream s);
const DraftStep* draft_step(const gpu::bf16* x, const W2& low, const W8& full, int N, int K, float* scores,
                            float* work, gpu::Stream s);
// Its last part. Rule: the draft is the largest score, the lower token on a tie (the rule of the target's own pick); a
// score that is not finite is the pick wherever it stands, for the host to refuse as it refuses such a target row.
void draft_choice(const DraftKept* kept, DraftPick* pick, gpu::Stream s);

}  // namespace ragon::kernels::glm53
