// GLM-5.3-Flash linear attention (KDA, Kimi delta attention): the per-layer core between the projections and
// o_proj, for M consecutive tokens of one conversation (docs/glm53-advisor-seq.md section 1.1).
#pragma once
#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

constexpr int kKdaHeadDim = 128;
constexpr int kKdaConv = 4;  // conv width; the window keeps kKdaConv - 1 inputs

// In: q, k, v [M][C] (the projections before the conv), f [M][C] (f_b(f_a(x)), before dt_bias), b [M][heads]
// (b_proj(x)), gate [M][C] (g_b(g_a(x))), all BF16; C = heads * 128. Weights: {q,k,v}_conv [C][4] F32, dt_bias [C],
// A_log [heads] F32, o_norm [128] BF16. State, read and written: S [heads][128 k][128 v] F32 and the conv window
// [3 (q, k, v)][3 taps, oldest first][C] F32. Out [M][C] BF16: the gated-normed output, o_proj's input.
// Tokens run in order inside the launch, so a prompt in one call and the same tokens one by one give the same bits.
// trace (diagnosis only, nullptr in serving): [M][4][C] BF16, the conv + SiLU outputs q, k, v and the recurrence
// output o before the gated norm, so tests/glm53/audit_kda.py can judge each step from the kernel's own input.
// steps (a drafted batch, nullptr otherwise): after each of the first `nsteps` tokens the state and the window as they
// stand then, kda_step_floats(heads) floats a token (state, then window, the layouts above), so dropping the rows
// after token t is a copy of step t back (the recurrence cannot be undone). nsteps < M: the last token's is `state`.
size_t kda_step_floats(int heads);
void kda_core(const gpu::bf16* q, const gpu::bf16* k, const gpu::bf16* v, const gpu::bf16* f, const gpu::bf16* b,
              const gpu::bf16* gate, const float* q_conv, const float* k_conv, const float* v_conv,
              const float* dt_bias, const float* A_log, const gpu::bf16* o_norm, float* state, float* window,
              int M, int heads, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace = nullptr, float* steps = nullptr,
              int nsteps = 0);

}  // namespace ragon::kernels::glm53
