// GLM-5.3-Flash residual kernels: the manifold-constrained hyper-connection (mHC) around every sub-block, the
// block RMSNorm and the final stream mean (docs/glm53-advisor-seq.md section 1). Streams are BF16 [M][4][D].
#pragma once
#include "backend/device.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53 {

constexpr int kStreams = 4;     // hc_mult
constexpr int kHcWeights = 24;  // (2 + 4) * 4: pre, post, comb
constexpr int kSinkhornIters = 20;
constexpr int kHcParts = 8 * kHcWeights;  // mhc_pre's scratch per row: 8 partial sums of each projection

// Per token: f = rmsnorm_unweighted(x flattened, F32) . fn^T (24 values; fn BF16 [24][4D]); post [M][4] F32,
// comb [M][4][4] F32 (softmax rows, then Sinkhorn: one column pass, then 19 row+column passes, each sum + 1e-6),
// collapsed [M][D] = bf16(sum_n pre[n] x[n]) summed in F32. `parts` is scratch of M * kHcParts floats. D % 256 == 0.
void mhc_pre(const gpu::bf16* x, const gpu::bf16* fn, const float* base, const float* scale, int M, int D,
             float eps, float* parts, float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s);
// The same with fn stored at 8 bits (w8.cuh): each element read as s[j] * q in F32.
void mhc_pre(const gpu::bf16* x, const W8& fn, const float* base, const float* scale, int M, int D, float eps,
             float* parts, float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s);
// out[n] = bf16(bf16(bf16(post[n]) y) + bf16(sum_m bf16(comb[m][n]) residual[m])), the mix summed in F32 in stream
// order. `out` may be `residual` (in place). D % 2 == 0.
void mhc_post(const gpu::bf16* y, const float* post, const float* comb, const gpu::bf16* residual, gpu::bf16* out,
              int M, int D, gpu::Stream s);
// The block norm: out = bf16(bf16(x * rsqrt(mean x^2 + eps)) * w), statistics in F32. D % 256 == 0.
void rmsnorm(const gpu::bf16* x, const gpu::bf16* w, int M, int D, float eps, gpu::bf16* out, gpu::Stream s);
// After the last layer: out [M][D] = bf16(sum_n x[n] / 4) (torch's BF16 mean: F32 sum, one rounding).
void stream_mean(const gpu::bf16* x, int M, int D, gpu::bf16* out, gpu::Stream s);

}  // namespace ragon::kernels::glm53
