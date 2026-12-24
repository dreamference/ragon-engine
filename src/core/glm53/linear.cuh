// GLM-5.3-Flash BF16 projections (every mixer projection, the shared expert, the router input side, the head):
// y [M][N] = x [M][K] . W [N][K]^T, F32 accumulation, one rounding to BF16 (or F32 out where the model keeps F32).
// Row-invariant: a row's result does not depend on M or on the other rows (the decode step and the prompt's
// chunk give the same bits for the same token). K % 8 == 0.
#pragma once
#include "backend/device.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53 {

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);
// The same with W stored at 8 bits (w8.cuh): each element read as s[n] * q in F32, the sum as above.
void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s);
// Row ids[i] of W [N][K] alone, for i < n (ids on the device): y[i] has the bits linear_bf16_f32out gives column ids[i]
// for the same x [K], because it is the same kernel. An id outside [0, N) gives a NaN and reads nothing.
void linear_rows_f32out(const gpu::bf16* x, const gpu::bf16* w, int N, int K, const int* ids, int n, float* y,
                        gpu::Stream s);
void linear_rows_f32out(const gpu::bf16* x, const W8& w, int N, int K, const int* ids, int n, float* y, gpu::Stream s);
// The embedding: streams [M][4][D] = embed[token] copied into each of the four streams (an 8-bit row: each element
// s * q rounded to BF16).
void embed_streams(const int* tokens, int M, const gpu::bf16* embed, int D, gpu::bf16* streams, gpu::Stream s);
void embed_streams(const int* tokens, int M, const W8& embed, int D, gpu::bf16* streams, gpu::Stream s);

}  // namespace ragon::kernels::glm53
