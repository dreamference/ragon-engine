// GLM-5.3-Flash projections on the GPU's matrix units (linear_matrix.hpp has the rule).
#pragma once
#include "backend/device.hpp"
#include "core/glm53/linear_matrix.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53::matrix {

// y [M][N] = x [M][K] . W [N][K]^T, one rounding to BF16, or F32 out. takes(N, K), M > 0, x and W on 16 bytes and y on two
// of its values, else std::invalid_argument. An 8-bit W is summed as its integers, exact in BF16, and row n's sum is
// multiplied by s[n]: sum |x q| before the scale must stay below 2^128, as sum |x w| must for 16 bits.
void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s);

// One product a head, in the same sums: y [M][heads][N] = x [M][heads][K] . (rows first + h * step on, N of them, of W
// [..][K])^T for head h: the attention's results through each head's value rows.
void heads_bf16(const gpu::bf16* x, int M, int heads, const gpu::bf16* w, int first, int step, int N, int K, gpu::bf16* y,
                gpu::Stream s);
void heads_bf16(const gpu::bf16* x, int M, int heads, const W8& w, int first, int step, int N, int K, gpu::bf16* y,
                gpu::Stream s);

}  // namespace ragon::kernels::glm53::matrix
