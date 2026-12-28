// The blocked projection for prompt chunks (linear_blocked.hpp has the rule; the bits of linear.cuh's row kernel), and
// project(), which chooses a projection's kernel.
#pragma once
#include "backend/device.hpp"
#include "core/glm53/linear.cuh"
#include "core/glm53/linear_matrix.cuh"

namespace ragon::kernels::glm53 {

namespace blocked {
// y [M][N] = x [M][K] . W [N][K]^T with the bits of linear.cuh's functions of the same name. K % 8 == 0 and
// N <= blocked::kMaxCols and K <= blocked::kMaxInputs, else std::invalid_argument. W as stored: BF16, or 8 bits (w8.cuh).
void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);
void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s);
// Whether a call goes to the blocked kernel: takes(M, N, K), a prompt chunk's rows. std::invalid_argument when neither
// kernel can run the sizes.
bool chosen(int M, int N, int K);
}  // namespace blocked

// A layer's projection. The one place of choice: the matrix units take every shape they can (linear_matrix.hpp: by N and
// K, never by M, so a token's bits do not depend on the piece it stands in); the others go to the blocked kernel when
// blocked::chosen, else to linear.cuh's. The head does not go through here: it runs one row of a width never measured.
template <typename W>
void project(const gpu::bf16* x, int M, const W& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  if (matrix::takes(N, K)) return matrix::linear_bf16(x, M, w, N, K, y, s);
  if (blocked::chosen(M, N, K)) return blocked::linear_bf16(x, M, w, N, K, y, s);
  linear_bf16(x, M, w, N, K, y, s);
}
template <typename W>
void project_f32out(const gpu::bf16* x, int M, const W& w, int N, int K, float* y, gpu::Stream s) {
  if (matrix::takes(N, K)) return matrix::linear_bf16_f32out(x, M, w, N, K, y, s);
  if (blocked::chosen(M, N, K)) return blocked::linear_bf16_f32out(x, M, w, N, K, y, s);
  linear_bf16_f32out(x, M, w, N, K, y, s);
}

}  // namespace ragon::kernels::glm53
