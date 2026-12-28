// A layer's projection: the one place that chooses its kernel.
#pragma once
#include "backend/device.hpp"
#include "core/glm53/linear.cuh"
#include "core/glm53/linear_matrix.cuh"

namespace ragon::kernels::glm53 {

// The matrix units take every shape they can (linear_matrix.hpp: by N and K, never by M, so a token's bits do not
// depend on the piece it stands in), which is every projection of the model; the row kernel (linear.cuh) takes the
// others. The head does not go through here: it runs one row of a width never measured.
template <typename W>
void project(const gpu::bf16* x, int M, const W& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  if (matrix::takes(N, K)) return matrix::linear_bf16(x, M, w, N, K, y, s);
  linear_bf16(x, M, w, N, K, y, s);
}
template <typename W>
void project_f32out(const gpu::bf16* x, int M, const W& w, int N, int K, float* y, gpu::Stream s) {
  if (matrix::takes(N, K)) return matrix::linear_bf16_f32out(x, M, w, N, K, y, s);
  linear_bf16_f32out(x, M, w, N, K, y, s);
}

}  // namespace ragon::kernels::glm53
