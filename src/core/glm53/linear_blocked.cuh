// The blocked BF16 projection for prompt chunks (linear_blocked.hpp has the rule), and the choice between it and the
// row kernel of linear.cuh. Both give the same bits, so the choice only decides the time.
#pragma once
#include "backend/device.hpp"
#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.hpp"

namespace ragon::kernels::glm53 {

namespace blocked {
// y [M][N] = x [M][K] . W [N][K]^T with the bits of linear.cuh's functions of the same name. K % 8 == 0 and
// N <= blocked::kMaxCols, else std::invalid_argument.
void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);
}  // namespace blocked

namespace blocked {
// Whether a call goes to the blocked kernel: `most` allows it and takes(M, N, K). std::invalid_argument when neither
// kernel can run the sizes.
bool chosen(Projection most, int M, int N, int K);
}  // namespace blocked

// A layer's projection: the blocked kernel when blocked::chosen, else linear.cuh's. A weight type the blocked kernel
// does not read has linear.cuh's kernel alone and stays on it. The head does not go through here: it runs one row of a
// width that was never measured.
template <typename W>
void project(Projection most, const gpu::bf16* x, int M, const W& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  const bool wide = blocked::chosen(most, M, N, K);
  if constexpr (requires { blocked::linear_bf16(x, M, w, N, K, y, s); }) {
    if (wide) return blocked::linear_bf16(x, M, w, N, K, y, s);
  }
  linear_bf16(x, M, w, N, K, y, s);
}
template <typename W>
void project_f32out(Projection most, const gpu::bf16* x, int M, const W& w, int N, int K, float* y, gpu::Stream s) {
  const bool wide = blocked::chosen(most, M, N, K);
  if constexpr (requires { blocked::linear_bf16_f32out(x, M, w, N, K, y, s); }) {
    if (wide) return blocked::linear_bf16_f32out(x, M, w, N, K, y, s);
  }
  linear_bf16_f32out(x, M, w, N, K, y, s);
}

}  // namespace ragon::kernels::glm53
