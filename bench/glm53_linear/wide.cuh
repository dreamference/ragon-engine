// y [M][N] = x [M][K] . W [N][K]^T with the bits of core/glm53/linear.cuh, for many rows (wide.hpp). K % 8 == 0.
// A candidate under measurement: the model does not call it.
#pragma once
#include "backend/device.hpp"

namespace ragon::bench::glm53_wide {

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);

}  // namespace ragon::bench::glm53_wide
