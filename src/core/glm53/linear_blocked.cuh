// The blocked BF16 projection for prompt chunks (linear_blocked.hpp has the rule), and the choice between it and the
// row kernel of linear.cuh. Both give the same bits, so the choice only decides the time.
#pragma once
#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

namespace blocked {
// y [M][N] = x [M][K] . W [N][K]^T with the bits of linear.cuh's functions of the same name. K % 8 == 0 and
// N <= blocked::kMaxCols, else std::invalid_argument.
void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);
}  // namespace blocked

enum class Projection { kReference, kBlocked };

// Whether project() may use the blocked kernel. Off at start; the stage sets it once, before its first run.
void allow_blocked_projection(bool on);

// A layer's projection: the blocked kernel when allowed and blocked::takes(M, N, K), else linear.cuh's. Returns the
// kernel it launched. The head does not go through here: it runs one row of a width that was never measured.
Projection project(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s);
Projection project_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s);

}  // namespace ragon::kernels::glm53
