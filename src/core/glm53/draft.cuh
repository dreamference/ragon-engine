// GLM-5.3-Flash draft layer (checkpoint layer 45, the one next-token-prediction layer; tests/glm53/ref_draft.py):
// the small operators it needs beyond the target layers' (glm53_model.cu composes them).
#pragma once
#include <cstddef>
#include <cstdint>

#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

// x[i] = bf16(x[i] + y[i]) for n values: the draft layer's plain residual (it has no hyper-connection streams).
void add_bf16(gpu::bf16* x, const gpu::bf16* y, size_t n, gpu::Stream s);

// The largest |x[i]| of n BF16 values into *out (device F32). n % 4 == 0.
void amax_bf16(const gpu::bf16* x, size_t n, float* out, gpu::Stream s);

// The index of the first of n F32 values that is a NaN or an infinity into *at (device); 0x7f7f7f7f when all are finite.
void first_nonfinite(const float* x, int n, int* at, gpu::Stream s);

}  // namespace ragon::kernels::glm53
