// Compile the actual bench front end against host memory. Only the device operations and kernels are substituted.
#include "bench.cu"

namespace ragon::kernels::glm53 {
void linear_bf16(const gpu::bf16*, int m, const gpu::bf16*, int n, int, gpu::bf16* y, gpu::Stream) {
  std::fill_n(y, size_t(m) * n, 0);
}
void linear_bf16_f32out(const gpu::bf16*, int m, const gpu::bf16*, int n, int, float* y, gpu::Stream) {
  std::fill_n(y, size_t(m) * n, 0.0f);
}
}  // namespace ragon::kernels::glm53

namespace ragon::bench::glm53_wide {
void linear_bf16(const gpu::bf16*, int m, const gpu::bf16*, int n, int, gpu::bf16* y, gpu::Stream) {
  std::fill_n(y, size_t(m) * n, gpu::fault("bf16 mismatch") ? 1 : 0);
}
void linear_bf16_f32out(const gpu::bf16*, int m, const gpu::bf16*, int n, int, float* y, gpu::Stream) {
  std::fill_n(y, size_t(m) * n, gpu::fault("f32 mismatch") ? 1.0f : 0.0f);
}
}  // namespace ragon::bench::glm53_wide

// Different slower stages, exactly half, equal-duration stages, and the two microbench boundaries.
constexpr PairTrace pass{{{10, 5}, {8, 0}}}, stop{{{8, 8}, {10, 4}}}, tie{{{10, 5}, {10, 4}}};
static_assert(verdict(3, pass).code == 0 && verdict(3, stop).code == 3 && verdict(3, tie).code == 3);
static_assert(verdict(3, std::nullopt).code == 4 && verdict(1.49, std::nullopt).code == 3);
static_assert(verdict(1.5, pass).code == 4 && verdict(2.99, pass).code == 4 && verdict(1.49, pass).code == 3);
