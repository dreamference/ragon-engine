// Compile the actual bench front end against host memory. Only the device operations and kernels are substituted.
#include <string_view>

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

// Replay the production shape table with exactly one gain changed; every other shape just qualifies.
constexpr bool gate_for(std::string_view name, bool gated) {
  for (const auto& changed : kShapes) {
    if (name != changed.name) continue;
    for (double gain : {1.49, 1.5, 2.99, 3.0}) {
      double worst = 1e30;
      for (const auto& s : kShapes)
        worst = minimum_gated_gain(worst, s, &s == &changed ? gain : 3.0);
      const int expected = !gated || gain == 3.0 ? 0 : (gain < 1.5 ? 3 : 4);
      if (verdict(worst, pass).code != expected) return false;
    }
    return true;
  }
  return false;
}
static_assert(gate_for("kda out", true));
static_assert(gate_for("dsa out", true));
static_assert(gate_for("kda q/k/v", true) && gate_for("shared gate/up", true) && gate_for("router", true));
static_assert(gate_for("dsa index q_b", false) && gate_for("shared down", false));
