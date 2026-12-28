// Compile the actual bench front end against host memory. Kernel stand-ins advance the replay clock.
#include <chrono>
#include <string_view>

namespace {
struct FixtureClock {
  using Clock = std::chrono::steady_clock;
  static inline Clock::time_point time{};
  static auto now() { return time; }
};
}  // namespace

#define GLM53_BENCH_CLOCK FixtureClock
#include "bench.cu"

namespace ragon::kernels::glm53 {
void linear_bf16(const gpu::bf16*, int m, const gpu::bf16*, int n, int, gpu::bf16* y, gpu::Stream) {
  FixtureClock::time += std::chrono::milliseconds(3);
  std::fill_n(y, size_t(m) * n, 0);
}
void linear_bf16_f32out(const gpu::bf16*, int m, const gpu::bf16*, int n, int, float* y, gpu::Stream) {
  FixtureClock::time += std::chrono::milliseconds(3);
  std::fill_n(y, size_t(m) * n, 0.0f);
}
void linear_bf16(const gpu::bf16* x, int m, const W8&, int n, int k, gpu::bf16* y, gpu::Stream s) {
  linear_bf16(x, m, x, n, k, y, s);
}
void linear_bf16_f32out(const gpu::bf16* x, int m, const W8&, int n, int k, float* y, gpu::Stream s) {
  linear_bf16_f32out(x, m, x, n, k, y, s);
}
void w8_pack(const gpu::bf16*, int64_t, int64_t, int8_t*, float*, gpu::Stream) {}
}  // namespace ragon::kernels::glm53

namespace ragon::kernels::glm53::blocked {
static void advance_clock(int n, int k) {
  const bool slow = n == 4096 && ((k == 8192 && gpu::fault("kda out")) || (k == 16384 && gpu::fault("dsa out")));
  FixtureClock::time += std::chrono::milliseconds(slow ? 4 : 1);
}
void linear_bf16(const gpu::bf16*, int m, const gpu::bf16*, int n, int k, gpu::bf16* y, gpu::Stream) {
  advance_clock(n, k);
  std::fill_n(y, size_t(m) * n, gpu::fault("bf16 mismatch") ? 1 : 0);
}
void linear_bf16_f32out(const gpu::bf16*, int m, const gpu::bf16*, int n, int k, float* y, gpu::Stream) {
  advance_clock(n, k);
  std::fill_n(y, size_t(m) * n, gpu::fault("f32 mismatch") ? 1.0f : 0.0f);
}
void linear_bf16(const gpu::bf16* x, int m, const W8&, int n, int k, gpu::bf16* y, gpu::Stream s) {
  linear_bf16(x, m, x, n, k, y, s);
}
void linear_bf16_f32out(const gpu::bf16* x, int m, const W8&, int n, int k, float* y, gpu::Stream s) {
  linear_bf16_f32out(x, m, x, n, k, y, s);
}
}  // namespace ragon::kernels::glm53::blocked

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
