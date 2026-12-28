// The projections' time by form: one GPU, random weights, no model.
//   glm53-linear-matrix-bench [--reps N] [ROWS...]        (default rows: 512 2048)
// Per shape and row count, median ms of N samples: the kernel that adds number by number (row kernel up to 15 rows,
// blocked kernel from 16) with 16-bit weights and with 8-bit ones, the engine's drafter GEMM (gemm_bf16, 16 bits, F32
// out), and the matrix-unit projections with 16 and with 8 bits. Then the sums over one piece on each box.
// Every call takes the next of many copies of W, 512 MB (8 bits: 256 MB) in all: a step finds no W in the L2 cache.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.cuh"
#include "core/glm53/linear_matrix.cuh"
#include "core/kernels.cuh"

namespace gpu = ragon::gpu;
namespace g = ragon::kernels::glm53;

namespace {

// Calls a piece makes on box 0 (layers 0-23) and box 1 (layers 24-44), as bench.cu counts them.
struct Shape {
  const char* name;
  int N, K, box0, box1;
};
constexpr Shape kShapes[] = {
    {"kda q/k/v", 8192, 4096, 54, 48},   {"kda out", 4096, 8192, 18, 16},     {"kda f_a/g_a", 128, 4096, 36, 32},
    {"kda f_b/g_b", 8192, 128, 36, 32},  {"kda beta", 64, 4096, 18, 16},      {"dsa q_a", 1536, 4096, 6, 5},
    {"dsa q_b", 16384, 1536, 6, 5},      {"dsa kv_a", 512, 4096, 6, 5},       {"dsa key/gate", 128, 4096, 12, 10},
    {"dsa index q_b", 4096, 1536, 6, 5}, {"dsa index w", 32, 4096, 6, 5},     {"dsa out", 4096, 16384, 6, 5},
    {"router", 288, 4096, 21, 21},       {"shared gate/up", 4096, 4096, 21, 21}, {"shared down", 4096, 2048, 21, 21}};
constexpr int kForms = 5;
constexpr const char* kNames[kForms] = {"add bf16", "add w8", "gemm_bf16", "matrix bf16", "matrix w8"};

void checked(gpu::Error e, const char* what) {
  if (e == gpu::kSuccess) return;
  std::fprintf(stderr, "%s: %s\n", what, gpu::error_string(e));
  std::exit(1);
}

// Ms a call: a sample repeats it for about 2 ms, so the clock and the wait at its end do not count.
template <typename Fn>
double sample(Fn&& call, int calls) {
  checked(gpu::device_sync(), "before a sample");
  const auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < calls; ++i) call(i);
  checked(gpu::device_sync(), "a sample");
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / calls;
}
template <typename Fn>
double median_ms(Fn&& call, int reps) {
  (void)sample(call, 1);
  const int calls = std::clamp(int(2.0 / std::max(sample(call, 1), 1e-3)), 1, 200);
  std::vector<double> t(reps);
  for (double& v : t) v = sample(call, calls);
  std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
  return t[reps / 2];
}

}  // namespace

int main(int argc, char** argv) {
  int reps = 9;
  std::vector<int> rows;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
    else rows.push_back(std::atoi(argv[i]));
  }
  if (rows.empty()) rows = {512, 2048};
  const int most = *std::max_element(rows.begin(), rows.end());
  if (*std::min_element(rows.begin(), rows.end()) < 1 || most > 4096) return std::fprintf(stderr, "rows: 1 to 4096\n"), 2;
  constexpr size_t kWeights = size_t(4096) * 16384, kCopies = 4;
  const size_t inputs = size_t(most) * 16384;
  std::vector<uint16_t> h(std::max(kWeights, inputs));
  std::mt19937 rng(7);
  for (auto& v : h) v = uint16_t((rng() & 0x807f) | ((118 + rng() % 8) << 7));
  gpu::bf16 *x, *w;
  int8_t* q;
  float *s, *y;
  checked(gpu::device_alloc(&x, inputs * 2), "x"), checked(gpu::device_alloc(&w, kCopies * kWeights * 2), "w");
  checked(gpu::device_alloc(&q, kCopies * kWeights), "q"), checked(gpu::device_alloc(&s, 16384 * 4), "s");
  checked(gpu::device_alloc(&y, inputs * 4), "y");
  checked(gpu::memcpy_sync(x, h.data(), inputs * 2, gpu::kH2D), "x");
  for (size_t c = 0; c < kCopies; ++c)
    checked(gpu::memcpy_sync(w + c * kWeights, h.data(), kWeights * 2, gpu::kH2D), "w");
  for (const int M : rows) {
    std::printf("%d rows, ms a call\n%-15s%6s%6s", M, "", "N", "K");
    for (const char* n : kNames) std::printf("%13s", n);
    std::printf("%10s\n", "Tflop/s");
    double box[2][kForms] = {};
    for (const Shape& c : kShapes) {
      const int N = c.N, K = c.K;
      const size_t one = size_t(N) * K, copies = kCopies * kWeights / one;
      const auto wide = [&](int i) { return w + i % copies * one; };
      for (size_t c = 0; c < copies; ++c) g::w8_pack(w, N, K, q + c * one, s, nullptr);
      const auto w8 = [&](int i) { return g::W8{q + i % copies * one, s}; };
      auto* out = reinterpret_cast<gpu::bf16*>(y);
      const double t[kForms] = {
          median_ms([&](int i) { g::blocked::chosen(M, N, K) ? g::blocked::linear_bf16(x, M, wide(i), N, K, out, nullptr)
                                                          : g::linear_bf16(x, M, wide(i), N, K, out, nullptr); }, reps),
          median_ms([&](int i) { g::blocked::chosen(M, N, K) ? g::blocked::linear_bf16(x, M, w8(i), N, K, out, nullptr)
                                                          : g::linear_bf16(x, M, w8(i), N, K, out, nullptr); }, reps),
          median_ms([&](int i) { ragon::kernels::gemm_bf16(x, M, wide(i), y, N, K, nullptr); }, reps),
          median_ms([&](int i) { g::matrix::linear_bf16(x, M, wide(i), N, K, out, nullptr); }, reps),
          median_ms([&](int i) { g::matrix::linear_bf16(x, M, w8(i), N, K, out, nullptr); }, reps)};
      std::printf("%-15s%6d%6d", c.name, N, K);
      for (int f = 0; f < kForms; ++f) {
        std::printf("%13.4f", t[f]);
        box[0][f] += c.box0 * t[f], box[1][f] += c.box1 * t[f];
      }
      std::printf("%10.1f\n", 2e-9 * M * N * K / t[3]);
    }
    for (int b = 0; b < 2; ++b) {
      std::printf("one piece, box %d           ", b);
      for (const double v : box[b]) std::printf("%13.1f", v);
      std::printf("\n");
    }
  }
  return 0;
}
