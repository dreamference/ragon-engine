// Is the blocked BF16 projection (wide.hpp) worth building into the GLM-5.3 stage? One GB10, random weights, no
// model. Every shape a prompt chunk projects, today's kernel (core/glm53/linear.cu) against the blocked one.
//
//   glm53-linear-bench --check          bits only: BF16 and F32 outputs equal at rows around every block edge
//   glm53-linear-bench [--reps N]       the check at 512 rows, then the times, the rule below, and a row sweep
//
// The rule, written before any run, on the shapes with 4,096-wide inputs at 512 rows:
//   build  bits equal and every one at least 3x faster            exit 0
//   stop   any bit differs (exit 1), or any one under 1.5x        exit 3
//   else   between the two: a decision, not a pass                exit 4
// The last lines sum each box's calls into one 512-row chunk. The measured chunk is 3.94 s (130 tokens a second): when
// today's sum is under half of that, this kernel is not the prompt's limit and the rule says stop too (exit 3).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/glm53/linear.cuh"
#include "gpu_test.hpp"
#include "wide.cuh"

using namespace ragon::test;
namespace gpu = ragon::gpu;
namespace today = ragon::kernels::glm53;
namespace wide = ragon::bench::glm53_wide;

namespace {

// Calls a chunk makes on box 0 (layers 0-23: 18 linear-attention, 6 sparse-attention, 21 expert layers) and box 1
// (layers 24-44: 16, 5, 21). The head is not here: only a prompt's last chunk runs it, on one row.
struct Shape {
  const char* name;
  int N, K, box0, box1;
  bool f32;
};
const Shape kShapes[] = {
    {"kda q/k/v", 8192, 4096, 54, 48, false},   {"kda out", 4096, 8192, 18, 16, false},
    {"kda f_a/g_a", 128, 4096, 36, 32, false},  {"kda f_b/g_b", 8192, 128, 36, 32, false},
    {"kda beta", 64, 4096, 18, 16, false},      {"dsa q_a", 1536, 4096, 6, 5, false},
    {"dsa q_b", 16384, 1536, 6, 5, false},      {"dsa kv_a", 512, 4096, 6, 5, false},
    {"dsa key/gate", 128, 4096, 12, 10, false}, {"dsa index q_b", 4096, 1536, 6, 5, false},
    {"dsa index w", 32, 4096, 6, 5, false},     {"dsa out", 4096, 16384, 6, 5, false},
    {"router", 288, 4096, 21, 21, true},        {"shared gate/up", 4096, 4096, 21, 21, false},
    {"shared down", 4096, 2048, 21, 21, false},
};
constexpr int kChunk = 512;
constexpr double kChunkMs = 3940;

void die_on_error() {
  if (const char* e = sync_error()) {
    std::printf("CUDA error: %s\nFAIL\n", e);
    std::exit(1);
  }
}

// BF16 bit patterns of both signs over 2^-8..2^7: sums of such terms change with the order.
gpu::bf16* random_bf16(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<uint16_t> h(n);
  for (auto& b : h) {
    const uint32_t r = rng();
    b = static_cast<uint16_t>((r & 0x807f) | ((119 + (r >> 16) % 16) << 7));
  }
  auto* d = alloc<gpu::bf16>(n);
  h2d(d, h.data(), n * 2);
  return d;
}

template <typename Out, typename Old, typename New>
bool same_bits(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, Old old_kernel, New new_kernel) {
  const size_t n = size_t(M) * N;
  Out *a = alloc<Out>(n), *b = alloc<Out>(n);
  // Different fills, so an output neither kernel stores differs.
  fill(a, 0x11, n * sizeof(Out));
  fill(b, 0x22, n * sizeof(Out));
  old_kernel(x, M, w, N, K, a, nullptr);
  new_kernel(x, M, w, N, K, b, nullptr);
  die_on_error();
  std::vector<char> ha(n * sizeof(Out)), hb(n * sizeof(Out));
  d2h(ha.data(), a, ha.size());
  d2h(hb.data(), b, hb.size());
  free_bytes(a);
  free_bytes(b);
  return ha == hb;
}

bool check(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K) {
  const bool ok = same_bits<gpu::bf16>(x, M, w, N, K, today::linear_bf16, wide::linear_bf16) &&
                  same_bits<float>(x, M, w, N, K, today::linear_bf16_f32out, wide::linear_bf16_f32out);
  if (!ok) std::printf("M %d N %d K %d: bits differ\n", M, N, K);
  return ok;
}

// Median ms of one call. A sample repeats the call until it lasts about 2 ms, so the clock and the launch do not count.
template <typename F>
double ms(int reps, F&& call) {
  const auto sample = [&](int calls) {
    die_on_error();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) call();
    die_on_error();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / calls;
  };
  sample(1);
  const int calls = std::clamp(static_cast<int>(2.0 / sample(1)), 1, 200);
  std::vector<double> t(reps);
  for (double& v : t) v = sample(calls);
  std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
  return t[reps / 2];
}

int run_check() {
  bool ok = true;
  int cases = 0;
  for (int K : {8, 128, 264, 1536, 4096}) {
    const int max_m = 200, max_n = 77;
    gpu::bf16 *x = random_bf16(size_t(max_m) * K, 1 + K), *w = random_bf16(size_t(max_n) * K, 2 + K);
    for (int M : {1, 4, 5, 8, 9, 63, 64, 65, 200})
      for (int N : {1, 8, 13, 77}) {
        ++cases;
        ok &= check(x, M, w, N, K);
      }
    free_bytes(x);
    free_bytes(w);
  }
  std::printf("%d cases\n%s\n", cases, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

int run_bench(int reps) {
  bool same = true;
  double worst = 1e30, sum_old[2] = {}, sum_new[2] = {};
  std::printf("%d rows, median of %d\n%-16s %6s %6s %10s %10s %7s\n", kChunk, reps, "shape", "N", "K", "today ms",
              "blocked ms", "times");
  for (const Shape& s : kShapes) {
    gpu::bf16 *x = random_bf16(size_t(kChunk) * s.K, 11), *w = random_bf16(size_t(s.N) * s.K, 12);
    const bool ok = check(x, kChunk, w, s.N, s.K);
    same &= ok;
    float* y = alloc<float>(size_t(kChunk) * s.N);
    auto* yb = reinterpret_cast<gpu::bf16*>(y);
    const double a = ms(reps, [&] {
      if (s.f32) today::linear_bf16_f32out(x, kChunk, w, s.N, s.K, y, nullptr);
      else today::linear_bf16(x, kChunk, w, s.N, s.K, yb, nullptr);
    });
    const double b = ms(reps, [&] {
      if (s.f32) wide::linear_bf16_f32out(x, kChunk, w, s.N, s.K, y, nullptr);
      else wide::linear_bf16(x, kChunk, w, s.N, s.K, yb, nullptr);
    });
    std::printf("%-16s %6d %6d %10.3f %10.3f %6.2fx%s\n", s.name, s.N, s.K, a, b, a / b, ok ? "" : "  BITS DIFFER");
    if (s.K == 4096) worst = std::min(worst, a / b);
    sum_old[0] += s.box0 * a, sum_old[1] += s.box1 * a;
    sum_new[0] += s.box0 * b, sum_new[1] += s.box1 * b;
    free_bytes(x);
    free_bytes(w);
    free_bytes(y);
  }
  // Where the blocked kernel overtakes. What limits today's kernel shows in the table above: the 512 x 4,096 weights
  // (4 MB) stay in cache and the 8,192 x 4,096 ones do not, so an equal time a product means that memory is not it.
  std::printf("\nrow sweep, N 8192 K 4096\n%6s %10s %10s %7s\n", "rows", "today ms", "blocked ms", "times");
  gpu::bf16 *x = random_bf16(size_t(kChunk) * 4096, 21), *w = random_bf16(size_t(8192) * 4096, 22);
  auto* y = alloc<gpu::bf16>(size_t(kChunk) * 8192);
  for (int M : {1, 4, 5, 8, 16, 32, 64, 128, 256, 512}) {
    const double a = ms(reps, [&] { today::linear_bf16(x, M, w, 8192, 4096, y, nullptr); });
    const double b = ms(reps, [&] { wide::linear_bf16(x, M, w, 8192, 4096, y, nullptr); });
    std::printf("%6d %10.3f %10.3f %6.2fx\n", M, a, b, a / b);
  }
  std::printf("\n");
  for (int box : {0, 1})
    std::printf("box %d, one chunk's projections: today %.0f ms, blocked %.0f ms\n", box, sum_old[box], sum_new[box]);
  // Both boxes work on a prompt at once, so the slower one sets the chunk's time.
  const bool minor = std::max(sum_old[0], sum_old[1]) < kChunkMs / 2;
  const char* verdict = !same ? "stop: bits differ"
                        : minor ? "stop: today's kernel is under half of a chunk"
                        : worst < 1.5 ? "stop: under 1.5x"
                        : worst < 3 ? "between 1.5x and 3x: needs a decision"
                                    : "build";
  std::printf("smallest gain at K 4096: %.2fx\n%s\n", worst, verdict);
  return !same ? 1 : minor || worst < 1.5 ? 3 : worst < 3 ? 4 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--check")) return run_check();
  int reps = 7;
  if (argc == 3 && !std::strcmp(argv[1], "--reps")) reps = std::atoi(argv[2]);
  else if (argc != 1) reps = 0;
  if (reps < 1) {
    std::fprintf(stderr, "usage: %s [--check | --reps N]\n", argv[0]);
    return 2;
  }
  return run_bench(reps);
}
