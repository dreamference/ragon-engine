// The blocked projection (core/glm53/linear_blocked.hpp) against the row kernel: one GB10, random weights, no
// model. Every shape a prompt chunk projects, the row kernel, "today" (core/glm53/linear.cu), against the blocked one.
//
//   glm53-linear-bench --check          bits only: BF16 and F32 outputs equal at rows around every block edge, with
//                                       the weights as BF16 and at 8 bits (core/glm53/w8.cuh)
//   glm53-linear-bench [--w8] [--reps N] [--trace-ms chunk0 linear0 chunk1 linear1]      --w8: times with 8 bits
// Supply both stages of the same baseline 512-row chunk. Stop below half linear time on a slowest stage or below
// 1.5x on any 4096-input shape or either attention output projection. All must reach 3x to qualify for model tests
// with a passing trace. Missing trace or intermediate gain needs a decision. Standalone estimates are diagnostic.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.cuh"

namespace gpu = ragon::gpu;
namespace today = ragon::kernels::glm53;
namespace wide = ragon::kernels::glm53::blocked;

namespace {

// Calls a chunk makes on box 0 (layers 0-23: 18 linear-attention, 6 sparse-attention, 21 expert layers) and box 1
// (layers 24-44: 16, 5, 21). The head is not here: only a prompt's last chunk runs it, on one row.
struct Shape {
  const char* name;
  int N, K, box0, box1;
  bool f32;
};
constexpr Shape kShapes[] = {
    {"kda q/k/v", 8192, 4096, 54, 48, false},   {"kda out", 4096, 8192, 18, 16, false},
    {"kda f_a/g_a", 128, 4096, 36, 32, false},  {"kda f_b/g_b", 8192, 128, 36, 32, false},
    {"kda beta", 64, 4096, 18, 16, false},      {"dsa q_a", 1536, 4096, 6, 5, false},
    {"dsa q_b", 16384, 1536, 6, 5, false},      {"dsa kv_a", 512, 4096, 6, 5, false},
    {"dsa key/gate", 128, 4096, 12, 10, false}, {"dsa index q_b", 4096, 1536, 6, 5, false},
    {"dsa index w", 32, 4096, 6, 5, false},     {"dsa out", 4096, 16384, 6, 5, false},
    {"router", 288, 4096, 21, 21, true},        {"shared gate/up", 4096, 4096, 21, 21, false},
    {"shared down", 4096, 2048, 21, 21, false},
};
constexpr double minimum_gated_gain(double worst, const Shape& s, double gain) {
  if (s.K == 4096 || (s.N == 4096 && (s.K == 8192 || s.K == 16384))) return std::min(worst, gain);
  return worst;
}

constexpr int kChunk = 512;

void checked(gpu::Error status, const char* operation) {
  if (status != gpu::kSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, gpu::error_string(status));
    std::exit(1);
  }
}

template <typename T>
T* alloc(size_t count) {
  T* ptr = nullptr;
  checked(gpu::device_alloc(&ptr, count * sizeof(T)), "allocate");
  return ptr;
}

void finish_launches() {
  checked(gpu::last_error(), "launch");
  checked(gpu::device_sync(), "synchronize");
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
  checked(gpu::memcpy_sync(d, h.data(), n * sizeof(*d), gpu::kH2D), "upload");
  return d;
}

// Random weights [N][K] on the device in the form a kernel reads; `free` gives the memory back.
template <typename WT>
struct Weights;
template <>
struct Weights<const gpu::bf16*> {
  gpu::bf16* w;
  Weights(int N, int K, unsigned seed) : w(random_bf16(size_t(N) * K, seed)) {}
  const gpu::bf16* view() const { return w; }
  void free() { checked(gpu::device_free(w), "free"); }
};
template <>
struct Weights<today::W8> {
  int8_t* q;
  float* s;
  Weights(int N, int K, unsigned seed) : q(alloc<int8_t>(size_t(N) * K)), s(alloc<float>(N)) {
    gpu::bf16* w = random_bf16(size_t(N) * K, seed);
    today::w8_pack(w, N, K, q, s, nullptr);
    finish_launches();
    checked(gpu::device_free(w), "free");
  }
  today::W8 view() const { return {q, s}; }
  void free() { checked(gpu::device_free(q), "free"), checked(gpu::device_free(s), "free"); }
};

template <typename Out, typename WT, typename Old, typename New>
bool same_bits(const gpu::bf16* x, int M, const WT& w, int N, int K, Old old_kernel, New new_kernel) {
  const size_t n = size_t(M) * N;
  Out *a = alloc<Out>(n), *b = alloc<Out>(n);
  // Different fills, so an output neither kernel stores differs.
  checked(gpu::memset_sync(a, 0x11, n * sizeof(Out)), "fill reference");
  checked(gpu::memset_sync(b, 0x22, n * sizeof(Out)), "fill candidate");
  old_kernel(x, M, w, N, K, a, nullptr);
  new_kernel(x, M, w, N, K, b, nullptr);
  finish_launches();
  std::vector<char> ha(n * sizeof(Out)), hb(n * sizeof(Out));
  checked(gpu::memcpy_sync(ha.data(), a, ha.size(), gpu::kD2H), "read reference");
  checked(gpu::memcpy_sync(hb.data(), b, hb.size(), gpu::kD2H), "read candidate");
  checked(gpu::device_free(a), "free");
  checked(gpu::device_free(b), "free");
  return ha == hb;
}

template <typename WT>
bool check(const gpu::bf16* x, int M, const WT& w, int N, int K) {
  // Called through lambdas: the row kernel has an overload per weight type, and a bare name would not say which.
  const bool ok = same_bits<gpu::bf16>(x, M, w, N, K, [](auto... a) { today::linear_bf16(a...); },
                                       [](auto... a) { wide::linear_bf16(a...); }) &&
                  same_bits<float>(x, M, w, N, K, [](auto... a) { today::linear_bf16_f32out(a...); },
                                   [](auto... a) { wide::linear_bf16_f32out(a...); });
  if (!ok) std::printf("M %d N %d K %d: bits differ\n", M, N, K);
  return ok;
}

// The host fixture advances this clock from its stand-in kernels during timing replays.
#ifndef GLM53_BENCH_CLOCK
#define GLM53_BENCH_CLOCK std::chrono::steady_clock
#endif

struct Times {
  double median, low, high;
};

Times times(std::vector<double> t) {
  std::sort(t.begin(), t.end());
  return {t[t.size() / 2], t.front(), t.back()};
}

// Ms of one call of each kernel. A sample repeats the call until it lasts about 2 ms, so the clock and the launch do
// not count. The kernel timed first alternates, so a drifting clock rate does not favour either.
template <typename Old, typename New>
std::pair<Times, Times> ms(int reps, Old&& old_call, New&& new_call) {
  const auto sample = [](auto& call, int calls) {
    finish_launches();
    const auto t0 = GLM53_BENCH_CLOCK::now();
    for (int i = 0; i < calls; ++i) call();
    finish_launches();
    return std::chrono::duration<double, std::milli>(GLM53_BENCH_CLOCK::now() - t0).count() / calls;
  };
  const auto warm = [&](auto& call) {
    sample(call, 1);
    return std::clamp(static_cast<int>(2.0 / sample(call, 1)), 1, 200);
  };
  const int old_calls = warm(old_call), new_calls = warm(new_call);
  std::vector<double> a, b;
  for (int i = 0; i < reps; ++i) {
    if (i % 2) b.push_back(sample(new_call, new_calls));
    a.push_back(sample(old_call, old_calls));
    if (i % 2 == 0) b.push_back(sample(new_call, new_calls));
  }
  return {times(a), times(b)};
}

template <typename WT>
bool check_all(const char* form) {
  bool ok = true;
  int cases = 0;
  for (int K : {8, 128, 264, 1536, 4096}) {
    const int max_m = 200, max_n = 77;
    gpu::bf16* x = random_bf16(size_t(max_m) * K, 1 + K);
    Weights<WT> w(max_n, K, 2 + K);
    for (int M : {1, 4, 5, 8, 9, 63, 64, 65, 200})
      for (int N : {1, 8, 13, 77}) {
        ++cases;
        ok &= check(x, M, w.view(), N, K);
      }
    checked(gpu::device_free(x), "free");
    w.free();
  }
  std::printf("%s: %d cases\n", form, cases);
  return ok;
}

int run_check() {
  const bool bf16 = check_all<const gpu::bf16*>("bf16"), ok = check_all<today::W8>("w8") && bf16;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

struct StageTrace {
  double chunk, linear;
};

struct PairTrace {
  StageTrace stage[2];

  constexpr bool below_half() const {
    const double longest = std::max(stage[0].chunk, stage[1].chunk);
    for (const auto& s : stage)
      if (s.chunk == longest && s.linear / s.chunk < 0.5) return true;
    return false;
  }
};

struct Verdict {
  int code;
  const char* reason;
};

constexpr Verdict verdict(double worst, const std::optional<PairTrace>& trace) {
  if (trace && trace->below_half()) return {3, "stop: under half the measured chunk on a slowest stage"};
  if (worst < 1.5) return {3, "stop: under 1.5x"};
  if (worst < 3) return {4, "between 1.5x and 3x: needs a decision"};
  if (!trace) return {4, "microbench threshold met: the two-stage trace is required"};
  return {0, "bench and trace thresholds met: proceed to design review and model tests"};
}

template <typename WT>
int run_bench(int reps, const std::optional<PairTrace>& trace) {
  double worst = 1e30, sum_old[2] = {}, sum_new[2] = {};
  std::printf("%d rows, median of %d\n%-16s %6s %6s %9s %8s %8s %9s %8s %8s %7s\n", kChunk, reps, "shape", "N", "K",
              "today ms", "low", "high", "blocked", "low", "high", "times");
  for (const Shape& s : kShapes) {
    gpu::bf16* x = random_bf16(size_t(kChunk) * s.K, 11);
    Weights<WT> store(s.N, s.K, 12);
    const WT w = store.view();
    if (!check(x, kChunk, w, s.N, s.K)) {
      checked(gpu::device_free(x), "free");
      store.free();
      return 1;
    }
    float* y = alloc<float>(size_t(kChunk) * s.N);
    auto* yb = reinterpret_cast<gpu::bf16*>(y);
    const auto [a, b] = ms(reps, [&] {
      if (s.f32) today::linear_bf16_f32out(x, kChunk, w, s.N, s.K, y, nullptr);
      else today::linear_bf16(x, kChunk, w, s.N, s.K, yb, nullptr);
    }, [&] {
      if (s.f32) wide::linear_bf16_f32out(x, kChunk, w, s.N, s.K, y, nullptr);
      else wide::linear_bf16(x, kChunk, w, s.N, s.K, yb, nullptr);
    });
    const double gain = a.median / b.median;
    std::printf("%-16s %6d %6d %9.3f %8.3f %8.3f %9.3f %8.3f %8.3f %6.2fx\n", s.name, s.N, s.K, a.median, a.low,
                a.high, b.median, b.low, b.high, gain);
    worst = minimum_gated_gain(worst, s, gain);
    sum_old[0] += s.box0 * a.median, sum_old[1] += s.box1 * a.median;
    sum_new[0] += s.box0 * b.median, sum_new[1] += s.box1 * b.median;
    checked(gpu::device_free(x), "free");
    store.free();
    checked(gpu::device_free(y), "free");
  }
  // From how many rows the blocked kernel wins, on the four widest shapes: the reason for kMinRows
  // (linear_blocked.hpp).
  std::printf("\nrow sweep, today / blocked ms and times\n%6s", "rows");
  const std::pair<int, int> widths[] = {{8192, 4096}, {4096, 4096}, {4096, 8192}, {4096, 16384}};
  for (const auto& [N, K] : widths) std::printf("   %14d x %5d", N, K);
  std::printf("\n");
  gpu::bf16* x = random_bf16(size_t(kChunk) * 16384, 21);
  Weights<WT> store(16384, 4096, 22);  // the values and the scales of every N x K below
  const WT w = store.view();
  auto* y = alloc<gpu::bf16>(size_t(kChunk) * 8192);
  for (int M : {1, 4, 5, 7, 8, 9, 12, 16, 24, 31, 32, 33, 48, 64, 128, 256, 512}) {
    std::printf("%6d", M);
    for (const auto& [N, K] : widths) {
      const auto [a, b] = ms(reps, [&, N = N, K = K] { today::linear_bf16(x, M, w, N, K, y, nullptr); },
                             [&, N = N, K = K] { wide::linear_bf16(x, M, w, N, K, y, nullptr); });
      std::printf("   %7.3f %7.3f %5.2fx", a.median, b.median, a.median / b.median);
    }
    std::printf("\n");
  }
  // The fewest rows the blocked kernel takes over, at every width the model has.
  std::printf("\n16 rows, today / blocked ms and times\n");
  for (const Shape& s : kShapes) {
    const auto [a, b] = ms(reps, [&] { today::linear_bf16(x, 16, w, s.N, s.K, y, nullptr); },
                           [&] { wide::linear_bf16(x, 16, w, s.N, s.K, y, nullptr); });
    std::printf("%-16s %6d %6d %7.3f %7.3f %5.2fx\n", s.name, s.N, s.K, a.median, b.median, a.median / b.median);
  }
  checked(gpu::device_free(x), "free");
  store.free();
  checked(gpu::device_free(y), "free");
  for (int box : {0, 1}) {
    std::printf("stage %d standalone call-count estimate: today %.0f ms, blocked %.0f ms\n",
                box, sum_old[box], sum_new[box]);
    if (trace) {
      const auto& s = trace->stage[box];
      std::printf("stage %d traced linear %.2f / chunk %.2f ms (%.1f%%)\n", box, s.linear, s.chunk,
                  100 * (s.linear / s.chunk));
    }
  }
  const auto result = verdict(worst, trace);
  std::printf("smallest gain across 4096-input shapes and both attention output projections: %.2fx\n%s\n", worst, result.reason);
  return result.code;
}

template <typename T>
bool number(const char* arg, T& value) {
  const char* end = arg + std::strlen(arg);
  const auto result = std::from_chars(arg, end, value);
  return result.ec == std::errc{} && result.ptr == end && std::isfinite(value);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--check")) return run_check();
  int reps = 7, i = 1;
  const bool w8 = i < argc && !std::strcmp(argv[i], "--w8");
  i += w8;
  if (i + 1 < argc && !std::strcmp(argv[i], "--reps")) {
    if (!number(argv[i + 1], reps) || reps < 1) reps = 0;
    i += 2;
  }
  std::optional<PairTrace> trace;
  if (i + 5 == argc && !std::strcmp(argv[i], "--trace-ms")) {
    ++i;
    trace.emplace();
    for (auto& s : trace->stage) {
      if (!number(argv[i++], s.chunk) || !number(argv[i++], s.linear) ||
          s.chunk <= 0 || s.linear < 0 || s.linear > s.chunk) {
        std::fprintf(stderr, "expected finite stage times with 0 <= linear <= chunk and chunk > 0\n");
        return 2;
      }
    }
  }
  if (i != argc || reps < 1) {
    std::fprintf(stderr, "usage: %s --check | [--w8] [--reps N] [--trace-ms chunk0 linear0 chunk1 linear1]\n", argv[0]);
    return 2;
  }
  return w8 ? run_bench<today::W8>(reps, trace) : run_bench<const gpu::bf16*>(reps, trace);
}
