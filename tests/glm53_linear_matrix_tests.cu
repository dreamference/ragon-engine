// The matrix-unit projections (core/glm53/linear_matrix.hpp) without a checkpoint, against sums in F64 on the host.
//
// Exact part: small integers and scales that are powers of two, so every partial sum in every order is exact in F32.
// The kernels must give the reference's bits: no tolerance, so one wrong row, column, scale or slice of K is a FAIL.
//
// Bounded part: random values over 24 binades and pairs that cancel. NVIDIA's PTX manual promises sums of at least
// single precision and leaves their order and rounding open, so the bound takes neither for granted. With
// S = sum |x w| of an output and u = 2^-23 (one last place, for any rounding), K additions err by at most K u S; the 8-bit
// form adds the rounding of s[n] times the sum, and BF16 out adds half a place of BF16 where the sum lies:
//   |y - exact| <= b = (K + 4) 2^-23 S                                   (F32 out)
//   |y - exact| <= b + half the spacing of BF16 at |exact| + b           (BF16 out)
//
// Row part: every row alone, in fours, in 16s and in 17s has the bits it has in the whole call.
//
// Heads: a product a head has the bits of the same rows and columns of one product of the whole matrix.
//
// Fault part: the same judges must reject a call with one wrong row, scale or slice; --faults runs these alone.
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/glm53/linear_matrix.cuh"
#include "glm53/check.hpp"

namespace gpu = ragon::gpu;
namespace g = ragon::kernels::glm53;
namespace mx = ragon::kernels::glm53::matrix;

namespace {

constexpr size_t kTail = 64;  // guard elements behind an output

void need_ok(gpu::Error e, const char* what) {
  if (e != gpu::kSuccess) throw std::runtime_error(std::string(what) + ": " + gpu::error_string(e));
}

template <typename T>
class Device {
 public:
  explicit Device(const std::vector<T>& h) {
    need_ok(gpu::device_alloc(&p_, h.size() * sizeof(T)), "allocate");
    need_ok(gpu::memcpy_sync(p_, h.data(), h.size() * sizeof(T), gpu::kH2D), "upload");
  }
  ~Device() { (void)gpu::device_free(p_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
};

float from_bf16(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
// Round half to even, as the device's conversion does (finite values).
uint16_t to_bf16(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f), low = u & 0xffff;
  return uint16_t((u >> 16) + (low > 0x8000 || (low == 0x8000 && (u >> 16 & 1))));
}

// One call's inputs on the host. The weight is bf16 [N][K], or q [N][K] with s [N].
struct Case {
  int M, N, K;
  std::vector<uint16_t> x, w;
  std::vector<int8_t> q;
  std::vector<float> s;
  double weight(bool ints, int n, int k) const {
    const size_t i = size_t(n) * K + k;
    return ints ? double(s[n]) * q[i] : double(from_bf16(w[i]));
  }
};

// Values whose every partial sum is exact in F32: |x| <= 4, |w| and |q| <= 127, K <= 16,384, so |sum| < 2^23.
Case exact_case(int M, int N, int K, std::mt19937& rng) {
  Case c{M, N, K, {}, {}, {}, {}};
  c.x.resize(size_t(M) * K), c.w.resize(size_t(N) * K), c.q.resize(size_t(N) * K), c.s.resize(N);
  for (auto& v : c.x) v = to_bf16(float(int(rng() % 9) - 4));
  for (size_t i = 0; i < c.w.size(); ++i) {
    const int v = int(rng() % 255) - 127;
    c.w[i] = to_bf16(float(v)), c.q[i] = int8_t(v);
  }
  for (int i = 0; i < 255 && i < int(c.q.size()); ++i) c.q[i] = int8_t(i - 127);  // every stored integer
  for (auto& v : c.s) v = std::ldexp(1.f, int(rng() % 9) - 4);
  return c;
}

// Exponents 2^-12..2^12, both signs, and in every third row of x a value followed by its negative against equal weights.
Case hard_case(int M, int N, int K, std::mt19937& rng) {
  Case c = exact_case(M, N, K, rng);
  const auto value = [&] { return uint16_t((rng() & 0x807f) | ((115 + rng() % 25) << 7)); };
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) {
      uint16_t& v = c.x[size_t(m) * K + k];
      v = m % 3 == 1 && k % 2 ? uint16_t(c.x[size_t(m) * K + k - 1] ^ 0x8000) : value();
    }
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      const size_t i = size_t(n) * K + k;
      if (k % 2) c.w[i] = c.w[i - 1], c.q[i] = c.q[i - 1];
      else c.w[i] = value();
    }
  for (auto& v : c.s) v = from_bf16(value()) / 127.f, v = std::fabs(v);
  return c;
}

struct Sums {
  std::vector<double> y, abs;  // [rows][N]
};
// The outputs of `rows` in F64, and the sums of magnitudes.
Sums reference(const Case& c, bool ints, const std::vector<int>& rows) {
  Sums r;
  r.y.resize(rows.size() * c.N), r.abs.resize(rows.size() * c.N);
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::vector<std::thread> pool;
  for (int t = 0; t < workers; ++t)
    pool.emplace_back([&, t] {
      std::vector<double> w(c.K);
      for (int n = t; n < c.N; n += workers) {
        for (int k = 0; k < c.K; ++k) w[k] = c.weight(ints, n, k);
        for (size_t i = 0; i < rows.size(); ++i) {
          const uint16_t* x = c.x.data() + size_t(rows[i]) * c.K;
          double y = 0, a = 0;
          for (int k = 0; k < c.K; ++k) {
            const double p = from_bf16(x[k]) * w[k];
            y += p, a += std::fabs(p);
          }
          r.y[i * c.N + n] = y, r.abs[i * c.N + n] = a;
        }
      }
    });
  for (auto& t : pool) t.join();
  return r;
}

// The rows a reference is computed for: all of a short call; of a long one, those at the edges of blocks and warps.
std::vector<int> judged_rows(int M) {
  std::vector<int> r;
  for (int m = 0; m < M; ++m)
    if (M <= 17 || m % 32 == 0 || m % 32 == 31 || m == M - 1 || m == 8) r.push_back(m);
  return r;
}

// What a damaged call does, to prove the judges.
enum class Fault { kNone, kRow, kScale, kSlice, kNan };

template <typename Out>
using Bits = std::conditional_t<std::is_same_v<Out, float>, uint32_t, uint16_t>;

// The kernel's output [M][N], called `step` rows at a time; throws when a call fails or writes outside it.
template <typename Out>
std::vector<Bits<Out>> run(const Case& c, bool ints, int step) {
  const Device<uint16_t> x(c.x), w(c.w);
  const Device<int8_t> q(c.q);
  const Device<float> s(c.s);
  const size_t n = size_t(c.M) * c.N;
  std::vector<Bits<Out>> h(n + kTail);
  std::memset(static_cast<void*>(h.data()), 0x5a, h.size() * sizeof(h[0]));
  const auto fill = h;
  const Device<Bits<Out>> y(h);
  for (int m = 0; m < c.M; m += step) {
    const auto* xm = reinterpret_cast<const gpu::bf16*>(x.get()) + size_t(m) * c.K;
    auto* ym = reinterpret_cast<Out*>(y.get()) + size_t(m) * c.N;
    const int rows = std::min(step, c.M - m);
    const auto call = [&](const auto& weight) {
      if constexpr (std::is_same_v<Out, float>) mx::linear_bf16_f32out(xm, rows, weight, c.N, c.K, ym, nullptr);
      else mx::linear_bf16(xm, rows, weight, c.N, c.K, ym, nullptr);
    };
    if (ints) call(g::W8{q.get(), s.get()});
    else call(reinterpret_cast<const gpu::bf16*>(w.get()));
  }
  if (const char* e = ragon::test::sync_error()) throw std::runtime_error(e);
  need_ok(gpu::memcpy_sync(h.data(), y.get(), h.size() * sizeof(h[0]), gpu::kD2H), "read back");
  if (std::memcmp(h.data() + n, fill.data() + n, kTail * sizeof(h[0]))) throw std::runtime_error("wrote behind the output");
  h.resize(n);
  return h;
}

Case damaged(Case c, Fault f) {
  if (f == Fault::kRow) std::swap_ranges(c.x.begin(), c.x.begin() + c.K, c.x.begin() + c.K);
  if (f == Fault::kScale) std::rotate(c.s.begin(), c.s.begin() + 1, c.s.end());
  if (f == Fault::kSlice)
    for (int k = c.K - 16; k < c.K; ++k) c.x[size_t(c.M - 1) * c.K + k] = 0;
  return c;
}

// An output's error over its bound; infinity for one that is no number.
template <typename Out>
double error_of(double value, double y, double S, int K) {
  const double b = std::ldexp((K + 4) * S, -23);
  const int place = std::ilogb(std::max(std::fabs(y) + b, 0x1p-126));
  const double half = std::is_same_v<Out, float> ? 0 : std::ldexp(1.0, place - 8);
  const double e = std::fabs(value - y) / (b + half);
  return value == y ? 0 : std::isfinite(e) ? e : INFINITY;
}

// The largest error of the call over its bound (> 1: FAIL); in the exact part, 0 or infinity.
template <typename Out>
double judge(const Case& c, bool ints, bool exact, Fault fault = Fault::kNone) {
  const std::vector<int> rows = judged_rows(c.M);
  const Sums want = reference(c, ints, rows);
  auto got = run<Out>(damaged(c, fault), ints, c.M);
  if (fault == Fault::kNan) got[c.N / 2] = Bits<Out>(~0u) >> 1;
  double worst = 0;
  for (size_t i = 0; i < rows.size(); ++i)
    for (int n = 0; n < c.N; ++n) {
      const double y = want.y[i * c.N + n], S = want.abs[i * c.N + n];
      const auto v = got[size_t(rows[i]) * c.N + n];
      double value;
      if constexpr (std::is_same_v<Out, float>) value = std::bit_cast<float>(v);
      else value = from_bf16(v);
      if (exact) {
        const float f = float(y);
        const double right = std::is_same_v<Out, float> ? f : from_bf16(to_bf16(f));
        if (!(value == right)) return INFINITY;
        continue;
      }
      worst = std::max(worst, error_of<Out>(value, y, S, c.K));
    }
  return worst;
}

template <typename Out>
bool rows_alone(const Case& c, bool ints) {
  const auto all = run<Out>(c, ints, c.M);
  for (int step : {1, 4, 16, 17})
    if (step < c.M && run<Out>(c, ints, step) != all) return false;
  return true;
}

double g_worst = 0;

bool check_shape(int M, int N, int K, bool alone, std::mt19937& rng) {
  bool ok = true;
  const Case exact = exact_case(M, N, K, rng), hard = hard_case(M, N, K, rng);
  for (const bool ints : {false, true}) {
    const bool e = judge<float>(exact, ints, true) == 0 && judge<gpu::bf16>(exact, ints, true) == 0;
    const double a = judge<float>(hard, ints, false), b = judge<gpu::bf16>(hard, ints, false);
    const bool r = !alone || (rows_alone<float>(hard, ints) && rows_alone<gpu::bf16>(hard, ints));
    g_worst = std::max(g_worst, a);
    if (e && a <= 1 && b <= 1 && r) continue;
    std::printf("M %d N %d K %d %s: exact %s, F32 %.3f and BF16 %.3f of the bound, rows alone %s: FAIL\n", M, N, K,
                ints ? "w8" : "bf16", e ? "ok" : "WRONG", a, b, r ? "ok" : "DIFFER");
    ok = false;
  }
  return ok;
}

// One product a head: head h of row m has the bits the whole matrix gives row m * heads + h at the head's own columns.
bool check_heads(int M, int heads, int first, int step, int N, int K, std::mt19937& rng) {
  bool ok = true;
  const Case c = hard_case(M * heads, first + heads * step, K, rng);
  const Device<uint16_t> x(c.x), w(c.w);
  const Device<int8_t> q(c.q);
  const Device<float> s(c.s);
  const size_t n = size_t(M) * heads * N;
  for (const bool ints : {false, true}) {
    const auto whole = run<gpu::bf16>(c, ints, c.M);
    std::vector<uint16_t> want(n + kTail, 0x5a5a), got(n + kTail);
    const Device<uint16_t> y(want);
    for (size_t i = 0; i < n; ++i) {
      const size_t row = i / N, h = row % heads;
      want[i] = whole[row * c.N + first + h * step + i % N];
    }
    const auto* xb = reinterpret_cast<const gpu::bf16*>(x.get());
    auto* yb = reinterpret_cast<gpu::bf16*>(y.get());
    if (ints) mx::heads_bf16(xb, M, heads, g::W8{q.get(), s.get()}, first, step, N, K, yb, nullptr);
    else mx::heads_bf16(xb, M, heads, reinterpret_cast<const gpu::bf16*>(w.get()), first, step, N, K, yb, nullptr);
    if (const char* e = ragon::test::sync_error()) throw std::runtime_error(e);
    need_ok(gpu::memcpy_sync(got.data(), y.get(), got.size() * 2, gpu::kD2H), "read back");
    if (got == want) continue;
    std::printf("M %d, %d heads of %d x %d, %s: other bits than the whole matrix: FAIL\n", M, heads, N, K, ints ? "w8" : "bf16");
    ok = false;
  }
  return ok;
}

// `shift` bytes off x and W, `off` values off y; with a step, three heads that far apart.
template <typename Out = float>
bool refused(int M, int N, int K, size_t shift, int off = 0, int step = 0) {
  alignas(16) static unsigned char room[64];
  auto* p = reinterpret_cast<gpu::bf16*>(room + shift);
  alignas(16) Out y[4];
  try {
    if constexpr (std::is_same_v<Out, float>) mx::linear_bf16_f32out(p, M, p, N, K, y + off, nullptr);
    else if (step) mx::heads_bf16(p, M, 3, p, 0, step, N, K, y + off, nullptr);
    else mx::linear_bf16(p, M, p, N, K, y + off, nullptr);
  } catch (const std::invalid_argument&) { return true; }
  std::printf("M %d N %d K %d shift %zu, y %d, step %d: not refused\n", M, N, K, shift, off, step);
  return false;
}

bool check_faults() {
  std::mt19937 rng(5113);
  // 1.9921875 + 1/512 returned as 2: within 2^-8 of the value, but beyond half a BF16 place of it.
  constexpr double sum = 1.994140625;
  bool ok = error_of<gpu::bf16>(2.0, sum, sum, 64) > 1 && error_of<gpu::bf16>(1.9921875, sum, sum, 64) <= 1;
  // Below 2^-126 BF16's spacing stays 2^-133: a whole one is too much.
  ok &= error_of<gpu::bf16>(0x1p-126 + 0x1p-133, 0x1p-126, 0x1p-126, 64) > 1;
  std::printf("fault place %s\n", ok ? "rejected" : "NOT SEEN: FAIL");
  for (const int M : {3, 300}) {
    const Case c = exact_case(M, 288, 4096, rng);
    ok &= judge<float>(c, false, false, Fault::kNan) > 1 && judge<gpu::bf16>(c, true, false, Fault::kNan) > 1;
    for (const bool ints : {false, true})
      for (const auto [f, name] : {std::pair{Fault::kRow, "row"}, {Fault::kScale, "scale"}, {Fault::kSlice, "slice"}}) {
        if (f == Fault::kScale && !ints) continue;
        const bool red = judge<float>(c, ints, true, f) > 0 && judge<gpu::bf16>(c, ints, true, f) > 0;
        std::printf("fault %-5s M %3d %-4s %s\n", name, M, ints ? "w8" : "bf16", red ? "rejected" : "NOT SEEN: FAIL");
        ok &= red;
      }
  }
  return ok;
}

// Every projection of the model, N x K.
constexpr std::pair<int, int> kModelShapes[] = {
    {8192, 4096}, {4096, 8192}, {128, 4096},  {8192, 128},   {64, 4096},  {1536, 4096}, {16384, 1536},
    {512, 4096},  {4096, 1536}, {32, 4096},   {4096, 16384}, {288, 4096}, {4096, 4096}, {4096, 2048}};

bool check_all() {
  std::mt19937 rng(13);
  bool ok = check_faults();
  int cases = 0;
  // Rows around the three forms' blocks, a warp's rows and the group of 1,024; columns around a pair, a warp's share
  // and a block; one, two and three stages of K, and an odd and an even number of them.
  for (int M : {1, 2, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1025})
    for (int N : {2, 30, 32, 34, 62, 64, 66, 126, 128, 130, 256, 258})
      for (int K : {64, 128, 192, 320}) ++cases, ok &= check_shape(M, N, K, false, rng);
  for (int M : {5, 40, 273}) ++cases, ok &= check_shape(M, 288, 256, true, rng);
  for (const auto [N, K] : kModelShapes)
    for (int M : {4, 276}) ++cases, ok &= check_shape(M, N, K, N <= 288 && M == 276, rng);
  for (int M : {1, 4, 17, 300}) ++cases, ok &= check_heads(M, 5, 256, 512, 256, 512, rng) & check_heads(M, 3, 0, 34, 34, 64, rng);
  ok &= refused(0, 2, 64, 0) & refused(-1, 2, 64, 0) & refused(1, 3, 64, 0) & refused(1, 0, 64, 0) &
        refused(1, 2, 32, 0) & refused(1, 2, 0, 0) & refused(1, 2, 64, 2) & refused(1, INT_MAX - 1, 64, 0) & refused(1, 2, 64, 0, 1) &
        refused<gpu::bf16>(1, 2, 64, 0, 1) & refused<gpu::bf16>(1, 2, 64, 0, 0, 1 << 30);
  std::printf("matrix projections: %d shapes, largest F32 error %.4f of the bound\n", cases, g_worst);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool ok = argc == 2 && std::string(argv[1]) == "--faults" ? check_faults() : check_all();
    std::printf("%s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("%s\nFAIL\n", e.what());
    return 1;
  }
}
