// Host only: linear_blocked.hpp gives every output of a call once, with the bits of core/glm53/linear.cu's order.
// `today` below is that kernel's loop written out; the 32 lanes are added by the same butterfly on both sides, which
// the device check (bench.cu --check) covers. Values span 2^-12..2^12 with both signs, so another order gives other
// bits.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/glm53/linear_blocked.hpp"

namespace g = ragon::kernels::glm53::blocked;

namespace {

float f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

float butterfly(const float* lanes) {
  float v[32], t[32];
  std::memcpy(v, lanes, sizeof v);
  for (int o = 16; o; o >>= 1) {
    for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
    std::memcpy(v, t, sizeof v);
  }
  return v[0];
}

// The two stored forms of a weight matrix [N][K] on the host: BF16 bits, and 8 bits with one F32 scale a row (w8.cuh).
struct Bytes {
  const int8_t* q;
  const float* s;
};
float at(const uint16_t* a, int row, int K, int k) { return f32(a[size_t(row) * K + k]); }
float at(const Bytes& a, int row, int K, int k) { return a.s[row] * static_cast<float>(a.q[size_t(row) * K + k]); }

template <typename W>
float today(const uint16_t* x, int m, const W& w, int n, int K) {
  float lanes[32];
  for (int l = 0; l < 32; ++l) {
    float a = 0.f;
    for (int k = l * 8; k < K; k += 256)
      for (int i = 0; i < 8; ++i) a = std::fmaf(at(x, m, K, k + i), at(w, n, K, k + i), a);
    lanes[l] = a;
  }
  return butterfly(lanes);
}

std::vector<uint16_t> values(size_t n, std::mt19937& rng) {
  std::vector<uint16_t> v(n);
  for (auto& b : v) b = static_cast<uint16_t>((rng() & 0x807f) | ((115 + rng() % 25) << 7));
  return v;
}

template <typename W>
bool check(const char* form, const uint16_t* x, int M, const W& w, int N, int K) {
  const auto load = [](const auto& a, int row, int cols, int k, float* f) {
    for (int i = 0; i < 8; ++i) f[i] = at(a, row, cols, k + i);
  };
  const auto fma = [](float a, float b, float c) { return std::fmaf(a, b, c); };
  std::vector<float> y(size_t(M) * N);
  std::vector<int> stored(y.size());
  const g::Grid gr = g::grid(M, N);
  bool ok = true;
  for (int cb = 0; cb < gr.col_blocks; ++cb)
    for (int rb = 0; rb < gr.row_blocks; ++rb)
      for (int warp = 0; warp < g::kWarps; ++warp) {
        const g::Tile t = g::tile(rb, cb, warp);
        if (t.row0 >= M || t.col0 >= N) continue;
        float acc[32][g::kSums];
        for (int l = 0; l < 32; ++l) g::lane_sums(x, M, w, N, K, t, l, acc[l], load, fma);
        for (int i = 0; i < g::kSums; ++i) {
          const int m = t.row0 + i % g::kRows, n = t.col0 + i / g::kRows;
          if (m >= M || n >= N) continue;
          float lanes[32];
          for (int l = 0; l < 32; ++l) lanes[l] = acc[l][i];
          y[size_t(m) * N + n] = butterfly(lanes);
          ++stored[size_t(m) * N + n];
        }
      }
  size_t missed = 0, differ = 0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      const size_t i = size_t(m) * N + n;
      missed += stored[i] != 1;
      differ += bits(y[i]) != bits(today(x, m, w, n, K));
    }
  ok = ok && !missed && !differ;
  if (!ok) std::printf("%s M %d N %d K %d: %zu outputs not stored once, %zu with other bits\n", form, M, N, K, missed, differ);
  return ok;
}

bool check(int M, int N, int K, std::mt19937& rng) {
  const auto x = values(size_t(M) * K, rng), w = values(size_t(N) * K, rng);
  std::vector<int8_t> q(size_t(N) * K);
  for (auto& v : q) v = static_cast<int8_t>(int(rng() % 255) - 127);
  std::vector<float> s(N);
  for (auto& v : s) v = std::ldexp(1.f + float(rng() % 8388608) / 8388608.f, int(rng() % 12) - 12);  // 24-bit scales
  const bool bf16 = check("bf16", x.data(), M, w.data(), N, K);
  return check("w8", x.data(), M, Bytes{q.data(), s.data()}, N, K) && bf16;
}

// The launch limit and the calls the stage hands over: decode, draft checks, the head and wider calls stay behind.
static_assert(g::grid(8, 1048560).col_blocks == 65535 && g::grid(8, 1048561).col_blocks == 65536);
static_assert(g::kMaxCols == 1048560);
static_assert(g::launch_rows(8) == 1048576 && g::launch_rows(4096) == 2048 && g::launch_rows(8192) == 1024);
static_assert(g::launch_rows(16384) == 512 && g::launch_rows(g::kMaxInputs) == 16);
static_assert(g::kMaxInputs == 524288);
// No launch passes the cap, and one more block of rows would.
constexpr bool launches_fill_the_cap() {
  for (int K = 8; K <= g::kMaxInputs; K += K < 4096 ? 8 : 1032) {
    const int64_t rows = g::launch_rows(K);
    if (rows < g::kBlockRows || rows % g::kBlockRows || rows * 2 * K > g::kLaunchInputs) return false;
    if ((rows + g::kBlockRows) * 2 * K <= g::kLaunchInputs) return false;
  }
  return true;
}
static_assert(launches_fill_the_cap());
static_assert(g::takes(512, 8192, 4096) && g::takes(512, 4096, 16384) && g::takes(16, 16384, 1536));
static_assert(!g::takes(1, 8192, 4096) && !g::takes(4, 8192, 4096) && !g::takes(15, 8192, 4096));
static_assert(!g::takes(512, 154880, 4096) && !g::takes(512, 4096, 16392) && !g::takes(512, 524281, 8));
static_assert(!g::valid(0, 8, 8) && !g::valid(8, 0, 8) && !g::valid(8, 8, 0) && !g::valid(8, 8, 12));
static_assert(!g::valid(8, 8, INT_MAX - 7) && !g::valid(INT_MAX, 8, 8) && !g::valid(8, INT_MAX, 8));

}  // namespace

int main() {
  std::mt19937 rng(534);
  int cases = 0, bad = 0;
  // Rows around the block (4) and four thread blocks (64); columns around the block (8) and the thread block (16); K at the model's widths and at
  // widths that leave lanes short (8, 264) or empty (128).
  for (int K : {8, 128, 264, 512, 1536, 4096})
    for (int M : {1, 4, 5, 8, 9, 63, 64, 65, 200, 512})
      for (int N : {1, 8, 13, 17}) {
        ++cases;
        bad += !check(M, N, K, rng);
      }
  std::printf("%d cases, %d failed\n%s\n", cases, bad, bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
