// Host only: wide.hpp gives every output of a call once, with the bits of core/glm53/linear.cu's order. `today` below
// is that kernel's loop written out; the 32 lanes are added by the same butterfly on both sides, which the device
// check (bench.cu --check) covers. Values span 2^-12..2^12 with both signs, so another order gives other bits.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "wide.hpp"

namespace g = ragon::bench::glm53_wide;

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

float today(const uint16_t* x, const uint16_t* w, int K) {
  float lanes[32];
  for (int l = 0; l < 32; ++l) {
    float a = 0.f;
    for (int k = l * 8; k < K; k += 256)
      for (int i = 0; i < 8; ++i) a = std::fmaf(f32(x[k + i]), f32(w[k + i]), a);
    lanes[l] = a;
  }
  return butterfly(lanes);
}

std::vector<uint16_t> values(size_t n, std::mt19937& rng) {
  std::vector<uint16_t> v(n);
  for (auto& b : v) b = static_cast<uint16_t>((rng() & 0x807f) | ((115 + rng() % 25) << 7));
  return v;
}

bool check(int M, int N, int K, std::mt19937& rng) {
  const auto x = values(size_t(M) * K, rng), w = values(size_t(N) * K, rng);
  const auto load = [](const uint16_t* p, float* f) {
    for (int i = 0; i < 8; ++i) f[i] = f32(p[i]);
  };
  const auto fma = [](float a, float b, float c) { return std::fmaf(a, b, c); };
  std::vector<float> y(size_t(M) * N);
  std::vector<int> stored(y.size());
  const g::Grid gr = g::grid(M, N);
  bool ok = gr.warps >= 1 && gr.warps <= g::kMaxWarps;
  for (int cb = 0; cb < gr.col_blocks; ++cb)
    for (int rb = 0; rb < gr.row_blocks; ++rb)
      for (int warp = 0; warp < gr.warps; ++warp) {
        const g::Tile t = g::tile(rb, cb, warp, gr.warps);
        if (t.row0 >= M) continue;
        float acc[32][g::kSums];
        for (int l = 0; l < 32; ++l) g::lane_sums(x.data(), M, w.data(), N, K, t, l, acc[l], load, fma);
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
      differ += bits(y[i]) != bits(today(x.data() + size_t(m) * K, w.data() + size_t(n) * K, K));
    }
  ok = ok && !missed && !differ;
  if (!ok) std::printf("M %d N %d K %d: %zu outputs not stored once, %zu with other bits\n", M, N, K, missed, differ);
  return ok;
}

}  // namespace

int main() {
  std::mt19937 rng(534);
  int cases = 0, bad = 0;
  // Rows around the block (8) and the thread block (64); columns around the block; K at the model's widths and at
  // widths that leave lanes short (8, 264) or empty (128).
  for (int K : {8, 128, 264, 512, 1536, 4096})
    for (int M : {1, 4, 5, 8, 9, 63, 64, 65, 200, 512})
      for (int N : {1, 8, 13}) {
        ++cases;
        bad += !check(M, N, K, rng);
      }
  std::printf("%d cases, %d failed\n%s\n", cases, bad, bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
