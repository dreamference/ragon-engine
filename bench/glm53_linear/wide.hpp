// The blocked BF16 projection for wide calls (a prompt chunk): which rows and columns a warp takes, and one lane's
// sums. Plain C++ on the host and device code under nvcc, so order_test.cpp runs the lines the kernel runs.
//
// Rule: an output's bits are those of core/glm53/linear.cu. There, lane l of a warp sums the terms k = 8l..8l+7,
// 8l+256.. in rising k with one F32 fused multiply-add each, from +0, and a fixed butterfly adds the 32 lanes.
// Here a lane keeps 64 such sums (8 rows x 8 columns) and touches each of them in that same order; only what happens
// between two terms of one sum changes. So a loaded input value serves 8 columns and a loaded weight 8 rows:
// 256 loaded bytes for 512 products, against 80 for 32.
#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GLM53_WIDE_HD __host__ __device__ __forceinline__
#define GLM53_WIDE_UNROLL _Pragma("unroll")
#else
#define GLM53_WIDE_HD inline
#define GLM53_WIDE_UNROLL
#endif

namespace ragon::bench::glm53_wide {

constexpr int kLanes = 32;
constexpr int kSlice = 8;                  // values a lane loads at once (16 bytes)
constexpr int kStride = kLanes * kSlice;   // a lane's next slice
constexpr int kRows = 8, kCols = 8;        // one warp's block of outputs
constexpr int kSums = kRows * kCols;
constexpr int kMaxWarps = 8;               // a thread block: up to 64 rows of the same 8 columns

struct Grid {
  int warps, row_blocks, col_blocks;
};

constexpr Grid grid(int M, int N) {
  const int tiles = (M + kRows - 1) / kRows, warps = tiles < kMaxWarps ? tiles : kMaxWarps;
  return {warps, (tiles + warps - 1) / warps, (N + kCols - 1) / kCols};
}

// First row and column of a warp's block. row0 >= M: the warp has nothing to do.
struct Tile {
  int row0, col0;
};

GLM53_WIDE_HD Tile tile(int row_block, int col_block, int warp, int warps) {
  return {(row_block * warps + warp) * kRows, col_block * kCols};
}

// acc[c * kRows + r] = lane `lane`'s sum for row row0 + r and column col0 + c. A row past M or a column past N
// repeats the last one, so the loops keep fixed bounds; the caller does not store those sums.
// load(p, f): the 8 BF16 values at p as F32. fma(a, b, c): a * b + c, rounded once.
template <typename Load, typename Fma>
GLM53_WIDE_HD void lane_sums(const uint16_t* x, int M, const uint16_t* w, int N, int K, Tile t, int lane, float* acc,
                             Load load, Fma fma) {
  GLM53_WIDE_UNROLL
  for (int i = 0; i < kSums; ++i) acc[i] = 0.f;
  for (int k = lane * kSlice; k < K; k += kStride) {
    float xf[kRows][kSlice];
    GLM53_WIDE_UNROLL
    for (int r = 0; r < kRows; ++r) {
      const int m = t.row0 + r < M ? t.row0 + r : M - 1;
      load(x + static_cast<int64_t>(m) * K + k, xf[r]);
    }
    GLM53_WIDE_UNROLL
    for (int c = 0; c < kCols; ++c) {
      const int n = t.col0 + c < N ? t.col0 + c : N - 1;
      float wf[kSlice];
      load(w + static_cast<int64_t>(n) * K + k, wf);
      GLM53_WIDE_UNROLL
      for (int r = 0; r < kRows; ++r) {
        float a = acc[c * kRows + r];
        GLM53_WIDE_UNROLL
        for (int i = 0; i < kSlice; ++i) a = fma(xf[r][i], wf[i], a);
        acc[c * kRows + r] = a;
      }
    }
  }
}

}  // namespace ragon::bench::glm53_wide
