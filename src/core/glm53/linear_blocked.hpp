// The blocked projection for wide calls (a prompt chunk): which rows and columns a warp takes, and one lane's
// sums. Plain C++ on the host and device code under nvcc, so bench/glm53_linear/order_test.cpp runs the lines the
// kernel runs.
//
// Rule: an output's bits are those of core/glm53/linear.cu. There, lane l of a warp sums the terms k = 8l..8l+7,
// 8l+256.. in rising k with one F32 fused multiply-add each, from +0, and a fixed butterfly adds the 32 lanes.
// Here a lane keeps 32 such sums (4 rows x 8 columns) and touches each of them in that same order; only what happens
// between two terms of one sum changes. So a loaded input value serves 8 columns and a loaded weight 4 rows:
// 192 loaded bytes for 256 products, against 80 for 32. 8 x 8 loads less but needs 200 registers a thread, so one
// block a processor instead of two (128 registers): 5.2 ms against 3.9 ms at 512 rows, N 8192, K 4096 on a GB10.
#pragma once
#include <climits>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GLM53_BLOCKED_HD __host__ __device__ __forceinline__
#define GLM53_BLOCKED_UNROLL _Pragma("unroll")
#else
#define GLM53_BLOCKED_HD inline
#define GLM53_BLOCKED_UNROLL
#endif

namespace ragon::kernels::glm53::blocked {

constexpr int kLanes = 32;
constexpr int kSlice = 8;                  // values a lane loads at once (16 bytes)
constexpr int kStride = kLanes * kSlice;   // a lane's next slice
constexpr int kRows = 4, kCols = 8;        // one warp's block of outputs
constexpr int kSums = kRows * kCols;
// A thread block: 8 warps, 16 rows x 16 columns, so the processor's cache serves each input and each weight to more
// than one warp. 32 rows x 8 columns read more: 3.74 ms against 3.29 at 512 rows, N 4096, K 8192 on a GB10.
constexpr int kTileRows = 4, kTileCols = 2;
constexpr int kWarps = kTileRows * kTileCols;
constexpr int kBlockRows = kTileRows * kRows, kBlockCols = kTileCols * kCols;

struct Grid {
  int row_blocks, col_blocks;
};

// M, N > 0. Written so that no sum passes INT_MAX.
constexpr Grid grid(int M, int N) {
  return {(M - 1) / kBlockRows + 1, (N - 1) / kBlockCols + 1};
}

// Rows of one launch: at most 16 MiB of inputs. Every column block reads all of them again, from the GPU's cache
// while they fit there and from memory when they do not: 2,048 rows of K 8192 in one launch take 13.5 ms per 512
// rows on a GB10, and 3.7 ms in launches of 512.
constexpr int64_t kLaunchInputs = int64_t{16} << 20;
constexpr int kMaxInputs = kLaunchInputs / 2 / kBlockRows;  // the widest K whose block of rows fits a launch
constexpr int launch_rows(int K) {  // K to kMaxInputs
  return static_cast<int>(kLaunchInputs / (2 * int64_t{K}) / kBlockRows * kBlockRows);
}

// Column blocks lie on the launch grid's y, which ends at 65,535.
constexpr int kMaxCols = 65535 * kBlockCols;

// What both kernels need: the last step of k, and of the row and column blocks, must not pass INT_MAX.
constexpr bool valid(int M, int N, int K) {
  constexpr int top = INT_MAX - kStride;
  return M > 0 && N > 0 && K > 0 && K % kSlice == 0 && M <= top && N <= top && K <= top;
}

// The calls the blocked kernel takes over: a prompt chunk's rows, at the widths measured (N and K to 16,384). Below
// kMinRows a call stays on the row kernel, as decode (1 row) and draft checks (4 rows) do: at 8 rows the gain is still
// 1.2x at N 4096, K 4096 on a GB10, from 16 rows on at least 1.7x at every width of the bench's row sweep.
constexpr int kMinRows = 16;
constexpr int kMaxWidth = 16384;
constexpr bool takes(int M, int N, int K) {
  return valid(M, N, K) && M >= kMinRows && N <= kMaxWidth && K <= kMaxWidth;
}
static_assert(kMaxWidth <= kMaxCols && kMaxWidth <= kMaxInputs);

// First row and column of a warp's outputs. row0 >= M or col0 >= N: the warp has nothing to do.
struct Tile {
  int row0, col0;
};

GLM53_BLOCKED_HD Tile tile(int row_block, int col_block, int warp) {
  return {row_block * kBlockRows + warp % kTileRows * kRows, col_block * kBlockCols + warp / kTileRows * kCols};
}

// acc[c * kRows + r] = lane `lane`'s sum for row row0 + r and column col0 + c. A row past M or a column past N
// repeats the last one, so the loops keep fixed bounds; the caller does not store those sums.
// load(a, row, K, k, f): the values [row][k .. k + 7] of a matrix of K columns as F32, for the inputs and for the
// weights in the form they are stored in. fma(a, b, c): a * b + c, rounded once.
template <typename X, typename W, typename Load, typename Fma>
GLM53_BLOCKED_HD void lane_sums(const X& x, int M, const W& w, int N, int K, Tile t, int lane, float* acc, Load load,
                                Fma fma) {
  GLM53_BLOCKED_UNROLL
  for (int i = 0; i < kSums; ++i) acc[i] = 0.f;
  for (int k = lane * kSlice; k < K; k += kStride) {
    float xf[kRows][kSlice];
    GLM53_BLOCKED_UNROLL
    for (int r = 0; r < kRows; ++r) {
      const int m = t.row0 + r < M ? t.row0 + r : M - 1;
      load(x, m, K, k, xf[r]);
    }
    GLM53_BLOCKED_UNROLL
    for (int c = 0; c < kCols; ++c) {
      const int n = t.col0 + c < N ? t.col0 + c : N - 1;
      float wf[kSlice];
      load(w, n, K, k, wf);
      GLM53_BLOCKED_UNROLL
      for (int r = 0; r < kRows; ++r) {
        float a = acc[c * kRows + r];
        GLM53_BLOCKED_UNROLL
        for (int i = 0; i < kSlice; ++i) a = fma(xf[r][i], wf[i], a);
        acc[c * kRows + r] = a;
      }
    }
  }
}

}  // namespace ragon::kernels::glm53::blocked
