// The blocked projection's kernel (linear_blocked.hpp has the rule) and the choice between the two kernels.
// Compiled with -fmad=false like linear.cu: the bits depend on it.
#include "core/glm53/linear_blocked.cuh"

#include <stdexcept>

#include "core/glm53/linear_blocked.hpp"
#include "core/launch.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error "the blocked projection's bits and row cutoff were checked on sm_121a only: check them on this device first"
#endif

namespace ragon::kernels::glm53 {
namespace blocked {
namespace {

struct Load8 {
  template <typename WT>
  __device__ __forceinline__ void operator()(const WT& a, int row, int K, int k, float* f) const {
    w_load8(a, row, K, k, f);
  }
};

struct Fma {
  __device__ __forceinline__ float operator()(float a, float b, float c) const { return fmaf(a, b, c); }
};

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(gpu::bf16* p, float v) { *p = __float2bfloat16(v); }

// Grid x = row blocks, y = column blocks: neighbours in x read the same weights.
template <typename OutT, typename WT>
__global__ void __launch_bounds__(kWarps * kLanes)
    blocked_kernel(const gpu::bf16* __restrict__ x, int M, const WT w, int N, int K, OutT* __restrict__ y) {
  pdl_begin();
  const int lane = threadIdx.x & (kLanes - 1);
  const Tile t = tile(blockIdx.x, blockIdx.y, threadIdx.x / kLanes);
  if (t.row0 >= M || t.col0 >= N) return;
  float acc[kSums];
  lane_sums(x, M, w, N, K, t, lane, acc, Load8{}, Fma{});
#pragma unroll
  for (int i = 0; i < kSums; ++i) {
    float v = acc[i];
#pragma unroll
    for (int o = kLanes / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int m = t.row0 + i % kRows, n = t.col0 + i / kRows;
    if (lane == 0 && m < M && n < N) put(y + static_cast<size_t>(m) * N + n, v);
  }
}

template <typename OutT, typename WT>
void run(const char* what, const gpu::bf16* x, int M, const WT& w, int N, int K, OutT* y, gpu::Stream s) {
  if (!valid(M, N, K) || N > kMaxCols || K > kMaxInputs)
    throw std::invalid_argument("glm53 blocked projection: M, N > 0, K % 8 == 0, N to 1,048,560 and K to 524,288");
  const int step = launch_rows(K);
  for (int m = 0, rows; m < M; m += rows) {
    rows = M - m < step ? M - m : step;
    const Grid g = grid(rows, N);
    launch_kernel(what, blocked_kernel<OutT, WT>, dim3(g.row_blocks, g.col_blocks), dim3(kWarps * kLanes), 0, s,
                  x + static_cast<size_t>(m) * K, rows, w, N, K, y + static_cast<size_t>(m) * N);
  }
}

}  // namespace

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_blocked_bf16", x, M, w, N, K, y, s);
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_blocked_f32", x, M, w, N, K, y, s);
}

void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_blocked_w8", x, M, w, N, K, y, s);
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_blocked_w8_f32", x, M, w, N, K, y, s);
}

bool chosen(int M, int N, int K) {
  if (!valid(M, N, K)) throw std::invalid_argument("glm53 projection: M, N > 0 and K % 8 == 0");
  return takes(M, N, K);
}

}  // namespace blocked
}  // namespace ragon::kernels::glm53
