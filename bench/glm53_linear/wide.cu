// The blocked BF16 projection's kernel (wide.hpp has the rule). Compile with -fmad=false like core/glm53/linear.cu.
#include "wide.cuh"

#include <stdexcept>

#include "core/launch.cuh"
#include "wide.hpp"

namespace ragon::bench::glm53_wide {
namespace {

struct Load8 {
  __device__ __forceinline__ void operator()(const uint16_t* p, float* f) const {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const gpu::bf16x2* h = reinterpret_cast<const gpu::bf16x2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 v = __bfloat1622float2(h[i]);
      f[2 * i] = v.x;
      f[2 * i + 1] = v.y;
    }
  }
};

struct Fma {
  __device__ __forceinline__ float operator()(float a, float b, float c) const { return fmaf(a, b, c); }
};

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(gpu::bf16* p, float v) { *p = __float2bfloat16(v); }

// Grid x = row blocks, y = column blocks: neighbours in x read the same weights.
template <typename OutT>
__global__ void __launch_bounds__(kMaxWarps * kLanes)
    wide_kernel(const uint16_t* __restrict__ x, int M, const uint16_t* __restrict__ w, int N, int K,
                OutT* __restrict__ y) {
  kernels::pdl_begin();
  const int lane = threadIdx.x & (kLanes - 1);
  const Tile t = tile(blockIdx.x, blockIdx.y, threadIdx.x / kLanes, blockDim.x / kLanes);
  if (t.row0 >= M) return;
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

template <typename OutT>
void run(const char* what, const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, OutT* y, gpu::Stream s) {
  if (M <= 0 || N <= 0 || K <= 0 || K % kSlice) throw std::invalid_argument("glm53 wide: M, N > 0 and K % 8 == 0");
  const Grid g = grid(M, N);
  kernels::launch_kernel(what, wide_kernel<OutT>, dim3(g.row_blocks, g.col_blocks), dim3(g.warps * kLanes), 0, s,
                         reinterpret_cast<const uint16_t*>(x), M, reinterpret_cast<const uint16_t*>(w), N, K, y);
}

}  // namespace

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_wide_bf16", x, M, w, N, K, y, s);
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_wide_f32", x, M, w, N, K, y, s);
}

}  // namespace ragon::bench::glm53_wide
