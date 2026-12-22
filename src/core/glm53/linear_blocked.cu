// The blocked BF16 projection's kernel (linear_blocked.hpp has the rule) and the choice between the two kernels.
// Compiled with -fmad=false like linear.cu: the bits depend on it.
#include "core/glm53/linear_blocked.cuh"

#include <stdexcept>

#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.hpp"
#include "core/launch.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error "the blocked projection's bits and row cutoff were checked on sm_121a only: check them on this device first"
#endif

namespace ragon::kernels::glm53 {
namespace blocked {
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
    blocked_kernel(const uint16_t* __restrict__ x, int M, const uint16_t* __restrict__ w, int N, int K,
                OutT* __restrict__ y) {
  pdl_begin();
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
  if (!valid(M, N, K) || N > kMaxCols)
    throw std::invalid_argument("glm53 blocked projection: M, N > 0, K % 8 == 0 and at most 524,280 columns");
  const Grid g = grid(M, N);
  launch_kernel(what, blocked_kernel<OutT>, dim3(g.row_blocks, g.col_blocks), dim3(g.warps * kLanes), 0, s,
                         reinterpret_cast<const uint16_t*>(x), M, reinterpret_cast<const uint16_t*>(w), N, K, y);
}

}  // namespace

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_blocked_bf16", x, M, w, N, K, y, s);
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_blocked_f32", x, M, w, N, K, y, s);
}

}  // namespace blocked

namespace {

bool g_allowed = false;

template <typename OutT, typename Kernel>
Projection launch(Kernel reference, Kernel candidate, const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K,
                  OutT* y, gpu::Stream s) {
  if (!blocked::valid(M, N, K)) throw std::invalid_argument("glm53 projection: M, N > 0 and K % 8 == 0");
  const bool use = g_allowed && blocked::takes(M, N, K);
  (use ? candidate : reference)(x, M, w, N, K, y, s);
  return use ? Projection::kBlocked : Projection::kReference;
}

}  // namespace

void allow_blocked_projection(bool on) { g_allowed = on; }

Projection project(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  return launch(&linear_bf16, &blocked::linear_bf16, x, M, w, N, K, y, s);
}

Projection project_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  return launch(&linear_bf16_f32out, &blocked::linear_bf16_f32out, x, M, w, N, K, y, s);
}

}  // namespace ragon::kernels::glm53
