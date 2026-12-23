// GLM-5.3-Flash residual kernels (glm53/mhc.cuh). Rule: compute in the reference's order and precision (F32 where
// it upcasts, a BF16 rounding wherever it stores BF16), so the streams between layers match the reference to one
// BF16 ulp; the 16,384-long projection of mhc_pre is the only long sum (F32, tree order).
#include "core/glm53/mhc.cuh"

#include "core/elem.cuh"
#include "core/launch.cuh"

#include <stdexcept>

namespace ragon::kernels::glm53 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + expf(-v)); }

// Sum of `v` over the block; every thread gets it. `red` holds kThreads / 32 floats.
__device__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) t += red[w];
  return t;
}

// The pre-mix projection f = (x / rms(x)) . fn^T, the 24 sums split over gridDim.y blocks per row (blockIdx.y takes
// weights j with j % gridDim.y == blockIdx.y; the row is blockIdx.x, so M may exceed grid.y's 65,535). Every block
// recomputes the row's norm and every sum keeps the one-block order (thread i adds elements i, i + 256, ... in turn,
// then the warp butterfly), so the split changes no bit; it exists because one block per row left decode on a single
// SM: 134 us a call, 48 calls a token on a stage. A thread loads kBatch elements before it adds them (in the same
// order): its 64 loads otherwise wait one after another. parts [M][8][24]: each warp's sum.
constexpr int kBatch = 8;

template <typename WT>
__global__ void __launch_bounds__(kThreads) mhc_project_kernel(const gpu::bf16* __restrict__ x, const WT fn, int D,
                                                               float eps, float* __restrict__ parts) {
  pdl_begin();
  __shared__ float red[kThreads / 32];
  const int t = blockIdx.x, W = kStreams * D, g = blockIdx.y, groups = gridDim.y;
  const gpu::bf16* xr = x + static_cast<size_t>(t) * W;
  float ss = 0.f;
  for (int i0 = threadIdx.x; i0 < W; i0 += kThreads * kBatch) {
    float xv[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) xv[b] = i0 + b * kThreads < W ? __bfloat162float(xr[i0 + b * kThreads]) : 0.f;
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      if (i0 + b * kThreads < W) ss += xv[b] * xv[b];
  }
  const float rinv = rsqrtf(block_sum(ss, red) / static_cast<float>(W) + eps);
  float* pr = parts + (static_cast<size_t>(t) * (kThreads / 32) + (threadIdx.x >> 5)) * kHcWeights;
  for (int j = g; j < kHcWeights; j += groups) {
    float acc = 0.f;
    for (int i0 = threadIdx.x; i0 < W; i0 += kThreads * kBatch) {
      float xv[kBatch], fv[kBatch];
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        const bool in = i0 + b * kThreads < W;
        xv[b] = in ? __bfloat162float(xr[i0 + b * kThreads]) : 0.f;
        fv[b] = in ? w_at(fn, j, W, i0 + b * kThreads) : 0.f;
      }
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        if (i0 + b * kThreads >= W) break;
        const float v = xv[b] * rinv;
        acc += v * fv[b];
      }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) pr[j] = acc;
  }
}

// One block per row: f[j] = the warps' sums in warp order, then pre, post and comb (lanes 0-15 of warp 0 hold one
// comb entry each; every row and column sum is taken in index order by each lane, as one thread did), then the
// collapse.
__global__ void __launch_bounds__(kThreads) mhc_mix_kernel(const gpu::bf16* __restrict__ x,
                                                           const float* __restrict__ parts,
                                                           const float* __restrict__ base,
                                                           const float* __restrict__ scale, int D,
                                                           float* __restrict__ post, float* __restrict__ comb,
                                                           gpu::bf16* __restrict__ collapsed) {
  pdl_begin();
  __shared__ float f[kHcWeights];
  __shared__ float c[kStreams][kStreams];
  __shared__ float pre_s[kStreams];
  const int t = blockIdx.x, W = kStreams * D;
  const gpu::bf16* xr = x + static_cast<size_t>(t) * W;
  if (threadIdx.x < kHcWeights) {
    const float* pr = parts + static_cast<size_t>(t) * (kThreads / 32) * kHcWeights;
    float v = 0.f;
    for (int w = 0; w < kThreads / 32; ++w) v += pr[w * kHcWeights + threadIdx.x];
    f[threadIdx.x] = v;
  }
  __syncthreads();
  const float hc_eps = 1e-6f;
  if (threadIdx.x < kStreams) {
    const int n = threadIdx.x;
    pre_s[n] = sigm(f[n] * scale[0] + base[n]) + hc_eps;
    post[t * kStreams + n] = 2.f * sigm(f[kStreams + n] * scale[1] + base[kStreams + n]);
  }
  if (threadIdx.x < kStreams * kStreams) {
    constexpr unsigned kLanes = (1u << (kStreams * kStreams)) - 1;
    const int m = threadIdx.x / kStreams, n = threadIdx.x % kStreams;
    float z[kStreams], mx = -INFINITY, sum = 0.f;  // softmax over the last index, then + eps
    for (int q = 0; q < kStreams; ++q) {
      const int k = 2 * kStreams + m * kStreams + q;
      z[q] = f[k] * scale[2] + base[k];
      mx = fmaxf(mx, z[q]);
    }
    for (int q = 0; q < kStreams; ++q) sum += (z[q] = expf(z[q] - mx));
    float cv = z[n] / sum + hc_eps;
    c[m][n] = cv;
    __syncwarp(kLanes);
    auto pass = [&](bool cols) {
      float s = 0.f;
      for (int q = 0; q < kStreams; ++q) s += cols ? c[q][n] : c[m][q];
      __syncwarp(kLanes);
      cv /= s + hc_eps;
      c[m][n] = cv;
      __syncwarp(kLanes);
    };
    pass(true);
    for (int it = 0; it < kSinkhornIters - 1; ++it) {
      pass(false);
      pass(true);
    }
    comb[(t * kStreams + m) * kStreams + n] = cv;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += kThreads) {
    float v = 0.f;
#pragma unroll
    for (int n = 0; n < kStreams; ++n) v += pre_s[n] * __bfloat162float(xr[static_cast<size_t>(n) * D + d]);
    collapsed[static_cast<size_t>(t) * D + d] = __float2bfloat16(v);
  }
}

__global__ void mhc_post_kernel(const gpu::bf16* __restrict__ y, const float* __restrict__ post,
                                const float* __restrict__ comb, const gpu::bf16* residual, gpu::bf16* out, int D) {
  pdl_begin();
  const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const size_t row = static_cast<size_t>(t) * kStreams * D;
  float r[kStreams];
#pragma unroll
  for (int m = 0; m < kStreams; ++m) r[m] = __bfloat162float(residual[row + static_cast<size_t>(m) * D + d]);
  const float yv = __bfloat162float(y[static_cast<size_t>(t) * D + d]);
#pragma unroll
  for (int n = 0; n < kStreams; ++n) {
    const float a = rbf(rbf(post[t * kStreams + n]) * yv);
    float b = 0.f;
#pragma unroll
    for (int m = 0; m < kStreams; ++m) b += rbf(comb[(t * kStreams + m) * kStreams + n]) * r[m];
    out[row + static_cast<size_t>(n) * D + d] = __float2bfloat16(a + rbf(b));
  }
}

__global__ void __launch_bounds__(kThreads) rmsnorm_kernel(const gpu::bf16* __restrict__ x,
                                                           const gpu::bf16* __restrict__ w, int D, float eps,
                                                           gpu::bf16* __restrict__ out) {
  pdl_begin();
  __shared__ float red[kThreads / 32];
  const size_t row = static_cast<size_t>(blockIdx.x) * D;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += kThreads) {
    const float v = __bfloat162float(x[row + d]);
    ss += v * v;
  }
  const float r = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += kThreads)
    out[row + d] = __float2bfloat16(rbf(__bfloat162float(x[row + d]) * r) * __bfloat162float(w[d]));
}

__global__ void stream_mean_kernel(const gpu::bf16* __restrict__ x, int D, gpu::bf16* __restrict__ out) {
  pdl_begin();
  const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const size_t row = static_cast<size_t>(t) * kStreams * D;
  float v = 0.f;
#pragma unroll
  for (int n = 0; n < kStreams; ++n) v += __bfloat162float(x[row + static_cast<size_t>(n) * D + d]);
  out[static_cast<size_t>(t) * D + d] = __float2bfloat16(v / kStreams);
}

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53: ") + what);
}

template <typename WT>
void pre(const gpu::bf16* x, const WT& fn, const float* base, const float* scale, int M, int D, float eps, float* parts,
         float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s) {
  need(D % kThreads == 0 && M > 0, "mhc_pre: D % 256 == 0, M > 0");
  static_assert(kHcParts == kThreads / 32 * kHcWeights, "parts: one sum per warp and weight");
  // Blocks per row: the smallest divisor of 24 that brings the launch to 64 blocks, at most 24 a row (24 at decode,
  // so 1 or 2 rows stay below 64; 1 from 64 rows on): the GPU's SMs share the projection and a prefill row's norm is
  // not recomputed 24 times. Rows go on grid.x (up to 2^31 - 1), the groups on grid.y.
  int groups = 1;
  while (groups < kHcWeights && M * groups < 64) {
    do ++groups; while (kHcWeights % groups);
  }
  launch_kernel(launch_name<WT>("glm53_mhc_project", "glm53_mhc_project_w8"), mhc_project_kernel<WT>, dim3(M, groups),
                dim3(kThreads), 0, s, x, fn, D, eps, parts);
  launch_kernel("glm53_mhc_mix", mhc_mix_kernel, dim3(M), dim3(kThreads), 0, s, x, static_cast<const float*>(parts),
                base, scale, D, post, comb, collapsed);
}

}  // namespace

void mhc_pre(const gpu::bf16* x, const gpu::bf16* fn, const float* base, const float* scale, int M, int D,
             float eps, float* parts, float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s) {
  pre(x, fn, base, scale, M, D, eps, parts, post, comb, collapsed, s);
}

void mhc_pre(const gpu::bf16* x, const W8& fn, const float* base, const float* scale, int M, int D, float eps,
             float* parts, float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s) {
  pre(x, fn, base, scale, M, D, eps, parts, post, comb, collapsed, s);
}

void mhc_post(const gpu::bf16* y, const float* post, const float* comb, const gpu::bf16* residual, gpu::bf16* out,
              int M, int D, gpu::Stream s) {
  need(D % 2 == 0 && M > 0, "mhc_post: D % 2 == 0, M > 0");
  launch_kernel("glm53_mhc_post", mhc_post_kernel, dim3((D + kThreads - 1) / kThreads, M), dim3(kThreads), 0, s, y,
                post, comb, residual, out, D);
}

void rmsnorm(const gpu::bf16* x, const gpu::bf16* w, int M, int D, float eps, gpu::bf16* out, gpu::Stream s) {
  need(D % kThreads == 0 && M > 0, "rmsnorm: D % 256 == 0, M > 0");
  launch_kernel("glm53_rmsnorm", rmsnorm_kernel, dim3(M), dim3(kThreads), 0, s, x, w, D, eps, out);
}

void stream_mean(const gpu::bf16* x, int M, int D, gpu::bf16* out, gpu::Stream s) {
  need(M > 0, "stream_mean: M > 0");
  launch_kernel("glm53_stream_mean", stream_mean_kernel, dim3((D + kThreads - 1) / kThreads, M), dim3(kThreads), 0,
                s, x, D, out);
}

}  // namespace ragon::kernels::glm53
