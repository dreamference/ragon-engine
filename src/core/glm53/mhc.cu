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

__global__ void __launch_bounds__(kThreads) mhc_pre_kernel(const gpu::bf16* __restrict__ x,
                                                           const gpu::bf16* __restrict__ fn,
                                                           const float* __restrict__ base,
                                                           const float* __restrict__ scale, int D, float eps,
                                                           float* __restrict__ post, float* __restrict__ comb,
                                                           gpu::bf16* __restrict__ collapsed) {
  pdl_begin();
  __shared__ float red[kThreads / 32];
  __shared__ float part[kThreads / 32][kHcWeights];
  __shared__ float pre_s[kStreams];
  const int t = blockIdx.x, W = kStreams * D;
  const gpu::bf16* xr = x + static_cast<size_t>(t) * W;
  float ss = 0.f;
  for (int i = threadIdx.x; i < W; i += kThreads) {
    const float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  const float rinv = rsqrtf(block_sum(ss, red) / static_cast<float>(W) + eps);
  float acc[kHcWeights];
#pragma unroll
  for (int j = 0; j < kHcWeights; ++j) acc[j] = 0.f;
  for (int i = threadIdx.x; i < W; i += kThreads) {
    const float v = __bfloat162float(xr[i]) * rinv;
#pragma unroll
    for (int j = 0; j < kHcWeights; ++j) acc[j] += v * __bfloat162float(fn[static_cast<size_t>(j) * W + i]);
  }
#pragma unroll
  for (int j = 0; j < kHcWeights; ++j) {
    float v = acc[j];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5][j] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float f[kHcWeights];
    for (int j = 0; j < kHcWeights; ++j) {
      float v = 0.f;
      for (int w = 0; w < kThreads / 32; ++w) v += part[w][j];
      f[j] = v;
    }
    const float hc_eps = 1e-6f;
    for (int n = 0; n < kStreams; ++n) {
      pre_s[n] = sigm(f[n] * scale[0] + base[n]) + hc_eps;
      post[t * kStreams + n] = 2.f * sigm(f[kStreams + n] * scale[1] + base[kStreams + n]);
    }
    float c[kStreams][kStreams];
    for (int m = 0; m < kStreams; ++m) {  // softmax over the last index, then + eps
      float z[kStreams], mx = -INFINITY, sum = 0.f;
      for (int n = 0; n < kStreams; ++n) {
        const int k = 2 * kStreams + m * kStreams + n;
        z[n] = f[k] * scale[2] + base[k];
        mx = fmaxf(mx, z[n]);
      }
      for (int n = 0; n < kStreams; ++n) sum += (z[n] = expf(z[n] - mx));
      for (int n = 0; n < kStreams; ++n) c[m][n] = z[n] / sum + hc_eps;
    }
    auto cols = [&] {
      for (int n = 0; n < kStreams; ++n) {
        float s = 0.f;
        for (int m = 0; m < kStreams; ++m) s += c[m][n];
        for (int m = 0; m < kStreams; ++m) c[m][n] /= s + hc_eps;
      }
    };
    cols();
    for (int it = 0; it < kSinkhornIters - 1; ++it) {
      for (int m = 0; m < kStreams; ++m) {
        float s = 0.f;
        for (int n = 0; n < kStreams; ++n) s += c[m][n];
        for (int n = 0; n < kStreams; ++n) c[m][n] /= s + hc_eps;
      }
      cols();
    }
    for (int m = 0; m < kStreams; ++m)
      for (int n = 0; n < kStreams; ++n) comb[(t * kStreams + m) * kStreams + n] = c[m][n];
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

}  // namespace

void mhc_pre(const gpu::bf16* x, const gpu::bf16* fn, const float* base, const float* scale, int M, int D,
             float eps, float* post, float* comb, gpu::bf16* collapsed, gpu::Stream s) {
  need(D % kThreads == 0 && M > 0, "mhc_pre: D % 256 == 0, M > 0");
  launch_kernel("glm53_mhc_pre", mhc_pre_kernel, dim3(M), dim3(kThreads), 0, s, x, fn, base, scale, D, eps, post,
                comb, collapsed);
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
