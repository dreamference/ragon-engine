#include "core/glm53/mla.cuh"

#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"
#include "core/glm53/linear.cuh"
#include "core/glm53/mhc.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kHead = 256, kWarps = 8, kMaxCtx = 12288;

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ float block_max(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0];
  for (int i = 1; i < kWarps; ++i) r = fmaxf(r, red[i]);
  __syncthreads();
  return r;
}

__device__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < kWarps; ++i) r += red[i];
  __syncthreads();
  return r;
}

// Block (token, head), 256 threads. Scores in shared memory, then softmax, then each thread one value dimension.
__global__ void __launch_bounds__(256) mla_attention_kernel(const gpu::bf16* __restrict__ q,
                                                            const gpu::bf16* __restrict__ kv, int pos0, int H,
                                                            gpu::bf16* __restrict__ out) {
  pdl_begin();
  extern __shared__ float sc[];
  __shared__ float red[kWarps];
  const int t = blockIdx.x, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = pos0 + t + 1;
  const size_t kv_row = size_t(H) * 2 * kHead;
  float qv[8];
  {
    const uint4 u = reinterpret_cast<const uint4*>(q + (size_t(t) * H + h) * kHead)[lane];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      qv[2 * i] = f.x, qv[2 * i + 1] = f.y;
    }
  }
  const float scale = 0.0625f;  // 256^-0.5
  for (int j = warp; j < n; j += kWarps) {
    const uint4 u = reinterpret_cast<const uint4*>(kv + j * kv_row + size_t(h) * 2 * kHead)[lane];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float d = 0.f;
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      d = fmaf(qv[2 * i], f.x, d);
      d = fmaf(qv[2 * i + 1], f.y, d);
    }
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (lane == 0) sc[j] = d * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
  m = block_max(m, red);
  float sum = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float e = expf(sc[j] - m);
    sc[j] = e;
    sum += e;
  }
  sum = block_sum(sum, red);
  const float inv = 1.f / sum;
  for (int j = threadIdx.x; j < n; j += blockDim.x) sc[j] = rbf(sc[j] * inv);
  __syncthreads();
  const int d = threadIdx.x;
  float acc = 0.f;
  const gpu::bf16* v = kv + size_t(h) * 2 * kHead + kHead + d;
  for (int j = 0; j < n; ++j) acc = fmaf(sc[j], __bfloat162float(v[j * kv_row]), acc);
  out[(size_t(t) * H + h) * kHead + d] = __float2bfloat16(acc);
}

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53 ") + what);
}
size_t al(size_t b) { return (b + 255) / 256 * 256; }

}  // namespace

void mla_dense_attention(const gpu::bf16* q, const gpu::bf16* kv, int M, int pos0, int H, int dn, int dv,
                         gpu::bf16* out, gpu::Stream s) {
  need(M > 0 && pos0 >= 0 && dn == kHead && dv == kHead && pos0 + M <= kMaxCtx,
       "mla_dense_attention: dn == dv == 256, pos0 + M <= 12288");
  const size_t smem = size_t(pos0 + M) * 4;
  if (smem > 48 * 1024)
    cudaFuncSetAttribute(mla_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kMaxCtx * 4));
  launch_kernel("glm53_mla_attention", mla_attention_kernel, dim3(M, H), dim3(256), smem, s, q, kv, pos0, H, out);
}

size_t MlaScratch::bytes(int M, int max_context, const MlaWeights& w) {
  const size_t m = M;
  return al(m * w.Rq * 2) * 2 + al(m * w.H * w.dn * 2) + al(m * w.R * 2) +
         al(size_t(max_context) * w.H * (w.dn + w.dv) * 2) + al(m * w.H * w.dv * 2);
}

MlaScratch MlaScratch::carve(void* base, int M, int max_context, const MlaWeights& w) {
  const size_t m = M;
  char* p = static_cast<char*>(base);
  auto take = [&](size_t b) {
    auto* r = reinterpret_cast<gpu::bf16*>(p);
    p += al(b);
    return r;
  };
  MlaScratch t;
  t.qa = take(m * w.Rq * 2);
  t.qr = take(m * w.Rq * 2);
  t.q = take(m * w.H * w.dn * 2);
  t.ca = take(m * w.R * 2);
  t.kv = take(size_t(max_context) * w.H * (w.dn + w.dv) * 2);
  t.o = take(m * w.H * w.dv * 2);
  return t;
}

void mla_dense_layer(const gpu::bf16* x, int M, int pos, const MlaWeights& w, gpu::bf16* latent, const MlaScratch& t,
                     gpu::bf16* y, gpu::Stream s) {
  linear_bf16(x, M, w.q_a, w.Rq, w.D, t.qa, s);
  rmsnorm(t.qa, w.q_a_norm, M, w.Rq, w.eps, t.qr, s);
  linear_bf16(t.qr, M, w.q_b, w.H * w.dn, w.Rq, t.q, s);
  linear_bf16(x, M, w.kv_a, w.R, w.D, t.ca, s);
  rmsnorm(t.ca, w.kv_a_norm, M, w.R, w.eps, latent + size_t(pos) * w.R, s);
  // Every cached latent expanded again (the dense form; the absorbed form comes with the decode work).
  linear_bf16(latent, pos + M, w.kv_b, w.H * (w.dn + w.dv), w.R, t.kv, s);
  mla_dense_attention(t.q, t.kv, M, pos, w.H, w.dn, w.dv, t.o, s);
  linear_bf16(t.o, M, w.o, w.D, w.H * w.dv, y, s);
}

}  // namespace ragon::kernels::glm53
