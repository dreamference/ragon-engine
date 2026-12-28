// The attention kernel as it was before one block served several heads (one block per head and query row): the bits
// core/glm53/dsa.cu must keep. For ragon-glm53-dsa-tests alone, built with -fmad=false as dsa.cu is.
#pragma once
#include "core/glm53/dsa.cuh"
#include "core/launch.cuh"

namespace attend_ref {
using namespace ragon::kernels;
using namespace ragon::kernels::glm53;
namespace gpu = ragon::gpu;

constexpr float kScale = 0.0625f;
constexpr int kAttThreads = 256, kAttWarps = kAttThreads / 32;

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float ld(const gpu::bf16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Sum of `v` over a block of `kWarps` warps in a fixed tree; every thread gets it. `red` holds kWarps floats.
template <int kWarps>
__device__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) t += red[w];
  return t;
}

// The 16 latent dims lane `lane` owns in both passes: r = half * 256 + lane * 8 + k (two 16-byte loads per row).
__device__ __forceinline__ void load_row16(const gpu::bf16* c, int lane, float (&x)[16]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint4 raw = *reinterpret_cast<const uint4*>(c + half * (kMlaLatent / 2) + lane * 8);
    const gpu::bf16* e = reinterpret_cast<const gpu::bf16*>(&raw);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[half * 8 + k] = __bfloat162float(e[k]);
  }
}

// One block per (head, query row). Scores s_j = (q_abs . c_j) / 16 for the row's selected tokens (a warp per token,
// a fixed lane tree); the exact maximum; l = sum exp(s_j - max) in a fixed block tree; p_j = bf16(exp(s_j - max) /
// l); then warp w takes the w-th contiguous eighth of the tokens and sums p_j c_j in token order, and the eight
// partial sums are added in warp order: o_lat = bf16(o). Every order depends on the row's selection alone.
__global__ void __launch_bounds__(kAttThreads) kernel(const gpu::bf16* __restrict__ q_abs,
                                                      const gpu::bf16* __restrict__ latent,
                                                      const int* __restrict__ sel, int H,
                                                      gpu::bf16* __restrict__ o_lat,
                                                      gpu::bf16* __restrict__ trace) {
  pdl_begin();
  __shared__ float qa[kMlaLatent];
  __shared__ float sc[kDsaMaxAttend];
  __shared__ int ids[kDsaMaxAttend];
  __shared__ float part[kAttWarps][kMlaLatent];
  __shared__ float lw[kAttWarps];
  __shared__ int count;
  const int h = blockIdx.x, m = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t qrow = (static_cast<size_t>(m) * H + h) * kMlaLatent;
  for (int r = threadIdx.x; r < kMlaLatent; r += kAttThreads) qa[r] = ld(q_abs + qrow + r);
  if (threadIdx.x == 0) count = kDsaMaxAttend;
  __syncthreads();
  const int* row = sel + static_cast<size_t>(m) * kDsaMaxAttend;
  for (int j = threadIdx.x; j < kDsaMaxAttend; j += kAttThreads) {
    const int t = row[j];
    ids[j] = t;
    if (t < 0) atomicMin(&count, j);
  }
  __syncthreads();
  const int n = count;
  float qr[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) qr[k] = qa[(k / 8) * (kMlaLatent / 2) + lane * 8 + k % 8];
  for (int j = warp; j < n; j += kAttWarps) {
    float x[16];
    load_row16(latent + static_cast<size_t>(ids[j]) * kMlaLatent, lane, x);
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) v += x[k] * qr[k];
    v = warp_sum(v);
    if (lane == 0) sc[j] = v * kScale;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += kAttThreads) mx = fmaxf(mx, sc[j]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) lw[warp] = mx;
  __syncthreads();
  mx = lw[0];
#pragma unroll
  for (int w = 1; w < kAttWarps; ++w) mx = fmaxf(mx, lw[w]);
  __syncthreads();
  float l = 0.f;
  for (int j = threadIdx.x; j < n; j += kAttThreads) l += (sc[j] = expf(sc[j] - mx));
  l = block_sum<kAttWarps>(l, lw);
  for (int j = threadIdx.x; j < n; j += kAttThreads) {
    sc[j] = rbf(sc[j] / l);
    if (trace) trace[(static_cast<size_t>(m) * H + h) * kDsaMaxAttend + j] = __float2bfloat16(sc[j]);  // exact copy
  }
  __syncthreads();
  const int per = (n + kAttWarps - 1) / kAttWarps, j0 = warp * per, j1 = min(n, j0 + per);
  float acc[16] = {};
  for (int j = j0; j < j1; ++j) {
    const float pj = sc[j];
    float x[16];
    load_row16(latent + static_cast<size_t>(ids[j]) * kMlaLatent, lane, x);
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] += pj * x[k];
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) part[warp][(k / 8) * (kMlaLatent / 2) + lane * 8 + k % 8] = acc[k];
  __syncthreads();
  for (int r = threadIdx.x; r < kMlaLatent; r += kAttThreads) {
    float o = 0.f;
#pragma unroll
    for (int w = 0; w < kAttWarps; ++w) o += part[w][r];
    o_lat[qrow + r] = __float2bfloat16(o);
  }
}

// o_lat [M][H][512] and the softmax weights trace [M][H][kDsaMaxAttend] for q_abs [M][H][512].
inline void attend(const gpu::bf16* q_abs, const gpu::bf16* latent, const int* sel, int M, int H, gpu::bf16* o_lat,
                   gpu::bf16* trace) {
  launch_kernel("attend_ref", kernel, dim3(H, M), dim3(kAttThreads), 0, nullptr, q_abs, latent, sel, H, o_lat, trace);
}
}  // namespace attend_ref
