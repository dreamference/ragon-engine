// GLM-5.3-Flash mixture of experts and dense NVFP4 MLP (glm53/moe.cuh). The upstream lines each rounding mirrors
// are named where it happens (modeling_glm5_next.py: Glm5NextTextTopkRouter, Glm5NextTextExperts, Glm5NextTextMLP,
// Glm5NextTextMoE).
#include "core/glm53/moe.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "core/glm53/linear_blocked.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kBlock = 1152;    // one (16-row tile, 128-value chunk) block of the store
constexpr int kTileWarps = 4;   // warps per thread block in the expert GEMMs
constexpr int kShare = 2;       // of them on one 16-row tile, each with its part of the expert's rows
constexpr int kBlockTiles = kTileWarps / kShare;
// Token groups of 8 a warp keeps in registers through one pass over K. A pass reads the weights again, and a piece of
// 2,048 tokens gives an expert 57 rows on average, more than a warp's registers hold. So kShare warps go through the
// same weights side by side, and what one of them loads the other finds in the L1 cache.
constexpr int kGateUpGroups = 4, kDownGroups = 6;
constexpr unsigned kAll = 0xffffffffu;

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }

// Two values to one byte, the first in the low nibble (round to nearest even, saturating at 6), as the engine's
// activation quantizer encodes them (prefill_gemm.cu).
__device__ __forceinline__ uint8_t e2m1x2(float lo, float hi) {
  uint16_t out;
  asm("{\n .reg .b8 b;\n cvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n mov.b16 %0, {b, b};\n}" : "=h"(out) : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(out & 0xffu);
}

__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
        "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// Upstream _apply_gate / Glm5NextTextMLP.forward on BF16 gate and up: gate.clamp(max=10), up.clamp(-10, 10),
// F.silu(gate) stored BF16, silu * up stored BF16. silu in double, so its BF16 rounding is the exact value's.
__device__ __forceinline__ float swiglu1(float g, float u) {
  g = fminf(g, 10.f);
  u = fminf(fmaxf(u, -10.f), 10.f);
  const double d = g;
  const float s = bf16r(static_cast<float>(d / (1.0 + exp(-d))));
  return bf16r(s * u);
}

// ---- the store ------------------------------------------------------------------------------------------------
// One thread per 4-byte word of the output: 256 value words then 32 scale words per block.
__global__ void retile_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, uint8_t* __restrict__ out,
                              int N, int K) {
  pdl_begin();
  const int chunks = K / 128;
  const size_t words = static_cast<size_t>(N / 16) * chunks * (kBlock / 4);
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < words;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t blk = i / (kBlock / 4);
    const int word = static_cast<int>(i % (kBlock / 4));
    const int tile = static_cast<int>(blk / chunks), chunk = static_cast<int>(blk % chunks);
    uint32_t v;
    int at;
    if (word < 256) {  // step s, lane L, register a
      const int s = word / 128, L = (word / 4) % 32, a = word % 4;
      const size_t row = static_cast<size_t>(tile) * 16 + (L >> 2) + 8 * (a & 1);
      v = *reinterpret_cast<const uint32_t*>(w + row * (K / 2) + chunk * 64 + s * 32 + 16 * (a >> 1) + 4 * (L & 3));
      at = s * 512 + L * 16 + a * 4;
    } else {  // step s, entry 2g + h: row g + 8h's four scales of the step
      const int s = (word - 256) / 16, en = (word - 256) % 16;
      const size_t row = static_cast<size_t>(tile) * 16 + (en >> 1) + 8 * (en & 1);
      v = *reinterpret_cast<const uint32_t*>(ws + row * (K / 16) + chunk * 8 + s * 4);
      at = 1024 + s * 64 + en * 4;
    }
    *reinterpret_cast<uint32_t*>(out + blk * kBlock + at) = v;
  }
}

// ---- activation quantization ------------------------------------------------------------------------------------
// Four lanes per block of 16 (each four values): scale = E4M3(gscale * amax / 6), values = E2M1(x / (scale /
// gscale)); the arithmetic of prefill_gemm.cu's put_nvfp4, operation for operation.
__global__ void quant_kernel(const gpu::bf16* __restrict__ x, size_t quads, float gscale, uint8_t* __restrict__ q,
                             uint8_t* __restrict__ sf) {
  pdl_begin();
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < quads; i += stride) {
    const uint2 raw = reinterpret_cast<const uint2*>(x)[i];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const gpu::bf16x2*>(&raw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const gpu::bf16x2*>(&raw.y));
    const float v[4] = {a.x, a.y, b.x, b.y};
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, 2));
    const __nv_fp8_e4m3 sc(gscale * (amax * (1.f / 6.f)));
    const float sv = static_cast<float>(sc);
    const float os = sv != 0.f ? 1.f / (sv * (1.f / gscale)) : 0.f;
    const uint32_t lo = e2m1x2(v[0] * os, v[1] * os), hi = e2m1x2(v[2] * os, v[3] * os);
    reinterpret_cast<uint16_t*>(q)[i] = static_cast<uint16_t>(lo | (hi << 8));
    if ((i & 3) == 0) sf[i >> 2] = sc.__x;
  }
}

// ---- router -----------------------------------------------------------------------------------------------------
// Upstream Glm5NextTextTopkRouter.forward with n_group = topk_group = 1: scores = sigmoid(logits) (F32),
// choice = scores + bias, top 8 of choice (an exact tie: the lower index), weights = scores / (sum + 1e-20) * 2.5
// (two F32 roundings, as `topk_weights /= denominator` then `* routed_scaling_factor`); the sum runs in ascending
// expert order. Then the plan: per active expert (ascending) its pairs in ascending order. One block, 32 warps.
constexpr int kPerLane = (kExperts + 31) / 32;  // 9

__global__ void __launch_bounds__(1024) select_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                      int M, int* __restrict__ idx, float* __restrict__ wout,
                                                      int* __restrict__ plan) {
  pdl_begin();
  __shared__ uint16_t chosen[kMoeMaxRows * kTopK];  // 32 KB: with int a block would pass its 48 KB
  __shared__ int count[kExperts], first[kExperts];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int m = warp; m < M; m += 32) {
    float sc[kPerLane], ch[kPerLane];
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      const int e = lane + 32 * k;
      sc[k] = e < kExperts ? 1.f / (1.f + expf(-logits[static_cast<size_t>(m) * kExperts + e])) : 0.f;
      ch[k] = e < kExperts ? sc[k] + bias[e] : -INFINITY;
    }
    unsigned picked = 0;
    for (int round = 0; round < kTopK; ++round) {
      float best = -INFINITY;
      int be = 1 << 30;
#pragma unroll
      for (int k = 0; k < kPerLane; ++k)
        if (!(picked >> k & 1) && (ch[k] > best || (ch[k] == best && lane + 32 * k < be))) best = ch[k], be = lane + 32 * k;
      for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(kAll, best, o);
        const int oe = __shfl_xor_sync(kAll, be, o);
        if (ob > best || (ob == best && oe < be)) best = ob, be = oe;
      }
      if ((be & 31) == lane) picked |= 1u << (be >> 5);
    }
    // The chosen 8 in ascending expert index: expert lane + 32 k sits at the count of chosen ones before it.
    float mine[kPerLane];
    int pos = 0;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      const unsigned ball = __ballot_sync(kAll, picked >> k & 1);
      const int at = pos + __popc(ball & ((1u << lane) - 1));
      if (picked >> k & 1) {
        idx[static_cast<size_t>(m) * kTopK + at] = lane + 32 * k;
        chosen[m * kTopK + at] = static_cast<uint16_t>(lane + 32 * k);
      }
      mine[k] = sc[k];
      pos += __popc(ball);
    }
    __syncwarp();
    // Scores of the chosen, in slot order, gathered to every lane; the sum in slot (ascending expert) order.
    float s[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      const int e = chosen[m * kTopK + j];
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) v = k == (e >> 5) ? mine[k] : v;
      s[j] = __shfl_sync(kAll, v, e & 31);
    }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) sum += s[j];
    const float denom = sum + 1e-20f;
    if (lane < kTopK) {
      float v = s[0];
#pragma unroll
      for (int j = 1; j < kTopK; ++j) v = j == lane ? s[j] : v;
      wout[static_cast<size_t>(m) * kTopK + lane] = v / denom * 2.5f;
    }
  }
  __syncthreads();
  const int pairs = M * kTopK;
  for (int e = threadIdx.x; e < kExperts; e += blockDim.x) {
    int c = 0;
    for (int p = 0; p < pairs; ++p) c += chosen[p] == e;
    count[e] = c;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int r = 0, at = 0;
    for (int e = 0; e < kExperts; ++e) {
      first[e] = at;
      if (count[e]) {
        plan[1 + r] = e;
        plan[kPlanOffset + r] = at;
        ++r;
        at += count[e];
      }
    }
    plan[0] = r;
    plan[kPlanOffset + r] = at;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < kExperts; e += blockDim.x) {
    if (!count[e]) continue;
    int at = kPlanRows + first[e];
    for (int p = 0; p < pairs; ++p)
      if (chosen[p] == e) plan[at++] = p;
  }
}

__global__ void plan_dense_kernel(int M, int* __restrict__ plan) {
  pdl_begin();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < M; i += gridDim.x * blockDim.x) plan[kPlanRows + i] = i;
  if (blockIdx.x == 0 && threadIdx.x == 0) plan[0] = 1, plan[1] = 0, plan[kPlanOffset] = 0, plan[kPlanOffset + 1] = M;
}

// ---- the expert GEMMs -----------------------------------------------------------------------------------------
struct GemmArgs {
  const uint8_t* const* blocks;
  const float* scale2;
  float a13, a2;
  int width;
  const int* plan;
  int topk;             // input row of pair p: p / topk (gate/up reads x rows); down reads pair rows
  const uint8_t* xq;    // A4 input rows
  const uint8_t* xs;
  uint8_t* q2;          // gate/up out
  uint8_t* sf2;
  gpu::bf16* y;         // down out
};

// One warp: a 16-row tile of one expert's projection(s) over K, for its rows 8 G at a time. For each 128-value chunk
// the warp loads the tile's block (one 16-byte piece per lane per step) and, per group of 8 rows, each lane its
// row's 8 bytes of values and 2 x 4 scales, then two m16n8k64 MMAs per projection.
template <int P, int G>
struct Acc {
  float c[G][P][4];
};

template <int P, int G>
__device__ __forceinline__ void tile_gemm(const uint8_t* const (&wt)[P], int chunks, const uint8_t* const (&xr)[G],
                                          const uint8_t* const (&sr)[G], int ng, Acc<P, G>& acc, int lane) {
  const int sidx = ((lane >> 2) * 2 + (lane & 1)) * 4;
#pragma unroll
  for (int j = 0; j < G; ++j)
#pragma unroll
    for (int q = 0; q < P; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc.c[j][q][i] = 0.f;
#pragma unroll 2
  for (int c = 0; c < chunks; ++c) {
    uint4 a[P][2];
    uint32_t sa[P][2];
#pragma unroll
    for (int q = 0; q < P; ++q) {
      const uint8_t* b = wt[q] + static_cast<size_t>(c) * kBlock;
      a[q][0] = __ldg(reinterpret_cast<const uint4*>(b + lane * 16));
      a[q][1] = __ldg(reinterpret_cast<const uint4*>(b + 512 + lane * 16));
      sa[q][0] = __ldg(reinterpret_cast<const uint32_t*>(b + 1024 + sidx));
      sa[q][1] = __ldg(reinterpret_cast<const uint32_t*>(b + 1088 + sidx));
    }
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (j >= ng) break;
      uint32_t bv[4] = {0u, 0u, 0u, 0u};
      uint2 bs = make_uint2(0u, 0u);
      if (xr[j]) {
        const uint8_t* x = xr[j] + c * 64;
        bv[0] = *reinterpret_cast<const uint32_t*>(x);
        bv[1] = *reinterpret_cast<const uint32_t*>(x + 16);
        bv[2] = *reinterpret_cast<const uint32_t*>(x + 32);
        bv[3] = *reinterpret_cast<const uint32_t*>(x + 48);
        bs = *reinterpret_cast<const uint2*>(sr[j] + c * 8);
      }
#pragma unroll
      for (int q = 0; q < P; ++q) {
        mma_fp4(acc.c[j][q], a[q][0], bv[0], bv[1], sa[q][0], bs.x);
        mma_fp4(acc.c[j][q], a[q][1], bv[2], bv[3], sa[q][1], bs.y);
      }
    }
  }
}

// The groups of 8 rows a warp takes in the pass that starts with `left` rows to go: `count` from the pass's `first` on.
struct Part {
  int first, count;
  __device__ __forceinline__ Part(int left, int groups, int warp) {
    const int all = min((left + 7) / 8, groups * kShare), each = (all + kShare - 1) / kShare;
    first = warp % kShare * each;
    count = min(each, all - first);
  }
};

// Upstream Glm5NextTextExperts.forward / Glm5NextTextMLP.forward up to the down projection's input:
// gate_up = F.linear (BF16 out: alpha * acc rounded once), _apply_gate (swiglu1), then the down projection's W4A4
// input quantization with the layer's a2, written as NVFP4 [pair][width / 2] and scales [pair][width / 16].
__global__ void __launch_bounds__(kTileWarps * 32) gate_up_kernel(GemmArgs p) {
  pdl_begin();
  const int r = blockIdx.y;
  if (r >= p.plan[0]) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tiles = p.width / 16, chunks = kMoeHidden / 128;
  const int warp = threadIdx.x >> 5, tile = blockIdx.x * kBlockTiles + warp / kShare;
  if (tile >= tiles) return;
  const int e = p.plan[1 + r], beg = p.plan[kPlanOffset + r], end = p.plan[kPlanOffset + r + 1];
  const int* rows = p.plan + kPlanRows;
  const size_t proj = static_cast<size_t>(tiles) * chunks * kBlock;
  const uint8_t* gw = p.blocks[e] + static_cast<size_t>(tile) * chunks * kBlock;
  const uint8_t* const wt[2] = {gw, gw + proj};
  const float ag = p.a13 * p.scale2[3 * e], au = p.a13 * p.scale2[3 * e + 1], gs2 = 1.f / p.a2;
  for (int pass = beg; pass < end; pass += 8 * kShare * kGateUpGroups) {
    const Part part(end - pass, kGateUpGroups, warp);
    const int pb = pass + 8 * part.first, ng = part.count;
    if (ng <= 0) continue;
    const uint8_t* xr[kGateUpGroups];
    const uint8_t* sr[kGateUpGroups];
#pragma unroll
    for (int j = 0; j < kGateUpGroups; ++j) {
      const int i = pb + 8 * j + g;
      const size_t tok = i < end ? static_cast<size_t>(rows[i] / p.topk) : 0;
      xr[j] = i < end ? p.xq + tok * (kMoeHidden / 2) + 4 * t : nullptr;
      sr[j] = i < end ? p.xs + tok * (kMoeHidden / 16) : nullptr;
    }
    Acc<2, kGateUpGroups> acc;
    tile_gemm<2, kGateUpGroups>(wt, chunks, xr, sr, ng, acc, lane);
#pragma unroll
    for (int j = 0; j < kGateUpGroups; ++j) {
      if (j >= ng) break;
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {  // MMA columns 2t + ci: rows g (c[ci]) and g + 8 (c[2 + ci])
        const int i = pb + 8 * j + 2 * t + ci;
        const float lo = swiglu1(bf16r(ag * acc.c[j][0][ci]), bf16r(au * acc.c[j][1][ci]));
        const float hi = swiglu1(bf16r(ag * acc.c[j][0][2 + ci]), bf16r(au * acc.c[j][1][2 + ci]));
        // The 16 values of this column's block sit in the 8 lanes of equal t (rows g and g + 8).
        float amax = fmaxf(fabsf(lo), fabsf(hi));
        amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, 16));
        const __nv_fp8_e4m3 sc(gs2 * (amax * (1.f / 6.f)));
        const float sv = static_cast<float>(sc);
        const float os = sv != 0.f ? 1.f / (sv * (1.f / gs2)) : 0.f;
        const float slo = lo * os, shi = hi * os;
        const float nlo = __shfl_down_sync(kAll, slo, 4), nhi = __shfl_down_sync(kAll, shi, 4);  // row g + 1
        if (i < end && !(g & 1)) {
          const size_t pair = static_cast<size_t>(rows[i]);
          uint8_t* q = p.q2 + pair * (p.width / 2) + tile * 8;
          q[g / 2] = e2m1x2(slo, nlo);
          q[4 + g / 2] = e2m1x2(shi, nhi);
          if (g == 0) p.sf2[pair * (p.width / 16) + tile] = sc.__x;
        }
      }
    }
  }
}

// Upstream: current_hidden_states = F.linear(..., down_proj) (BF16 out); here per pair row, before the weighting.
__global__ void __launch_bounds__(kTileWarps * 32) down_kernel(GemmArgs p) {
  pdl_begin();
  const int r = blockIdx.y;
  if (r >= p.plan[0]) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tiles = kMoeHidden / 16, chunks = p.width / 128;
  const int warp = threadIdx.x >> 5, tile = blockIdx.x * kBlockTiles + warp / kShare;
  if (tile >= tiles) return;
  const int e = p.plan[1 + r], beg = p.plan[kPlanOffset + r], end = p.plan[kPlanOffset + r + 1];
  const int* rows = p.plan + kPlanRows;
  const size_t proj = static_cast<size_t>(p.width / 16) * (kMoeHidden / 128) * kBlock;
  const uint8_t* const wt[1] = {p.blocks[e] + 2 * proj + static_cast<size_t>(tile) * chunks * kBlock};
  const float ad = p.a2 * p.scale2[3 * e + 2];
  for (int pass = beg; pass < end; pass += 8 * kShare * kDownGroups) {
    const Part part(end - pass, kDownGroups, warp);
    const int pb = pass + 8 * part.first, ng = part.count;
    if (ng <= 0) continue;
    const uint8_t* xr[kDownGroups];
    const uint8_t* sr[kDownGroups];
#pragma unroll
    for (int j = 0; j < kDownGroups; ++j) {
      const int i = pb + 8 * j + g;
      const size_t pr = i < end ? static_cast<size_t>(rows[i]) : 0;
      xr[j] = i < end ? p.q2 + pr * (p.width / 2) + 4 * t : nullptr;
      sr[j] = i < end ? p.sf2 + pr * (p.width / 16) : nullptr;
    }
    Acc<1, kDownGroups> acc;
    tile_gemm<1, kDownGroups>(wt, chunks, xr, sr, ng, acc, lane);
#pragma unroll
    for (int j = 0; j < kDownGroups; ++j) {
      if (j >= ng) break;
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int i = pb + 8 * j + 2 * t + ci;
        if (i >= end) continue;
        gpu::bf16* yr = p.y + static_cast<size_t>(rows[i]) * kMoeHidden + tile * 16;
        yr[g] = __float2bfloat16(ad * acc.c[j][0][ci]);
        yr[g + 8] = __float2bfloat16(ad * acc.c[j][0][2 + ci]);
      }
    }
  }
}

__global__ void swiglu_kernel(const gpu::bf16* __restrict__ gu, int M, int I, gpu::bf16* __restrict__ h) {
  pdl_begin();
  const size_t n = static_cast<size_t>(M) * I;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / I, k = i % I;
    const float g = __bfloat162float(gu[m * 2 * I + k]), u = __bfloat162float(gu[m * 2 * I + I + k]);
    h[i] = __float2bfloat16(swiglu1(g, u));
  }
}

// Upstream: (current_hidden_states * top_k_weights).to(bf16) (a BF16 row times an F32 weight in F32, rounded),
// final_hidden_states.index_add_ in BF16 in ascending expert order (the slots are ascending), then
// hidden_states + shared_experts(residuals) in BF16. One block per token, 8 values per thread.
__global__ void __launch_bounds__(512) combine_kernel(const gpu::bf16* __restrict__ y, const float* __restrict__ w,
                                                      const gpu::bf16* __restrict__ shared, gpu::bf16* __restrict__ out) {
  pdl_begin();
  const size_t m = blockIdx.x, d = threadIdx.x * 8;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < kTopK; ++j) {
    const float wj = w[m * kTopK + j];
    const uint4 raw = *reinterpret_cast<const uint4*>(y + (m * kTopK + j) * kMoeHidden + d);
    const gpu::bf16x2* v = reinterpret_cast<const gpu::bf16x2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(v[i]);
      acc[2 * i] = bf16r(acc[2 * i] + bf16r(f.x * wj));
      acc[2 * i + 1] = bf16r(acc[2 * i + 1] + bf16r(f.y * wj));
    }
  }
  const uint4 raw = *reinterpret_cast<const uint4*>(shared + m * kMoeHidden + d);
  const gpu::bf16x2* v = reinterpret_cast<const gpu::bf16x2*>(&raw);
  uint4 res;
  gpu::bf16x2* o = reinterpret_cast<gpu::bf16x2*>(&res);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(v[i]);
    o[i] = __floats2bfloat162_rn(acc[2 * i] + f.x, acc[2 * i + 1] + f.y);
  }
  *reinterpret_cast<uint4*>(out + m * kMoeHidden + d) = res;
}

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53 moe: ") + what);
}

GemmArgs args(const ExpertSet& set, const int* plan, int topk) {
  return GemmArgs{set.blocks, set.scale2, set.a13, set.a2, set.width, plan, topk,
                  nullptr, nullptr, nullptr, nullptr, nullptr};
}

size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

}  // namespace

size_t expert_tiled_bytes(int N, int K) { return static_cast<size_t>(N / 16) * (K / 128) * kBlock; }

void retile_expert_nvfp4(const uint8_t* w, const uint8_t* wscale, uint8_t* out, int N, int K, gpu::Stream s) {
  need(N > 0 && K > 0 && N % 16 == 0 && K % 128 == 0, "retile: N % 16 == 0 and K % 128 == 0");
  const size_t words = expert_tiled_bytes(N, K) / 4;
  const int grid = static_cast<int>(std::min<size_t>((words + 255) / 256, 4096));
  launch_kernel("glm53_retile_expert", retile_kernel, dim3(grid), dim3(256), 0, s, w, wscale, out, N, K);
}

void quant_rows_nvfp4(const gpu::bf16* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sf, gpu::Stream s) {
  need(M > 0 && K > 0 && K % 128 == 0, "quant_rows_nvfp4: K % 128 == 0");
  const size_t quads = static_cast<size_t>(M) * K / 4;
  const int grid = static_cast<int>(std::min<size_t>((quads + 255) / 256, 2048));
  launch_kernel("glm53_quant_rows", quant_kernel, dim3(grid), dim3(256), 0, s, x, quads, 1.f / input_scale, q, sf);
}

void router_select(const float* logits, const float* bias, int M, int* idx, float* w, int* plan, gpu::Stream s) {
  need(M > 0 && M <= kMoeMaxRows, "router_select: 1 <= M <= 2048");
  launch_kernel("glm53_router_select", select_kernel, dim3(1), dim3(1024), 0, s, logits, bias, M, idx, w, plan);
}

void plan_dense(int M, int* plan, gpu::Stream s) {
  need(M > 0 && M <= kMoeMaxRows, "plan_dense: 1 <= M <= 2048");
  launch_kernel("glm53_plan_dense", plan_dense_kernel, dim3((M + 255) / 256), dim3(256), 0, s, M, plan);
}

void expert_gate_up(const ExpertSet& set, const int* plan, int groups, int topk, const uint8_t* xq, const uint8_t* xs,
                    uint8_t* q2, uint8_t* sf2, gpu::Stream s) {
  need(set.width % 128 == 0 && groups > 0, "expert_gate_up: width % 128 == 0");
  GemmArgs p = args(set, plan, topk);
  p.xq = xq, p.xs = xs, p.q2 = q2, p.sf2 = sf2;
  const int tiles = set.width / 16;
  launch_kernel("glm53_expert_gate_up", gate_up_kernel, dim3((tiles + kBlockTiles - 1) / kBlockTiles, groups),
                dim3(kTileWarps * 32), 0, s, p);
}

void expert_down(const ExpertSet& set, const int* plan, int groups, const uint8_t* q2, const uint8_t* sf2,
                 gpu::bf16* y, gpu::Stream s) {
  need(set.width % 128 == 0 && groups > 0, "expert_down: width % 128 == 0");
  GemmArgs p = args(set, plan, 1);
  p.q2 = const_cast<uint8_t*>(q2), p.sf2 = const_cast<uint8_t*>(sf2), p.y = y;
  launch_kernel("glm53_expert_down", down_kernel, dim3(kMoeHidden / 16 / kBlockTiles, groups), dim3(kTileWarps * 32),
                0, s, p);
}

void swiglu_bf16(const gpu::bf16* gu, int M, int I, gpu::bf16* h, gpu::Stream s) {
  need(M > 0 && I > 0, "swiglu_bf16: M, I > 0");
  const size_t n = static_cast<size_t>(M) * I;
  const int grid = static_cast<int>(std::min<size_t>((n + 255) / 256, 2048));
  launch_kernel("glm53_swiglu", swiglu_kernel, dim3(grid), dim3(256), 0, s, gu, M, I, h);
}

void moe_combine(const gpu::bf16* y, const float* w, const gpu::bf16* shared, int M, gpu::bf16* out, gpu::Stream s) {
  need(M > 0, "moe_combine: M > 0");
  launch_kernel("glm53_moe_combine", combine_kernel, dim3(M), dim3(kMoeHidden / 8), 0, s, y, w, shared, out);
}

size_t moe_scratch_bytes(int max_m) {
  const size_t m = static_cast<size_t>(max_m), p = m * kTopK;
  return align256(m * kExperts * 4) + 2 * align256(p * 4) + align256((kPlanRows + p) * 4) +
         align256(m * kMoeHidden / 2) + align256(m * kMoeHidden / 16) + align256(p * kExpertWidth / 2) +
         align256(p * kExpertWidth / 16) + align256(p * kMoeHidden * 2) + align256(m * kMoeHidden * 2) +
         align256(m * kExpertWidth * 2) + align256(m * kMoeHidden * 2);
}

MoeScratch moe_scratch(void* base, int max_m) {
  need(max_m > 0 && max_m <= kMoeMaxRows, "moe_scratch: 1 <= max_m <= 2048");
  static_assert(kDenseWidth / 2 <= kTopK * kExpertWidth / 2, "the dense MLP's q2 fits the experts' buffer");
  const size_t m = static_cast<size_t>(max_m), p = m * kTopK;
  char* at = static_cast<char*>(base);
  auto take = [&](size_t n) {
    char* r = at;
    at += align256(n);
    return r;
  };
  MoeScratch s{};
  s.logits = reinterpret_cast<float*>(take(m * kExperts * 4));
  s.idx = reinterpret_cast<int*>(take(p * 4));
  s.w = reinterpret_cast<float*>(take(p * 4));
  s.plan = reinterpret_cast<int*>(take((kPlanRows + p) * 4));
  s.xq = reinterpret_cast<uint8_t*>(take(m * kMoeHidden / 2));
  s.xs = reinterpret_cast<uint8_t*>(take(m * kMoeHidden / 16));
  s.q2 = reinterpret_cast<uint8_t*>(take(p * kExpertWidth / 2));
  s.sf2 = reinterpret_cast<uint8_t*>(take(p * kExpertWidth / 16));
  s.y = reinterpret_cast<gpu::bf16*>(take(p * kMoeHidden * 2));
  s.sh_gu = reinterpret_cast<gpu::bf16*>(take(m * kMoeHidden * 2));
  s.sh_h = reinterpret_cast<gpu::bf16*>(take(m * kExpertWidth * 2));
  s.sh = reinterpret_cast<gpu::bf16*>(take(m * kMoeHidden * 2));
  return s;
}

namespace {

template <typename WT>
void forward(const gpu::bf16* x, int M, const MoeWeightsOf<WT>& w, const MoeScratch& s, gpu::bf16* out,
             gpu::Stream st) {
  need(M > 0 && M <= kMoeMaxRows && w.experts.width == kExpertWidth, "moe_forward: 1 <= M <= 2048, width 2048");
  const int groups = std::min(kExperts, M * kTopK);
  project_f32out(x, M, w.router, kExperts, kMoeHidden, s.logits, st);
  router_select(s.logits, w.bias, M, s.idx, s.w, s.plan, st);
  quant_rows_nvfp4(x, M, kMoeHidden, w.experts.a13, s.xq, s.xs, st);
  expert_gate_up(w.experts, s.plan, groups, kTopK, s.xq, s.xs, s.q2, s.sf2, st);
  expert_down(w.experts, s.plan, groups, s.q2, s.sf2, s.y, st);
  project(x, M, w.shared_gu, 2 * kExpertWidth, kMoeHidden, s.sh_gu, st);
  swiglu_bf16(s.sh_gu, M, kExpertWidth, s.sh_h, st);
  project(s.sh_h, M, w.shared_down, kMoeHidden, kExpertWidth, s.sh, st);
  moe_combine(s.y, s.w, s.sh, M, out, st);
}

}  // namespace

void moe_forward(const gpu::bf16* x, int M, const MoeWeights& w, const MoeScratch& s, gpu::bf16* out, gpu::Stream st) {
  forward(x, M, w, s, out, st);
}

void moe_forward(const gpu::bf16* x, int M, const MoeWeightsW8& w, const MoeScratch& s, gpu::bf16* out,
                 gpu::Stream st) {
  forward(x, M, w, s, out, st);
}

void dense_mlp_forward(const gpu::bf16* x, int M, const ExpertSet& set, const MoeScratch& s, gpu::bf16* out,
                       gpu::Stream st) {
  need(M > 0 && M <= kMoeMaxRows && set.width == kDenseWidth, "dense_mlp_forward: 1 <= M <= 2048, width 12288");
  plan_dense(M, s.plan, st);
  quant_rows_nvfp4(x, M, kMoeHidden, set.a13, s.xq, s.xs, st);
  expert_gate_up(set, s.plan, 1, 1, s.xq, s.xs, s.q2, s.sf2, st);
  expert_down(set, s.plan, 1, s.q2, s.sf2, out, st);
}

}  // namespace ragon::kernels::glm53
