// GLM-5.3-Flash DSA layer kernels (glm53/dsa.cuh). Rule: every sum a row's result depends on runs in an order fixed
// by that row alone (token order, dimension order or a fixed warp tree), so a token's bits never depend on how many
// rows share the launch; the softmax is two-pass (exact maximum, then F32 sums in token order) for the same reason.
#include "core/glm53/dsa.cuh"

#include "core/glm53/mhc.cuh"
#include "backend/error.hpp"
#include "backend/runtime.hpp"
#include "core/launch.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ragon::kernels::glm53 {
namespace {

constexpr int kRows = 8;  // query rows per block in the kv_b products (the weights are read once per 8 rows)
constexpr float kScale = 0.0625f;  // 256^-0.5, exact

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

// The indexer key of one token: nn.LayerNorm(128, eps 1e-6) in F32, one rounding. One thread per channel.
__device__ float layernorm_ch(const gpu::bf16* row, const gpu::bf16* w, const gpu::bf16* b, float* red) {
  const int ch = threadIdx.x;
  const float x = ld(row + ch);
  const float mu = block_sum<kIndexKeyDim / 32>(x, red) / kIndexKeyDim;
  const float var = block_sum<kIndexKeyDim / 32>((x - mu) * (x - mu), red) / kIndexKeyDim;
  return rbf((x - mu) * rsqrtf(var + 1e-6f) * ld(w + ch) + ld(b + ch));
}

// One block per group of 4 positions the append touches (g0 = p / 4 ...), one thread per channel. A complete group
// is pooled: a = softmax over its 4 positions of (gate + ape) in F32, rounded to BF16; each product a * key rounded
// to BF16; their F32 sum in position order rounded once (the model's `(weights.to(bf16) * keys).sum(2)`). Positions
// before p come from the tail. Block 0 alone also writes the new unfinished group's tokens into the tail, after it
// has read the old tail, so no block reads a slot another block writes.
template <typename WT>
__global__ void __launch_bounds__(kIndexKeyDim) index_append_kernel(
    int p, int M, const gpu::bf16* __restrict__ ik, const gpu::bf16* __restrict__ w, const gpu::bf16* __restrict__ b,
    const gpu::bf16* __restrict__ gate, const WT ape, gpu::bf16* __restrict__ pooled,
    gpu::bf16* __restrict__ tail, gpu::bf16* __restrict__ keys) {
  pdl_begin();
  __shared__ float red[kIndexKeyDim / 32];
  const int ch = threadIdx.x, end = p + M, g = p / kIndexPool + blockIdx.x, first = g * kIndexPool;
  gpu::bf16* tail_gate = tail + kIndexPool * kIndexKeyDim;
  if (first + kIndexPool <= end) {
    float key[kIndexPool], z[kIndexPool];
#pragma unroll
    for (int s = 0; s < kIndexPool; ++s) {
      const int pos = first + s;
      if (pos < p) {
        key[s] = ld(tail + s * kIndexKeyDim + ch);
        z[s] = ld(tail_gate + s * kIndexKeyDim + ch);
      } else {
        const size_t row = static_cast<size_t>(pos - p) * kIndexKeyDim;
        key[s] = layernorm_ch(ik + row, w, b, red);
        z[s] = ld(gate + row + ch);
      }
      z[s] += w_at(ape, s, kIndexKeyDim, ch);
    }
    float mx = z[0];
#pragma unroll
    for (int s = 1; s < kIndexPool; ++s) mx = fmaxf(mx, z[s]);
    float e[kIndexPool], sum = 0.f;
#pragma unroll
    for (int s = 0; s < kIndexPool; ++s) sum += (e[s] = expf(z[s] - mx));
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < kIndexPool; ++s) acc += rbf(rbf(e[s] / sum) * key[s]);
    pooled[static_cast<size_t>(g) * kIndexKeyDim + ch] = __float2bfloat16(acc);
  }
  if (blockIdx.x == 0 && keys) {  // every row's key and gate, the same values the tail takes
    for (int pos = p; pos < end; ++pos) {
      const size_t row = static_cast<size_t>(pos - p) * kIndexKeyDim;
      keys[2 * row + ch] = __float2bfloat16(layernorm_ch(ik + row, w, b, red));
      keys[2 * row + kIndexKeyDim + ch] = gate[row + ch];
    }
  }
  if (blockIdx.x == 0 && end % kIndexPool != 0) {
    for (int pos = max(p, end - end % kIndexPool); pos < end; ++pos) {
      const size_t row = static_cast<size_t>(pos - p) * kIndexKeyDim;
      const int slot = pos % kIndexPool;
      tail[slot * kIndexKeyDim + ch] = __float2bfloat16(layernorm_ch(ik + row, w, b, red));
      tail_gate[slot * kIndexKeyDim + ch] = gate[row + ch];
    }
  }
}

constexpr int kMaxIndexHeads = 32;  // index_n_heads
constexpr int kTopGroups = kIndexTopk / kIndexPool;

// Group scores for query rows m (position p + m) over the complete groups g < (p + m + 1) / 4, one thread per group:
// sum_h (w_h / sqrt(heads)) relu((qi_h . K_g) / sqrt(128)) in F32, each dot in dimension order, the heads in order
// (Glm5NextTextIndexerSelector.forward). A zero score is stored as +0 so the selection's ties compare as the
// model's sort does (-0 == +0).
__global__ void __launch_bounds__(128) index_score_kernel(int p, const gpu::bf16* __restrict__ qi,
                                                          const gpu::bf16* __restrict__ wi, int heads, float wscale,
                                                          const gpu::bf16* __restrict__ pooled, int stride,
                                                          float* __restrict__ scores) {
  pdl_begin();
  __shared__ float qs[kMaxIndexHeads][kIndexKeyDim];
  __shared__ float ws[kMaxIndexHeads];
  const int m = blockIdx.y, n = (p + m + 1) / kIndexPool, g = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = threadIdx.x; i < heads * kIndexKeyDim; i += blockDim.x)
    qs[i / kIndexKeyDim][i % kIndexKeyDim] = ld(qi + static_cast<size_t>(m) * heads * kIndexKeyDim + i);
  for (int h = threadIdx.x; h < heads; h += blockDim.x) ws[h] = ld(wi + static_cast<size_t>(m) * heads + h) * wscale;
  __syncthreads();
  if (g >= n) return;
  float acc[kMaxIndexHeads] = {};
  const gpu::bf16* key = pooled + static_cast<size_t>(g) * kIndexKeyDim;
  for (int k0 = 0; k0 < kIndexKeyDim; k0 += 8) {
    const uint4 raw = *reinterpret_cast<const uint4*>(key + k0);
    const gpu::bf16* e = reinterpret_cast<const gpu::bf16*>(&raw);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float kv = __bfloat162float(e[k]);
#pragma unroll
      for (int h = 0; h < kMaxIndexHeads; ++h)
        if (h < heads) acc[h] += qs[h][k0 + k] * kv;
    }
  }
  float sc = 0.f;
#pragma unroll
  for (int h = 0; h < kMaxIndexHeads; ++h)
    if (h < heads) sc += ws[h] * fmaxf(acc[h] * 0.08838834764831845f, 0.f);  // 128^-0.5
  scores[static_cast<size_t>(m) * stride + g] = sc == 0.f ? 0.f : sc;
}

// A float's order as an unsigned key (larger float, larger key).
__device__ __forceinline__ uint32_t order_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kSelThreads = 1024;

// Exclusive prefix sum over the block in thread order; returns this thread's prefix, `total` gets the block's sum.
__device__ int block_scan(int v, int* warp_tot, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) warp_tot[warp] = x;
  __syncthreads();
  int before = 0;
  total = 0;
  for (int w = 0; w < kSelThreads / 32; ++w) {
    if (w < warp) before += warp_tot[w];
    total += warp_tot[w];
  }
  return before + x - v;
}

// One block per query row: the top 512 groups by score (ties: the lower index, the model's deterministic order),
// found by a radix select on the order keys (four 8-bit passes), every group when at most 512 are complete; written
// as ascending token ids, then the unfinished group's tokens, then -1.
__global__ void __launch_bounds__(kSelThreads) index_select_kernel(int p, const float* __restrict__ scores, int stride,
                                                                   int* __restrict__ sel) {
  pdl_begin();
  __shared__ int hist[256];
  __shared__ int warp_tot[kSelThreads / 32];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  const int m = blockIdx.x, last = p + m, n = (last + 1) / kIndexPool;
  const float* row = scores + static_cast<size_t>(m) * stride;
  int* out = sel + static_cast<size_t>(m) * kDsaMaxAttend;
  const bool all = n <= kTopGroups;
  uint32_t thr = 0;
  int need = 0;  // how many groups whose key equals thr are taken, lowest index first
  if (!all) {
    if (threadIdx.x == 0) s_prefix = 0, s_need = kTopGroups;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = threadIdx.x; i < 256; i += kSelThreads) hist[i] = 0;
      __syncthreads();
      const uint32_t prefix = s_prefix, mask = shift == 24 ? 0u : ~0u << (shift + 8);
      for (int g = threadIdx.x; g < n; g += kSelThreads) {
        const uint32_t k = order_key(row[g]);
        if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xff], 1);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int want = s_need, b = 255;
        while (hist[b] < want) want -= hist[b--];
        s_need = want;
        s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      }
      __syncthreads();
    }
    thr = s_prefix;
    need = s_need;
  }
  int written = 0, ties = 0;
  for (int g0 = 0; g0 < n; g0 += kSelThreads) {
    const int g = g0 + threadIdx.x;
    const uint32_t k = g < n ? order_key(row[g]) : 0u;
    const int eq = g < n && !all && k == thr;
    int tot;
    const int tie_rank = ties + block_scan(eq, warp_tot, tot);
    ties += tot;
    const int take = g < n && (all || k > thr || (eq && tie_rank < need));
    const int at = written + block_scan(take, warp_tot, tot);
    written += tot;
    if (take)
#pragma unroll
      for (int o = 0; o < kIndexPool; ++o) out[at * kIndexPool + o] = g * kIndexPool + o;
  }
  const int tail0 = written * kIndexPool, open = last + 1 - n * kIndexPool;
  for (int j = tail0 + threadIdx.x; j < kDsaMaxAttend; j += kSelThreads)
    out[j] = j < tail0 + open ? n * kIndexPool + (j - tail0) : -1;
}

// q_abs [M][H][512] = bf16(sum_d q[m][h][d] kv_b[h*512 + d][r]), d in order. Block (head, 8 rows), thread r.
template <typename WT>
__global__ void __launch_bounds__(kMlaLatent) absorb_kernel(const gpu::bf16* __restrict__ q, const WT kv_b, int M,
                                                            int H, gpu::bf16* __restrict__ q_abs) {
  pdl_begin();
  __shared__ float qs[kRows][kMlaHeadDim];
  const int h = blockIdx.x, m0 = blockIdx.y * kRows, r = threadIdx.x, rows = min(kRows, M - m0);
  for (int i = threadIdx.x; i < kRows * kMlaHeadDim; i += blockDim.x) {
    const int mi = i / kMlaHeadDim, d = i % kMlaHeadDim;
    qs[mi][d] = mi < rows ? ld(q + (static_cast<size_t>(m0 + mi) * H + h) * kMlaHeadDim + d) : 0.f;
  }
  __syncthreads();
  float acc[kRows] = {};
  const size_t row0 = static_cast<size_t>(h) * 2 * kMlaHeadDim;  // head h's key rows
#pragma unroll 4
  for (int d = 0; d < kMlaHeadDim; ++d) {
    const float wv = w_at(kv_b, row0 + d, kMlaLatent, r);
#pragma unroll
    for (int i = 0; i < kRows; ++i) acc[i] += qs[i][d] * wv;
  }
  for (int i = 0; i < rows; ++i)
    q_abs[(static_cast<size_t>(m0 + i) * H + h) * kMlaLatent + r] = __float2bfloat16(acc[i]);
}

constexpr int kAttThreads = 256;  // 8 warps
constexpr int kAttWarps = kAttThreads / 32;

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

// One lane's share of the fixed warp tree for S <= 32 sums at once (a power of two): at each step a lane passes on the
// half of its sums its partner keeps, so S sums cost about S exchanges and not 5 S. Partners add the same two values,
// and a + b == b + a, so each sum has warp_sum's bits. Sum i ends as v[0] of lane i * (32 / S).
template <int S>
__device__ __forceinline__ void warp_sums(float (&v)[S]) {
  int n = S;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    if (n == 1) {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
      continue;
    }
    n /= 2;
    const bool upper = threadIdx.x & o;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const float keep = upper ? v[i + n] : v[i], give = upper ? v[i] : v[i + n];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, give, o);
    }
  }
}

constexpr int kAttShare = 4, kAttShareRows = 16;  // heads a block takes, from this many rows on
constexpr int kAttTokens = 8;  // selected tokens a warp scores at once

// One block per (kHeads heads, query row): a selected token's latent is loaded once for all of them in either pass.
// Scores s_j = (q_abs . c_j) / 16 for the row's selected tokens (one lane tree per token and head); the exact maximum;
// l = sum exp(s_j - max) in a fixed block tree; p_j = bf16(exp(s_j - max) / l); then warp w takes the w-th contiguous
// eighth of the tokens and sums p_j c_j in token order, and the eight partial sums are added in warp order:
// o_lat = bf16(o). Every order depends on the row's selection alone, so kHeads never shows in the bits. Four heads need
// 41 KB of shared memory: two blocks a processor.
template <int kHeads>
__global__ void __launch_bounds__(kAttThreads) attend_kernel(const gpu::bf16* __restrict__ q_abs,
                                                             const gpu::bf16* __restrict__ latent,
                                                             const int* __restrict__ sel, int H,
                                                             gpu::bf16* __restrict__ o_lat,
                                                             gpu::bf16* __restrict__ trace) {
  pdl_begin();
  constexpr int kSums = kHeads * kAttTokens, kLaneStep = 32 / kSums;
  static_assert(kSums <= 32 && 32 % kSums == 0);
  __shared__ float qo[kHeads][kMlaLatent];  // the queries, then the outputs
  __shared__ float sc[kHeads][kDsaMaxAttend];
  __shared__ float lw[kHeads][kAttWarps];
  __shared__ int count;
  const int h0 = blockIdx.x * kHeads, m = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int heads = min(kHeads, H - h0);  // the last block may hold fewer; the sums of the others are not stored
  const size_t q0 = (static_cast<size_t>(m) * H + h0) * kMlaLatent;
  for (int i = threadIdx.x; i < kHeads * kMlaLatent; i += kAttThreads)
    qo[i / kMlaLatent][i % kMlaLatent] = i < heads * kMlaLatent ? ld(q_abs + q0 + i) : 0.f;
  if (threadIdx.x == 0) count = kDsaMaxAttend;
  __syncthreads();
  const int* row = sel + static_cast<size_t>(m) * kDsaMaxAttend;
  for (int j = threadIdx.x; j < kDsaMaxAttend; j += kAttThreads)
    if (row[j] < 0) atomicMin(&count, j);
  __syncthreads();
  const int n = count;
  for (int j0 = warp * kAttTokens; j0 < n; j0 += kAttWarps * kAttTokens) {
    float v[kSums];
#pragma unroll
    for (int i = 0; i < kSums; ++i) v[i] = 0.f;
    const gpu::bf16* c[kAttTokens];
#pragma unroll
    for (int j = 0; j < kAttTokens; ++j) c[j] = latent + static_cast<size_t>(row[min(j0 + j, n - 1)]) * kMlaLatent;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int r0 = half * (kMlaLatent / 2) + lane * 8;
      float x[kAttTokens][8];
#pragma unroll
      for (int j = 0; j < kAttTokens; ++j) w_load8(c[j], 0, kMlaLatent, r0, x[j]);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        float q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = qo[h][r0 + k];
#pragma unroll
        for (int j = 0; j < kAttTokens; ++j)
#pragma unroll
          for (int k = 0; k < 8; ++k) v[h * kAttTokens + j] += x[j][k] * q[k];
      }
    }
    warp_sums(v);
    const int i = lane / kLaneStep, j = j0 + i % kAttTokens;
    if (lane % kLaneStep == 0 && j < n) sc[i / kAttTokens][j] = v[0] * kScale;
  }
  __syncthreads();
  float mx[kHeads], l[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    mx[h] = -INFINITY;
    for (int j = threadIdx.x; j < n; j += kAttThreads) mx[h] = fmaxf(mx[h], sc[h][j]);
    for (int o = 16; o; o >>= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], o));
    if (lane == 0) lw[h][warp] = mx[h];
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    mx[h] = lw[h][0];
#pragma unroll
    for (int w = 1; w < kAttWarps; ++w) mx[h] = fmaxf(mx[h], lw[h][w]);
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    l[h] = 0.f;
    for (int j = threadIdx.x; j < n; j += kAttThreads) l[h] += (sc[h][j] = expf(sc[h][j] - mx[h]));
    l[h] = warp_sum(l[h]);
    if (lane == 0) lw[h][warp] = l[h];
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    l[h] = 0.f;
#pragma unroll
    for (int w = 0; w < kAttWarps; ++w) l[h] += lw[h][w];
    for (int j = threadIdx.x; j < n; j += kAttThreads) {
      sc[h][j] = rbf(sc[h][j] / l[h]);
      if (trace && h < heads)
        trace[(static_cast<size_t>(m) * H + h0 + h) * kDsaMaxAttend + j] = __float2bfloat16(sc[h][j]);  // exact copy
    }
  }
  for (int i = threadIdx.x; i < kHeads * kMlaLatent; i += kAttThreads) qo[i / kMlaLatent][i % kMlaLatent] = 0.f;
  __syncthreads();
  const int per = (n + kAttWarps - 1) / kAttWarps, j0 = warp * per, j1 = min(n, j0 + per);
  float acc[kHeads][16];
#pragma unroll
  for (int i = 0; i < kHeads * 16; ++i) acc[i / 16][i % 16] = 0.f;
  for (int j = j0; j < j1; ++j) {
    float x[16];
    load_row16(latent + static_cast<size_t>(row[j]) * kMlaLatent, lane, x);
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float pj = sc[h][j];
#pragma unroll
      for (int k = 0; k < 16; ++k) acc[h][k] += pj * x[k];
    }
  }
  for (int w = 0; w < kAttWarps; ++w) {  // in warp order
    if (w == warp)
#pragma unroll
      for (int i = 0; i < kHeads * 16; ++i)
        qo[i / 16][(i % 16 / 8) * (kMlaLatent / 2) + lane * 8 + i % 8] += acc[i / 16][i % 16];
    __syncthreads();
  }
  for (int i = threadIdx.x; i < heads * kMlaLatent; i += kAttThreads)
    o_lat[q0 + i] = __float2bfloat16(qo[i / kMlaLatent][i % kMlaLatent]);
}

// out [M][H][256] = bf16(sum_r o_lat[m][h][r] kv_b[h*512 + 256 + e][r]). Block (head, 8 outputs e, 8 rows); a warp
// per e, lanes over r in a fixed tree.
template <typename WT>
__global__ void __launch_bounds__(256) expand_kernel(const gpu::bf16* __restrict__ o_lat, const WT kv_b, int M, int H,
                                                     gpu::bf16* __restrict__ out) {
  pdl_begin();
  __shared__ float os[kRows][kMlaLatent];
  const int h = blockIdx.x, e = blockIdx.y * 8 + (threadIdx.x >> 5), m0 = blockIdx.z * kRows;
  const int lane = threadIdx.x & 31, rows = min(kRows, M - m0);
  for (int i = threadIdx.x; i < kRows * kMlaLatent; i += blockDim.x) {
    const int mi = i / kMlaLatent, r = i % kMlaLatent;
    os[mi][r] = mi < rows ? ld(o_lat + (static_cast<size_t>(m0 + mi) * H + h) * kMlaLatent + r) : 0.f;
  }
  __syncthreads();
  const size_t row = static_cast<size_t>(h) * 2 * kMlaHeadDim + kMlaHeadDim + e;  // head h's value row e
  float wr[16];  // the dims load_row16 gives this lane: r = half * 256 + lane * 8 + k
#pragma unroll
  for (int half = 0; half < 2; ++half)
    w_load8(kv_b, row, kMlaLatent, half * (kMlaLatent / 2) + lane * 8, wr + half * 8);
  for (int i = 0; i < rows; ++i) {
    float v = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
      for (int k = 0; k < 8; ++k) v += wr[half * 8 + k] * os[i][half * (kMlaLatent / 2) + lane * 8 + k];
    v = warp_sum(v);
    if (lane == 0) out[(static_cast<size_t>(m0 + i) * H + h) * kMlaHeadDim + e] = __float2bfloat16(v);
  }
}

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53: ") + what);
}

template <typename WT>
void append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
            const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const WT& ape, gpu::Stream s,
            gpu::bf16* keys) {
  need(p >= 0 && M > 0, "dsa_append: p >= 0, M > 0");
  rmsnorm(kv, kv_a_norm, M, kMlaLatent, 1e-5f, c.latent + static_cast<size_t>(p) * kMlaLatent, s);
  const int groups = (p + M - 1) / kIndexPool - p / kIndexPool + 1;
  launch_kernel(launch_name<WT>("glm53_index_append", "glm53_index_append_w8"), index_append_kernel<WT>, dim3(groups),
                dim3(kIndexKeyDim), 0, s, p, M, ik, k_norm_w, k_norm_b, gate, ape, c.pooled, c.tail, keys);
}

template <typename WT>
void attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const WT& kv_b, int M, int heads, void* scratch,
            gpu::bf16* out, gpu::Stream s, gpu::bf16* trace) {
  need(M > 0 && heads > 0, "dsa_attend: M > 0, heads > 0");
  auto* q_abs = static_cast<gpu::bf16*>(scratch);
  gpu::bf16* o_lat = q_abs + static_cast<size_t>(M) * heads * kMlaLatent;
  const int tiles = (M + kRows - 1) / kRows;
  launch_kernel(launch_name<WT>("glm53_mla_absorb", "glm53_mla_absorb_w8"), absorb_kernel<WT>, dim3(heads, tiles),
                dim3(kMlaLatent), 0, s, q, kv_b, M, heads, q_abs);
  // A prompt chunk has rows for every processor, so a block takes several heads; a step's few rows spread by head.
  const int share = M >= kAttShareRows ? kAttShare : 1;
  launch_kernel("glm53_dsa_attend", share == 1 ? attend_kernel<1> : attend_kernel<kAttShare>,
                dim3((heads + share - 1) / share, M), dim3(kAttThreads), 0, s, q_abs, c.latent, sel, heads, o_lat, trace);
  launch_kernel(launch_name<WT>("glm53_mla_expand", "glm53_mla_expand_w8"), expand_kernel<WT>,
                dim3(heads, kMlaHeadDim / 8, tiles), dim3(256), 0, s, o_lat, kv_b, M, heads, out);
}

}  // namespace

void dsa_append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
                const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const gpu::bf16* ape,
                gpu::Stream s, gpu::bf16* keys) {
  append(c, p, M, kv, kv_a_norm, ik, k_norm_w, k_norm_b, gate, ape, s, keys);
}

void dsa_append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
                const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const W8& ape,
                gpu::Stream s, gpu::bf16* keys) {
  append(c, p, M, kv, kv_a_norm, ik, k_norm_w, k_norm_b, gate, ape, s, keys);
}

void dsa_rewind_tail(const DsaCache& c, const gpu::bf16* before, const gpu::bf16* keys, int start, int pos,
                     gpu::Stream s) {
  need(start >= 0 && pos > start, "dsa_rewind_tail: start < pos");
  constexpr size_t kRow = kIndexKeyDim * 2;  // bytes of one key or one gate
  for (int x = pos - pos % kIndexPool; x < pos; ++x) {
    const int slot = x % kIndexPool;
    const gpu::bf16* key = x < start ? before + slot * kIndexKeyDim : keys + size_t(x - start) * 2 * kIndexKeyDim;
    const gpu::bf16* gate = x < start ? before + (kIndexPool + slot) * kIndexKeyDim : key + kIndexKeyDim;
    gpu::Error e = gpu::memcpy_async(c.tail + slot * kIndexKeyDim, key, kRow, gpu::kD2D, s);
    if (e == gpu::kSuccess)
      e = gpu::memcpy_async(c.tail + (kIndexPool + slot) * kIndexKeyDim, gate, kRow, gpu::kD2D, s);
    if (e != gpu::kSuccess) gpu::throw_error(e, "glm53 dsa_rewind_tail: copy");
  }
}

size_t dsa_select_scratch_bytes(int p, int M) { return size_t(M) * ((p + M) / kIndexPool + 1) * sizeof(float); }

void dsa_select(const DsaCache& c, int p, int M, const gpu::bf16* qi, const gpu::bf16* wi, int heads, void* scratch,
                int* sel, gpu::Stream s) {
  need(p >= 0 && M > 0 && heads > 0 && heads <= kMaxIndexHeads, "dsa_select: p >= 0, M > 0, 0 < heads <= 32");
  const int stride = (p + M) / kIndexPool + 1;
  auto* scores = static_cast<float*>(scratch);
  launch_kernel("glm53_index_score", index_score_kernel, dim3((stride + 127) / 128, M), dim3(128), 0, s, p, qi, wi,
                heads, static_cast<float>(1.0 / std::sqrt(static_cast<double>(heads))), c.pooled, stride, scores);
  launch_kernel("glm53_index_select", index_select_kernel, dim3(M), dim3(kSelThreads), 0, s, p, scores, stride, sel);
}

size_t dsa_scratch_bytes(int M, int heads) { return size_t(2) * M * heads * kMlaLatent * sizeof(gpu::bf16); }

void dsa_attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const gpu::bf16* kv_b, int M, int heads,
                void* scratch, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace) {
  attend(q, c, sel, kv_b, M, heads, scratch, out, s, trace);
}

void dsa_attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const W8& kv_b, int M, int heads,
                void* scratch, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace) {
  attend(q, c, sel, kv_b, M, heads, scratch, out, s, trace);
}

}  // namespace ragon::kernels::glm53
