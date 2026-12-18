// GLM-5.3-Flash DSA layer kernels (glm53/dsa.cuh). Rule: every sum a row's result depends on runs in an order fixed
// by that row alone (token order, dimension order or a fixed warp tree), so a token's bits never depend on how many
// rows share the launch; the softmax is two-pass (exact maximum, then F32 sums in token order) for the same reason.
#include "core/glm53/dsa.cuh"

#include "core/glm53/mhc.cuh"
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
__global__ void __launch_bounds__(kIndexKeyDim) index_append_kernel(
    int p, int M, const gpu::bf16* __restrict__ ik, const gpu::bf16* __restrict__ w, const gpu::bf16* __restrict__ b,
    const gpu::bf16* __restrict__ gate, const gpu::bf16* __restrict__ ape, gpu::bf16* __restrict__ pooled,
    gpu::bf16* __restrict__ tail) {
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
      z[s] += ld(ape + s * kIndexKeyDim + ch);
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
  if (blockIdx.x == 0 && end % kIndexPool != 0) {
    for (int pos = max(p, end - end % kIndexPool); pos < end; ++pos) {
      const size_t row = static_cast<size_t>(pos - p) * kIndexKeyDim;
      const int slot = pos % kIndexPool;
      tail[slot * kIndexKeyDim + ch] = __float2bfloat16(layernorm_ch(ik + row, w, b, red));
      tail_gate[slot * kIndexKeyDim + ch] = gate[row + ch];
    }
  }
}

__global__ void select_causal_kernel(int p, int* __restrict__ sel) {
  pdl_begin();
  const int last = p + blockIdx.x;
  int* row = sel + static_cast<size_t>(blockIdx.x) * kDsaMaxAttend;
  for (int j = threadIdx.x; j < kDsaMaxAttend; j += blockDim.x) row[j] = j <= last ? j : -1;
}

// q_abs [M][H][512] = bf16(sum_d q[m][h][d] kv_b[h*512 + d][r]), d in order. Block (head, 8 rows), thread r.
__global__ void __launch_bounds__(kMlaLatent) absorb_kernel(const gpu::bf16* __restrict__ q,
                                                            const gpu::bf16* __restrict__ kv_b, int M, int H,
                                                            gpu::bf16* __restrict__ q_abs) {
  pdl_begin();
  __shared__ float qs[kRows][kMlaHeadDim];
  const int h = blockIdx.x, m0 = blockIdx.y * kRows, r = threadIdx.x, rows = min(kRows, M - m0);
  for (int i = threadIdx.x; i < kRows * kMlaHeadDim; i += blockDim.x) {
    const int mi = i / kMlaHeadDim, d = i % kMlaHeadDim;
    qs[mi][d] = mi < rows ? ld(q + (static_cast<size_t>(m0 + mi) * H + h) * kMlaHeadDim + d) : 0.f;
  }
  __syncthreads();
  float acc[kRows] = {};
  const gpu::bf16* wk = kv_b + static_cast<size_t>(h) * 2 * kMlaHeadDim * kMlaLatent + r;
#pragma unroll 4
  for (int d = 0; d < kMlaHeadDim; ++d) {
    const float wv = ld(wk + static_cast<size_t>(d) * kMlaLatent);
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

// One block per (head, query row). Scores s_j = (q_abs . c_j) / 16 for the row's selected tokens (a warp per token,
// a fixed lane tree); the exact maximum; l = sum exp(s_j - max) in a fixed block tree; p_j = bf16(exp(s_j - max) /
// l); then warp w takes the w-th contiguous eighth of the tokens and sums p_j c_j in token order, and the eight
// partial sums are added in warp order: o_lat = bf16(o). Every order depends on the row's selection alone.
__global__ void __launch_bounds__(kAttThreads) attend_kernel(const gpu::bf16* __restrict__ q_abs,
                                                             const gpu::bf16* __restrict__ latent,
                                                             const int* __restrict__ sel, int H,
                                                             gpu::bf16* __restrict__ o_lat) {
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
  for (int j = threadIdx.x; j < n; j += kAttThreads) sc[j] = rbf(sc[j] / l);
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

// out [M][H][256] = bf16(sum_r o_lat[m][h][r] kv_b[h*512 + 256 + e][r]). Block (head, 8 outputs e, 8 rows); a warp
// per e, lanes over r in a fixed tree.
__global__ void __launch_bounds__(256) expand_kernel(const gpu::bf16* __restrict__ o_lat,
                                                     const gpu::bf16* __restrict__ kv_b, int M, int H,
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
  const gpu::bf16* wv = kv_b + (static_cast<size_t>(h) * 2 * kMlaHeadDim + kMlaHeadDim + e) * kMlaLatent;
  float wr[16];
  load_row16(wv, lane, wr);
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

}  // namespace

void dsa_append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
                const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const gpu::bf16* ape,
                gpu::Stream s) {
  need(p >= 0 && M > 0, "dsa_append: p >= 0, M > 0");
  rmsnorm(kv, kv_a_norm, M, kMlaLatent, 1e-5f, c.latent + static_cast<size_t>(p) * kMlaLatent, s);
  const int groups = (p + M - 1) / kIndexPool - p / kIndexPool + 1;
  launch_kernel("glm53_index_append", index_append_kernel, dim3(groups), dim3(kIndexKeyDim), 0, s, p, M, ik,
                k_norm_w, k_norm_b, gate, ape, c.pooled, c.tail);
}

void dsa_select_causal(int p, int M, int* sel, gpu::Stream s) {
  need(p >= 0 && M > 0, "dsa_select_causal: p >= 0, M > 0");
  if (p + M > kDsaMaxAttend)
    throw std::invalid_argument("glm53: a DSA context above 2,051 tokens needs the indexer's selection (milestone 1)");
  launch_kernel("glm53_select_causal", select_causal_kernel, dim3(M), dim3(256), 0, s, p, sel);
}

size_t dsa_scratch_bytes(int M, int heads) { return size_t(2) * M * heads * kMlaLatent * sizeof(gpu::bf16); }

void dsa_attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const gpu::bf16* kv_b, int M, int heads,
                void* scratch, gpu::bf16* out, gpu::Stream s) {
  need(M > 0 && heads > 0, "dsa_attend: M > 0, heads > 0");
  auto* q_abs = static_cast<gpu::bf16*>(scratch);
  gpu::bf16* o_lat = q_abs + static_cast<size_t>(M) * heads * kMlaLatent;
  const int tiles = (M + kRows - 1) / kRows;
  launch_kernel("glm53_mla_absorb", absorb_kernel, dim3(heads, tiles), dim3(kMlaLatent), 0, s, q, kv_b, M, heads,
                q_abs);
  launch_kernel("glm53_dsa_attend", attend_kernel, dim3(heads, M), dim3(kAttThreads), 0, s, q_abs, c.latent, sel,
                heads, o_lat);
  launch_kernel("glm53_mla_expand", expand_kernel, dim3(heads, kMlaHeadDim / 8, tiles), dim3(256), 0, s, o_lat, kv_b,
                M, heads, out);
}

}  // namespace ragon::kernels::glm53
