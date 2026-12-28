// The latent attention's matrix-unit kernel (dsa_matrix.cuh has the rule).
//
// A block takes one query row and 64 heads, or 16 heads for few rows, so that a step's row spreads over 4 processors.
// Shared memory: the queries, two tiles of 64 selected rows (one multiplies while the next arrives), the scores and the
// weights. 512 threads keep the 64 x 512 value sums in registers, 64 each.
#include "core/glm53/dsa_matrix.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "backend/error.hpp"
#include "core/glm53/dsa.cuh"
#include "core/glm53/matrix_unit.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53::matrix {
namespace {

constexpr int kTokens = 64;                       // selected tokens a tile holds
constexpr int kTiles = (kDsaMaxAttend + kTokens - 1) / kTokens;
constexpr int kRowBytes = kMlaLatent * 2, kUnits = kRowBytes / 16;
constexpr int kWeightBytes = kTokens * 2;         // a head's weights of a tile
constexpr float kScoreScale = 0.0625f;            // 256^-0.5
constexpr int kManyRows = 48;                     // from here on a block takes 64 heads

template <int kHeads>
struct Share {
  static constexpr int kWarps = kHeads / 4, kThreads = kWarps * 32;
  static constexpr int kMF = kHeads / 16, kDims = kMlaLatent / kWarps, kNF = kDims / 8;  // a warp's value sums
  static constexpr int kBytesQ = kHeads * kRowBytes, kBytesC = kTokens * kRowBytes;
  static constexpr int kScores = kBytesQ + 2 * kBytesC, kWeights = kScores + kHeads * kTokens * 4;
  static constexpr int kPerHead = kWeights + kHeads * kWeightBytes;  // a float a head
  static constexpr int kCount = kPerHead + kHeads * 4, kLargest = kCount + 16;
  static constexpr int smem(bool trace) { return kLargest + (trace ? kTiles * kHeads * 4 : 0) + 16; }
};

__device__ __forceinline__ void copy16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}

template <int kHeads, bool kTrace>
__global__ void __launch_bounds__(Share<kHeads>::kThreads)
    attend_matrix_kernel(const gpu::bf16* __restrict__ q_abs, const gpu::bf16* __restrict__ latent,
                         const int* __restrict__ sel, int H, gpu::bf16* __restrict__ o_lat, gpu::bf16* __restrict__ trace) {
  using F = Share<kHeads>;
  pdl_begin();
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = lane >> 2, pair = (lane & 3) * 2;
  const int m = blockIdx.y, head0 = blockIdx.x * kHeads;
  const uint32_t base = smem_addr(smem);
  float* const scores = reinterpret_cast<float*>(smem + F::kScores);
  float* const per_head = reinterpret_cast<float*>(smem + F::kPerHead);
  int* const count = reinterpret_cast<int*>(smem + F::kCount);
  float* const largest = reinterpret_cast<float*>(smem + F::kLargest);  // with a trace: [tile][head]

  const size_t q0 = (static_cast<size_t>(m) * H + head0) * kMlaLatent;
#pragma unroll
  for (int i = tid; i < kHeads * kUnits; i += F::kThreads)
    *reinterpret_cast<uint4*>(smem + swizzled(i / kUnits, i % kUnits, kRowBytes)) =
        *reinterpret_cast<const uint4*>(q_abs + q0 + i * 8);
  const int* const row = sel + static_cast<size_t>(m) * kDsaMaxAttend;
  if (tid == 0) *count = kDsaMaxAttend;
  __syncthreads();
  for (int j = tid; j < kDsaMaxAttend; j += F::kThreads)
    if (row[j] < 0) atomicMin(count, j);
  __syncthreads();
  const int n = *count, tiles = (n + kTokens - 1) / kTokens;

  // This thread's share of a tile of selected rows: kCopies pieces of 16 bytes at one place of as many rows. Their
  // token ids are read one tile ahead of the copy that needs them.
  constexpr int kCopies = kTokens * kUnits / F::kThreads, kEvery = F::kThreads / kUnits;
  int ids[kCopies];
  const auto read_ids = [&](int tile) {
#pragma unroll
    for (int c = 0; c < kCopies; ++c) ids[c] = row[min(tile * kTokens + tid / kUnits + c * kEvery, n - 1)];
  };
  const auto copy_tile = [&](int tile) {
    const uint32_t at = base + F::kBytesQ + (tile & 1) * F::kBytesC;
#pragma unroll
    for (int c = 0; c < kCopies; ++c)
      copy16(at + swizzled(tid / kUnits + c * kEvery, tid % kUnits, kRowBytes),
             latent + static_cast<size_t>(ids[c]) * kMlaLatent + tid % kUnits * 8);
  };
  read_ids(0);
  copy_tile(0);
  asm volatile("cp.async.commit_group;");
  if (tiles > 1) read_ids(1);

  float sum[F::kMF][F::kNF][4] = {};  // the values' sums: heads x this warp's dimensions
  const int h = tid >> 3, part = tid & 7;  // the softmax: 8 threads a head, 8 tokens each
  float top = -INFINITY, total = 0.f;      // the head's largest score and sum of weights so far
  for (int tile = 0; tile < tiles; ++tile) {
    const uint32_t c_at = base + F::kBytesQ + (tile & 1) * F::kBytesC;
    __syncthreads();  // every warp is done with the tile before, whose place the next one takes
    if (tile + 1 < tiles) {
      copy_tile(tile + 1);
      if (tile + 2 < tiles) read_ids(tile + 2);
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();

    // Scores: a warp takes 16 heads x 16 tokens over the 512 dimensions.
    {
      const int hs = warp / 4 * 16, js = warp % 4 * 16;
      float s[2][4] = {};
#pragma unroll 4
      for (int k = 0; k < kMlaLatent / 16; ++k) {
        uint32_t a[4], b[4];
        ldmatrix(a, base + swizzled(hs + (lane & 15), 2 * k + (lane >> 4), kRowBytes));
        ldmatrix(b, c_at + swizzled(js + (lane & 7) + ((lane >> 4) << 3), 2 * k + ((lane >> 3) & 1), kRowBytes));
        mma(s[0], a, b[0], b[1]);
        mma(s[1], a, b[2], b[3]);
      }
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          *reinterpret_cast<float2*>(scores + (hs + group + 8 * r) * kTokens + js + c * 8 + pair) =
              make_float2(s[c][2 * r], s[c][2 * r + 1]);
    }
    __syncthreads();

    // The softmax so far. A place past the last token weighs nothing.
    {
      float e[8], best = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int j = part * 8 + i;
        e[i] = tile * kTokens + j < n ? scores[h * kTokens + j] * kScoreScale : -INFINITY;
        best = fmaxf(best, e[i]);
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
      const float now = fmaxf(top, best), keep = expf(top - now);
      top = now;
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) t += (e[i] = expf(e[i] - now));
#pragma unroll
      for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
      total = total * keep + t;
      gpu::bf16x2 w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = __floats2bfloat162_rn(e[2 * i], e[2 * i + 1]);
      *reinterpret_cast<uint4*>(smem + F::kWeights + swizzled(h, part, kWeightBytes)) = *reinterpret_cast<uint4*>(w);
      if (part == 0) per_head[h] = keep;
      if constexpr (kTrace) {
        if (part == 0) largest[tile * kHeads + h] = now;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (const int j = tile * kTokens + part * 8 + i; j < n)
            trace[(static_cast<size_t>(m) * H + head0 + h) * kDsaMaxAttend + j] = __float2bfloat16(e[i]);
      }
    }
    __syncthreads();

    // The values: a warp takes every head x its dimensions over the 64 tokens.
#pragma unroll
    for (int f = 0; f < F::kMF; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float keep = per_head[f * 16 + group + 8 * r];
#pragma unroll
        for (int d = 0; d < F::kNF; ++d) sum[f][d][2 * r] *= keep, sum[f][d][2 * r + 1] *= keep;
      }
#pragma unroll
    for (int k = 0; k < kTokens / 16; ++k) {
      uint32_t a[F::kMF][4];
#pragma unroll
      for (int f = 0; f < F::kMF; ++f)
        ldmatrix(a[f], base + F::kWeights + swizzled(f * 16 + (lane & 15), 2 * k + (lane >> 4), kWeightBytes));
#pragma unroll
      for (int d = 0; d < F::kNF; d += 2) {
        uint32_t b[4];
        ldmatrix_turned(b, c_at + swizzled(k * 16 + (lane & 15), warp * F::kDims / 8 + d + (lane >> 4), kRowBytes));
#pragma unroll
        for (int f = 0; f < F::kMF; ++f) {
          mma(sum[f][d], a[f], b[0], b[1]);
          mma(sum[f][d + 1], a[f], b[2], b[3]);
        }
      }
    }
  }
  __syncthreads();
  if (part == 0) per_head[h] = total;
  if constexpr (kTrace) {
    __syncthreads();
    for (int j = part; j < n; j += 8) {
      gpu::bf16& p = trace[(static_cast<size_t>(m) * H + head0 + h) * kDsaMaxAttend + j];
      p = __float2bfloat16(__bfloat162float(p) * expf(largest[j / kTokens * kHeads + h] - top) / total);
    }
  }
  __syncthreads();
#pragma unroll
  for (int f = 0; f < F::kMF; ++f)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int head = f * 16 + group + 8 * r;
      const float all = per_head[head];
#pragma unroll
      for (int d = 0; d < F::kNF; ++d)
        *reinterpret_cast<gpu::bf16x2*>(o_lat + q0 + static_cast<size_t>(head) * kMlaLatent + warp * F::kDims + d * 8 + pair) =
            __floats2bfloat162_rn(sum[f][d][2 * r] / all, sum[f][d][2 * r + 1] / all);
    }
}

template <int kHeads, bool kTrace>
void launch(const gpu::bf16* q_abs, const gpu::bf16* latent, const int* sel, int M, int heads, gpu::bf16* o_lat,
            gpu::Stream s, gpu::bf16* trace) {
  using F = Share<kHeads>;
  constexpr int bytes = F::smem(kTrace);
  static const bool ready = [] {
    const cudaError_t e = cudaFuncSetAttribute(attend_matrix_kernel<kHeads, kTrace>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) gpu::throw_error(e, "glm53 matrix attention: shared memory");
    return true;
  }();
  (void)ready;
  launch_kernel("glm53_matrix_attend", attend_matrix_kernel<kHeads, kTrace>, dim3(heads / kHeads, M), dim3(F::kThreads),
                bytes, s, q_abs, latent, sel, heads, o_lat, trace);
}

}  // namespace

void attend(const gpu::bf16* q_abs, const gpu::bf16* latent, const int* sel, int M, int heads, gpu::bf16* o_lat,
            gpu::Stream s, gpu::bf16* trace) {
  if (M < 1 || M > 65535 || heads < 1 || heads % 16)
    throw std::invalid_argument("glm53 matrix attention: 1 to 65,535 rows, heads a multiple of 16");
  const bool many = M >= kManyRows && heads % 64 == 0;
  if (trace)
    many ? launch<64, true>(q_abs, latent, sel, M, heads, o_lat, s, trace)
         : launch<16, true>(q_abs, latent, sel, M, heads, o_lat, s, trace);
  else
    many ? launch<64, false>(q_abs, latent, sel, M, heads, o_lat, s, nullptr)
         : launch<16, false>(q_abs, latent, sel, M, heads, o_lat, s, nullptr);
}

}  // namespace ragon::kernels::glm53::matrix
