// The latent attention's matrix-unit kernel (dsa_matrix.cuh has the rule).
//
// A block takes one query row and 32 heads, or 16 heads for few rows, so that a step's row spreads over 4 processors.
// Shared memory, all 101,376 bytes a block may have: the queries, two tiles of 32 selected rows (one multiplies while the
// next arrives), a tile's weights, and what the warps tell each other of the softmax. Scores and value sums stay in
// registers, 4 and 64 a thread.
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

constexpr int kTokens = 32;                       // selected tokens a tile holds
constexpr int kTiles = (kDsaMaxAttend + kTokens - 1) / kTokens;
constexpr int kRowBytes = kMlaLatent * 2, kUnits = kRowBytes / 16;
constexpr int kWeightBytes = kTokens * 2;         // a head's weights of a tile
constexpr float kScoreScale = 0.0625f;            // 256^-0.5
constexpr int kManyRows = 48;                     // from here on a block takes 32 heads

template <int kHeads>
struct Share {
  static constexpr int kWarps = kHeads / 4, kThreads = kWarps * 32;
  static constexpr int kMF = kHeads / 16, kDims = kMlaLatent / kWarps, kNF = kDims / 8;  // a warp's value sums
  static constexpr int kBytesQ = kHeads * kRowBytes, kBytesC = kTokens * kRowBytes;
  static constexpr int kWeights = kBytesQ + 2 * kBytesC;
  static constexpr int kParts = kWeights + kHeads * kWeightBytes;  // [2][4 warps][heads]: largest score, sum of weights
  static constexpr int kLargest = kParts + 2 * 4 * kHeads * 4;     // with a trace: [tile][head]
  static constexpr int smem(bool trace) { return kLargest + (trace ? kTiles * kHeads * 4 : 0); }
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
  float* const tops = reinterpret_cast<float*>(smem + F::kParts);
  float* const sums = tops + 4 * kHeads;
  int* const count = reinterpret_cast<int*>(tops);  // before the first tile only
  float* const largest = reinterpret_cast<float*>(smem + F::kLargest);

  const size_t q0 = (static_cast<size_t>(m) * H + head0) * kMlaLatent;
#pragma unroll
  for (int i = tid; i < kHeads * kUnits; i += F::kThreads)  // heads past the last are zeros and are not stored
    *reinterpret_cast<uint4*>(smem + swizzled(i / kUnits, i % kUnits, kRowBytes)) =
        head0 + i / kUnits < H ? *reinterpret_cast<const uint4*>(q_abs + q0 + i * 8) : make_uint4(0, 0, 0, 0);
  const int* const row = sel + static_cast<size_t>(m) * kDsaMaxAttend;
  if (tid == 0) *count = kDsaMaxAttend;
  __syncthreads();
  for (int j = tid; j < kDsaMaxAttend; j += F::kThreads)
    if (row[j] < 0) atomicMin(count, j);
  __syncthreads();
  const int n = *count, tiles = (n + kTokens - 1) / kTokens;
  if (n == 0) {  // nothing to attend to
    for (int i = tid; i < kHeads * kMlaLatent / 2 && head0 + 2 * i / kMlaLatent < H; i += F::kThreads)
      *reinterpret_cast<gpu::bf16x2*>(o_lat + q0 + 2 * i) = __floats2bfloat162_rn(0.f, 0.f);
    return;
  }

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
  float top[F::kMF][2], total[F::kMF][2];  // of this lane's heads: the largest score and the sum of weights so far
#pragma unroll
  for (int f = 0; f < F::kMF; ++f) top[f][0] = top[f][1] = -INFINITY, total[f][0] = total[f][1] = 0.f;
  const int mine = warp / 4, part = warp % 4;  // the scores of a warp: 16 heads x 8 tokens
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

    float s[4] = {};
#pragma unroll 4
    for (int k = 0; k < kUnits / 2; ++k) {
      uint32_t a[4], b[2];
      ldmatrix(a, base + swizzled(mine * 16 + (lane & 15), 2 * k + (lane >> 4), kRowBytes));
      ldmatrix(b, c_at + swizzled(part * 8 + (lane & 7), 2 * k + ((lane >> 3) & 1), kRowBytes));
      mma(s, a, b[0], b[1]);
    }

    // The softmax so far. A place past the last token weighs nothing.
    const int j0 = part * 8 + pair;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) s[2 * r + i] = tile * kTokens + j0 + i < n ? s[2 * r + i] * kScoreScale : -INFINITY;
      float best = fmaxf(s[2 * r], s[2 * r + 1]);
      best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
      best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
      if ((lane & 3) == 0) tops[part * kHeads + mine * 16 + group + 8 * r] = best;
    }
    __syncthreads();
    float keep[F::kMF][2];
#pragma unroll
    for (int f = 0; f < F::kMF; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float* t = tops + f * 16 + group + 8 * r;
        const float now = fmaxf(top[f][r], fmaxf(fmaxf(t[0], t[kHeads]), fmaxf(t[2 * kHeads], t[3 * kHeads])));
        keep[f][r] = expf(top[f][r] - now);
        top[f][r] = now;
      }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int head = mine * 16 + group + 8 * r;
      const float e0 = expf(s[2 * r] - top[mine][r]), e1 = expf(s[2 * r + 1] - top[mine][r]);
      *reinterpret_cast<gpu::bf16x2*>(smem + F::kWeights + swizzled(head, j0 / 8, kWeightBytes) + pair * 2) =
          __floats2bfloat162_rn(e0, e1);
      float t = e0 + e1;
      t += __shfl_xor_sync(0xffffffffu, t, 1);
      t += __shfl_xor_sync(0xffffffffu, t, 2);
      if ((lane & 3) == 0) sums[part * kHeads + head] = t;
      if constexpr (kTrace) {
        if ((lane & 3) == 0 && part == 0) largest[tile * kHeads + head] = top[mine][r];
        gpu::bf16* const to = trace + (static_cast<size_t>(m) * H + head0 + head) * kDsaMaxAttend + tile * kTokens + j0;
        if (head0 + head < H && tile * kTokens + j0 < n) to[0] = __float2bfloat16(e0);
        if (head0 + head < H && tile * kTokens + j0 + 1 < n) to[1] = __float2bfloat16(e1);
      }
    }
    __syncthreads();
#pragma unroll
    for (int f = 0; f < F::kMF; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float* t = sums + f * 16 + group + 8 * r;
        total[f][r] = total[f][r] * keep[f][r] + ((t[0] + t[kHeads]) + (t[2 * kHeads] + t[3 * kHeads]));
      }

    // The values: a warp takes every head x its dimensions over the 64 tokens.
#pragma unroll
    for (int f = 0; f < F::kMF; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int d = 0; d < F::kNF; ++d) sum[f][d][2 * r] *= keep[f][r], sum[f][d][2 * r + 1] *= keep[f][r];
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
  if constexpr (kTrace) {
    if ((lane & 3) == 0)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int head = mine * 16 + group + 8 * r;
        for (int j = part; head0 + head < H && j < n; j += 4) {
          gpu::bf16& p = trace[(static_cast<size_t>(m) * H + head0 + head) * kDsaMaxAttend + j];
          const float down = expf(largest[j / kTokens * kHeads + head] - top[mine][r]);
          p = __float2bfloat16(__bfloat162float(p) * down / total[mine][r]);
        }
      }
  }
#pragma unroll
  for (int f = 0; f < F::kMF; ++f)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int head = f * 16 + group + 8 * r;
      const float all = total[f][r];
      if (head0 + head >= H) continue;
#pragma unroll
      for (int d = 0; d < F::kNF; ++d)
        *reinterpret_cast<gpu::bf16x2*>(o_lat + q0 + head * kMlaLatent + warp * F::kDims + d * 8 + pair) =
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
  launch_kernel("glm53_matrix_attend", attend_matrix_kernel<kHeads, kTrace>, dim3((heads - 1) / kHeads + 1, M),
                dim3(F::kThreads), bytes, s, q_abs, latent, sel, heads, o_lat, trace);
}

}  // namespace

void attend(const gpu::bf16* q_abs, const gpu::bf16* latent, const int* sel, int M, int heads, gpu::bf16* o_lat,
            gpu::Stream s, gpu::bf16* trace) {
  if (M < 1 || M > 65535 || heads < 1) throw std::invalid_argument("glm53 matrix attention: 1 to 65,535 rows, heads > 0");
  const auto at = [](const gpu::bf16* p) { return reinterpret_cast<uintptr_t>(p); };
  if ((at(q_abs) | at(latent)) % 16 || at(o_lat) % 4)
    throw std::invalid_argument("glm53 matrix attention: queries and latents lie on 16 bytes, o_lat on 4");
  const bool many = M >= kManyRows && heads > 16;
  if (trace)  // its scaling needs the room 16 more queries take; a head has the same bits in both forms
    launch<16, true>(q_abs, latent, sel, M, heads, o_lat, s, trace);
  else if (many)
    launch<32, false>(q_abs, latent, sel, M, heads, o_lat, s, nullptr);
  else
    launch<16, false>(q_abs, latent, sel, M, heads, o_lat, s, nullptr);
}

}  // namespace ragon::kernels::glm53::matrix
