// The 2-bit copy of the output head and the draft step over it (glm53/w2.cuh).
#include "core/glm53/w2.cuh"

#include "core/glm53/linear.cuh"
#include "core/launch.cuh"

#include <stdexcept>
#include <string>

namespace ragon::kernels::glm53 {
namespace {

constexpr int kWarps = 8;

// The scale of the group at w before rounding; one warp, a lane a column. `m` is the warp's shared scratch.
__device__ float group_fit(const uint16_t* __restrict__ w, float* m) {
  const int lane = threadIdx.x & 31;
  const uint32_t key = (uint32_t(w[lane] & 0x7fff) << 5) | lane;  // unique, so every lane finds its own place
  int place = 0;
#pragma unroll
  for (int o = 1; o < 32; ++o) place += __shfl_xor_sync(0xffffffffu, key, o) > key;
  m[place] = w2_float((key >> 5) << 16);
  __syncwarp();
  const float fit = w2_fit(m);
  __syncwarp();
  return fit;
}

__global__ void __launch_bounds__(kWarps * 32) top_kernel(const uint16_t* __restrict__ w, int groups, uint32_t* top) {
  pdl_begin();
  __shared__ float m[kWarps][kW2Group];
  const int warp = threadIdx.x >> 5;
  const uint16_t* row = w + static_cast<size_t>(blockIdx.x) * groups * kW2Group;
  uint32_t best = 0;
  for (int g = warp; g < groups; g += kWarps)
    best = max(best, w2_bits(group_fit(row + g * kW2Group, m[warp])) & 0x7fffffffu);
  if ((threadIdx.x & 31) == 0) atomicMax(top, best);
}

__global__ void __launch_bounds__(kWarps * 32)
    pack_kernel(const uint16_t* __restrict__ w, int groups, float factor, W2Word* __restrict__ q,
                uint8_t* __restrict__ scales) {
  pdl_begin();
  __shared__ float m[kWarps][kW2Group];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t first = static_cast<size_t>(blockIdx.x) * groups;
  for (int g = warp; g < groups; g += kWarps) {
    const uint16_t* group = w + (first + g) * kW2Group;
    const uint8_t code = w2_encode(group_fit(group, m[warp]) / factor);
    const uint32_t b = group[lane];
    const uint32_t big = __ballot_sync(0xffffffffu, w2_float((b & 0x7fff) << 16) > 2.f * w2_scale(code, factor));
    const uint32_t neg = __ballot_sync(0xffffffffu, b >> 15);
    if (lane == 0) {
      q[first + g] = W2Word{big, neg};
      scales[first + g] = code;
    }
  }
}

// One warp a row, as the full head's kernel: lane l sums the groups l, l + 32, ... and a fixed butterfly adds the lanes.
__global__ void __launch_bounds__(kWarps * 32) score_kernel(const gpu::bf16* __restrict__ x, const W2 w, int N,
                                                            int groups, float* __restrict__ y) {
  pdl_begin();
  const int lane = threadIdx.x & 31, n = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (n >= N) return;
  const W2Word* q = w.q + static_cast<size_t>(n) * groups;
  const uint8_t* s = w.s + static_cast<size_t>(n) * groups;
  float acc = 0.f;
  for (int g = lane; g < groups; g += 32) {
    const uint2 c = *reinterpret_cast<const uint2*>(q + g);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 u = *reinterpret_cast<const uint4*>(x + g * kW2Group + j * 8);
      const gpu::bf16x2* h = reinterpret_cast<const gpu::bf16x2*>(&u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 v = __bfloat1622float2(h[i / 2]);
        const int bit = j * 8 + i;
        const float level = w2_float((((c.x >> bit) & 1u) ? 0x40400000u : 0x3f800000u) | (((c.y >> bit) & 1u) << 31));
        sum = fmaf(level, i % 2 ? v.y : v.x, sum);
      }
    }
    acc = fmaf(w2_scale(s[g], w.factor), sum, acc);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[n] = acc;
}

// One warp, a kept place a lane; the butterfly leaves every lane the better of the two it saw.
__global__ void choice_kernel(const DraftKept* __restrict__ kept, DraftPick* __restrict__ pick) {
  static_assert(kDraftKeep == 32);
  const int lane = threadIdx.x;
  float v = kept->score[lane];
  int id = kept->id[lane];
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float pv = __shfl_xor_sync(0xffffffffu, v, o);
    const int pid = __shfl_xor_sync(0xffffffffu, id, o);
    const bool number = isfinite(v), pnumber = isfinite(pv);
    if (number != pnumber ? number : number && (pv > v || (pv == v && pid < id))) v = pv, id = pid;
  }
  if (lane == 0) *pick = {id, v};
}

void check(int64_t N, int64_t K, const char* what) {
  if (N <= 0 || K <= 0 || K % kW2Group || N > 0x7fffffff || K > 0x7fffffff)
    throw std::invalid_argument(std::string("glm53 ") + what + ": N > 0 and K a multiple of 32");
}

template <typename WT>
const DraftStep* step(const gpu::bf16* x, const W2& low, const WT& full, int N, int K, float* scores, float* work,
                      gpu::Stream s) {
  if (N < kDraftKeep) throw std::invalid_argument("glm53 draft_step: a head of 32 rows or more");
  auto* out = reinterpret_cast<DraftStep*>(work);
  DraftKept* kept = &out->kept;
  float* rest = work + sizeof(DraftStep) / sizeof(float);
  w2_scores(x, low, N, K, scores, s);
  topk_rows(scores, 1, N, kDraftKeep, rest + kDraftKeep, rest, kept->id, s);
  linear_rows_f32out(x, full, N, K, kept->id, kDraftKeep, kept->score, s);
  draft_choice(kept, &out->pick, s);
  return out;
}

}  // namespace

void w2_top(const gpu::bf16* w, int64_t N, int64_t K, uint32_t* top, gpu::Stream s) {
  check(N, K, "w2_top");
  if (const gpu::Error e = gpu::memset_async(top, 0, sizeof *top, s); e != gpu::kSuccess)
    throw std::runtime_error(std::string("glm53 w2_top: ") + gpu::error_string(e));
  launch_kernel("glm53_w2_top", top_kernel, dim3(static_cast<unsigned>(N)), dim3(kWarps * 32), 0, s,
                reinterpret_cast<const uint16_t*>(w), int(K / kW2Group), top);
}

void w2_pack(const gpu::bf16* w, int64_t N, int64_t K, float factor, W2Word* q, uint8_t* scales, gpu::Stream s) {
  check(N, K, "w2_pack");
  launch_kernel("glm53_w2_pack", pack_kernel, dim3(static_cast<unsigned>(N)), dim3(kWarps * 32), 0, s,
                reinterpret_cast<const uint16_t*>(w), int(K / kW2Group), factor, q, scales);
}

void w2_scores(const gpu::bf16* x, const W2& w, int N, int K, float* y, gpu::Stream s) {
  check(N, K, "w2_scores");
  launch_kernel("glm53_w2_scores", score_kernel, dim3((N + kWarps - 1) / kWarps), dim3(kWarps * 32), 0, s, x, w, N,
                K / kW2Group, y);
}

void draft_choice(const DraftKept* kept, DraftPick* pick, gpu::Stream s) {
  launch_kernel("glm53_w2_choice", choice_kernel, dim3(1), dim3(32), 0, s, kept, pick);
}

size_t draft_work_floats() {
  return sizeof(DraftStep) / sizeof(float) + kDraftKeep + topk_scratch_floats(1, kDraftKeep);
}

const DraftStep* draft_step(const gpu::bf16* x, const W2& low, const gpu::bf16* full, int N, int K, float* scores,
                            float* work, gpu::Stream s) {
  return step(x, low, full, N, K, scores, work, s);
}
const DraftStep* draft_step(const gpu::bf16* x, const W2& low, const W8& full, int N, int K, float* scores,
                            float* work, gpu::Stream s) {
  return step(x, low, full, N, K, scores, work, s);
}

}  // namespace ragon::kernels::glm53
