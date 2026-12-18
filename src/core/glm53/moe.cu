#include "core/glm53/moe.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"
#include "core/glm53/linear.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kPerLane = 32;  // E <= 32 * 32

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53 ") + what);
}
void check(gpu::Error e, const char* what) {
  if (e != gpu::kSuccess) throw std::runtime_error(std::string("glm53 moe: ") + what + ": " + gpu::error_string(e));
}

// One warp per token: sigmoid scores, top-k of score + bias (the larger first, the lower index on a tie), then the
// chosen scores normalised (F32, in choice order) and scaled.
__global__ void router_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int topk,
                              float scale, int* __restrict__ idx, float* __restrict__ w) {
  pdl_begin();
  const int t = blockIdx.x, lane = threadIdx.x;
  float sc[kPerLane], ch[kPerLane];
#pragma unroll
  for (int j = 0; j < kPerLane; ++j) {
    const int e = lane + 32 * j;
    if (e < E) {
      sc[j] = 1.f / (1.f + expf(-logits[size_t(t) * E + e]));
      ch[j] = sc[j] + bias[e];
    } else {
      sc[j] = 0.f;
      ch[j] = -INFINITY;
    }
  }
  float picked[kMaxTopk];
  int picked_e[kMaxTopk];
  for (int k = 0; k < topk; ++k) {
    float best = -INFINITY;
    int be = 1 << 30;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int e = lane + 32 * j;
      if (e < E && (ch[j] > best || (ch[j] == best && e < be))) best = ch[j], be = e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ob > best || (ob == best && oe < be)) best = ob, be = oe;
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j)
      if (lane + 32 * j == be) s = sc[j], ch[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
    picked_e[k] = be;
  }
  if (lane == 0) {
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) sum += picked[k];
    const float den = sum + 1e-20f;
    for (int k = 0; k < topk; ++k) {
      idx[size_t(t) * topk + k] = picked_e[k];
      w[size_t(t) * topk + k] = picked[k] / den * scale;
    }
  }
}

__global__ void gather_kernel(const gpu::bf16* __restrict__ x, const int* __restrict__ rows, int H,
                              gpu::bf16* __restrict__ out) {
  pdl_begin();
  const size_t r = blockIdx.x, src = rows[r];
  for (int d = threadIdx.x; d < H; d += blockDim.x) out[r * H + d] = x[src * H + d];
}

// rows_out[slot] = bf16(y[r] * w[slot]) for the r-th row of one expert.
__global__ void scatter_kernel(const gpu::bf16* __restrict__ y, const int* __restrict__ slots, const float* __restrict__ w,
                               int H, gpu::bf16* __restrict__ rows_out) {
  pdl_begin();
  const size_t r = blockIdx.x, slot = slots[r];
  const float wt = w[slot];
  for (int d = threadIdx.x; d < H; d += blockDim.x)
    rows_out[slot * H + d] = __float2bfloat16(__bfloat162float(y[r * H + d]) * wt);
}

// out[t] = bf16(sum in BF16 over the token's slots in ascending expert order, then + shared).
__global__ void combine_kernel(const gpu::bf16* __restrict__ rows, const int* __restrict__ idx, int topk, int H,
                               const gpu::bf16* __restrict__ shared, gpu::bf16* __restrict__ out) {
  pdl_begin();
  const size_t t = blockIdx.x;
  int order[kMaxTopk];
  for (int k = 0; k < topk; ++k) order[k] = k;
  for (int a = 1; a < topk; ++a)  // insertion sort of the slots by expert (stable: a repeated expert keeps order)
    for (int b = a; b > 0 && idx[t * topk + order[b]] < idx[t * topk + order[b - 1]]; --b) {
      const int tmp = order[b];
      order[b] = order[b - 1];
      order[b - 1] = tmp;
    }
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    float acc = 0.f;
    for (int k = 0; k < topk; ++k)
      acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(rows[(t * topk + order[k]) * H + d])));
    out[t * H + d] = __float2bfloat16(acc + __bfloat162float(shared[t * H + d]));
  }
}

size_t al(size_t b) { return (b + 255) / 256 * 256; }

}  // namespace

void router_topk(const float* logits, const float* bias, int M, int E, int topk, float scale, int* idx, float* w,
                 gpu::Stream s) {
  need(M > 0 && E > 0 && E <= 32 * kPerLane && topk > 0 && topk <= kMaxTopk && topk <= E,
       "router_topk: E <= 1024, 0 < topk <= 8");
  launch_kernel("glm53_router", router_kernel, dim3(M), dim3(32), 0, s, logits, bias, E, topk, scale, idx, w);
}

size_t MoeScratch::bytes(int M, const MoeWeights& w) {
  const size_t m = M, k = w.topk;
  return al(m * w.E * 4) + al(m * k * 4) + al(m * k * 4) + al(2 * m * k * 4) + 2 * al(m * w.H * 2) +
         al(m * k * w.H * 2) + al(m * 2 * w.Is * 2) + al(m * w.Is * 2) + al(m * w.H * 2) +
         al(MlpScratch::bytes(M, w.H, w.I));
}

MoeScratch MoeScratch::carve(void* base, int M, const MoeWeights& w) {
  const size_t m = M, k = w.topk;
  char* p = static_cast<char*>(base);
  auto take = [&](size_t b) {
    void* r = p;
    p += al(b);
    return r;
  };
  MoeScratch t;
  t.logits = static_cast<float*>(take(m * w.E * 4));
  t.idx = static_cast<int*>(take(m * k * 4));
  t.w = static_cast<float*>(take(m * k * 4));
  t.plan = static_cast<int*>(take(2 * m * k * 4));
  t.xe = static_cast<gpu::bf16*>(take(m * w.H * 2));
  t.ye = static_cast<gpu::bf16*>(take(m * w.H * 2));
  t.rows = static_cast<gpu::bf16*>(take(m * k * w.H * 2));
  t.sgu = static_cast<gpu::bf16*>(take(m * 2 * w.Is * 2));
  t.sh = static_cast<gpu::bf16*>(take(m * w.Is * 2));
  t.sy = static_cast<gpu::bf16*>(take(m * w.H * 2));
  t.mlp = take(MlpScratch::bytes(M, w.H, w.I));
  return t;
}

void moe_nvfp4(const gpu::bf16* x, int M, const MoeWeights& w, const MoeScratch& t, gpu::bf16* out, gpu::Stream s,
               std::vector<int>* idx_host, std::vector<float>* w_host) {
  const int k = w.topk, H = w.H;
  // The shared expert (BF16, clamped SwiGLU).
  linear_bf16(x, M, w.shared_gate, w.Is, H, t.sgu, s);
  linear_bf16(x, M, w.shared_up, w.Is, H, t.sgu + size_t(M) * w.Is, s);
  swiglu_bf16(t.sgu, size_t(M) * w.Is, w.limit, t.sh, s);
  linear_bf16(t.sh, M, w.shared_down, H, w.Is, t.sy, s);
  // The router, then the plan on the host: each expert's rows and slots, experts in ascending order.
  linear_bf16_f32out(x, M, w.router, w.E, H, t.logits, s);
  router_topk(t.logits, w.bias, M, w.E, k, w.scale, t.idx, t.w, s);
  std::vector<int> idx(size_t(M) * k);
  check(gpu::memcpy_async(idx.data(), t.idx, idx.size() * 4, gpu::kD2H, s), "copy choices");
  if (w_host) {
    w_host->resize(idx.size());
    check(gpu::memcpy_async(w_host->data(), t.w, idx.size() * 4, gpu::kD2H, s), "copy weights");
  }
  check(gpu::stream_sync(s), "choices");
  std::vector<int> count(w.E + 1, 0);
  for (int e : idx) ++count[e + 1];
  for (int e = 0; e < w.E; ++e) count[e + 1] += count[e];
  std::vector<int> plan(2 * idx.size());
  std::vector<int> fill(count.begin(), count.end() - 1);
  for (size_t i = 0; i < idx.size(); ++i) {
    const int r = fill[idx[i]]++;
    plan[r] = static_cast<int>(i / k);                       // the token
    plan[idx.size() + r] = static_cast<int>(i);              // its slot
  }
  check(gpu::memcpy_async(t.plan, plan.data(), plan.size() * 4, gpu::kH2D, s), "copy plan");
  const MlpScratch ms = MlpScratch::carve(t.mlp, M, H, w.I);
  for (int e = 0; e < w.E; ++e) {
    const int n = count[e + 1] - count[e];
    if (n == 0) continue;
    launch_kernel("glm53_gather", gather_kernel, dim3(n), dim3(256), 0, s, x, t.plan + count[e], H, t.xe);
    mlp_nvfp4(t.xe, n, w.gate[e], w.up[e], w.down[e], ms, t.ye, s, w.limit);
    launch_kernel("glm53_scatter", scatter_kernel, dim3(n), dim3(256), 0, s, t.ye, t.plan + idx.size() + count[e],
                  t.w, H, t.rows);
  }
  launch_kernel("glm53_combine", combine_kernel, dim3(M), dim3(256), 0, s, t.rows, t.idx, k, H, t.sy, out);
  if (idx_host) *idx_host = std::move(idx);
  check(gpu::stream_sync(s), "moe");  // the plan's host buffer must outlive its copy
}

}  // namespace ragon::kernels::glm53
