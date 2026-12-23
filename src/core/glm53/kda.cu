// GLM-5.3-Flash KDA core (glm53/kda.cuh). One block per head, one thread per value column: the thread holds its
// column S[0..127][v] in registers for the whole call, so the delta rule's two sums over k are a thread's own
// (no cross-thread sum, a fixed order) and only the norms of q, k and the output need a block sum. Per token:
// conv + SiLU of the thread's q, k and v channel (BF16 out, as the model's conv returns its input dtype), L2 norms
// (eps 1e-6) and q * 128^-0.5, decay exp(g) per k channel with g = -5 sigmoid(exp(A_log) (f + dt_bias)),
// beta = BF16 sigmoid(b), the recurrence in F32, the output rounded to BF16, then the gated RMSNorm (eps 1e-5).
#include "core/glm53/kda.cuh"

#include "core/launch.cuh"

#include <stdexcept>

namespace ragon::kernels::glm53 {
namespace {

constexpr int D = kKdaHeadDim;
constexpr int kWarps = D / 32;

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float ld(const gpu::bf16* p) { return __bfloat162float(*p); }

// Sum over the block (128 threads), the same order every call; `red` holds kWarps floats.
__device__ __forceinline__ float head_sum(float x, float* red) {
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) t += red[w];
  return t;
}

// The causal conv of one channel: window w[0..2] (oldest first) and the current input; returns BF16(silu(.)).
__device__ __forceinline__ float conv_silu(float (&w)[kKdaConv - 1], float x, const float* wt) {
  float a = 0.f;
#pragma unroll
  for (int j = 0; j < kKdaConv - 1; ++j) a += wt[j] * w[j];
  a += wt[kKdaConv - 1] * x;
#pragma unroll
  for (int j = 0; j < kKdaConv - 2; ++j) w[j] = w[j + 1];
  w[kKdaConv - 2] = x;
  return rbf(a / (1.f + expf(-a)));
}

__global__ void __launch_bounds__(D) kda_core_kernel(
    const gpu::bf16* __restrict__ q, const gpu::bf16* __restrict__ k, const gpu::bf16* __restrict__ v,
    const gpu::bf16* __restrict__ f, const gpu::bf16* __restrict__ b, const gpu::bf16* __restrict__ gate,
    const float* __restrict__ q_conv, const float* __restrict__ k_conv, const float* __restrict__ v_conv,
    const float* __restrict__ dt_bias, const float* __restrict__ A_log, const gpu::bf16* __restrict__ o_norm,
    float* __restrict__ state, float* __restrict__ window, int M, int heads, gpu::bf16* __restrict__ out,
    gpu::bf16* __restrict__ trace, float* __restrict__ steps, int nsteps) {
  pdl_begin();
  __shared__ float red[kWarps];
  __shared__ float qs[D], ks[D], decay[D];
  const int h = blockIdx.x, j = threadIdx.x, C = heads * D, c = h * D + j;
  float wt[3][kKdaConv], win[3][kKdaConv - 1];
#pragma unroll
  for (int i = 0; i < kKdaConv; ++i) {
    wt[0][i] = q_conv[c * kKdaConv + i];
    wt[1][i] = k_conv[c * kKdaConv + i];
    wt[2][i] = v_conv[c * kKdaConv + i];
  }
#pragma unroll
  for (int s = 0; s < 3; ++s)
#pragma unroll
    for (int i = 0; i < kKdaConv - 1; ++i) win[s][i] = window[(s * (kKdaConv - 1) + i) * C + c];
  float S[D];  // column j of head h's state: S[kk] = state[h][kk][j]
  float* st = state + static_cast<size_t>(h) * D * D + j;
#pragma unroll
  for (int kk = 0; kk < D; ++kk) S[kk] = st[kk * D];
  const float a = expf(A_log[h]), bias = dt_bias[c], nw = ld(o_norm + j);
  for (int t = 0; t < M; ++t) {
    const size_t row = static_cast<size_t>(t) * C + c;
    const float qc = conv_silu(win[0], ld(q + row), wt[0]);
    const float kc = conv_silu(win[1], ld(k + row), wt[1]);
    const float vc = conv_silu(win[2], ld(v + row), wt[2]);
    const float qn = sqrtf(head_sum(qc * qc, red) + 1e-6f);
    const float kn = sqrtf(head_sum(kc * kc, red) + 1e-6f);
    qs[j] = qc / qn * 0.08838834764831845f;  // 128^-0.5, as the model's F32 scale
    ks[j] = kc / kn;
    const float g = -5.f * (1.f / (1.f + expf(-(a * (ld(f + row) + bias)))));
    decay[j] = expf(g);
    const float beta = rbf(1.f / (1.f + expf(-ld(b + static_cast<size_t>(t) * heads + h))));
    __syncthreads();
    float kv = 0.f;
#pragma unroll
    for (int kk = 0; kk < D; ++kk) {
      S[kk] *= decay[kk];
      kv += S[kk] * ks[kk];
    }
    const float delta = (vc - kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int kk = 0; kk < D; ++kk) {
      S[kk] += ks[kk] * delta;
      o += S[kk] * qs[kk];
    }
    o = rbf(o);
    if (trace) {  // diagnosis only: every value is already BF16, so the copies are exact
      gpu::bf16* tr = trace + static_cast<size_t>(t) * 4 * C + c;
      tr[0] = __float2bfloat16(qc);
      tr[C] = __float2bfloat16(kc);
      tr[2 * C] = __float2bfloat16(vc);
      tr[3 * C] = __float2bfloat16(o);
    }
    const float r = rsqrtf(head_sum(o * o, red) / static_cast<float>(D) + 1e-5f);
    const float gt = ld(gate + row);
    out[row] = __float2bfloat16(nw * (o * r) * (1.f / (1.f + expf(-gt))));
    if (t < nsteps) {  // the state after this token, for dropping the rows after it (same values as `state` gets)
      float* sp = steps + static_cast<size_t>(t) * (static_cast<size_t>(heads) * D * D + 3 * (kKdaConv - 1) * C);
      float* sc = sp + static_cast<size_t>(h) * D * D + j;
#pragma unroll
      for (int kk = 0; kk < D; ++kk) sc[kk * D] = S[kk];
      float* wp = sp + static_cast<size_t>(heads) * D * D;
#pragma unroll
      for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int i = 0; i < kKdaConv - 1; ++i) wp[(s * (kKdaConv - 1) + i) * C + c] = win[s][i];
    }
    __syncthreads();  // qs, ks, decay are rewritten by the next token
  }
#pragma unroll
  for (int kk = 0; kk < D; ++kk) st[kk * D] = S[kk];
#pragma unroll
  for (int s = 0; s < 3; ++s)
#pragma unroll
    for (int i = 0; i < kKdaConv - 1; ++i) window[(s * (kKdaConv - 1) + i) * C + c] = win[s][i];
}

}  // namespace

size_t kda_step_floats(int heads) { return size_t(heads) * D * D + size_t(3) * (kKdaConv - 1) * heads * D; }

void kda_core(const gpu::bf16* q, const gpu::bf16* k, const gpu::bf16* v, const gpu::bf16* f, const gpu::bf16* b,
              const gpu::bf16* gate, const float* q_conv, const float* k_conv, const float* v_conv,
              const float* dt_bias, const float* A_log, const gpu::bf16* o_norm, float* state, float* window,
              int M, int heads, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace, float* steps, int nsteps) {
  if (M <= 0 || heads <= 0) throw std::invalid_argument("glm53 kda_core: M > 0, heads > 0");
  if (nsteps < 0 || nsteps >= M || (nsteps > 0 && !steps)) throw std::invalid_argument("glm53 kda_core: 0 <= nsteps < M");
  launch_kernel("glm53_kda_core", kda_core_kernel, dim3(heads), dim3(D), 0, s, q, k, v, f, b, gate, q_conv, k_conv,
                v_conv, dt_bias, A_log, o_norm, state, window, M, heads, out, trace, steps, nsteps);
}

}  // namespace ragon::kernels::glm53
