// The vision tower's kernels (vision.hpp; specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.9). Values are BF16 in memory and
// FP32 in registers. bfloat(x) of a float rounds to nearest, ties to even, as the CUDA tower's __float2bfloat16_rn
// (measured on an M5 Pro over 4 million values; only results below 1.2e-38 become 0).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float rb(float x) { return float(bfloat(x)); }

// A linear layer, one 64 x 64 tile of its output a threadgroup of 4 simdgroups: the product stays in the matmul's
// registers until the bias is added and the sum rounded, so no FP32 copy of it reaches memory. The matmul does not read
// past the tensors' extents (N 4,304 ends inside a tile).
struct LinearArgs {
  uint M, N, K;
  uint act, residual;  // vision.hpp's Act; whether out is added to
};

// Either GELU far below 0: 0, and NaN for minus infinity, where the CUDA tower's formulas multiply it by 0.
inline float below(float x) { return isinf(x) ? NAN : 0.f; }
// x times the normal distribution's Phi(x), GELU. MSL has no erf: Phi(-z) = exp(-z^2 / 2) g(1 / (1 + 0.3 z)) for z >= 0, g a
// polynomial fitted here to a relative error of 2.2e-6 up to z = 13, past which Phi(-z) < 2^-126. Written for the tail, it
// keeps the digits that 1 + erf(x) loses below -3.
inline float gelu_erf(float x) {
  const float z = min(fabs(x), 13.f), t = 1 / (1 + 0.3f * z);
  float g = -0.084590085f;
  g = g * t + 0.24056067f;
  g = g * t - 0.048625562f;
  g = g * t + 0.16474941f;
  g = g * t + 0.10671102f;
  g = g * t + 0.12127327f;
  g = g * t - 7.9665464e-05f;
  const float q = exp(-0.5f * z * z) * g;
  return x < 0 ? (x <= -13 ? below(x) : x * q) : x * (1 - q);
}
// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), the published approximation of it, as a logistic function: the same
// value, and digits below -4 as well.
inline float gelu_tanh(float x) {
  if (x < -10) return below(x);
  const float z = min(x, 10.f);
  return x / (1 + exp(-2 * 0.7978845608028654f * (z + 0.044715f * z * z * z)));
}
kernel void vis_linear(device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]], device const bfloat* b [[buffer(2)]],
                       device bfloat* out [[buffer(3)]], constant LinearArgs& a [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]]) {
  auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x, dextents<int32_t, 2>(a.K, a.M));
  auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(w, dextents<int32_t, 2>(a.K, a.N));
  constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto mX = tX.slice(0, tg.y * 64);
  auto mW = tW.slice(0, tg.x * 64);
  auto y = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
  op.run(mX, mW, y);
#pragma unroll
  for (uint16_t i = 0; i < y.get_capacity(); ++i)
    if (y.is_valid_element(i)) {
      const auto at = y.get_multidimensional_index(i);
      const uint r = tg.y * 64 + uint(at[1]), c = tg.x * 64 + uint(at[0]);
      if (c >= a.N) continue;
      device bfloat& o = out[(ulong)r * a.N + c];
      float v = rb(y[i] + float(b[c]));
      if (a.act == 1) v = rb(gelu_tanh(v));
      if (a.act == 2) v = rb(gelu_erf(v));
      o = r < a.M ? bfloat(a.residual ? float(o) + v : v) : bfloat(0);
    }
}

// LayerNorm, one row a threadgroup of one simdgroup.
struct NormArgs {
  uint cols;
  float eps;
};
kernel void vis_norm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                     device const bfloat* b [[buffer(2)]], device bfloat* out [[buffer(3)]], constant NormArgs& a [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* xr = x + (ulong)row * a.cols;
  device bfloat* o = out + (ulong)row * a.cols;
  float s = 0;
  for (uint c = lane; c < a.cols; c += 32) s += float(xr[c]);
  const float mean = simd_sum(s) / float(a.cols);
  float v = 0;
  for (uint c = lane; c < a.cols; c += 32) {
    const float d = float(xr[c]) - mean;
    v += d * d;
  }
  const float rstd = rsqrt(simd_sum(v) / float(a.cols) + a.eps);
  for (uint c = lane; c < a.cols; c += 32) o[c] = bfloat((float(xr[c]) - mean) * rstd * float(w[c]) + float(b[c]));
}

// The rotary embedding of q and k: grid (2 x heads x 36, n).
kernel void vis_rotary(device bfloat* qkv [[buffer(0)]], device const uint2* at [[buffer(1)]],
                       device const float2* turns [[buffer(2)]], constant uint& heads [[buffer(3)]],
                       uint2 g [[thread_position_in_grid]]) {
  const uint d = g.x % 36;
  const float2 t = turns[at[g.y][d / 18] * 18 + d % 18];
  device bfloat* v = qkv + (ulong)g.y * 3 * heads * 72 + g.x / 36 * 72 + d;
  const float a = float(v[0]), b = float(v[36]);
  v[0] = bfloat(a * t.x + (-b) * t.y);
  v[36] = bfloat(b * t.x + a * t.y);
}

// Attention of one head's 64 queries over all keys, a threadgroup of 8 simdgroups: the softmax runs over 64 keys at a time
// against the largest score so far (log2 units), and the sum of the values stays in the matmul's registers. Each simdgroup
// keeps 8 rows. The n x n scores are never stored.
struct AttentionArgs {
  uint n, heads, first;  // first: the query tile the grid starts at
  float scale;           // 1 / sqrt(72) in log2 units
};
kernel void vis_attention(device bfloat* qkv [[buffer(0)]], device bfloat* out [[buffer(1)]],
                          constant AttentionArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint T = 64, D = 72;
  threadgroup float S[T * T];
  threadgroup bfloat P[T * T];
  threadgroup float shrink[T], sum[T];
  const uint H = a.heads * D, rows = (a.n + T - 1) / T * T, r0 = (a.first + tg.x) * T;
  const dextents<int32_t, 2> all(D, rows);
  const array<int32_t, 2> stride{1, int(3 * H)};
  device bfloat* head = qkv + tg.y * D;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(head, all, stride);
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(head + H, all, stride);
  auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(head + 2 * H, all, stride);
  auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(T, T), array<int32_t, 2>{1, int(T)});
  constexpr auto d1 = matmul2d_descriptor(T, T, static_cast<int>(dynamic_extent), false, true, false);  // fixed: multiples of 16 only
  constexpr auto d2 = matmul2d_descriptor(T, D, T, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<8>> scores;
  matmul2d<d2, execution_simdgroups<8>> values;
  auto mQ = tQ.slice(0, r0);
  auto mK0 = tK.slice(0, 0);
  auto mV0 = tV.slice(0, 0);
  auto s = scores.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
  auto o = values.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) o[i] = 0;
  float most[8], l[8];
  for (uint r = 0; r < 8; ++r) most[r] = -INFINITY, l[r] = 0;
  for (uint j0 = 0; j0 < a.n; j0 += T) {
    auto mK = tK.slice(0, j0);
    scores.run(mQ, mK, s);
#pragma unroll
    for (uint16_t i = 0; i < s.get_capacity(); ++i)
      if (s.is_valid_element(i)) {
        const auto at = s.get_multidimensional_index(i);
        S[uint(at[1]) * T + uint(at[0])] = s[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 8; ++r) {
      const uint row = sg * 8 + r;
      const uint2 c(lane, lane + 32);
      const float2 x = select(float2(-INFINITY), float2(S[row * T + c.x], S[row * T + c.y]) * a.scale, j0 + c < a.n);
      const float m = max(most[r], simd_max(max(x.x, x.y))), k = exp2(most[r] - m);
      const float2 p = exp2(x - m);
      P[row * T + c.x] = bfloat(p.x);
      P[row * T + c.y] = bfloat(p.y);
      l[r] = l[r] * k + simd_sum(p.x + p.y);
      most[r] = m;
      if (lane == 0) shrink[row] = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
      if (o.is_valid_element(i)) o[i] *= shrink[o.get_multidimensional_index(i)[1]];
    auto mV = tV.slice(0, j0);
    values.run(tP, mV, o);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // P and S are the next tile's
  }
  if (lane == 0)
    for (uint r = 0; r < 8; ++r) sum[sg * 8 + r] = 1 / l[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) {
      const auto at = o.get_multidimensional_index(i);
      const uint r = r0 + uint(at[1]);
      out[(ulong)r * H + tg.y * D + uint(at[0])] = r < a.n ? bfloat(o[i] * sum[at[1]]) : bfloat(0);
    }
}

// The interpolated position embedding, added to the patch embeddings: grid (hidden, n).
kernel void vis_add_pos(device bfloat* x [[buffer(0)]], device const bfloat* table [[buffer(1)]],
                        device const uint* idx [[buffer(2)]], device const bfloat* wt [[buffer(3)]],
                        constant uint2& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {  // a: n, hidden
  float s = 0;
  for (uint i = 0; i < 4; ++i) {
    const uint k = i * a.x + at.y;
    s += rb(float(table[(ulong)idx[k] * a.y + at.x]) * float(wt[k]));  // the weights are BF16, and so is each product
  }
  device bfloat* o = x + (ulong)at.y * a.y + at.x;
  *o = bfloat(float(*o) + rb(s));  // the sum rounds once
}
