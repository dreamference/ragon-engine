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
};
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
      if (c < a.N) out[(ulong)r * a.N + c] = r < a.M ? bfloat(y[i] + float(b[c])) : bfloat(0);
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
