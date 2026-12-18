#include "core/glm53/mlp.cuh"

#include <algorithm>
#include <stdexcept>

#include "core/kernels.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kThreads = 256;

int blocks_for(size_t n) { return static_cast<int>(std::min<size_t>((n + kThreads - 1) / kThreads, 4096)); }

__global__ void to_f32_kernel(const gpu::bf16* __restrict__ x, size_t n, float* __restrict__ y) {
  pdl_begin();
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    y[i] = __bfloat162float(x[i]);
}

__global__ void to_bf16_kernel(const float* __restrict__ x, size_t n, gpu::bf16* __restrict__ y) {
  pdl_begin();
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    y[i] = __float2bfloat16(x[i]);
}

// h = bf16(bf16(silu(min(g, limit))) * clamp(u, -limit, limit)); g = gu[0..n), u = gu[n..2n).
__global__ void swiglu_kernel(const gpu::bf16* __restrict__ gu, size_t n, float limit, gpu::bf16* __restrict__ h) {
  pdl_begin();
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = fminf(__bfloat162float(gu[i]), limit);
    const float u = fminf(fmaxf(__bfloat162float(gu[n + i]), -limit), limit);
    const float a = __bfloat162float(__float2bfloat16(g / (1.f + expf(-g))));
    h[i] = __float2bfloat16(a * u);
  }
}

void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("glm53 ") + what);
}

}  // namespace

size_t nvfp4_tiled_bytes(int N, int K) { return tiled_bytes_nvfp4(N, K); }

void nvfp4_retile(const uint8_t* w, const uint8_t* scales, uint8_t* tiled, int N, int K, gpu::Stream s) {
  need(N > 0 && K > 0 && N % 128 == 0 && K % 128 == 0, "nvfp4_retile: N % 128 == 0 and K % 128 == 0");
  retile_nvfp4(w, scales, tiled, N, K, s);
}

void quant_act_bf16(const gpu::bf16* x, int M, int K, float input_scale, float* f32, uint8_t* q, uint8_t* sf,
                    gpu::Stream s) {
  need(M > 0 && K % 16 == 0, "quant_act_bf16: M > 0 and K % 16 == 0");
  const size_t n = static_cast<size_t>(M) * K;
  launch_kernel("glm53_to_f32", to_f32_kernel, dim3(blocks_for(n)), dim3(kThreads), 0, s, x, n, f32);
  quant_act_nvfp4(f32, M, K, input_scale, q, sf, s);
}

void nvfp4_linear(const uint8_t* q, const uint8_t* sf, int M, const Nvfp4Linear& w, float* f32, gpu::bf16* y,
                  gpu::Stream s) {
  need(M > 0 && w.N % 128 == 0 && w.K % 128 == 0, "nvfp4_linear: M > 0, N % 128 == 0 and K % 128 == 0");
  prefill_gemm_nvfp4(q, sf, M, w.tiled, w.input_scale * w.scale2, f32, w.N, w.N, w.K, false, s);
  const size_t n = static_cast<size_t>(M) * w.N;
  launch_kernel("glm53_to_bf16", to_bf16_kernel, dim3(blocks_for(n)), dim3(kThreads), 0, s, f32, n, y);
}

void swiglu_bf16(const gpu::bf16* gu, size_t n, float limit, gpu::bf16* h, gpu::Stream s) {
  launch_kernel("glm53_swiglu", swiglu_kernel, dim3(blocks_for(n)), dim3(kThreads), 0, s, gu, n, limit, h);
}

size_t MlpScratch::bytes(int M, int H, int I) {
  const size_t m = M, w = std::max(H, I);
  auto al = [](size_t b) { return (b + 255) / 256 * 256; };
  return al(m * std::max<size_t>(H, 2 * I) * 4) + al(m * w / 2) + al(m * w / 16) + al(m * 2 * I * 2) + al(m * I * 2);
}

MlpScratch MlpScratch::carve(void* base, int M, int H, int I) {
  const size_t m = M, w = std::max(H, I);
  auto al = [](size_t b) { return (b + 255) / 256 * 256; };
  char* p = static_cast<char*>(base);
  MlpScratch t;
  t.f32 = reinterpret_cast<float*>(p), p += al(m * std::max<size_t>(H, 2 * I) * 4);
  t.q = reinterpret_cast<uint8_t*>(p), p += al(m * w / 2);
  t.sf = reinterpret_cast<uint8_t*>(p), p += al(m * w / 16);
  t.gu = reinterpret_cast<gpu::bf16*>(p), p += al(m * 2 * I * 2);
  t.h = reinterpret_cast<gpu::bf16*>(p);
  return t;
}

void mlp_nvfp4(const gpu::bf16* x, int M, const Nvfp4Linear& gate, const Nvfp4Linear& up, const Nvfp4Linear& down,
               const MlpScratch& t, gpu::bf16* out, gpu::Stream s, float limit) {
  const int H = gate.K, I = gate.N;
  need(up.N == I && up.K == H && down.N == H && down.K == I, "mlp_nvfp4: gate/up [I][H], down [H][I]");
  const size_t n = static_cast<size_t>(M) * I;
  // gate and up quantize the same x, each with its own input_scale.
  quant_act_bf16(x, M, H, gate.input_scale, t.f32, t.q, t.sf, s);
  nvfp4_linear(t.q, t.sf, M, gate, t.f32, t.gu, s);
  quant_act_bf16(x, M, H, up.input_scale, t.f32, t.q, t.sf, s);
  nvfp4_linear(t.q, t.sf, M, up, t.f32, t.gu + n, s);
  swiglu_bf16(t.gu, n, limit, t.h, s);
  quant_act_bf16(t.h, M, I, down.input_scale, t.f32, t.q, t.sf, s);
  nvfp4_linear(t.q, t.sf, M, down, t.f32, out, s);
}

}  // namespace ragon::kernels::glm53
