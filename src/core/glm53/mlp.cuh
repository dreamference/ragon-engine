// GLM-5.3-Flash NVFP4 MLPs (layers 0-2's dense MLP, every routed expert): the clamped SwiGLU
// down(bf16(bf16(silu(min(g, 10))) * clamp(u, -10, 10))) with g, u, down W4A4 products: the weights NVFP4 from the
// checkpoint (retiled once for the block-scaled tensor-core GEMM in prefill_gemm.cu), the activations quantized to
// NVFP4 with each projection's input_scale as the checkpoint prescribes (tests/glm53/nvfp4.py quant_act, bit for
// bit). Every product is rounded to BF16, as upstream's BF16 linear layers. Row-invariant (a token's result does not
// depend on M or on the other rows). N % 128 == 0, K % 128 == 0.
#pragma once
#include <cstddef>
#include <cstdint>

#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

struct Nvfp4Linear {
  const uint8_t* tiled = nullptr;  // retile_nvfp4's layout (values and E4M3 block scales)
  float input_scale = 0.f;         // the activation's global scale is 1 / input_scale
  float scale2 = 0.f;              // weight_scale_2
  int N = 0, K = 0;
};

// The checkpoint's [N][K/2] codes and [N][K/16] scales (device) -> the tiled blob (nvfp4_tiled_bytes(N, K)).
size_t nvfp4_tiled_bytes(int N, int K);
void nvfp4_retile(const uint8_t* w, const uint8_t* scales, uint8_t* tiled, int N, int K, gpu::Stream s);

// x [M][K] BF16 -> NVFP4 codes q [M][K/2] (low nibble first) and E4M3 scales sf [M][K/16]; `f32` is scratch [M][K].
void quant_act_bf16(const gpu::bf16* x, int M, int K, float input_scale, float* f32, uint8_t* q, uint8_t* sf,
                    gpu::Stream s);
// y [M][N] BF16 = bf16(x . W^T) from the quantized x.
void nvfp4_linear(const uint8_t* q, const uint8_t* sf, int M, const Nvfp4Linear& w, float* f32, gpu::bf16* y,
                  gpu::Stream s);

// h [n] = bf16(bf16(silu(min(g, limit))) * clamp(u, -limit, limit)) of gu = g [n] then u [n] (BF16).
void swiglu_bf16(const gpu::bf16* gu, size_t n, float limit, gpu::bf16* h, gpu::Stream s);

// Scratch for mlp_nvfp4 with up to M rows and intermediate size I (hidden H).
struct MlpScratch {
  float* f32 = nullptr;      // [M][max(H, 2 I)]
  uint8_t* q = nullptr;      // [M][max(H, I) / 2]
  uint8_t* sf = nullptr;     // [M][max(H, I) / 16]
  gpu::bf16* gu = nullptr;   // [M][2 I]
  gpu::bf16* h = nullptr;    // [M][I]
  static size_t bytes(int M, int H, int I);
  static MlpScratch carve(void* base, int M, int H, int I);
};

// out [M][H] = the clamped SwiGLU MLP of x [M][H]. `h_out` (optional, [M][I]): the down projection's input.
void mlp_nvfp4(const gpu::bf16* x, int M, const Nvfp4Linear& gate, const Nvfp4Linear& up, const Nvfp4Linear& down,
               const MlpScratch& t, gpu::bf16* out, gpu::Stream s, float limit = 10.f);

}  // namespace ragon::kernels::glm53
