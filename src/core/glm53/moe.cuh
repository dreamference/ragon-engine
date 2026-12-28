// GLM-5.3-Flash mixture of experts (layers 3-44) and the dense NVFP4 MLP (layers 0-2).
//
// One layer: router (F32 logits over 288 experts, sigmoid, top 8 of score + bias, weights score / sum * 2.5), the 8
// chosen NVFP4 experts down(swiglu(gate x, up x)), each weighted row rounded to BF16 and added in BF16 in ascending
// expert index, then + the BF16 shared expert. Every NVFP4 product is W4A4: its input is quantized with the layer's
// static input_scale (one for every expert's gate and up, one for every down: the checkpoint calibrated one each per
// layer) and dynamic E4M3 scales per 16, and multiplied on block-scaled tensor cores (mma kind::mxf4nvf4).
//
// One numeric path for every M: the expert GEMMs put 16 weight rows on the MMA's M side and up to 8 token rows on
// its N side, so a token's row is the same sequence of MMAs whether it is decoded alone or sits in a prompt chunk
// (decode and prefill give the same bits).
//
// The expert store (built once at load by retile_expert_nvfp4 from the checkpoint's row-major tensors): each
// projection [N][K] is cut into (16-row tile, 128-value chunk) blocks of 1,152 bytes, tile-major, in the order the
// MMA reads its A fragments: for each of the chunk's two 64-value steps, 512 bytes where lane L (g = L / 4,
// t = L % 4) finds its 16 bytes {row g bytes 4t.., row g+8 bytes 4t.., row g bytes 16+4t.., row g+8 bytes 16+4t..}
// of the step's 32 bytes; then each step's 64 bytes of E4M3 scales, entry 2g + h holding row g + 8h's four scales.
// A warp reads every block with one 16-byte load per lane per step (512 contiguous bytes) and no shuffles; the bytes
// are the checkpoint's (values 4,194,304 + scales 524,288 for a 2048 x 4096 projection), only reordered.
// An expert's block is gate | up | down, each expert_tiled_bytes(); a layer is 288 of them (4,076,863,488 bytes).
#pragma once
#include <cstddef>
#include <cstdint>

#include "backend/device.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53 {

constexpr int kMoeHidden = 4096, kExperts = 288, kTopK = 8, kExpertWidth = 2048, kDenseWidth = 12288;
// The largest M one call takes (a prompt chunk): nearly every expert of a layer is loaded once per call however many
// rows it has. The largest link message (link.hpp) holds as many.
constexpr int kMoeMaxRows = 2048;

// Bytes of one projection [N][K] in the store; N % 16 == 0, K % 128 == 0.
size_t expert_tiled_bytes(int N, int K);
// Checkpoint tensors (values U8 [N][K/2], scales E4M3 [N][K/16]) -> the store's order at `out`.
void retile_expert_nvfp4(const uint8_t* w, const uint8_t* wscale, uint8_t* out, int N, int K, gpu::Stream s);

// A set of NVFP4 SwiGLU MLPs of one width: the 288 routed experts of a layer, or the one dense MLP of layers 0-2.
struct ExpertSet {
  const uint8_t* const* blocks;  // device [n]: expert e's gate | up | down in the store's order
  const float* scale2;           // device [n][3]: weight_scale_2 of gate, up, down
  float a13, a2;                 // input_scale of the gate/up products and of the down product (one per layer)
  int width;                     // intermediate size: kExpertWidth or kDenseWidth
};

// The BF16 matrices as stored: WT is const gpu::bf16* (as the checkpoint has them) or W8 (8 bits, w8.cuh).
template <typename WT>
struct MoeWeightsOf {
  ExpertSet experts;  // kExperts routed experts, width kExpertWidth
  WT router;          // [288][4096] mlp.gate.weight
  const float* bias;  // [288] e_score_correction_bias
  WT shared_gu;       // [4096][4096]: shared_experts.gate_proj rows, then up_proj rows
  WT shared_down;     // [4096][2048]
};
using MoeWeights = MoeWeightsOf<const gpu::bf16*>;
using MoeWeightsW8 = MoeWeightsOf<W8>;

// The plan of one call (ints): [0] active experts n; [1 + r] the r-th active expert (ascending index);
// [kPlanOffset + r] its first row in [kPlanRows ...), r = 0..n (the last is the total); [kPlanRows + i] a pair
// token * topk + slot. Rows of one expert are in ascending pair order.
constexpr int kPlanOffset = 1 + kExperts, kPlanRows = kPlanOffset + kExperts + 1;

// Every buffer a call needs, for up to max_m rows (<= kMoeMaxRows). Pair rows (token * 8 + slot) for q2/sf2/y.
struct MoeScratch {
  float* logits;     // [M][288]
  int* idx;          // [M][8] chosen experts, ascending
  float* w;          // [M][8] their weights
  int* plan;         // kPlanRows + 8 M
  uint8_t* xq;       // [M][2048] the input in NVFP4 (gate/up's A4 operand)
  uint8_t* xs;       // [M][256]
  uint8_t* q2;       // [8 M][1024] (dense: [M][6144]) the down projection's NVFP4 input
  uint8_t* sf2;      // [8 M][128]  (dense: [M][768])
  gpu::bf16* y;      // [8 M][4096] each chosen expert's output row
  gpu::bf16* sh_gu;  // [M][4096] the shared expert's gate | up
  gpu::bf16* sh_h;   // [M][2048]
  gpu::bf16* sh;     // [M][4096]
};
size_t moe_scratch_bytes(int max_m);
MoeScratch moe_scratch(void* base, int max_m);

// The stages, in the order moe_forward runs them (each callable alone for tests).
// x BF16 [M][K] -> NVFP4 codes [M][K/2] and E4M3 scales [M][K/16] with global scale 1 / input_scale: the same
// arithmetic as kernels::quant_act_nvfp4 (prefill_gemm.cu) on BF16 input. K % 128 == 0.
void quant_rows_nvfp4(const gpu::bf16* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sf, gpu::Stream s);
// logits [M][288] F32 -> idx, w (ascending expert index; an exact tie goes to the lower index) and the plan.
void router_select(const float* logits, const float* bias, int M, int* idx, float* w, int* plan, gpu::Stream s);
// The plan of a dense MLP: one expert (0) on every row.
void plan_dense(int M, int* plan, gpu::Stream s);
// q2/sf2[pair] = NVFP4_a2(swiglu(gate, up)) of the pair's token; groups = the most active experts there can be.
void expert_gate_up(const ExpertSet& set, const int* plan, int groups, int topk, const uint8_t* xq, const uint8_t* xs,
                    uint8_t* q2, uint8_t* sf2, gpu::Stream s);
// y[pair] = BF16(alpha * down . q2[pair]).
void expert_down(const ExpertSet& set, const int* plan, int groups, const uint8_t* q2, const uint8_t* sf2,
                 gpu::bf16* y, gpu::Stream s);
// gu [M][2 I] (gate | up, BF16) -> h [M][I] = bf16(bf16(silu(min(g, 10))) * clamp(u, -10, 10)).
void swiglu_bf16(const gpu::bf16* gu, int M, int I, gpu::bf16* h, gpu::Stream s);
// out [M][4096] = bf16(sum_j in ascending expert order of bf16(y[m * 8 + j] * w[m][j]), each add BF16) + shared.
void moe_combine(const gpu::bf16* y, const float* w, const gpu::bf16* shared, int M, gpu::bf16* out, gpu::Stream s);

// One MoE layer: x BF16 [M][4096] (the post-norm input) -> out BF16 [M][4096]. 1 <= M <= scratch's max_m.
void moe_forward(const gpu::bf16* x, int M, const MoeWeights& w, const MoeScratch& scratch, gpu::bf16* out,
                 gpu::Stream s);
void moe_forward(const gpu::bf16* x, int M, const MoeWeightsW8& w, const MoeScratch& scratch, gpu::bf16* out,
                 gpu::Stream s);
// The dense MLP of layers 0-2 (set.width == kDenseWidth, one block): out [M][4096].
void dense_mlp_forward(const gpu::bf16* x, int M, const ExpertSet& set, const MoeScratch& scratch, gpu::bf16* out,
                       gpu::Stream s);

}  // namespace ragon::kernels::glm53
