// GLM-5.3-Flash mixture of experts (layers 3-44): a sigmoid router with a bias for the choice (F32 logits over the
// experts, top-k by score + bias, lower index first on a tie, weights the chosen scores normalised and scaled), the
// routed experts as NVFP4 MLPs (mlp.cuh) over the rows that chose them, and the combine as upstream's index_add_:
// each expert's row times its weight rounded to BF16, added in BF16 in ascending expert order, then the BF16 shared
// expert added in BF16 (tests/glm53/ref_layers.py combine; checked against upstream torch).
// This first form plans the experts on the host (one copy of the choices per call): rung c's prefill.
#pragma once
#include <cstddef>
#include <vector>

#include "backend/device.hpp"
#include "core/glm53/mlp.cuh"

namespace ragon::kernels::glm53 {

constexpr int kMaxTopk = 8;

// logits [M][E] F32 -> idx [M][topk] (descending score + bias), w [M][topk] F32. E <= 1024, topk <= kMaxTopk.
void router_topk(const float* logits, const float* bias, int M, int E, int topk, float scale, int* idx, float* w,
                 gpu::Stream s);

struct MoeWeights {
  const gpu::bf16* router = nullptr;  // [E][H]
  const float* bias = nullptr;        // [E]
  const Nvfp4Linear *gate = nullptr, *up = nullptr, *down = nullptr;  // E each (host arrays)
  const gpu::bf16 *shared_gate = nullptr, *shared_up = nullptr, *shared_down = nullptr;  // [Is][H], [Is][H], [H][Is]
  int E = 0, H = 0, I = 0, Is = 0, topk = 0;
  float scale = 0.f, limit = 0.f;
};

struct MoeScratch {
  static size_t bytes(int M, const MoeWeights& w);
  static MoeScratch carve(void* base, int M, const MoeWeights& w);
  float* logits = nullptr;  // [M][E]
  int* idx = nullptr;       // [M][topk]
  float* w = nullptr;       // [M][topk]
  int* plan = nullptr;      // [2][M topk]: rows (token) then slots (token * topk + j), grouped by expert
  gpu::bf16 *xe = nullptr, *ye = nullptr;  // [M][H]: one expert's rows in, out
  gpu::bf16* rows = nullptr;               // [M][topk][H]: the weighted rows
  gpu::bf16 *sgu = nullptr, *sh = nullptr, *sy = nullptr;  // the shared expert: [M][2 Is], [M][Is], [M][H]
  void* mlp = nullptr;      // MlpScratch for M rows
};

// out [M][H] = MoE(x). `idx_host` / `w_host` (optional): the choices, as copied for the plan.
void moe_nvfp4(const gpu::bf16* x, int M, const MoeWeights& w, const MoeScratch& t, gpu::bf16* out, gpu::Stream s,
               std::vector<int>* idx_host = nullptr, std::vector<float>* w_host = nullptr);

}  // namespace ragon::kernels::glm53
