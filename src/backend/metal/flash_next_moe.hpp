// Qwen3.8-Flash-Next's mixture of experts on one of the advisor's Macs: a token's ten experts of 512, in NVFP4, and the
// shared expert, in MXFP8. The pairs of a pass that take the same expert run together.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <string>

#include "backend/metal/flash_next.hpp"

namespace ragon::metal::flash_next {

constexpr uint32_t kPicks = 10;  // experts a token, kernels.metal's kPicks

struct MoeShape {
  uint32_t D = 0, M = 0, E = 0;  // a row's width, an expert's, the number of experts
};

// The rows between the operators, for `rows` tokens a pass; one serves every layer of a stage.
struct MoeScratch {
  MoeScratch(Queue& q, const MoeShape& s, uint32_t rows);
  uint32_t rows = 0;
  View router, expert, weight;         // [T][E], [T][kPicks] twice
  View order, batches, groups, start;  // moe_plan's
  View rounded, z, y;                  // [T][D], [T kPicks][M], [T kPicks][D]
  View gate, up, down, open;           // the shared expert's
};

class MoeBlock {
 public:
  // `mlp` is the tensors' prefix, "model.language_model.layers.0.mlp.". Throws std::runtime_error for a tensor that is
  // missing or not of the format and shape the kernels read. The buffers must outlive the block.
  MoeBlock(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& mlp);
  const MoeShape& shape() const { return shape_; }
  float input_scale() const { return in_; }
  // x [T][D] to out [T][D]. Throws std::length_error, with nothing encoded, when a view or the scratch is too small.
  void encode(Queue& q, View x, View out, const MoeScratch& scratch, uint32_t T) const;
  // The steps of encode(), on views the caller has sized.
  void encode_route(Queue& q, View router, View expert, View weight, uint32_t T) const;
  // From scratch.expert to the pairs' order and batches; their gate and up products of the rounded rows, to scratch.z;
  // that at NVFP4 precision, in place; their down products, to scratch.y.
  void encode_plan(Queue& q, const MoeScratch& scratch, uint32_t T) const;
  void encode_gate_up(Queue& q, const MoeScratch& scratch, uint32_t T) const;
  void encode_down_round(Queue& q, const MoeScratch& scratch, uint32_t T) const;
  void encode_down(Queue& q, const MoeScratch& scratch, uint32_t T) const;
  void encode_sum(Queue& q, View y, View weight, View shared, View open, View out, uint32_t T) const;

 private:
  void encode_batches(Queue& q, const char* kernel, View from, View to, size_t counts, const MoeScratch& scratch, uint32_t T) const;

  const MetalStageBuffers& buffers_;
  MoeShape shape_;
  Matrix router_, open_, gate_, up_, down_;
  View experts_;  // [E] kernels.metal's Expert: the three matrices' addresses and scales
  float in_ = 0;  // the gate and up products' input scale, one for all the experts of a layer
};

// x [rows][K] at NVFP4 precision under an input scale, as the product with an NVFP4 matrix reads it.
void encode_nvfp4_round(Queue& q, View x, View y, float scale, uint32_t rows, uint32_t K);

}  // namespace ragon::metal::flash_next
