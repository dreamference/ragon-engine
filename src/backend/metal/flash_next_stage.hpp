// A range of Qwen3.8-Flash-Next's layers on one of the advisor's Macs, and what follows the last one: the streams' final
// mixing and the head.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend/metal/flash_next.hpp"
#include "backend/metal/flash_next_moe.hpp"
#include "backend/metal/flash_next_sparse.hpp"
#include "backend/metal/flash_next_table.hpp"

namespace ragon::metal::flash_next {

// One session on a range: `pos` tokens so far. Not copied: a copy would share the buffers and count its own tokens. Its
// buffers are locked while it lives.
struct RangeState {
  RangeState() = default;
  RangeState(RangeState&&) = default;
  RangeState& operator=(RangeState&&) = default;
  struct Layer {
    State delta;
    SparseState sparse;
    View history;
  };
  Lease lease;
  std::vector<Layer> layers;
  uint32_t pos = 0;
  const class LayerRange* range = nullptr;  // the one it was made for; none once a pass has failed
};

class LayerRange {
 public:
  // Layers first .. last - 1 below `root` ("model.language_model."), for passes of up to `rows` tokens and sessions of up
  // to `capacity`. A layer is what its tensors say. Throws std::runtime_error for a tensor that is missing or not of the
  // format and shape the kernels read. The buffers must outlive the range.
  LayerRange(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& root, uint32_t first,
             uint32_t last, uint32_t rows, uint32_t capacity, uint32_t budget = 512);
  RangeState state(Queue& q) const;
  // What the layer encoded last has chosen, while `after` runs and the caller has waited for the GPU.
  View experts() const { return moe_scratch_->expert; }
  View groups() const { return sparse_scratch_ ? sparse_scratch_->chosen : View{}; }
  // What it chose by: the router's values [T][experts], and the turned index queries [T][index heads + 1][128], which the
  // groups' scores are made of with the state's index keys.
  View router() const { return moe_scratch_->router; }
  View index_queries() const { return sparse_scratch_ ? sparse_scratch_->index_q : View{}; }
  uint32_t rows() const { return rows_; }  // of a pass, at most
  const Shape& shape() const { return shape_; }  // the streams' S and D
  uint32_t table_width() const { return table_width_; }  // of a token's rows of the n-gram table; 0: no layer reads it
  // Encodes the layers on h [T][S][D], in place, and moves the state on by T tokens. `table` [T][table_width()]: the
  // tokens' unpacked table rows. Throws std::length_error, with nothing encoded, for more tokens than the pass or the
  // session holds and for views too small. A pass that throws later has moved some layers on and not others: no pass
  // takes that state again. `after` is called behind each layer with its number; without it a pass of several tokens is
  // handed to the GPU layer by layer.
  void encode(Queue& q, View h, View table, RangeState& state, uint32_t T, const std::function<void(uint32_t)>& after = {}) const;

 private:
  struct Layer {
    std::optional<TableInjection> table;
    std::optional<DeltaNetBlock> delta;
    std::optional<GatedResidual> residual;  // of the sparse attention; the DeltaNet block has its own
    std::optional<SparseAttention> sparse;
    GatedResidual before_experts;
    MoeBlock experts;
  };
  std::vector<Layer> layers_;
  uint32_t first_, rows_, capacity_, table_width_ = 0;
  Shape shape_;
  std::unique_ptr<Scratch> scratch_;
  std::unique_ptr<TableInjection::Scratch> table_scratch_;
  std::unique_ptr<SparseScratch> sparse_scratch_;
  std::unique_ptr<Rotation> turn_;
  std::unique_ptr<MoeScratch> moe_scratch_;
};

// The streams mixed into one row and its product with the head's matrix.
class Head {
 public:
  Head(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& mixer, const std::string& head, uint32_t rows);
  uint32_t vocabulary() const { return head_.N; }
  View mixed() const { return scratch_.mixed; }  // [T][D] of the last pass
  // h [T][S][D] to logits [T][vocabulary()]. Throws std::length_error, with nothing encoded, for a view too small.
  void encode(Queue& q, View h, View logits, uint32_t T) const;

 private:
  GatedResidual mixer_;
  Matrix head_;
  Scratch scratch_;
};

}  // namespace ragon::metal::flash_next
