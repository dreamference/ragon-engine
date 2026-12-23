// A stage's weights as Metal buffers (stage_ranges.hpp has the plan), and the first operator that reads them.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <vector>

#include "backend/metal/device.hpp"
#include "backend/metal/stage_ranges.hpp"

namespace ragon::metal {

// Every buffer is locked in memory (Queue::wire) while the object lives.
class MetalStageBuffers : public StageBuffers {
 public:
  explicit MetalStageBuffers(Queue& q) : q_(q) {}
  bool wrap(const void* pages, size_t bytes) override;
  void* add(size_t bytes) override;
  View view(const StagePlan::Place& p) const { return {buffers_[p.buffer], size_t(p.offset)}; }
  // For a kernel that reads tensors by their addresses, which Metal does not see among the encoder's bindings.
  void use(id<MTLComputeCommandEncoder> e) const {
    for (id<MTLBuffer> b : buffers_) [e useResource:b usage:MTLResourceUsageRead];
  }

 private:
  bool keep(id<MTLBuffer> b, const void* pages, size_t bytes);
  Queue& q_;
  Lease lease_;
  std::vector<id<MTLBuffer>> buffers_;
};

// Encodes y = W x for `rows` rows of f32 (x [rows][K], y [rows][N]) with the NVFP4 matrix `prefix` of the stage, read
// where the file put it. Throws before it encodes when x or y is too small (check_room). Weights only: a calibrated
// input scale is for the caller to apply to x.
void encode_projection(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& prefix,
                       View x, View y, uint32_t rows);

}  // namespace ragon::metal
