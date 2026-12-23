#include "backend/metal/stage_buffers.hpp"

#include "backend/metal/args.hpp"

namespace ragon::metal {

// Read-only once loaded, so without hazard tracking, as the node's weights.
static const MTLResourceOptions kStageOpts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

bool MetalStageBuffers::keep(id<MTLBuffer> b, const void* pages, size_t bytes) {
  if (!b) return false;
  if (Queue::wire(pages, bytes)) lease_.add(b);
  buffers_.push_back(b);
  return true;
}

bool MetalStageBuffers::wrap(const void* pages, size_t bytes) {
  id<MTLBuffer> b = [q_.dev newBufferWithBytesNoCopy:const_cast<void*>(pages) length:bytes options:kStageOpts deallocator:nil];
  return keep(b, pages, bytes);
}

void* MetalStageBuffers::add(size_t bytes) {
  id<MTLBuffer> b = [q_.dev newBufferWithLength:bytes options:kStageOpts];
  return keep(b, [b contents], bytes) ? [b contents] : nullptr;
}

void encode_projection(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& prefix,
                       View x, View y, uint32_t rows) {
  const Nvfp4Matrix m = nvfp4_matrix(w, prefix);
  const auto room = [](const View& v) { return uint64_t(v.off < [v.buf length] ? [v.buf length] - v.off : 0); };
  check_room(m, rows, room(x), room(y));
  const GemvArgs a{m.out, m.in, m.in, m.out, rows, m.scale, 0, 0, 0};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe("gemv_nvfp4", rows == 1 ? 1 : 8, kPackedWeights)];
  bind(e, {x, buffers.view(*m.weights), buffers.view(*m.scales), y});
  bind_args(e, 4, a);
  [q.pre(e) dispatchThreadgroups:MTLSizeMake((m.out + 7) / 8, (rows + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace ragon::metal
