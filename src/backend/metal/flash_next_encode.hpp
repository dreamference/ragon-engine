// What the Flash-Next layer files (flash_next*.mm) share: one dispatch, the checks of a view's size and of a tensor's type
// and shape, and a tensor of the stage as a kernel's matrix.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/metal/flash_next.hpp"

namespace ragon::metal::flash_next {

inline id<MTLComputeCommandEncoder> start(Queue& q, const char* kernel, std::initializer_list<View> views, uint32_t rows = 0,
                                   uint32_t variant = 0) {
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(kernel, rows, variant)];
  bind(e, views);
  return e;
}
inline void threads(Queue& q, id<MTLComputeCommandEncoder> e, MTLSize grid) {
  [q.pre(e) dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(grid.width, 256), 1, 1)];
}
inline void groups(Queue& q, id<MTLComputeCommandEncoder> e, NSUInteger x, NSUInteger y = 1) {
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

inline void need(const View& v, uint64_t bytes, const char* what) {
  if (v.empty() || v.off > [v.buf length] || [v.buf length] - v.off < bytes) throw std::length_error(std::string(what) + " is too small");
}

// A view of the scratch struct S and the 4-byte values it holds for each token.
template <class S>
struct Width {
  View S::*view;
  size_t values;
};
template <class S, size_t N>
void make(Queue& q, S& scratch, const std::array<Width<S>, N>& widths, uint32_t rows) {
  for (const auto& [view, values] : widths)
    if (values) scratch.*view = q.alloc(rows * values * 4);
}
// Throws std::length_error unless every view holds T tokens of these widths: a scratch may be another block's.
template <class S, size_t N>
void fits(const S& scratch, const std::array<Width<S>, N>& widths, uint32_t T) {
  for (const auto& [view, values] : widths)
    if (values) need(scratch.*view, uint64_t(T) * values * 4, "a scratch buffer of this block");
}

using Dims = std::vector<uint64_t>;
inline const StagePlan::Place& tensor(const StageWeights& w, const std::string& name, const char* dtype, const Dims& shape) {
  const auto& p = w.at(name);
  if (p.tensor.dtype != dtype || p.tensor.shape != shape) throw std::runtime_error(name + " is not of the expected type and shape");
  return p;
}

// A short BF16 vector, in f32.
inline View vector(Queue& q, const StageWeights& w, const std::string& name, const Dims& shape) {
  const auto& p = tensor(w, name, "BF16", shape);
  const size_t n = size_t(p.tensor.bytes / 2);
  const View v = q.alloc(n * 4);
  for (size_t i = 0; i < n; ++i) {
    uint16_t half;
    std::memcpy(&half, w.host(p) + 2 * i, 2);
    const uint32_t bits = uint32_t(half) << 16;
    std::memcpy(v.host<uint32_t>() + i, &bits, 4);
  }
  return v;
}
inline uint32_t dimension(const StageWeights& w, const std::string& name, size_t i) {
  const auto& shape = w.at(name).tensor.shape;
  if (i >= shape.size()) throw std::runtime_error(name + " has too few dimensions");
  return uint32_t(shape[i]);
}
inline Matrix bf16(const StageWeights& w, const MetalStageBuffers& buffers, const std::string& name, uint32_t N, uint32_t K) {
  return {buffers.view(tensor(w, name, "BF16", {N, K})), {}, N, K};
}
inline Matrix mxfp8(const StageWeights& w, const MetalStageBuffers& buffers, const std::string& name, uint32_t N, uint32_t K) {
  return {buffers.view(tensor(w, name, "F8_E4M3", {N, K})), buffers.view(tensor(w, name + "_scale", "U8", {N, K / 32})), N, K, name};
}

}  // namespace ragon::metal::flash_next
