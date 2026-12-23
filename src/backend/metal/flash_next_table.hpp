// The injection of Qwen3.8-Flash-Next's n-gram table into the residual streams (its layer 1), on one of the advisor's
// Macs: the 16 rows a token looks up give one value and a key a stream; a stream takes as much of the value as its key
// and the stream agree, and a short convolution brings in the tokens 3, 6 and 9 before.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <string>

#include "backend/metal/flash_next.hpp"

namespace ragon::metal::flash_next {

class TableInjection {
 public:
  static constexpr uint32_t kReach = 9;  // rows of history
  // `ple` is the tensors' prefix, "model.language_model.layers.1.ple.". Throws as DeltaNetBlock does.
  TableInjection(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& ple);
  const Shape& shape() const { return shape_; }
  uint32_t width() const { return key_.K; }  // of a token's 16 table rows together
  // A session's history [kReach][S D], zero at its start.
  View history(Queue& q) const { return q.alloc(size_t(kReach) * shape_.S * shape_.D * 4); }
  // The rows between the operators, for `rows` tokens a pass.
  struct Scratch {
    Scratch(Queue& q, const Shape& s, uint32_t rows);
    View key, normed, value, open, gated;
  };
  // Adds the injection of the tokens' unpacked rows [T][width()] to h [T][S][D] and moves the history on by T tokens.
  // Throws std::length_error, with nothing encoded, when a view or the scratch is too small.
  void encode(Queue& q, View h, View rows, View history, const Scratch& scratch, uint32_t T) const;
  void check(View history) const;  // throws std::length_error for a history too short, as encode() does
  // The steps of encode(), on views the caller has sized.
  void encode_open(Queue& q, View key, View normed, View open, uint32_t T) const;
  void encode_gate(Queue& q, View value, View open, View gated, uint32_t T) const;
  void encode_taps(Queue& q, View gated, View normed, View history, View h, uint32_t T) const;

 private:
  Shape shape_;
  Matrix key_, value_;
  View key_norm_, query_norm_, conv_norm_, conv_w_;
};

}  // namespace ragon::metal::flash_next
