// The check of the checkpoint's vision tower before a Mac reads pictures (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1,
// §20.9): from the shard headers alone, no weight is read and no buffer made. Host code, tested without a Mac.
// The tower (vision.hpp) checks its weights with it, and only tests make one yet: ragon-serve on a Mac has no option that turns pictures on, and off it must not look at the tower.
#pragma once

#include <cstddef>
#include <string>

#include "core/vision_config.hpp"

namespace ragon::metal {

struct VisionWeights {
  int tensors = 0;
  size_t bytes = 0;         // of the tensors, in the mapped shards
  // Of those that do not start on 16 bytes of their file, which the loader copies into a buffer. A minimum: it also copies
  // a tensor whose mapping Metal refuses, which a header cannot tell. The loader must charge such a copy before it makes it.
  size_t copied_bytes = 0;
};

// The tower of the checkpoint in `dir`: every tensor once, in the shard its index names (or in the one file of a checkpoint
// without an index), BF16 and of its exact shape, and none beside them. An equal number of values is not enough: a
// transposed matrix has it too. Throws an exception that names the first tensor that is wrong.
// `c`: the published tower, or a test's small one.
VisionWeights check_vision_weights(const std::string& dir, const VisionConfig& c = {});

}  // namespace ragon::metal
