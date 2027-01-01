// The check of the checkpoint's vision tower before a Mac reads pictures (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1,
// §20.9): from the shard headers alone, no weight is read and no buffer made. Host code, tested without a Mac.
// Only tests call it yet: ragon-serve on a Mac has no option that turns pictures on, and off it must not look at the tower.
#pragma once

#include <cstddef>
#include <string>

namespace ragon::metal {

struct VisionWeights {
  int tensors = 0;
  size_t bytes = 0;         // of the tensors, in the mapped shards
  size_t copied_bytes = 0;  // of those that do not start on 16 bytes of their file: the loader copies them into a buffer
};

// The tower of the checkpoint in `dir`: every tensor there, BF16 and of its exact shape, and none beside them. An equal
// number of values is not enough: a transposed matrix has it too. Throws std::runtime_error with the first tensor that
// is wrong.
VisionWeights check_vision_weights(const std::string& dir);

}  // namespace ragon::metal
