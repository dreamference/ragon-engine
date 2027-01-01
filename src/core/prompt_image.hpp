// A picture as a prompt holds it, for every backend: no GPU type, so the host-only programs and the Metal build share it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ragon {

// Images (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.3, §20.7): a prompt holds an image as `tokens()` copies of the
// image's id, an id at or above kImageTokenBase that the server's registry gives each distinct image, so every prefix
// match tells two images apart. The engine never looks such an id up in the vocabulary.
constexpr int kImageTokenBase = 1000000;
struct PromptImage {
  int token = 0;              // the image's id in the prompt
  int grid_h = 0, grid_w = 0; // the patch grid (both even)
  int tokens() const { return grid_h * grid_w / 4; }
  std::shared_ptr<const std::vector<uint16_t>> patches;  // BF16 bits [grid_h * grid_w][1536], merge-window order
};

// Host memory of a prepared picture, a token of it: 4 patches of 1536 BF16 values.
constexpr size_t kImageTokenBytes = 4 * 1536 * sizeof(uint16_t);  // 12,288

}  // namespace ragon
