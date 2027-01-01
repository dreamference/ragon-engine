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

// The largest picture that is decoded, whatever its format. The model sees at most 16.8 megapixels of any picture (a
// larger one is scaled down), so the limit is about memory: 120 megapixels are 360 MB of RGB, and a buffer of 480 MB
// for a PNG or WebP with an alpha channel and for every lossless WebP. It is above what people send: a phone's photo has
// 12 to 50 megapixels, its largest mode and a medium-format camera 100 to 108; a 200-megapixel one is refused.
constexpr uint64_t kMaxImagePixels = 120000000, kMaxImageSide = 65536;
constexpr size_t kMaxImageFile = size_t(20) << 20;  // and its largest file
// The blocks with code tables of their own that a WebP may cut its picture or its alpha into. A block costs its decoder some
// 40 KB before it has read one of its tables. libwebp's own encoder makes at most 2,614 (2,600 since its version 0.5).
constexpr uint64_t kMaxWebpCodeBlocks = 4096;

}  // namespace ragon
