// The vision tower's dimensions (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1), for every backend: no GPU type.
#pragma once

namespace ragon {

struct VisionConfig {
  int depth = 27;
  int hidden = 1152;
  int heads = 16;
  int head_dim = 72;
  int inter = 4304;      // the blocks' MLP width
  int inter_pad = 4352;  // padded to the BF16 GEMM's 64-wide K tiles (fc2's weight padded with zero columns at load)
  int out = 5120;        // the language model's hidden size
  int patch = 16, temporal = 2, merge = 2, channels = 3;
  int pos_side = 48;     // the learned position table is pos_side x pos_side
  int patch_dim() const { return channels * temporal * patch * patch; }  // 1536
  int merged() const { return hidden * merge * merge; }                  // 4608
};

}  // namespace ragon
