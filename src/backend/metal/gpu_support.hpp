// Which Apple GPUs this engine serves on, as plain data (no Objective-C, no device), so tests/metal_gpu_support_tests.cpp
// checks the rule without the hardware. Rule: a GPU serves only after the full model's greedy text matched the
// reference on its kind. The tile layout alone does not decide it: family 9 chips (M4) have the M2's pair layout and
// have not run the full model.
#pragma once

#include <string>

namespace ragon::metal {

struct GpuSupport {
  const char* refusal;  // why the engine stops on this GPU; nullptr: it serves
  bool ane;             // the Neural Engine split is on by default (RAGON_METAL_ANE overrides it)
};

// layout: probe_layouts (0: one 16-column tile, 1: the pair layout, -1: neither); family: gpu_family (8: M2 generation).
inline GpuSupport gpu_support(int layout, int family) {
  if (layout == 0) return {nullptr, true};
  // Family 8 matches the reference on 11 of 11 prompts (400 greedy tokens each) without the split, on 9 or 10 with it.
  if (layout == 1 && family == 8) return {nullptr, false};
  if (layout == 1) return {"this GPU (Apple M1, M3 or M4 generation) is not supported by Ragon's Metal engine", false};
  return {"this GPU's matrix tile layout is unknown: not supported by Ragon's Metal engine", false};
}

// The verify GEMV's kernel for a tile layout: the pair layout has its own variant of every gemv_tc kernel.
inline std::string gemv_tc_name(const std::string& kernel, int layout) { return layout == 1 ? kernel + "_pair" : kernel; }

}  // namespace ragon::metal
