// Which Apple GPUs this engine serves on, as plain data (no Objective-C, no device), so tests/metal_gpu_support_tests.cpp
// checks the rule without the hardware. Rule: only a listed pair of tile layout and GPU family serves, every other GPU
// is refused at load. The tile probe selects the kernels and the GPU family limits which devices can use them.
#pragma once

#include <string>

namespace ragon::metal {

struct GpuSupport {
  const char* refusal;  // why the engine stops on this GPU; nullptr: it serves
  bool ane;             // the Neural Engine split is on by default (RAGON_METAL_ANE overrides it)
  const char* ane_off = nullptr;  // why the split is off by default on a GPU that serves
};

// layout: probe_layouts (0: one 16-column tile, 1: the pair layout, -1: neither); family: gpu_family (8: M2 generation).
inline GpuSupport gpu_support(int layout, int family) {
  // M5: the generation the reference text comes from.
  if (layout == 0 && family == 10) return {nullptr, true};
  // An M3 or M4 with the M5's layout starts as it always has: a Mac node accepts an M3 or later. No such chip has been
  // measured; the one M4 Pro that was has the pair layout.
  if (layout == 0 && family == 9) return {nullptr, true};
  // M2: matches the reference on 11 of 11 prompts (400 greedy tokens each) without the split, on 9 or 10 with it.
  if (layout == 1 && family == 8) return {nullptr, false, "its greedy text matches the reference only without it"};
  // An M3 or M4 with the pair layout starts with the M2's kernels and default, untested: no full model has run on one.
  if (layout == 1 && family == 9) return {nullptr, false, "untested on M3 and M4"};
  if (layout < 0) return {"this GPU's matrix tile layout is unknown: not supported by Ragon's Metal engine", false};
  if (family == 7) return {"this GPU (Apple M1 generation) is not supported by Ragon's Metal engine", false};
  return {"this GPU's generation is untested: not supported by Ragon's Metal engine", false};
}

// The verify GEMV's kernel for a tile layout: the pair layout has its own variant of every gemv_tc kernel.
inline std::string gemv_tc_name(const std::string& kernel, int layout) { return layout == 1 ? kernel + "_pair" : kernel; }

}  // namespace ragon::metal
