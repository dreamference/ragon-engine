// Quick check of which Apple GPUs the Metal engine serves on and with which defaults: no GPU, no model weights.
#include <cstdio>
#include <string>

#include "backend/metal/gpu_support.hpp"

using namespace ragon::metal;

int main() {
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    if (!c) {
      std::printf("FAIL %s\n", what.c_str());
      ++fails;
    }
  };
  // every layout probe_layouts returns with every family gpu_family can answer: only the listed pairs serve
  for (int layout : {-1, 0, 1})
    for (int family = 0; family <= 20; ++family) {
      const GpuSupport g = gpu_support(layout, family);
      const std::string who = "layout " + std::to_string(layout) + ", family " + std::to_string(family);
      const bool single_tile = layout == 0 && (family == 9 || family == 10);
      const bool pair_tile = layout == 1 && (family == 8 || family == 9);
      if (single_tile || pair_tile) {
        check(!g.refusal, who + " serves");
        check(g.ane == single_tile, who + " has the expected Neural Engine default");
        // the start's note gives the M2's measured reason to the M2 only
        const std::string why = g.ane_off ? g.ane_off : "";
        check(why == (single_tile ? "" : family == 8 ? "its greedy text matches the reference only without it" : "it has the M2's tile layout"),
              who + " says why the split is off");
        check(why.find("untested") == std::string::npos, who + " is supported, so its text does not call it untested");
      } else {
        check(g.refusal && std::string(g.refusal).find("not supported by Ragon's Metal engine") != std::string::npos,
              who + " is refused in plain words");
        check(!g.ane, who + " has no Neural Engine split");
      }
    }
  if (fails) return 1;
  std::printf("metal gpu support tests: all passed\n");
  return 0;
}
