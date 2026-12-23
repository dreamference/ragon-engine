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
  // every layout probe_layouts returns with every family gpu_family can answer: these three serve, the rest is refused
  for (int layout : {-1, 0, 1})
    for (int family = 0; family <= 20; ++family) {
      const GpuSupport g = gpu_support(layout, family);
      const std::string who = "layout " + std::to_string(layout) + ", family " + std::to_string(family);
      const bool m5 = layout == 0 && family == 10, m3 = layout == 0 && family == 9, m2 = layout == 1 && family == 8;
      if (m5 || m3 || m2) {
        check(!g.refusal, who + " serves");
        check(g.ane == !m2, who + (m2 ? " starts with the Neural Engine split off" : " keeps the Neural Engine split on"));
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
