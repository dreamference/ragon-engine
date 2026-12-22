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
  check(!gpu_support(1, 8).refusal, "the pair layout on family 8 (M2) serves");
  check(!gpu_support(1, 8).ane, "family 8 starts with the Neural Engine split off");
  for (int family : {0, 7, 9, 10, 11}) {
    const char* r = gpu_support(1, family).refusal;
    check(r && std::string(r).find("is not supported by Ragon's Metal engine") != std::string::npos,
          "the pair layout on family " + std::to_string(family) + " is refused in plain words");
  }
  for (int family : {0, 7, 8, 9, 10, 11}) {
    const char* r = gpu_support(-1, family).refusal;
    check(r && std::string(r).find("layout is unknown") != std::string::npos,
          "an unknown layout on family " + std::to_string(family) + " is refused");
  }
  for (int family : {9, 10, 11}) {
    check(!gpu_support(0, family).refusal, "layout 0 on family " + std::to_string(family) + " serves");
    check(gpu_support(0, family).ane, "layout 0 on family " + std::to_string(family) + " keeps the Neural Engine split on");
  }
  if (fails) return 1;
  std::printf("metal gpu support tests: all passed\n");
  return 0;
}
