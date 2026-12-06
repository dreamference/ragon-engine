// Quick check of the Metal projection format choice: no GPU, no model weights.
#include <cstdio>
#include <cstring>

#include "backend/metal/projection.hpp"

using namespace ragon::metal;

int main() {
  int fails = 0;
  auto check = [&](bool c, const char* what) {
    if (!c) {
      std::printf("FAIL %s\n", what);
      ++fails;
    }
  };
  check(projection(nullptr) == Proj::kQ4, "unset -> q4 (the Mac default)");
  check(projection("q4") == Proj::kQ4, "q4 -> q4");
  check(projection("fp8") == Proj::kFp8, "fp8 stays selectable");
  check(projection("") == Proj::kUnknown && projection("FP8") == Proj::kUnknown && projection("nvfp4") == Proj::kUnknown, "other values are refused");
  check(std::strcmp(projection_name(projection(nullptr)), "q4") == 0, "the start-up line names q4");
  if (fails) return 1;
  std::printf("metal projection tests: all passed\n");
  return 0;
}
