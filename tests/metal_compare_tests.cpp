// Quick check of the Metal kernel tests' own judgement (metal_compare.hpp): no GPU, no model weights.
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "metal_compare.hpp"

using namespace ragon::metal;

int main() {
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    if (!c) {
      std::printf("FAIL %s\n", what.c_str());
      ++fails;
    }
  };
  const size_t n = 9 * 200;  // rows x columns of one verify GEMV check
  std::vector<double> ref(n);
  for (size_t i = 0; i < n; ++i) ref[i] = std::sin(double(i)) * 3900.0;
  const std::vector<float> good(ref.begin(), ref.end());
  auto accepted = [&](const std::vector<float>& got) { return deviation(ref.data(), got.data(), n).within(1e-3); };

  check(accepted(good), "the reference rounded to float is accepted");
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (const float bad : {nan, inf, -inf}) {
    const std::string name = std::to_string(bad);
    check(!accepted(std::vector<float>(n, bad)), "an output of nothing but " + name + " is refused");
    for (const size_t at : {size_t(0), n / 2, n - 1}) {
      std::vector<float> one = good;
      one[at] = bad;
      check(!accepted(one), "one " + name + " at " + std::to_string(at) + " is refused");
    }
  }
  std::vector<float> off = good;
  off[n / 2] += 8.0f;  // 2e-3 of the largest
  check(!accepted(off), "a finite value outside the bound is refused");
  std::vector<double> bad_ref = ref;
  bad_ref[1] = double(inf);
  check(!deviation(bad_ref.data(), good.data(), n).within(1e-3), "a reference that is not finite is refused");
  if (fails) return 1;
  std::printf("metal compare tests: all passed\n");
  return 0;
}
