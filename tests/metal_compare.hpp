// How the Metal kernel tests judge a kernel's output against a reference, as plain C++ so that
// tests/metal_compare_tests.cpp checks the judgement itself without a GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace ragon::metal {

struct Deviation {
  double most;     // the largest |got - ref|; infinite as soon as one value on either side is not finite
  double largest;  // the largest finite |ref|
  bool within(double rel) const { return std::isfinite(most) && most <= rel * largest; }
};

// Rule: a value that is not finite is a failure, never skipped. std::max(d, NaN) keeps d, so without the test an
// output of nothing but NaN reads as a difference of 0.
template <class Ref, class Got>
Deviation deviation(const Ref* ref, const Got* got, size_t n) {
  Deviation v{0, 0};
  for (size_t i = 0; i < n; ++i) {
    const double r = double(ref[i]), g = double(got[i]);
    v.most = std::max(v.most, std::isfinite(r) && std::isfinite(g) ? std::fabs(g - r) : std::numeric_limits<double>::infinity());
    if (std::isfinite(r)) v.largest = std::max(v.largest, std::fabs(r));
  }
  return v;
}

}  // namespace ragon::metal
