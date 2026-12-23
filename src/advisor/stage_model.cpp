#include "advisor/stage_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ragon::advisor {

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

uint64_t digest_of(const float* l, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(l[i])) {
      throw std::domain_error("logit " + std::to_string(i) + " is " + std::to_string(l[i]) + ": no greedy pick");
    }
  }
  return fnv1a(l, n * sizeof(float));
}

Pick pick_of(const float* l, size_t n) {
  if (n == 0) throw std::invalid_argument("pick of an empty logit row");
  const uint64_t digest = digest_of(l, n);
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    if (l[i] > l[best]) best = i;
  }
  float second = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (i != best) second = std::max(second, l[i]);
  }
  return {uint32_t(best), l[best] - second, digest};
}

}  // namespace ragon::advisor
