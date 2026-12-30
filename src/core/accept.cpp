#include "core/accept.hpp"

#include <algorithm>
#include <cmath>

namespace ragon {

Dist target_dist(const float* vals, const int* ids, int K, const SamplingParams& p) {
  const int k = (p.top_k > 0 && p.top_k < K) ? p.top_k : K;
  std::vector<double> probs(k);
  double sum = 0;
  for (int i = 0; i < k; ++i) sum += probs[i] = std::exp((double(vals[i]) - vals[0]) / p.temperature);
  for (double& pr : probs) pr /= sum;
  int keep = k;
  if (p.top_p < 1.f) {
    double cum = 0;
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      if (cum >= p.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  if (p.min_p > 0.f) {
    const double floor = probs[0] * p.min_p;
    int n = 0;
    while (n < keep && probs[n] >= floor) ++n;
    keep = std::max(n, 1);
  }
  double kept = 0;
  for (int i = 0; i < keep; ++i) kept += probs[i];
  Dist d(keep);
  for (int i = 0; i < keep; ++i) d[i] = {ids[i], probs[i] / kept};
  return d;
}

int draw(const Dist& d, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  const double u = uni(rng);
  double cum = 0;
  for (const auto& [t, pr] : d) {
    cum += pr;
    if (u < cum) return t;
  }
  return d.back().first;
}

}  // namespace ragon
