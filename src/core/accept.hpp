// Exact acceptance for speculative sampling (the standard rejection rule), on the host.
#pragma once

#include <algorithm>
#include <functional>
#include <random>
#include <utility>
#include <vector>

#include "core/sampling.hpp"

namespace ragon {

using Dist = std::vector<std::pair<int, double>>;  // (token, probability), probabilities summing to 1

// The target's sampling distribution for one row from its top-K logits (sorted, descending): the chain
// of sample_topk (temperature, top-k, top-p, min-p), as (token, probability) pairs.
Dist target_dist(const float* vals, const int* ids, int K, const SamplingParams& p);

// The token of a row that allows none (the device's top-K filler). Such a row's distribution is empty: the accept rules
// end at it, with this token and without a draw.
constexpr int kNoToken = 0x7fffffff;

// Draws from a distribution (the last token if rounding leaves u above the total).
int draw(const Dist& d, std::mt19937_64& rng);

// One verify's chain: P[i] is the target's distribution after row i (i = 0 .. E: row 0 is the anchor's),
// drafts[i] the token drafted for position i + 1, and q(i, t) the draft's probability of token t there.
// Draft i is accepted with probability min(1, P[i](d) / q(i, d)); on the first rejection the next token
// is drawn from max(0, P[i] - q(i, .)) normalized; if every draft is accepted it is drawn from P[E].
// Returns (accepted drafts, next token). The emitted tokens are distributed exactly as sampling from P directly would give.
//
// P(i) is asked for row i only once every draft before it is accepted. It returns a reference to a row that is there, or
// the row itself when it is made on being reached, which then lives for that step: a row that is there is never copied.
template <class Rows>
std::pair<int, int> accept_sampled_rows(const Rows& P, const std::vector<int>& drafts,
                                        const std::function<double(int, int)>& q, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  const int E = static_cast<int>(drafts.size());
  for (int i = 0; i < E; ++i) {
    const int tok = drafts[i];
    const auto& row = P(i);
    if (row.empty()) return {i, kNoToken};
    double pd = 0;
    for (const auto& [t, pr] : row)
      if (t == tok) pd = pr;
    const double qd = q(i, tok);
    if (uni(rng) * qd < pd) continue;  // accepted with probability min(1, p / q)
    Dist R;
    double total = 0;
    for (const auto& [t, pr] : row) {
      const double r = std::max(0.0, pr - q(i, t));
      if (r > 0) {
        R.push_back({t, r});
        total += r;
      }
    }
    if (total <= 0) return {i, draw(row, rng)};
    for (auto& [t, r] : R) r /= total;
    return {i, draw(R, rng)};
  }
  const auto& row = P(E);
  return {E, row.empty() ? kNoToken : draw(row, rng)};
}
inline std::pair<int, int> accept_sampled(const std::vector<Dist>& P, const std::vector<int>& drafts,
                                          const std::function<double(int, int)>& q, std::mt19937_64& rng) {
  return accept_sampled_rows([&](int i) -> const Dist& { return P[i]; }, drafts, q, rng);
}

}  // namespace ragon
