// Exact acceptance for speculative sampling (the standard rejection rule), on the host.
#pragma once

#include <functional>
#include <random>
#include <utility>
#include <vector>

#include "core/sampling.hpp"

namespace ragon {

using Dist = std::vector<std::pair<int, double>>;  // (token, probability), probabilities summing to 1

// One verify's chain: P[i] is the target's distribution after row i (i = 0 .. E: row 0 is the anchor's),
// drafts[i] the token drafted for position i + 1, and q(i, t) the draft's probability of token t there.
// Draft i is accepted with probability min(1, P[i](d) / q(i, d)); on the first rejection the next token
// is drawn from max(0, P[i] - q(i, .)) normalized; if every draft is accepted it is drawn from P[E].
// P is asked for a row only once every draft before it is accepted. Returns (accepted drafts, next token). The emitted tokens are distributed exactly as sampling from
// P directly would give.
std::pair<int, int> accept_sampled(const std::function<Dist(int)>& P, const std::vector<int>& drafts,
                                   const std::function<double(int, int)>& q, std::mt19937_64& rng);
inline std::pair<int, int> accept_sampled(const std::vector<Dist>& P, const std::vector<int>& drafts,
                                          const std::function<double(int, int)>& q, std::mt19937_64& rng) {
  return accept_sampled([&](int i) { return P[i]; }, drafts, q, rng);
}

// The target's sampling distribution for one row from its top-K logits (sorted, descending): the chain
// of sample_topk (temperature, top-k, top-p, min-p), as (token, probability) pairs.
Dist target_dist(const float* vals, const int* ids, int K, const SamplingParams& p);

// Draws from a distribution (the last token if rounding leaves u above the total).
int draw(const Dist& d, std::mt19937_64& rng);

}  // namespace ragon
