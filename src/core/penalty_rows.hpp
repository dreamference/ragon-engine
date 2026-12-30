// The accept rules for a request with a presence or repetition penalty. Host only, so tests/spec_tests.cpp runs them.
//
// A penalty depends on every token written, so the device's top K of a row's raw logits may miss the token the penalties
// lift. Each row is therefore judged from all its logits by the plain sampler's own selection (top_logits), after the
// output the plain path would have there: what is committed, the anchor, and the drafts between the anchor and the row.
// A row is about 1 MB, so it is read only when the accept rule reaches it, about 5 of a step's 8 to 16.
#pragma once

#include <functional>
#include <numeric>
#include <random>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "core/accept.hpp"
#include "core/sampling.hpp"
#include "core/tree.hpp"

namespace ragon {

struct PenaltyRows {
  const SamplingParams& p;
  std::vector<int> output;          // the request's committed output, then the anchor
  const std::vector<int>& token;    // per row: the anchor, then the drafts
  const DraftTree* tree = nullptr;  // the rows' parents; null: a chain, row r after row r - 1
  int cut = 0;                      // a chain's drafts that may be accepted
  const int32_t* masks = nullptr;   // structured output: a mask of `words` words per row; null: none
  int words = 0;
  std::function<std::span<const float>(int)> logits;  // row r's raw logits, valid until the next call

  int parent(int r) const { return tree ? tree->parent[r] : r - 1; }
  TopLogits top(int r) const {
    std::vector<int> seen = output;
    for (int u = r; u > 0; u = parent(u)) seen.push_back(token[u]);
    return top_logits(logits(r), p, seen, masks ? masks + size_t(r) * words : nullptr);
  }
  Dist dist(int r) const {
    const TopLogits t = top(r);
    return target_dist(t.vals.data(), t.ids.data(), static_cast<int>(t.ids.size()), p);
  }
};

// Returns the accepted rows (the anchor's first; a chain's are 0, 1, ..) and the token after them. q: accept_sampled's.
inline std::pair<std::vector<int>, int> accept_penalized(const PenaltyRows& rows,
                                                         const std::function<double(int, int)>& q, std::mt19937_64& rng) {
  const bool greedy = rows.p.temperature <= 0.f;
  const auto argmax = [&](int r) { return rows.top(r).ids[0]; };
  const auto dist = [&](int r) { return rows.dist(r); };
  int next = 0;
  if (rows.tree) {
    std::vector<int> path =
        greedy ? accept_tree_greedy_rows(*rows.tree, argmax, next) : accept_tree_sampled_rows(*rows.tree, dist, q, rng, next);
    return {std::move(path), next};
  }
  int accepted = 0;
  if (greedy) {
    while (next = argmax(accepted), accepted < rows.cut && rows.token[accepted + 1] == next) ++accepted;
  } else {
    const std::vector<int> drafts(rows.token.begin() + 1, rows.token.begin() + 1 + rows.cut);
    std::tie(accepted, next) = accept_sampled_rows(dist, drafts, q, rng);
  }
  std::vector<int> path(accepted + 1);
  std::iota(path.begin(), path.end(), 0);
  return {std::move(path), next};
}

}  // namespace ragon
