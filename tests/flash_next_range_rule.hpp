// How whole layers of the checkpoint are judged against the published code in float64, all of it built without the rounding of
// activations. float32 then stays within 2^-9 of a stream's rms, but for one event: two experts, or two key groups, whose
// values at the cutoff are so close that float32 takes the other one. Such a token is excused only when that is what
// happened: its values are finite, its own choice differs, and the two choices are a tie by the reference's own values. The
// kernel's do not count: a wrong one would vouch for the choice it caused. The reference keeps its router's values and not
// its key groups', so other key groups have no excuse.
// Host only, so the rules are tested without a GPU (flash_next_layer_tests.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "flash_next_ref.hpp"

namespace flash_next {

// The widest gap that is a tie, in shares of the token's largest value, 6e-5. The published float32 router is at most 5e-6
// from float64 in a layer alone, and the streams' own error grows by half along a chain; both values move, and four times
// that is for sums in another order. Under the streams' 2^-9 a third of all tokens would count as tied.
constexpr double kTie = 1.0 / 16384;
// Tokens of a layer that may choose otherwise: one in 15,000 does in the published float32.
constexpr size_t kTies = 2;

// A token that chose otherwise than the reference: the ids it took and left, and how far apart their values are.
struct Other {
  size_t token = 0;
  std::string kind;
  std::vector<int64_t> took, left;
  double gap = INFINITY;
  std::string text() const {
    const auto list = [](const std::vector<int64_t>& v) {
      std::string s;
      for (const int64_t i : v) s += (s.empty() ? "" : ",") + std::to_string(i);
      return s.empty() ? "none" : s;
    };
    char g[32];
    std::snprintf(g, sizeof g, "%.1e", gap);
    return "token " + std::to_string(token) + ", " + kind + " " + list(took) + " for " + list(left) + ", gap " + g;
  }
};

// `mine` and `want` in ascending order. share[id]: the reference's value less the lowest one it chose, in shares of the token's
// largest; empty when the reference has none. No tie: a choice of another size, an id without a finite value, and values
// that do not put `want` before the rest.
inline std::optional<Other> other(size_t token, const std::string& kind, const std::vector<int64_t>& mine, const std::vector<int64_t>& want,
                                  const std::vector<float>& share) {
  Other o{token, kind, {}, {}, INFINITY};
  std::set_difference(mine.begin(), mine.end(), want.begin(), want.end(), std::back_inserter(o.took));
  std::set_difference(want.begin(), want.end(), mine.begin(), mine.end(), std::back_inserter(o.left));
  if (o.took.empty() && o.left.empty()) return {};
  if (o.took.size() != o.left.size()) return o;
  double low = 0, high = 0;
  for (const auto* ids : {&o.took, &o.left})
    for (const int64_t i : *ids) {
      if (i < 0 || size_t(i) >= share.size()) return o;
      const double v = double(share[size_t(i)]);
      if (!std::isfinite(v) || (ids == &o.took ? v > 0 : v < 0)) return o;
      low = std::min(low, v), high = std::max(high, v);
    }
  o.gap = high - low;
  return o;
}

// What one layer did with every token.
struct LayerResult {
  std::vector<double> off;     // [T] the largest difference in shares of the stream's rms
  std::vector<Other> others;   // in the order of their tokens
  size_t strange = 0;          // values that are not finite
  size_t outside() const { return size_t(std::count_if(off.begin(), off.end(), [](double v) { return !(v <= kStreams); })); }
  size_t tokens(const std::string& kind) const { return size_t(std::count_if(others.begin(), others.end(), [&](const Other& o) { return o.kind == kind; })); }
};

// Why a layer run alone, from the reference's own streams, is not right; empty when it is. A choice moves its own token
// only, so a token outside the bound that chose as the reference did has no excuse.
inline std::vector<std::string> wrong_alone(const LayerResult& r) {
  std::vector<std::string> why;
  if (r.off.empty()) why.push_back("no token was compared");
  if (r.strange) why.push_back(std::to_string(r.strange) + " values are not finite");
  std::vector<size_t> tokens;
  for (const Other& o : r.others) {
    if (!(o.gap <= kTie)) why.push_back("not a tie: " + o.text());
    if (tokens.empty() || tokens.back() != o.token) tokens.push_back(o.token);
  }
  if (tokens.size() > kTies) why.push_back(std::to_string(tokens.size()) + " tokens chose otherwise, allowed " + std::to_string(kTies));
  for (size_t t = 0; t < r.off.size(); ++t)
    if (!std::isfinite(r.off[t])) why.push_back("token " + std::to_string(t) + " has no finite distance");
    else if (r.off[t] > kStreams && !std::binary_search(tokens.begin(), tokens.end(), t))
      why.push_back("token " + std::to_string(t) + " is off by " + std::to_string(r.off[t]) + " and chose as the reference did");
  return why;
}

// Layers one after the other. A token that chose otherwise moves every token after it, in that layer or the next ones, and
// none before it: so up to the first one, every token of every layer is held to the bound. The choice that ends these
// tokens must be a tie itself, or a fault could end them early and hide behind it.
struct ChainResult {
  std::vector<std::string> why;  // empty: right
  size_t before = 0;             // tokens before the first other choice, to the last layer
  double worst = 0;              // of them, after the last layer
  std::vector<std::pair<size_t, Other>> ends;  // each layer and choice that made them fewer
};
inline ChainResult judge_chain(const std::vector<LayerResult>& layers, uint32_t first = 0) {
  ChainResult c;
  if (layers.empty() || layers[0].off.empty()) return c.why.push_back("no token was compared"), c;
  c.before = layers[0].off.size();
  for (size_t i = 0; i < layers.size(); ++i) {
    const LayerResult& r = layers[i];
    const std::string at = "layer " + std::to_string(first + i) + ": ";
    if (r.strange) c.why.push_back(at + std::to_string(r.strange) + " values are not finite");
    if (r.off.size() != layers[0].off.size()) return c.why.push_back(at + "other tokens"), c;
    size_t next = c.before;
    for (const Other& o : r.others) {
      if (o.token >= c.before) continue;  // behind an earlier one
      if (!(o.gap <= kTie)) c.why.push_back(at + "not a tie: " + o.text());
      c.ends.emplace_back(first + i, o);
      next = std::min(next, o.token);
    }
    c.before = next, c.worst = 0;
    for (size_t t = 0; t < c.before; ++t) c.worst = std::max(c.worst, std::isnan(r.off[t]) ? INFINITY : r.off[t]);
    if (!(c.worst <= kStreams)) c.why.push_back(at + "a token before every other choice is off by " + std::to_string(c.worst));
  }
  if (!c.before) c.why.push_back("no token is left before the first other choice: nothing holds the last layer's streams");
  return c;
}

}  // namespace flash_next
