// The routing step of one layer, repeated on the host from the rows the router received and the pack file's own gate and
// bias. It shares no code with the step it checks, and a difference upstream of the router cannot reach it.
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "advisor/packed_half.hpp"
#include "advisor/packed_ops.hpp"

namespace ragon::advisor::packed {
// The bytes of one tensor as the pack file holds them, not as the device does.
template <class T>
std::vector<T> pack_values(const PackedHalf& half, const std::string& name) {
  const auto& t = half.tensors.at(name);
  std::vector<T> values(t.bytes / sizeof(T));
  std::ifstream in(t.shard, std::ios::binary);
  if (values.size() * sizeof(T) != t.bytes ||
      !in.seekg(std::streamoff(t.file_offset)).read(reinterpret_cast<char*>(values.data()), std::streamsize(t.bytes)))
    throw std::runtime_error("cannot read " + name);
  return values;
}

// The `count` highest of `n` values: their indices in ascending order, a tie to the lower index. No answer when a value
// is not finite, which is not the empty list that no values give. `margin` receives how far the last chosen one is above the best one left out.
template <class T>
std::optional<std::vector<int>> best_of(const T* values, int n, int count, double* margin = nullptr) {
  if (!std::all_of(values, values + n, [](T v) { return std::isfinite(v); })) return std::nullopt;
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + std::min(count + 1, n), order.end(),
                    [&](int a, int b) { return values[a] != values[b] ? values[a] > values[b] : a < b; });
  if (margin) *margin = count < n ? double(values[order[count - 1]]) - values[order[count]] : INFINITY;
  order.resize(count);
  std::sort(order.begin(), order.end());
  return order;
}

// The definition is the model reference's (tests/glm53/ref_layers.py, router): the gate cast to F32, then the logits, the
// sigmoid and the bias in F64, the best sums, a tie to the lower expert. `gives` holds this derivation against the picks
// the reference itself recorded, so an error made both here and in the step is found too.
// - A logit may be off by the bound of its F64 sum, whatever the order: columns * 2^-53 of the sum of the magnitudes.
// - A score may be off by 2^-50 of itself. Double exp is documented at 1 ulp, the addition and the division add half an
//   ulp each, and there are two such errors, the device's and the host's.
// - A pick has no allowance. Rounding can turn it only when two sums at the cutoff agree to about 15 digits. Such a token
//   is a miss like any other, and least_margin says how close the closest cutoff was.
class RouterCheck {
 public:
  int wrong_scores = 0;  // tokens with a logit or a score that this one's inputs do not give
  int wrong_picks = 0;   // tokens with other experts than the derived scores and the pack's bias give
  double least_margin = INFINITY;

  RouterCheck() = default;
  RouterCheck(const PackedHalf& half, const std::string& mlp, int chosen) : chosen_(chosen) {
    const auto& shape = half.tensors.at(mlp + "gate.weight").shape;
    experts_ = int(shape.at(0)), width_ = int(shape.at(1));
    const auto gate = pack_values<int8_t>(half, mlp + "gate.weight");
    const auto scale = pack_values<float>(half, mlp + "gate.weight.ragon_row_scale");
    bias_ = pack_values<float>(half, mlp + "gate.e_score_correction_bias");
    // By column, so that all experts of one input value are neighbours.
    gate_.resize(gate.size());
    largest_.assign(width_, 0);
    for (int e = 0; e < experts_; ++e)
      for (int k = 0; k < width_; ++k) {
        const float weight = gate[size_t(e) * width_ + k] * scale[e];
        gate_[size_t(k) * experts_ + e] = weight;
        largest_[k] = std::max(largest_[k], std::fabs(weight));
      }
  }
  static size_t host_bytes(size_t experts, size_t width) { return experts * width * (sizeof(float) + 1); }
  int experts() const { return experts_; }
  bool passes() const { return !wrong_scores && !wrong_picks; }

  // A comparison with a value that is not finite is false, so such a logit is a miss.
  // One token: its row, its logits, its scores before the bias, its picks in ascending order.
  void token(const Bf* x, const double* logits, const double* scores, const int* picks) {
    const auto want = derive(x);
    bool right = true;
    for (int e = 0; e < experts_; ++e) {
      const double score = sigmoid(logits[e]);
      right = right && std::fabs(logits[e] - sums_[e]) <= allowed_ &&
              std::fabs(scores[e] - score) <= 0x1p-50 * score + std::numeric_limits<double>::min();
    }
    wrong_scores += !right;
    wrong_picks += !want || !std::equal(want->begin(), want->end(), picks);
    if (want) least_margin = std::min(least_margin, margin_);
  }
  // Whether this derivation gives the reference's picks from the reference's row.
  bool gives(const Bf* x, const uint16_t* picks) {
    const auto want = derive(x);
    return want && std::equal(want->begin(), want->end(), picks);
  }

 private:
  static double sigmoid(double x) { return 1. / (1. + std::exp(-x)); }
  std::optional<std::vector<int>> derive(const Bf* x) {
    sums_.assign(experts_, 0);
    double size = 0;
    for (int k = 0; k < width_; ++k) {
      const double v = real(x[k]);
      const float* column = gate_.data() + size_t(k) * experts_;
      for (int e = 0; e < experts_; ++e) sums_[e] += v * column[e];
      size += std::fabs(v) * largest_[k];
    }
    allowed_ = width_ * 0x1p-53 * size;
    choice_.resize(experts_);
    for (int e = 0; e < experts_; ++e) choice_[e] = sigmoid(sums_[e]) + bias_[e];
    return best_of(choice_.data(), experts_, chosen_, &margin_);
  }

  int experts_ = 0, width_ = 0, chosen_ = 0;
  std::vector<float> gate_, bias_, largest_;
  std::vector<double> sums_, choice_;
  double allowed_ = 0, margin_ = INFINITY;
};
}  // namespace ragon::advisor::packed
