// The routing step of one layer, repeated on the host from the rows the router received and the pack file's own gate and
// bias. It shares no code with the step it checks, and a difference upstream of the router cannot reach it.
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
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

// Every step has a single right result, so it is repeated from the pack file and the row, not bounded:
// - The logit is a sum over the columns in ascending order, then one product with the row's scale. F32 addition and
//   multiplication round correctly everywhere, also near the underflow, and a BF16 value times an I8 weight has 16
//   significant bits, so a fused step gives the same number.
// - The score takes e^-x in double and rounds it to F32. The rest is correctly rounded F32. e^-x above F32 is infinity
//   and gives 0, below F32 it is 0 and gives 1. Double exp is documented at 1 ulp on every backend, so two of them
//   differ by at most 2. For each of the 4,278,190,080 finite logits, 4 ulp either way leave the score as it is.
// - The choice adds the bias in F32 and takes the best, a tie to the lower expert.
// So no score and no choice is excused, however close the cutoff.
class RouterCheck {
 public:
  int wrong_scores = 0;  // tokens with a logit or a score that this one's inputs do not give
  int wrong_picks = 0;   // tokens with other experts than the derived scores and the pack's bias give

  RouterCheck() = default;
  RouterCheck(const PackedHalf& half, const std::string& mlp, int chosen) : chosen_(chosen) {
    const auto& shape = half.tensors.at(mlp + "gate.weight").shape;
    experts_ = int(shape.at(0)), width_ = int(shape.at(1));
    const auto gate = pack_values<int8_t>(half, mlp + "gate.weight");
    scale_ = pack_values<float>(half, mlp + "gate.weight.ragon_row_scale");
    bias_ = pack_values<float>(half, mlp + "gate.e_score_correction_bias");
    // By column, so that all experts of one input value are neighbours.
    gate_.resize(gate.size());
    for (int e = 0; e < experts_; ++e)
      for (int k = 0; k < width_; ++k) gate_[size_t(k) * experts_ + e] = gate[size_t(e) * width_ + k];
  }
  static size_t host_bytes(size_t experts, size_t width) { return experts * width * (sizeof(float) + 1); }
  int experts() const { return experts_; }
  bool passes() const { return !wrong_scores && !wrong_picks; }

  // One token: its row, its logits, its scores before the bias, its picks in ascending order.
  void token(const Bf* x, const float* logits, const float* scores, const int* picks) {
    sum_.assign(experts_, 0);
    for (int k = 0; k < width_; ++k) {
      const float v = real(x[k]);
      const float* column = gate_.data() + size_t(k) * experts_;
      for (int e = 0; e < experts_; ++e) sum_[e] += v * column[e];
    }
    bool right = true;
    derived_.resize(experts_);
    for (int e = 0; e < experts_; ++e) {
      const float logit = sum_[e] * scale_[e], score = 1.f / (1.f + float(std::exp(-double(logit))));
      right = right && std::isfinite(logit) && logits[e] == logit && scores[e] == score;
      derived_[e] = score + bias_[e];
    }
    wrong_scores += !right;
    const auto want = best(derived_);
    wrong_picks += want.empty() || !std::equal(want.begin(), want.end(), picks);
  }

 private:
  // The experts of the highest sums in ascending order, or none when a sum is not a number.
  std::vector<int> best(const std::vector<float>& sums) const {
    if (std::any_of(sums.begin(), sums.end(), [](float v) { return std::isnan(v); })) return {};
    std::vector<int> order(experts_);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + chosen_, order.end(),
                      [&](int a, int b) { return sums[a] != sums[b] ? sums[a] > sums[b] : a < b; });
    order.resize(chosen_);
    std::sort(order.begin(), order.end());
    return order;
  }

  int experts_ = 0, width_ = 0, chosen_ = 0;
  std::vector<float> gate_, scale_, bias_, sum_, derived_;
};
}  // namespace ragon::advisor::packed
