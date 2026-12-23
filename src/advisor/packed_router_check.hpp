// The routing step of one layer, repeated on the host from the rows the router received and the pack file's own gate and
// bias. It shares no code with the step it checks, and a difference upstream of the router cannot reach it.
#pragma once
#include <algorithm>
#include <cfloat>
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

// Every step but one has a single right result, so it is repeated, not bounded:
// - The logit is a sum over the columns in ascending order, then one product with the row's scale. F32 addition and
//   multiplication round correctly everywhere, also near the underflow, and a BF16 value times an I8 weight has 16
//   significant bits, so a fused step gives the same number.
// - The choice adds the bias to the router's own scores in F32 and takes the best, a tie to the lower expert. So no two
//   experts are ever too close to call.
// Only expf in the score differs between backends. The largest documented error is 3 ulp (2 for CUDA, 1 for glibc). A
// fused addition may skip its last rounding, so it gets 4.
class RouterCheck {
 public:
  int wrong_scores = 0;  // tokens with a logit other than this one, or a score that expf's error cannot give
  int wrong_picks = 0;   // tokens with other experts than the router's scores and the pack's bias give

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
    for (int e = 0; e < experts_; ++e) {
      const float logit = sum_[e] * scale_[e];
      // e^0 is exact. The rest of the score falls with e^-x, so the two ends of its error give the two ends of the score.
      const double power = std::exp(-double(logit)), error = logit == 0 ? 0 : 4 * (FLT_EPSILON * power + FLT_TRUE_MIN);
      const float low = 1.f / (1.f + float(power + error)), high = 1.f / (1.f + float(std::max(0., power - error)));
      right = right && logits[e] == logit && scores[e] >= low && scores[e] <= high;  // a NaN fails
    }
    wrong_scores += !right;

    order_.resize(experts_);
    std::iota(order_.begin(), order_.end(), 0);
    for (int e = 0; e < experts_; ++e) sum_[e] = scores[e] + bias_[e];
    if (std::any_of(sum_.begin(), sum_.end(), [](float v) { return std::isnan(v); })) {
      ++wrong_picks;
      return;
    }
    std::partial_sort(order_.begin(), order_.begin() + chosen_, order_.end(),
                      [&](int a, int b) { return sum_[a] != sum_[b] ? sum_[a] > sum_[b] : a < b; });
    std::sort(order_.begin(), order_.begin() + chosen_);
    wrong_picks += !std::equal(picks, picks + chosen_, order_.begin());
  }

 private:
  int experts_ = 0, width_ = 0, chosen_ = 0;
  std::vector<float> gate_, scale_, bias_, sum_;
  std::vector<int> order_;
};
}  // namespace ragon::advisor::packed
