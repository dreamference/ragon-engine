// The routing step of one layer, repeated on the host in F64 from the rows the router received and the pack file's own
// gate and bias. It shares no code with the step it checks, and a difference upstream of the router cannot reach it.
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

class RouterCheck {
 public:
  int wrong_scores = 0;  // tokens with a logit further from F64 than its rounding can take it
  int wrong_picks = 0;   // tokens with another expert set that no tie at the cutoff explains
  int tied = 0;          // tokens whose other expert set such a tie does explain
  double worst = 0;      // the largest logit error, as a part of its bound

  RouterCheck() = default;
  RouterCheck(const PackedHalf& half, const std::string& mlp, int chosen) : chosen_(chosen) {
    const auto& shape = half.tensors.at(mlp + "gate.weight").shape;
    experts_ = int(shape.at(0)), width_ = int(shape.at(1));
    const auto gate = pack_values<int8_t>(half, mlp + "gate.weight");
    const auto scale = pack_values<float>(half, mlp + "gate.weight.ragon_row_scale");
    const auto bias = pack_values<float>(half, mlp + "gate.e_score_correction_bias");
    scale_.assign(scale.begin(), scale.end());
    bias_.assign(bias.begin(), bias.end());
    // By column, so that all experts of one input value are neighbours.
    gate_.resize(gate.size());
    for (int e = 0; e < experts_; ++e)
      for (int k = 0; k < width_; ++k) gate_[size_t(k) * experts_ + e] = gate[size_t(e) * width_ + k];
  }
  static size_t host_bytes(size_t experts, size_t width) { return experts * width * (sizeof(double) + 1); }
  int experts() const { return experts_; }
  bool passes() const { return !wrong_scores && !wrong_picks; }

  // One token: its row, its logits, its picks in ascending order.
  //
  // How far F32 can move a logit follows from the row and the gate alone. A BF16 value times an I8 weight has 16
  // significant bits, so every product is exact and only the additions round: after each, the error grows by at most
  // u = 2^-24 of the partial sum. The row scale rounds once more. The score's slope is at most s(1 - s)e^d over a
  // distance d, where d also holds 8 ulp for the backend's expf, and 8u covers the additions and the division.
  void token(const Bf* x, const float* logits, const int* picks) {
    constexpr double u = 0x1.00002p-24;  // a little above 2^-24: F64's own rounding
    sum_.assign(experts_, 0), error_.assign(experts_, 0), value_.resize(experts_), bound_.resize(experts_);
    for (int k = 0; k < width_; ++k) {
      const double v = real(x[k]);
      const double* column = gate_.data() + size_t(k) * experts_;
      for (int e = 0; e < experts_; ++e) {
        sum_[e] += v * column[e];
        error_[e] += u * (std::fabs(sum_[e]) + error_[e]);
      }
    }
    bool scores = true;
    for (int e = 0; e < experts_; ++e) {
      const double logit = sum_[e] * scale_[e];
      const double moved = scale_[e] * (error_[e] + u * (std::fabs(sum_[e]) + error_[e]));
      const double off = std::fabs(logits[e] - logit);
      scores = scores && off <= moved;  // a NaN fails
      if (off > 0) worst = std::max(worst, moved > 0 ? off / moved : INFINITY);
      const double s = 1 / (1 + std::exp(-logit)), d = moved + 0x1p-20;
      value_[e] = s + bias_[e];
      bound_[e] = s * (1 - s) * d * std::exp(d) + 8 * u * (1 + std::fabs(bias_[e]));
    }
    wrong_scores += !scores;

    // The best experts by the F64 scores; a tie goes to the lower one.
    order_.resize(experts_);
    std::iota(order_.begin(), order_.end(), 0);
    std::partial_sort(order_.begin(), order_.begin() + chosen_, order_.end(),
                      [&](int a, int b) { return value_[a] != value_[b] ? value_[a] > value_[b] : a < b; });
    std::sort(order_.begin(), order_.begin() + chosen_);
    if (std::equal(picks, picks + chosen_, order_.begin())) return;
    bool explained = picks[0] >= 0 && picks[chosen_ - 1] < experts_;
    for (int i = 1; i < chosen_; ++i) explained = explained && picks[i - 1] < picks[i];
    for (int i = 0; explained && i < chosen_; ++i) {
      const int in = picks[i];
      if (std::binary_search(order_.begin(), order_.begin() + chosen_, in)) continue;
      for (int j = 0; j < chosen_; ++j) {
        const int out = order_[j];
        if (std::binary_search(picks, picks + chosen_, out)) continue;
        explained = explained && value_[out] - value_[in] <= bound_[out] + bound_[in];
      }
    }
    ++(explained ? tied : wrong_picks);
  }

 private:
  int experts_ = 0, width_ = 0, chosen_ = 0;
  std::vector<double> gate_, scale_, bias_, sum_, error_, value_, bound_;
  std::vector<int> order_;
};
}  // namespace ragon::advisor::packed
