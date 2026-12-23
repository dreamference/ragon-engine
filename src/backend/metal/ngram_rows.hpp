// Which rows of Qwen3.8-Flash-Next's n-gram table a token looks up: 16 rows of 160 values, 8 for its pair with the
// token before it and 8 for its triple. Host arithmetic; the table stays in its files (TableWindows).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ragon::metal {

class NgramRows {
 public:
  static constexpr int kHeads = 16, kGram = 3;

  // `multipliers` are the checkpoint's layer_multipliers, `eos` its end-of-text token.
  NgramRows(const int64_t* multipliers, int64_t eos) : eos_(eos), before_{eos, eos} {
    for (int i = 0; i < kGram; ++i) multipliers_[i] = uint64_t(multipliers[i]);
    // Head h's rows are its own range of the table, as long as the h-th prime from 20,000,000 on.
    uint64_t prime = 20000000 - 1, at = 0;
    for (int h = 0; h < kHeads; ++h) {
      do ++prime;
      while (!is_prime(prime));
      sizes_[h] = prime, starts_[h] = at, at += prime;
    }
  }

  // Writes kHeads row numbers a token and keeps the last two tokens for the next call.
  void next(const int64_t* tokens, size_t n, uint64_t* rows) {
    for (size_t t = 0; t < n; ++t) {
      // An n-gram never reaches back over an end-of-text token: from it on, the older tokens count as end-of-text.
      const int64_t one = before_[1], two = one == eos_ ? eos_ : before_[0];
      const uint64_t pair = uint64_t(tokens[t]) * multipliers_[0] ^ uint64_t(one) * multipliers_[1];
      const uint64_t triple = pair ^ uint64_t(two) * multipliers_[2];
      for (int h = 0; h < kHeads; ++h) rows[t * kHeads + h] = starts_[h] + (h < kHeads / 2 ? pair : triple) % sizes_[h];
      before_ = {before_[1], tokens[t]};
    }
  }

 private:
  static bool is_prime(uint64_t v) {
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
      if (v % d == 0) return false;
    return v > 1;
  }

  int64_t eos_;
  std::array<int64_t, 2> before_;  // the session's last two tokens, oldest first
  std::array<uint64_t, kGram> multipliers_{};
  std::array<uint64_t, kHeads> sizes_{}, starts_{};
};

}  // namespace ragon::metal
