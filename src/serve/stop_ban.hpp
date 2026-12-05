// `ignore_eos` (API §3): a request's output never holds the end-of-sequence token or <|im_end|>, so it runs to its token
// cap. It is a token constraint like structured output's (core/constraint.hpp), so every path that chooses a token
// (the first one, a plain step, a batch's host draw, a speculative chain or tree and its verify) skips the two ids
// before the choice, and a drafter's proposal of one is never accepted. A row is all ones but those two bits: 4,748
// words at a 151,936-id vocabulary. Header only, so tests/spec_tests.cpp runs it without a GPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/constraint.hpp"

namespace ragon::serve {

class StopBan final : public TokenConstraint {
 public:
  // `words`: the mask width every constraint of the engine shares (the vocabulary / 32, rounded up); `banned`: the
  // ids never chosen (a negative one, a token the tokenizer lacks, is skipped).
  StopBan(int words, const std::vector<int>& banned) : words_(words) {
    for (int id : banned)
      if (id >= 0 && id < words * 32) banned_.push_back(id);
  }
  int words() const override { return words_; }
  void fill(int32_t* mask) override {
    std::fill_n(mask, words_, int32_t(-1));
    for (int id : banned_) mask[id >> 5] &= ~int32_t(1u << (id & 31));
  }
  bool accept(int id) override { return std::find(banned_.begin(), banned_.end(), id) == banned_.end(); }
  void rollback(int) override {}  // no state: every row is the same mask
  bool terminated() const override { return false; }

 private:
  int words_;
  std::vector<int> banned_;
};

}  // namespace ragon::serve
