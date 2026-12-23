// `thinking_token_budget` (API §3): a request's thinking span holds at most that many tokens before `</think>`, which
// is then the only token allowed. It is a token constraint like structured output's (core/constraint.hpp), so every
// path that chooses a token follows it: the first one, a plain step, a batch's host draw, a speculative chain, lookup
// or tree and its verify. Up to the budget every row is all ones, so the model may end its thinking earlier by itself.
// After `</think>` the request's own constraint (structured output) holds, and without one this constraint has ended:
// the engine then chooses as for a request without any. Header only, so tests/spec_tests.cpp runs it without a GPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

#include "core/constraint.hpp"

namespace ragon::serve {

class ThinkingBudget final : public TokenConstraint {
 public:
  // `words`: the mask width every constraint of the engine shares; `answer`: what holds after `</think>`, or null.
  ThinkingBudget(int words, int budget, int think_end, std::shared_ptr<TokenConstraint> answer)
      : words_(words), budget_(budget), think_end_(think_end), answer_(std::move(answer)) {}
  int words() const override { return words_; }
  void fill(int32_t* mask) override {
    if (ended_) {
      if (answer_) answer_->fill(mask);
      else std::fill_n(mask, words_, int32_t(-1));
      return;
    }
    std::fill_n(mask, words_, thought_ < budget_ ? int32_t(-1) : int32_t(0));
    mask[think_end_ >> 5] |= int32_t(1u << (think_end_ & 31));
  }
  bool accept(int id) override {
    if (ended_) {
      if (answer_ && !answer_->accept(id)) return false;
      ++answered_;
      return true;
    }
    if (id == think_end_) return ended_ = true;
    if (thought_ >= budget_) return false;
    ++thought_;
    return true;
  }
  void rollback(int n) override {
    const int answered = std::min(n, answered_);
    if (answer_ && answered > 0) answer_->rollback(answered);
    answered_ -= answered;
    n -= answered;
    if (n > 0 && ended_) {
      ended_ = false;
      --n;
    }
    thought_ -= n;
  }
  bool terminated() const override { return ended_ && (!answer_ || answer_->terminated()); }

 private:
  int words_, budget_, think_end_;
  std::shared_ptr<TokenConstraint> answer_;
  int thought_ = 0;     // tokens accepted before `</think>`
  bool ended_ = false;  // `</think>` accepted
  int answered_ = 0;    // tokens accepted after it
};

}  // namespace ragon::serve
