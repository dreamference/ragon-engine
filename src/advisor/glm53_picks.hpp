// The picks of the stage with the head. Rule: the GPU finds each verified row's token and gap, and the host only hashes
// the row, on its own thread while the GPU drafts. A pick by the host reads the row three times, 0.65 ms each of the
// four a round verifies. The answer is pick_of's, bit for bit and refusal for refusal (tests/glm53_picks_tests.cu).
#pragma once

#include <cmath>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#include "advisor/pair.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_model.hpp"

namespace ragon::advisor {

class Glm53Picks {
 public:
  // For up to `rows` rows of `vocab` logits at a time.
  Glm53Picks(Glm53Model& model, uint32_t rows, uint32_t vocab)
      : model_(model), vocab_(vocab), host_(size_t(rows) * vocab) {}

  // Tokens and gaps of logits [n][vocab] on the device; the digests follow in finish(). The device's rows are free for
  // the next step when this returns: the hash reads the host's copy.
  std::vector<Pick> start(const float* logits, uint32_t n) {
    if (n < 1 || size_t(n) * vocab_ > host_.size()) throw std::logic_error("glm53 picks: more rows than it was made for");
    if (hashes_.valid()) hashes_.wait();  // an answer that failed before its finish() may still be read there
    const std::vector<Glm53Top2> top = model_.top2(logits, int(n));
    if (const gpu::Error e = gpu::memcpy_sync(host_.data(), logits, size_t(n) * vocab_ * sizeof(float), gpu::kD2H);
        e != gpu::kSuccess)
      throw std::runtime_error(std::string("glm53 picks: logits: ") + gpu::error_string(e));
    // The default policy: where no thread can be started, finish() does the work itself.
    hashes_ = std::async([rows = host_.data(), n, vocab = size_t(vocab_)] {
      std::vector<uint64_t> h(n);
      for (uint32_t r = 0; r < n; ++r) h[r] = digest_of(rows + r * vocab, vocab);
      return h;
    });
    std::vector<Pick> picks;
    for (const Glm53Top2& t : top) {
      // Infinity leads its row and a row without two numbers has an empty place, whose token no draft may read. The
      // hash meets the same row and names the logit.
      if (!std::isfinite(t.value[0]) || !std::isfinite(t.value[1]) || uint32_t(t.token[0]) >= vocab_ ||
          uint32_t(t.token[1]) >= vocab_) {
        hashes_.get();
        throw std::logic_error("glm53 picks: a row of numbers without a top 2");
      }
      picks.push_back({uint32_t(t.token[0]), t.value[0] - t.value[1], 0});
    }
    return picks;
  }

  // The digests of the last start()'s picks. Throws what pick_of throws for the first logit that is not finite.
  void finish(std::vector<Pick>* picks) {
    if (!hashes_.valid()) throw std::logic_error("glm53 picks: digests without picks");
    const std::vector<uint64_t> h = hashes_.get();
    if (h.size() != picks->size()) throw std::logic_error("glm53 picks: digests of other picks");
    for (size_t r = 0; r < h.size(); ++r) (*picks)[r].digest = h[r];
  }

 private:
  Glm53Model& model_;
  const uint32_t vocab_;
  std::vector<float> host_;
  std::future<std::vector<uint64_t>> hashes_;  // after host_: it is destroyed first, and that waits for the thread
};

}  // namespace ragon::advisor
