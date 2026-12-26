// One packed half as a stage of the pair (advisor/stage_model.hpp), for one conversation at a time.
#pragma once
#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
// `Dev` launches kernels, copies and clears (packed_probe.hpp's Device). `memory` is the half's whole runtime
// allocation: the conversation's state, the rows and the kernels' scratch.
template <class Dev>
class PackedStage final : public StageModel {
 public:
  PackedStage(const PackedHalf& half, const PackedDestination& weights, const StagePlan& plan, Workspace memory, Dev dev)
      : weights_{half, weights},
        plan_(plan),
        shape_(half),
        memory_(weights_, plan_.geometry, shape_, memory, plan.context, plan.chunk),
        dev_(dev),
        head_(half.stage == 1),
        vocabulary_(weights_.rows(head_ ? "lm_head.weight" : kEmbedding)) {}
  PackedStage(const PackedStage&) = delete;
  PackedStage& operator=(const PackedStage&) = delete;

  uint32_t row_bytes() const override { return uint32_t(4 * shape_.width * sizeof(Bf)); }
  uint32_t max_rows() const override { return uint32_t(plan_.chunk); }
  bool has_embed() const override { return !head_; }
  bool has_head() const override { return head_; }
  uint64_t max_context() const override { return plan_.context; }
  uint32_t vocab() const override { return uint32_t(vocabulary_); }

  void open(uint32_t session) override {
    check(!open_, "this stage holds one conversation, and it is taken");
    for (const auto& s : memory_.states) dev_.clear(s.moving, s.moving_bytes);
    open_ = true, session_ = session, position_ = 0, rows_ = 0;
  }
  // Nothing to report: every run waits for its layers and throws what they failed with.
  const char* close(uint32_t session) override {
    if (knows(session)) open_ = false;
    return nullptr;
  }
  bool knows(uint32_t session) const override { return open_ && session == session_; }
  uint64_t position(uint32_t session) const override {
    require(session);
    return position_;
  }

  void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) override {
    admit(session, n);
    // No kernel checks an index.
    for (uint32_t i = 0; i < n; ++i) check(tokens[i] < vocab(), "token outside vocabulary");
    const auto table = weights_.matrix(kEmbedding);
    for (uint32_t i = 0; i < n; ++i) dev_.launch(shape_.width, Lookup{table, int(tokens[i]), row(i), 4});
    layers(n);
  }
  void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) override {
    admit(session, n);
    dev_.write(memory_.streams, rows, size_t(n) * row_bytes());
    layers(n);
  }
  void read_rows(uint8_t* rows) override { dev_.read(rows, memory_.streams, size_t(rows_) * row_bytes()); }
  std::vector<Pick> picks(uint32_t n) override {
    check(head_ && n >= 1 && n <= rows_, "no such rows to pick from");
    auto scratch = memory_.scratch;
    auto normed = scratch.template take<Bf>(shape_.width);
    auto logits = scratch.template take<float>(vocabulary_);
    std::vector<float> host(vocabulary_);
    std::vector<Pick> picks;
    for (uint32_t i = rows_ - n; i < rows_; ++i) {
      read_head(weights_, dev_.launch, row(i), normed, logits);
      dev_.read(host.data(), logits, host.size() * sizeof(float));
      picks.push_back(pick_of(host.data(), host.size()));
    }
    return picks;
  }

  // The pack has no draft layer, so a run never has rows to take back.
  void rewind(uint32_t, uint64_t) override { throw std::logic_error("a packed stage does not draft"); }
  void draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) override { rewind(0, 0); }

 private:
  static constexpr const char* kEmbedding = "model.language_model.embed_tokens.weight";
  Bf* row(uint32_t i) const { return memory_.streams + size_t(i) * 4 * shape_.width; }
  void require(uint32_t session) const { check(knows(session), "no such conversation"); }
  void admit(uint32_t session, uint32_t n) const {
    require(session);
    check(n >= 1 && n <= max_rows(), "a run holds 1 to " + std::to_string(plan_.chunk) + " rows");
    if (n > plan_.context - position_) throw std::length_error("the conversation is past the stage's context");
  }
  void layers(uint32_t n) {
    for (size_t i = 0; i < shape_.layers.size(); ++i) {
      Layer<decltype(dev_.launch)>{weights_, plan_.geometry, dev_.launch, layer_prefix(shape_.layers[i]), shape_.width}
          .run(memory_.streams, int(n), int(position_), memory_.states[i], memory_.scratch);
      // Waits for the layer: Windows resets a GPU after 2 seconds of queued work, and 32 rows of a layer take 0.6.
      Bf done;
      dev_.read(&done, memory_.streams, sizeof done);
    }
    position_ += n, rows_ = n;
  }

  Weights weights_;
  StagePlan plan_;
  HalfShape shape_;
  Session memory_;
  Dev dev_;
  bool head_, open_ = false;
  int vocabulary_;
  uint32_t session_ = 0, rows_ = 0;
  uint64_t position_ = 0;
};
}  // namespace ragon::advisor::packed
