// One stage of the three-Mac chain as the advisor's runtime runs it (StageModel): the session's rules, over the layers
// the GPU holds. It is made from a MacStage, so nothing here exists unless the chain's switch is on and the stage was
// admitted. Host only: the GPU's half is StageLayers (mac_stage_metal.mm), so the rules are tested without one.
//
// Between two stages a position is its four streams in BF16, 20,480 bytes for the model, rounded to the nearest value
// and to even at a tie. The layers work in f32, so this is the one rounding a chain adds to its layers.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "advisor/mac_stage_load.hpp"
#include "advisor/stage_model.hpp"
#include "backend/metal/ngram_rows.hpp"

namespace ragon::advisor::mac {

// What config.json says and no tensor does.
struct ModelConfig {
  int64_t eos = 0;             // the end-of-text token, which cuts the n-grams
  uint32_t vocabulary = 0;      // token ids are below it; the middle stage has neither the embedding nor the head to ask
  uint32_t indexer_groups = 0;  // groups of four tokens the sparse attention takes
};
// Throws std::runtime_error for a config without them or with one that is no whole number of 32 bits, or of a model whose
// experts per token or group size the kernels do not have.
ModelConfig read_model_config(const std::filesystem::path& dir);

// The GPU's half: the layers of one stage and the one session's state. Every buffer is made inside what was admitted.
// The buffers it shows are read and written between runs only.
class StageLayers {
 public:
  virtual ~StageLayers() = default;
  virtual uint32_t row_values() const = 0;   // of a position: its streams
  virtual uint32_t vocabulary() const = 0;   // of the embedding (stage 0) or the head (the last stage)
  virtual void start() = 0;                  // the state of a session at position 0
  virtual void drop() = 0;                   // gives the state's memory back; without a state it does nothing
  virtual std::span<float> streams() = 0;    // a chunk's positions, [chunk][row_values()]
  virtual std::span<uint8_t> table_weights() = 0;  // stage 0: a chunk's packed rows of the n-gram table
  virtual std::span<uint8_t> table_scales() = 0;   // and their scales
  virtual void embed(std::span<const uint32_t> tokens) = 0;  // stage 0: the tokens' embeddings become the first streams()
  virtual void run(uint32_t n) = 0;          // the layers on the first n streams(), in place; the state moves on; waits
  virtual std::span<const float> logits(uint32_t row) = 0;   // last stage: the head on row `row` of the last run; waits
};

// `stage` must outlive it. One session at a time: open() throws std::runtime_error for a second. A run that asks for more
// positions than a chunk or the session has throws std::length_error before anything is read or changed. A run that
// throws later leaves layers that have moved on beside layers that have not, so the session then only closes.
// It drafts none and cannot verify drafts: its layers keep one state, at the session's position. So max_draft() stays 0, by
// which an OPEN that asks for drafts is refused before a session opens, and rewind() and draft() throw std::logic_error.
class MacStageModel : public StageModel {
 public:
  MacStageModel(MacStage& stage, std::unique_ptr<StageLayers> layers, const ModelConfig& config);
  ~MacStageModel() override;
  MacStageModel(const MacStageModel&) = delete;
  MacStageModel& operator=(const MacStageModel&) = delete;

  uint32_t row_bytes() const override { return layers_->row_values() * 2; }
  uint32_t max_rows() const override { return uint32_t(stage_.load().chunk); }
  uint64_t max_context() const override { return uint64_t(stage_.load().context); }
  uint32_t vocab() const override { return vocabulary_; }
  bool has_embed() const override { return stage_.load().stage == 0; }
  bool has_head() const override { return stage_.load().stage == kStages - 1; }
  void open(uint32_t session) override;
  const char* close(uint32_t session) override;
  bool knows(uint32_t session) const override { return session_ && session_->id == session; }
  uint64_t position(uint32_t session) const override { return knows(session) ? session_->position : 0; }
  void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) override;
  void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) override;
  // Throws std::domain_error for a value that is not finite in BF16: the next stage could not tell what went wrong.
  void read_rows(uint8_t* rows) override;
  std::vector<Pick> picks(uint32_t n) override;
  void rewind(uint32_t session, uint64_t pos) override;
  void draft(uint32_t session, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override;

 private:
  struct Session {
    uint32_t id = 0;
    uint64_t position = 0;
    uint32_t last = 0;  // positions of the last run
    bool failed = false;
    std::optional<metal::NgramRows> ngrams;  // stage 0: with the last two tokens
  };
  Session& admit(uint32_t session, uint32_t n);
  void advance(Session& s, uint32_t n);
  const Session& ran() const;

  MacStage& stage_;
  std::unique_ptr<StageLayers> layers_;
  const uint32_t vocabulary_;
  std::optional<metal::NgramRows> ngrams_;  // of a session that has read nothing
  std::optional<Session> session_;
};

}  // namespace ragon::advisor::mac
