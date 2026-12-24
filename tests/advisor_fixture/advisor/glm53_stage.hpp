// Four deterministic layers in place of device compute for the native pair CLI fixture.
#pragma once
#include "advisor/pair.hpp"
#include "core/glm53_config.hpp"
#include "core/safetensors.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>

namespace ragon::advisor {
class Glm53StageModel final : public StageModel {
 public:
  Glm53StageModel(const std::string& dir, int first, int last, int chunk, int context, Glm53WeightFormat, int,
                  const std::vector<std::string>& shards, int draft, bool, bool)
      : first_(first), last_(last), chunk_(chunk), context_(context), draft_(draft) {
    if (std::getenv("FIXTURE_FORBID_LOAD")) throw std::runtime_error("unexpected stage load");
    Checkpoint checkpoint(dir, shards);
    for (int layer = first; layer <= last; ++layer)
      checkpoint.get("model.language_model.layers." + std::to_string(layer) + ".fixture");
  }
  static void dedicated_memory(long* free_mb, long* total_mb) {
    const char* total = std::getenv("FIXTURE_GPU_MIB");
    *free_mb = *total_mb = total ? std::stol(total) : 98304;
  }
  static void check_split(int layers, const std::vector<int>& cuts, int stage, int first, int last) {
    const auto slice = glm53_stages(layers, cuts).at(stage);
    if (slice.layer_begin != first || slice.layer_end != last + 1) throw std::invalid_argument("fixture split");
  }
  static size_t plan_bytes(const std::string&, int, int, int, int, int, Glm53WeightFormat, int,
                           const std::vector<std::string>&, int, bool, bool) {
    return 64;
  }
  static size_t runtime_bytes(size_t) { return 0; }
  int layers() const { return 4; }
  size_t session_bytes() const { return 16; }
  uint32_t row_bytes() const override { return 4; }
  uint32_t max_rows() const override { return chunk_; }
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ == 3; }
  void open(uint32_t s) override {
    if (const char* log = std::getenv("FIXTURE_OPENS")) std::ofstream(log, std::ios::app) << "stage opens\n";
    pos_[s] = 0;
    ++opens_;
  }
  void close(uint32_t s) override { pos_.erase(s); }
  bool knows(uint32_t s) const override { return pos_.count(s); }
  uint64_t position(uint32_t s) const override { return pos_.at(s); }
  uint64_t max_context() const override { return context_; }
  uint32_t vocab() const override { return 154880; }
  uint32_t max_draft() const override { return has_head() ? uint32_t(draft_) : 0; }
  void rewind(uint32_t s, uint64_t pos) override { pos_.at(s) = pos; }
  // The four layers are the whole model, so every draft is the token that follows.
  void draft(uint32_t, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    for (uint32_t i = 0, v = next[rows - 1]; i < k; ++i) out[i] = v = layers(v, 0, 3);
  }
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    rows_.assign(tokens, tokens+n); apply(s,n);
  }
  void run_rows(uint32_t s, const uint8_t* src, uint32_t n) override {
    rows_.resize(n); std::memcpy(rows_.data(), src, n*4); apply(s,n);
  }
  void read_rows(uint8_t* p) override { std::memcpy(p, rows_.data(), rows_.size()*4); }
  std::vector<Pick> picks(uint32_t n) override {
    std::vector<Pick> out;
    for (size_t i = rows_.size() - n; i < rows_.size(); ++i) out.push_back({rows_[i], 0, rows_[i]});
    return out;
  }
 private:
  static uint32_t layers(uint32_t v, int first, int last) {
    for (int l = first; l <= last; ++l) v = (v * (l + 2) + l + 1) % 257;
    return v;
  }
  void apply(uint32_t s, uint32_t n) {
    for (auto& v : rows_) v = layers(v, first_, last_);
    pos_.at(s) += n;
    // The second conversation stops at its eighth position, for good: its answer runs until this process is killed, at
    // the latest by itself after 60 s (the test needs less than 15).
    if (const char* held = std::getenv("FIXTURE_HOLD_SECOND"); held && opens_ == 2 && pos_.at(s) >= 8) {
      std::ofstream(held) << "held\n";
      std::this_thread::sleep_for(std::chrono::seconds(60));
      std::fputs("fixture: held for 60 s and not killed\n", stderr);
      std::_Exit(1);
    }
  }
  int first_, last_, chunk_, context_, draft_;
  std::map<uint32_t,uint64_t> pos_;
  int opens_ = 0;
  std::vector<uint32_t> rows_;
};
}
