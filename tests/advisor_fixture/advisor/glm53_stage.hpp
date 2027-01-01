// Four deterministic layers in place of device compute for the native pair CLI fixture.
#pragma once
#include "../../load_gate.hpp"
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
                  const std::vector<std::string>& shards, int, bool, int)
      : first_(first), last_(last), chunk_(chunk), context_(context) {
    if (std::getenv("FIXTURE_FORBID_LOAD")) throw std::runtime_error("unexpected stage load");
    load_gate();
    Checkpoint checkpoint(dir, shards);
    for (int layer = first; layer <= last; ++layer)
      checkpoint.get("model.language_model.layers." + std::to_string(layer) + ".fixture");
  }
  static void check_split(int layers, const std::vector<int>& cuts, int stage, int first, int last) {
    const auto slice = glm53_stages(layers, cuts).at(stage);
    if (slice.layer_begin != first || slice.layer_end != last + 1) throw std::invalid_argument("fixture split");
  }
  static size_t plan_bytes(const std::string&, int, int, int, int, int, Glm53WeightFormat, int,
                           const std::vector<std::string>&, int, bool) {
    return 64;
  }
  static size_t runtime_bytes(size_t) { return 0; }
  ~Glm53StageModel() override {
    if (const char* log = std::getenv("FIXTURE_FREED")) std::ofstream(log) << "model freed\n";
  }
  int layers() const { return 4; }
  size_t session_bytes() const { return 16; }
  static uint32_t row_bytes_of(const std::string&) {  // another width than the loaded one, as after a change of the files
    const char* other = std::getenv("FIXTURE_ROW_BYTES");
    return other ? uint32_t(std::atoi(other)) : 4;
  }
  uint32_t row_bytes() const override { return 4; }
  uint32_t max_rows() const override { return chunk_; }
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ == 3; }
  void open(uint32_t s) override {
    if (const char* log = std::getenv("FIXTURE_OPENS")) std::ofstream(log, std::ios::app) << "stage opens\n";
    pos_[s] = 0;
    if (const char* log = std::getenv("FIXTURE_DRIVER_PLACES"); log && has_embed())
      std::ofstream(log, std::ios::app) << pos_.size() << '\n';
    ++opens_;
  }
  const char* close(uint32_t s) override {
    pos_.erase(s);
    if (const char* log = std::getenv("FIXTURE_CLOSES")) std::ofstream(log, std::ios::app) << "stage closes\n";
    return std::getenv("FIXTURE_FAILED_CLOSES") ? "no release" : nullptr;
  }
  bool knows(uint32_t s) const override { return pos_.count(s); }
  uint64_t position(uint32_t s) const override { return pos_.at(s); }
  uint64_t max_context() const override { return context_; }
  uint32_t vocab() const override { return 154880; }
  void rewind(uint32_t, uint64_t) override { throw std::logic_error("the fixture does not draft"); }
  void draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) override {
    throw std::logic_error("the fixture does not draft");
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
  void apply(uint32_t s, uint32_t n) {
    if (std::getenv("FIXTURE_SLOW_STEPS")) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    for (auto& v : rows_) for (int l=first_; l<=last_; ++l) v = (v*(l+2) + l+1) % 257;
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
  int first_, last_, chunk_, context_;
  std::map<uint32_t,uint64_t> pos_;
  int opens_ = 0;
  std::vector<uint32_t> rows_;
};
}
