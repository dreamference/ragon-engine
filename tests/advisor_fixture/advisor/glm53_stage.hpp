// Four deterministic layers in place of device compute for the native pair CLI fixture.
#pragma once
#include "advisor/pair.hpp"
#include "core/glm53_config.hpp"
#include "core/safetensors.hpp"
#include <cstdlib>
#include <cstring>
#include <map>

namespace ragon::advisor {
class Glm53StageModel final : public StageModel {
 public:
  Glm53StageModel(const std::string& dir, int first, int last, int chunk, int, Glm53WeightFormat, int,
                  const std::vector<std::string>& shards)
      : first_(first), last_(last), chunk_(chunk) {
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
                           const std::vector<std::string>&) {
    return 64;
  }
  int layers() const { return 4; }
  size_t session_bytes() const { return 16; }
  uint32_t row_bytes() const override { return 4; }
  uint32_t max_rows() const override { return chunk_; }
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ == 3; }
  void open(uint32_t s) override {
    pos_[s] = 0;
  }
  void close(uint32_t s) override { pos_.erase(s); }
  bool knows(uint32_t s) const override { return pos_.count(s); }
  uint64_t position(uint32_t s) const override { return pos_.at(s); }
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    rows_.assign(tokens, tokens+n); apply(s,n);
  }
  void run_rows(uint32_t s, const uint8_t* src, uint32_t n) override {
    rows_.resize(n); std::memcpy(rows_.data(), src, n*4); apply(s,n);
  }
  void read_rows(uint8_t* p) override { std::memcpy(p, rows_.data(), rows_.size()*4); }
  Pick pick() override { return {rows_.back(), 0, rows_.back()}; }
 private:
  void apply(uint32_t s, uint32_t n) {
    for (auto& v : rows_) for (int l=first_; l<=last_; ++l) v = (v*(l+2) + l+1) % 257;
    pos_.at(s) += n;
  }
  int first_, last_, chunk_;
  std::map<uint32_t,uint64_t> pos_;
  std::vector<uint32_t> rows_;
};
}
