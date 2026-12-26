// The Metal half of `ragon-mac-stage` (mac_stage_run.hpp).
#include <algorithm>
#include <optional>
#include <string>

#include <unistd.h>

#include "advisor/mac_stage_run.hpp"
#include "backend/metal/flash_next_encode.hpp"
#include "backend/metal/flash_next_stage.hpp"
#include "backend/metal/stage_buffers.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor::mac {
namespace {

namespace fn = metal::flash_next;

// Until it goes, the queue's buffers are made inside `bytes`.
struct Room {
  metal::Queue& q;
  Room(metal::Queue& queue, uint64_t bytes) : q(queue) { q.room = size_t(bytes); }
  ~Room() { q.room = SIZE_MAX; }
  Room(const Room&) = delete;
};

class MetalLayers : public StageLayers {
 public:
  MetalLayers(metal::Queue& q, MacStage& stage, const ModelConfig& config) : q_(q), state_bytes_(stage.load().state) {
    @autoreleasepool {
      const Room room(q, stage.load().scratch);
      const metal::Leased held(q, lease_);
      const auto& w = stage.weights();
      const auto& b = static_cast<const metal::MetalStageBuffers&>(stage.weights().buffers());
      const std::string root = "model.language_model.";
      const uint32_t first = uint32_t(stage.load().stage) * kLayersPerStage, chunk = uint32_t(stage.load().chunk);
      range_.emplace(q, w, b, root, first, first + kLayersPerStage, chunk, uint32_t(stage.load().context), config.indexer_groups);
      const fn::Shape& s = range_->shape();
      h_ = q.alloc(size_t(chunk) * row_values() * 4);
      if (metal::TableWindows* table = stage.table()) {
        const std::string name = root + "embed_tokens.weight";
        embedding_ = fn::bf16(w, b, name, fn::dimension(w, name, 0), s.D);
        const size_t rows = size_t(chunk) * metal::NgramRows::kHeads;
        width_ = uint32_t(table->row_weights() * 2), scale_ = table->scale();
        if (range_->table_width() != metal::NgramRows::kHeads * width_)
          throw std::runtime_error("the layer that reads the n-gram table takes " + std::to_string(range_->table_width()) +
                                   " values a token, and the table's rows have " + std::to_string(width_));
        ids_ = q.alloc(size_t(chunk) * s.S * 4), rows_ = q.alloc(rows * width_ * 4);
        packed_ = q.alloc(rows * table->row_weights()), scales_ = q.alloc(rows * table->row_scales());
      }
      if (stage.load().stage == kStages - 1) {
        head_.emplace(q, w, b, root + "hyper_connection_mixer.", "lm_head.weight", 1);
        logits_ = q.alloc(size_t(head_->vocabulary()) * 4);
      }
    }
  }
  uint32_t row_values() const override { return range_->shape().S * range_->shape().D; }
  uint32_t vocabulary() const override { return head_ ? head_->vocabulary() : embedding_.N; }
  void start() override {
    @autoreleasepool {
      const Room room(q_, state_bytes_);
      state_ = range_->state(q_);
    }
  }
  void drop() override {
    @autoreleasepool {
      state_.reset();
    }
  }
  std::span<float> streams() override { return all<float>(h_); }
  std::span<uint8_t> table_weights() override { return all<uint8_t>(packed_); }
  std::span<uint8_t> table_scales() override { return all<uint8_t>(scales_); }
  void embed(std::span<const uint32_t> tokens) override {
    @autoreleasepool {
      fn::encode_embedding(q_, range_->shape(), embedding_, tokens.data(), uint32_t(tokens.size()), ids_, h_);
      q_.flush();
    }
  }
  void run(uint32_t n) override {
    @autoreleasepool {
      if (width_) fn::encode_table_rows(q_, packed_, scales_, scale_, n * metal::NgramRows::kHeads, width_, rows_);
      range_->encode(q_, h_, rows_, *state_, n);
      q_.sync();
    }
  }
  std::span<const float> logits(uint32_t row) override {
    @autoreleasepool {
      head_->encode(q_, h_.at(size_t(row) * row_values() * 4), logits_, 1);
      q_.sync();
    }
    return all<float>(logits_);
  }

 private:
  template <class V>
  static std::span<V> all(const metal::View& v) {
    if (v.empty()) return {};
    return {v.host<V>(), size_t([v.buf length] - v.off) / sizeof(V)};
  }
  metal::Queue& q_;
  metal::Lease lease_;  // of all but the session's state, which has its own
  uint64_t state_bytes_;
  std::optional<fn::LayerRange> range_;
  std::optional<fn::RangeState> state_;
  std::optional<fn::Head> head_;
  fn::Matrix embedding_;
  uint32_t width_ = 0;  // values in a row of the n-gram table; 0: not stage 0
  float scale_ = 0;
  metal::View h_, ids_, packed_, scales_, rows_, logits_;
};

class MetalRunner : public StageRunner {
 public:
  explicit MetalRunner(const metal::DeviceMessages& messages) {
    q_.messages = messages;
    @autoreleasepool {
      q_.open();
    }
  }
  StageDevice device() override {
    const long mb = serve::host_total_mb();
    return {mb > 0 ? uint64_t(mb) << 20 : 0, uint64_t([q_.dev recommendedMaxWorkingSetSize]),
            uint64_t([q_.dev maxBufferLength]), uint64_t(::getpagesize())};
  }
  std::unique_ptr<metal::StageBuffers> buffers() override { return std::make_unique<metal::MetalStageBuffers>(q_); }
  void project(metal::StageWeights& w, const std::string& prefix, std::span<const float> x, std::span<float> y) override {
    @autoreleasepool {
      metal::Lease lease;
      const metal::Leased held(q_, lease);
      const metal::View in = q_.alloc(x.size_bytes()), out = q_.alloc(y.size_bytes());
      std::copy(x.begin(), x.end(), in.host<float>());
      metal::encode_projection(q_, w, static_cast<metal::MetalStageBuffers&>(w.buffers()), prefix, in, out, 1);
      q_.sync();
      std::copy_n(out.host<float>(), y.size(), y.begin());
    }
  }
  std::unique_ptr<StageLayers> layers(MacStage& stage, const ModelConfig& config) override {
    return std::make_unique<MetalLayers>(q_, stage, config);
  }
  Locked locked() override { return {metal::Queue::wired_bytes, metal::Queue::wire_refused_bytes}; }

 private:
  metal::Queue q_;
};

}  // namespace

std::unique_ptr<StageRunner> metal_runner(const metal::DeviceMessages& messages) { return std::make_unique<MetalRunner>(messages); }

}  // namespace ragon::advisor::mac
