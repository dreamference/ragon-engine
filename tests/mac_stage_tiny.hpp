// A 48-layer checkpoint small enough to run on the CPU, for the tests of a Mac stage's session, and the layers of a stage
// of it in the CPU reference (flash_next_layer_ref.hpp) behind StageLayers. Its two layers are those of
// tests/flash_next/tiny_layers.safetensors, repeated: every fourth is the sparse attention, as in the model.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "advisor/mac_stage_model.hpp"
#include "advisor/mac_stage_run.hpp"
#include "flash_next_layer_ref.hpp"
#include "mac_stage_fixture.hpp"

namespace mac_stage_tiny {

namespace fixture = mac_stage_fixture;
namespace mac = ragon::advisor::mac;
using ragon::metal::NgramRows;

inline constexpr uint32_t kD = 64, kS = 4, kVocabulary = 96, kRowValues = 32;  // of a row of the n-gram table
inline constexpr int64_t kEos = 95, kMultipliers[3] = {0x1234567, 0x7654321, 0x1f2e3d5};
inline constexpr float kTableScale = 0.0625f;
inline constexpr uint64_t kTableRows = 2500012;  // in each of the 128 shards: every row NgramRows can name

inline std::string bf16(size_t n, float sd, uint32_t seed) {
  std::mt19937 rng(seed);
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    const float f = sd * (float(int(rng() % 2001)) / 1000 - 1);
    const uint16_t v = uint16_t(std::bit_cast<uint32_t>(f) >> 16);
    s.append(reinterpret_cast<const char*>(&v), 2);
  }
  return s;
}

inline nlohmann::json config() {
  return {{"text_config", {{"eos_token_id", kEos}, {"vocab_size", kVocabulary}, {"num_experts_per_tok", 10}, {"indexer_budget", 32}, {"indexer_compress_ratio", 4}}}};
}

// `fixtures`: tests/flash_next. The table's file is 5.8 GB of holes: a row is there once write_rows has written it, and
// zero before.
inline void write(const std::filesystem::path& dir, const std::string& fixtures) {
  const flash_next::Tensors t(fixtures + "/tiny_layers.safetensors");
  std::vector<fixture::T> out;
  const auto copy = [&](const std::string& from, const std::string& to) {
    for (const auto& [name, i] : t.all())
      if (name.starts_with(from)) {
        const auto b = t.raw(name);
        out.push_back({to + name.substr(from.size()), i.dtype, i.shape, std::string(b.begin(), b.end())});
      }
  };
  for (int l = 0; l < mac::kLayers; ++l) copy(fixture::kLm + "layers." + (l % 4 == 3 ? "1." : "0."), fixture::kLm + "layers." + std::to_string(l) + ".");
  copy(fixture::kLm + "layers.0.mlp_hyper_connection.", fixture::kLm + "hyper_connection_mixer.");
  std::erase_if(out, [](const fixture::T& x) {
    return (x.name.find(".ple.") != std::string::npos && !x.name.starts_with(fixture::kLm + "layers.1.")) ||
           x.name == fixture::kLm + "hyper_connection_mixer.block_inject_weight.weight";
  });
  const uint64_t K = NgramRows::kHeads * kRowValues;
  for (auto& x : out) {
    if (x.name.ends_with("ple.key_proj.weight")) x.shape = {kS * kD, K}, x.data = bf16(kS * kD * K, 0.2f, 1);
    if (x.name.ends_with("ple.value_proj.weight")) x.shape = {kD, K}, x.data = bf16(kD * K, 0.2f, 2);
  }
  out.push_back({fixture::kLm + "embed_tokens.weight", "BF16", {kVocabulary, kD}, bf16(kVocabulary * kD, 1.0f, 3)});
  out.push_back({"lm_head.weight", "BF16", {kVocabulary, kD}, bf16(kVocabulary * kD, 1.0f, 4)});
  out.push_back({fixture::kLm + "layers.1.ple.ple_embedding.layer_multipliers", "I64", {3},
                 std::string(reinterpret_cast<const char*>(kMultipliers), sizeof kMultipliers)});

  nlohmann::json index, header, table;
  std::string data;
  for (const auto& x : out) {
    header[x.name] = {{"dtype", x.dtype}, {"shape", x.shape}, {"data_offsets", {data.size(), data.size() + x.data.size()}}};
    data += x.data, index["weight_map"][x.name] = "model.safetensors";
  }
  const auto begin = [](std::ofstream& f, const nlohmann::json& h) {
    std::string text = h.dump();
    while (text.size() % 8) text += ' ';
    const uint64_t n = text.size();
    f << std::string(reinterpret_cast<const char*>(&n), 8) << text;
    return 8 + n;
  };
  {
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    begin(f, header), f << data;
  }
  uint64_t at = 4;
  table[fixture::kTable + "weight_scale_2"] = {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {0, 4}}};
  for (int s = 0; s < 128; ++s)
    for (const auto& [suffix, width, dtype] : {std::tuple{".weight", kRowValues / 2, "U8"}, std::tuple{".weight_scale", kRowValues / 16, "F8_E4M3"}}) {
      const uint64_t bytes = kTableRows * width;
      table[fixture::kTable + "shard_" + std::to_string(s) + suffix] = {{"dtype", dtype}, {"shape", {kTableRows, width}}, {"data_offsets", {at, at + bytes}}};
      at += bytes;
    }
  for (const auto& [name, _] : table.items()) index["weight_map"][name] = "table.safetensors";
  uint64_t start = 0;
  {
    std::ofstream f(dir / "table.safetensors", std::ios::binary);
    start = begin(f, table), f << fixture::f32(kTableScale);
  }
  std::filesystem::resize_file(dir / "table.safetensors", start + at);
  std::ofstream(dir / "model.safetensors.index.json") << index;
  std::ofstream(dir / "config.json") << config();
}

// The bytes of a row, by its number.
inline uint8_t table_byte(uint64_t row, size_t i, bool scale) {
  const uint64_t h = (row * 31 + i * 7 + (scale ? 3 : 0)) * 0x9E3779B97F4A7C15ull >> 40;
  return uint8_t(scale ? 0x30 + h % 16 : h);
}
// Writes the table's rows that `tokens` look up from a session's start.
inline void write_rows(const std::filesystem::path& dir, const std::vector<uint32_t>& tokens) {
  const std::vector<int64_t> ids(tokens.begin(), tokens.end());
  std::vector<uint64_t> rows(ids.size() * NgramRows::kHeads);
  NgramRows(kMultipliers, kEos).next(ids.data(), ids.size(), rows.data());
  const std::string path = dir / "table.safetensors";
  const flash_next::Tensors t(path);
  const int f = ::open(path.c_str(), O_WRONLY);
  bool ok = f >= 0;
  for (const uint64_t row : rows)
    for (const bool scale : {false, true}) {
      const auto& p = t.at(fixture::kTable + "shard_" + std::to_string(row / kTableRows) + (scale ? ".weight_scale" : ".weight"));
      std::vector<uint8_t> b(kRowValues / (scale ? 16 : 2));
      for (size_t i = 0; i < b.size(); ++i) b[i] = table_byte(row, i, scale);
      ok = ok && ::pwrite(f, b.data(), b.size(), off_t(p.offset + row % kTableRows * b.size())) == ssize_t(b.size());
    }
  if (f < 0 || ::close(f) != 0 || !ok) throw std::runtime_error("cannot write the table's rows");
}

// Fixed text: 45 tokens, so that the sparse layers choose among their groups from token 36 on; an end of text inside it.
// Each `other` is another text of that kind.
inline std::vector<uint32_t> text(size_t n = 45, size_t other = 0) {
  std::vector<uint32_t> t(n);
  for (size_t i = 0; i < n; ++i) t[i] = i == 20 ? uint32_t(kEos) : uint32_t((i * (37 + 6 * other) + i * i * 5 + 11 + 17 * other) % 95);
  return t;
}

// What a run did, for tests of what a stage asks of its layers.
struct Counts {
  std::atomic<int> starts = 0, drops = 0, runs = 0;
  ragon::metal::DeviceMessages device_failure;
  std::atomic<int> fail_in = 0;  // > 0: that run from now throws with half of the layers done
};

// In float64 between a pass's rows: activations are rounded to a coarse format, and where one lies on the edge of two of
// its values float32 can take the wrong one, which moves the token and, through the recurrence, every token after it.
class CpuLayers : public mac::StageLayers {
 public:
  CpuLayers(const std::filesystem::path& dir, mac::MacStage& stage, const mac::ModelConfig& c, Counts* counts = nullptr)
      : t_(dir / "model.safetensors"), stage_(stage), counts_(counts ? *counts : own_) {
    const int first = stage.load().stage * mac::kLayersPerStage, chunk = stage.load().chunk;
    for (int l = first; l < first + mac::kLayersPerStage; ++l)
      layers_.emplace_back(t_, fixture::kLm + "layers." + std::to_string(l) + ".", size_t(c.indexer_groups) * 4);
    h_.resize(size_t(chunk) * kS * kD);
    if (first == 0) {
      const size_t rows = size_t(chunk) * NgramRows::kHeads;
      embedding_ = flash_next::matrix(t_, fixture::kLm + "embed_tokens.weight");
      packed_.resize(rows * stage.table()->row_weights()), scales_.resize(rows * stage.table()->row_scales());
    }
    if (stage.load().stage == mac::kStages - 1)
      mixer_ = flash_next::Residual(t_, fixture::kLm + "hyper_connection_mixer.", false), head_ = flash_next::matrix(t_, "lm_head.weight");
  }
  uint32_t row_values() const override { return kS * kD; }
  uint32_t vocabulary() const override { return uint32_t(head_.N ? head_.N : embedding_.N); }
  void start() override {
    ++counts_.starts;
    for (const auto& l : layers_) state_.push_back(l.state<double>());
  }
  void drop() override { counts_.drops += !state_.empty(), state_.clear(); }
  std::span<float> streams() override { return h_; }
  std::span<uint8_t> table_weights() override { return packed_; }
  std::span<uint8_t> table_scales() override { return scales_; }
  void embed(std::span<const uint32_t> tokens) override {
    for (size_t i = 0; i < tokens.size() * kS * kD; ++i) h_[i] = float(embedding_.w[tokens[i / (kS * kD)] * kD + i % kD]);
  }
  void run(uint32_t n) override {
    ++counts_.runs;
    const bool fails = counts_.fail_in && --counts_.fail_in == 0;
    std::vector<double> h(h_.begin(), h_.begin() + long(size_t(n) * row_values())), rows;
    if (!packed_.empty()) {
      rows.resize(size_t(n) * NgramRows::kHeads * kRowValues);
      for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = float(fixture::e2m1(i % 2 ? packed_[i / 2] >> 4 : packed_[i / 2] & 15) * fixture::e4m3(scales_[i / 16]) * stage_.table()->scale());
    }
    for (size_t l = 0; l < layers_.size(); ++l) {
      if (fails && l == layers_.size() / 2) {
        if (counts_.device_failure.sink) counts_.device_failure.fail("metal: command buffer: fixture failure", 2);
        throw std::runtime_error("the GPU stopped");
      }
      layers_[l](h, rows, state_.at(l));
    }
    std::transform(h.begin(), h.end(), h_.begin(), [](double v) { return float(v); });
  }
  std::span<const float> logits(uint32_t row) override {
    const auto at = h_.begin() + long(size_t(row) * row_values());
    logits_ = flash_next::product(head_, mixer_.mixed(std::vector<float>(at, at + long(row_values()))));
    return logits_;
  }

 private:
  flash_next::Tensors t_;
  mac::MacStage& stage_;
  Counts own_;
  Counts& counts_;
  std::vector<flash_next::Layer> layers_;
  std::vector<flash_next::Layer::State<double>> state_;
  flash_next::Matrix embedding_, head_;
  flash_next::Residual mixer_;
  std::vector<float> h_, logits_;
  std::vector<uint8_t> packed_, scales_;
};

// Pages mapped, nothing on a GPU.
struct HostBuffers : ragon::metal::StageBuffers {
  std::vector<std::vector<uint8_t>> own;
  bool wrap(const void*, size_t) override { return true; }
  void* add(size_t bytes) override { return own.emplace_back(bytes).data(); }
};
inline mac::StageDevice device() { return {64 * mac::kGiB, 51 * mac::kGiB, 38 * mac::kGiB, uint64_t(::sysconf(_SC_PAGESIZE))}; }

// One stage of the checkpoint in `dir`, admitted with the switch on, and its session over the CPU's layers.
struct CpuStage {
  Counts counts;
  mac::MacStage stage;
  mac::MacStageModel model;
  CpuStage(const std::filesystem::path& dir, int s)
      : stage(dir, s, ragon::advisor::darwin_stage_memory("1", [] { return 64000L; }), device(), [] { return std::make_unique<HostBuffers>(); }),
        model(stage, std::make_unique<CpuLayers>(dir, stage, mac::read_model_config(dir), &counts), mac::read_model_config(dir)) {}
};

// The checkpoint's stage behind the command, its layers on the CPU.
struct Runner : mac::StageRunner {
  const std::filesystem::path& dir;
  Counts& counts;
  Runner(const std::filesystem::path& d, Counts& c) : dir(d), counts(c) {}
  mac::StageDevice device() override { return mac_stage_tiny::device(); }
  std::unique_ptr<ragon::metal::StageBuffers> buffers() override { return std::make_unique<HostBuffers>(); }
  void project(ragon::metal::StageWeights&, const std::string&, std::span<const float>, std::span<float> y) override { std::fill(y.begin(), y.end(), 0.0f); }
  std::unique_ptr<mac::StageLayers> layers(mac::MacStage& stage, const mac::ModelConfig& c) override {
    return std::make_unique<CpuLayers>(dir, stage, c, &counts);
  }
  uint64_t peak_resident() override { return 0; }
};

// The greedy answer of the three stages called in turn in this process: up to n tokens, the last one `eos` if it comes
// before. What the chain must equal, digest for digest.
inline std::vector<ragon::advisor::Pick> in_turn(mac::MacStageModel& a, mac::MacStageModel& b, mac::MacStageModel& c,
                                                 const std::vector<uint32_t>& prompt, size_t n, int64_t eos = -1) {
  std::vector<ragon::advisor::Pick> picks;
  std::vector<uint8_t> rows;
  a.open(9), b.open(9), c.open(9);
  for (auto step = prompt; picks.size() < n && (picks.empty() || picks.back().token != eos); step = {picks.back().token}) {
    for (size_t at = 0; at < step.size();) {
      const uint32_t T = uint32_t(std::min<size_t>(a.max_rows(), step.size() - at));
      rows.resize(size_t(T) * a.row_bytes());
      a.run_tokens(9, step.data() + at, T), a.read_rows(rows.data());
      b.run_rows(9, rows.data(), T), b.read_rows(rows.data());
      c.run_rows(9, rows.data(), T);
      at += T;
    }
    picks.push_back(c.pick());
  }
  a.close(9), b.close(9), c.close(9);
  return picks;
}

// One stage's part of in_turn for the first token of every prompt, so that a Mac that cannot hold three stages runs them
// one after the other: the rows come from `in` and go to `out` as the link carries them, chunk after chunk, prompt after
// prompt. The last stage gives the picks.
inline std::vector<ragon::advisor::Pick> one_in_turn(mac::MacStageModel& m, const std::vector<std::vector<uint32_t>>& prompts,
                                                     std::istream* in, std::ostream* out) {
  if (m.has_embed() == bool(in) || m.has_head() == bool(out)) throw std::runtime_error("stage 0 reads no rows and the last stage writes none");
  std::vector<ragon::advisor::Pick> picks;
  std::vector<uint8_t> rows;
  for (const auto& prompt : prompts) {
    if (prompt.empty()) throw std::runtime_error("an empty prompt");
    m.open(9);
    for (size_t at = 0; at < prompt.size();) {
      const uint32_t T = uint32_t(std::min<size_t>(m.max_rows(), prompt.size() - at));
      rows.resize(size_t(T) * m.row_bytes());
      if (!in) m.run_tokens(9, prompt.data() + at, T);
      else if (in->read(reinterpret_cast<char*>(rows.data()), long(rows.size()))) m.run_rows(9, rows.data(), T);
      else throw std::runtime_error("the rows end before the prompts do");
      if (out) m.read_rows(rows.data()), out->write(reinterpret_cast<const char*>(rows.data()), long(rows.size()));
      at += T;
    }
    if (!out) picks.push_back(m.pick());
    m.close(9);
  }
  if (in && in->peek() != std::istream::traits_type::eof()) throw std::runtime_error("rows are left after the last prompt");
  if (out && !out->flush()) throw std::runtime_error("the rows cannot be written");
  return picks;
}

}  // namespace mac_stage_tiny
