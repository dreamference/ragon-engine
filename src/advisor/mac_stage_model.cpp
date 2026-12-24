#include "advisor/mac_stage_model.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace ragon::advisor::mac {
namespace {

constexpr uint32_t kExpertsPerToken = 10, kGroup = 4;  // kernels.metal's kPicks and the sparse attention's groups
constexpr const char* kMultipliers = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";

uint16_t to_bf16(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f), rounded = u + 0x7FFF + (u >> 16 & 1);
  if ((u & 0x7F800000) == 0x7F800000 || (rounded & 0x7F800000) == 0x7F800000)
    throw std::domain_error("a stream of this stage's last layer is " + std::to_string(f) + ", which BF16 does not hold");
  return uint16_t(rounded >> 16);
}

// One of the config's numbers. It is checked before it is converted: converted first, 4294967392 (2^32 + 96) and 96.5
// both read as 96.
uint32_t whole_number(const nlohmann::json& text, const char* key) {
  const auto& v = text.at(key);
  if (!v.is_number_unsigned() || v.get<uint64_t>() > UINT32_MAX)
    throw std::runtime_error("config.json: " + std::string(key) + " is " + v.dump() + ", not a whole number from 0 to " + std::to_string(UINT32_MAX));
  return v.get<uint32_t>();
}

}  // namespace

ModelConfig read_model_config(const std::filesystem::path& dir) {
  std::ifstream f(dir / "config.json");
  if (!f) throw std::runtime_error("cannot open config.json");
  try {
    const auto text = nlohmann::json::parse(f).at("text_config");
    const uint32_t experts = whole_number(text, "num_experts_per_tok"), group = whole_number(text, "indexer_compress_ratio");
    const uint32_t budget = whole_number(text, "indexer_budget");
    if (experts != kExpertsPerToken || group != kGroup || !budget || budget % kGroup)
      throw std::runtime_error("config.json: " + std::to_string(experts) + " experts a token and " + std::to_string(budget) +
                               " tokens in groups of " + std::to_string(group) + "; the kernels take " +
                               std::to_string(kExpertsPerToken) + " experts and whole groups of " + std::to_string(kGroup));
    const uint32_t vocabulary = whole_number(text, "vocab_size");
    if (!vocabulary) throw std::runtime_error("config.json: a vocabulary of 0 tokens");
    return {whole_number(text, "eos_token_id"), vocabulary, budget / kGroup};
  } catch (const nlohmann::json::exception& e) {
    throw std::runtime_error(std::string("config.json: ") + e.what());
  }
}

MacStageModel::MacStageModel(MacStage& stage, std::unique_ptr<StageLayers> layers, const ModelConfig& config)
    : stage_(stage), layers_(std::move(layers)), vocabulary_(config.vocabulary) {
  if ((has_embed() || has_head()) && layers_->vocabulary() != vocabulary_)
    throw std::runtime_error("config.json names a vocabulary of " + std::to_string(vocabulary_) + ", and the stage's matrix has " +
                             std::to_string(layers_->vocabulary()) + " rows");
  if (!has_embed()) return;
  const auto& p = stage.weights().at(kMultipliers);
  std::array<int64_t, metal::NgramRows::kGram> m;
  if (p.tensor.dtype != "I64" || p.tensor.bytes != sizeof m) throw std::runtime_error(std::string(kMultipliers) + " is not three I64 values");
  std::memcpy(m.data(), stage.weights().host(p), sizeof m);
  ngrams_.emplace(m.data(), config.eos);
}

MacStageModel::~MacStageModel() { layers_->drop(); }

void MacStageModel::open(uint32_t session) {
  if (session_) throw std::runtime_error("a Mac stage holds one session, and session " + std::to_string(session_->id) + " is open");
  layers_->start();
  session_ = Session{session, 0, 0, false, ngrams_};
}

const char* MacStageModel::close(uint32_t session) {
  if (!knows(session)) return nullptr;
  session_.reset();
  layers_->drop();
  return nullptr;
}

MacStageModel::Session& MacStageModel::admit(uint32_t session, uint32_t n) {
  if (!knows(session)) throw std::runtime_error("session " + std::to_string(session) + " is not open");
  if (session_->failed) throw std::runtime_error("a run of session " + std::to_string(session) + " failed: it can only be closed");
  if (!n || n > max_rows()) throw std::length_error("a run is 1 to " + std::to_string(max_rows()) + " positions, not " + std::to_string(n));
  if (n > max_context() - session_->position)
    throw std::length_error("a session holds " + std::to_string(max_context()) + " positions: " + std::to_string(n) + " more at " +
                            std::to_string(session_->position) + " are too many");
  return *session_;
}

void MacStageModel::advance(Session& s, uint32_t n) {
  layers_->run(n);
  s.position += n, s.last = n, s.failed = false;
}

void MacStageModel::run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) {
  if (!has_embed()) throw std::logic_error("only stage 0 takes tokens");
  Session& s = admit(session, n);
  for (uint32_t i = 0; i < n; ++i)
    if (tokens[i] >= vocab())
      throw std::out_of_range("token " + std::to_string(tokens[i]) + " is past the vocabulary of " + std::to_string(vocab()));
  s.failed = true, s.last = 0;
  const std::vector<int64_t> ids(tokens, tokens + n);
  std::vector<uint64_t> rows(size_t(n) * metal::NgramRows::kHeads);
  s.ngrams->next(ids.data(), n, rows.data());
  stage_.table()->gather(rows, layers_->table_weights(), layers_->table_scales());
  layers_->embed({tokens, n});
  advance(s, n);
}

void MacStageModel::run_rows(uint32_t session, const uint8_t* rows, uint32_t n) {
  if (has_embed()) throw std::logic_error("stage 0 takes tokens");
  Session& s = admit(session, n);
  s.failed = true, s.last = 0;
  const auto h = layers_->streams().first(size_t(n) * layers_->row_values());
  for (size_t i = 0; i < h.size(); ++i) {
    uint16_t v;
    std::memcpy(&v, rows + 2 * i, 2);
    h[i] = std::bit_cast<float>(uint32_t(v) << 16);
  }
  advance(s, n);
}

const MacStageModel::Session& MacStageModel::ran() const {
  if (!session_ || !session_->last) throw std::logic_error("no run has left rows");
  return *session_;
}

void MacStageModel::read_rows(uint8_t* rows) {
  const auto h = layers_->streams().first(size_t(ran().last) * layers_->row_values());
  for (size_t i = 0; i < h.size(); ++i) {
    const uint16_t v = to_bf16(h[i]);
    std::memcpy(rows + 2 * i, &v, 2);
  }
}

std::vector<Pick> MacStageModel::picks(uint32_t n) {
  if (!has_head()) throw std::logic_error("only the last stage has the head");
  const uint32_t last = ran().last;
  if (!n || n > last) throw std::logic_error("picks of " + std::to_string(n) + " rows, and the last run left " + std::to_string(last));
  std::vector<Pick> out;
  for (uint32_t row = last - n; row < last; ++row) {
    const auto logits = layers_->logits(row);
    out.push_back(pick_of(logits.data(), logits.size()));
  }
  return out;
}

void MacStageModel::rewind(uint32_t, uint64_t) {
  throw std::logic_error("a Mac stage keeps no state to go back to: it verifies no drafts");
}

void MacStageModel::draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) {
  throw std::logic_error("a Mac stage has no draft model");
}

}  // namespace ragon::advisor::mac
