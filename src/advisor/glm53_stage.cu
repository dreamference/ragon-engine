#include "advisor/glm53_stage.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

namespace ragon::advisor {
namespace {

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) throw std::runtime_error("glm53 stage: " + what + ": " + gpu::error_string(e));
}

template <typename T>
T* device(size_t count, const char* what) {
  T* p = nullptr;
  check(gpu::device_alloc(&p, count * sizeof(T)), what);
  return p;
}

}  // namespace

Glm53StageModel::Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context)
    : max_context_(max_context) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  if (first < 0 || last < first || last >= cfg.layers) {
    throw std::invalid_argument("layers " + std::to_string(first) + "-" + std::to_string(last) + " of a model with " +
                                std::to_string(cfg.layers));
  }
  // The largest message is 64 MiB (link.hpp): 2,048 rows of 32,768 bytes.
  if (max_chunk < 1 || size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 > (64u << 20)) {
    throw std::invalid_argument("max_chunk " + std::to_string(max_chunk) + ": 1 to 2,048 rows");
  }
  embed_ = first == 0;
  head_ = last == cfg.layers - 1;
  const ragon::Glm53Stage st{embed_ ? 0 : 1, first, last + 1, embed_, head_};
  w_ = std::make_unique<Glm53Weights>(dir, cfg, st);
  m_ = std::make_unique<Glm53Model>(*w_, max_chunk, max_context);
  row_bytes_ = uint32_t(cfg.hc_mult) * cfg.hidden * 2;
  max_rows_ = uint32_t(max_chunk);
  vocab_ = cfg.vocab;
  streams_ = device<uint8_t>(size_t(max_rows_) * row_bytes_, "streams");
  tokens_ = device<int>(max_rows_, "tokens");
  if (head_) logits_ = device<float>(size_t(vocab_), "logits");
  host_logits_.resize(head_ ? vocab_ : 0);
}

size_t Glm53StageModel::plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                   int sessions) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  const ragon::Glm53Stage st{first == 0 ? 0 : 1, first, last + 1, first == 0, last == cfg.layers - 1};
  const Glm53LoadPlan lp = Glm53Weights::plan(dir, cfg, st);
  const size_t rows = size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 + size_t(max_chunk) * sizeof(int);
  return lp.held + lp.transient + Glm53Model::scratch_plan(cfg, st, max_chunk, max_context) +
         size_t(sessions) * Glm53Model::session_plan(cfg, st, max_context) + rows +
         (st.head ? size_t(cfg.vocab) * 4 : 0);
}

Glm53StageModel::~Glm53StageModel() {
  for (auto& [id, s] : sessions_) m_->close_session(*s);
  gpu::device_free(streams_);
  gpu::device_free(tokens_);
  if (logits_) gpu::device_free(logits_);
}

int Glm53StageModel::layers() const { return w_->config().layers; }
size_t Glm53StageModel::session_bytes() const { return m_->session_bytes(); }

void Glm53StageModel::open(uint32_t id) {
  close(id);
  sessions_[id] = std::make_unique<Glm53Session>(m_->open_session());
}

void Glm53StageModel::close(uint32_t id) {
  auto it = sessions_.find(id);
  if (it == sessions_.end()) return;
  m_->close_session(*it->second);
  sessions_.erase(it);
}

Glm53Session& Glm53StageModel::session(uint32_t id) {
  auto it = sessions_.find(id);
  if (it == sessions_.end()) throw std::logic_error("glm53 stage: session " + std::to_string(id) + " is not open");
  return *it->second;
}

uint64_t Glm53StageModel::position(uint32_t id) const {
  auto it = sessions_.find(id);
  if (it == sessions_.end()) throw std::logic_error("glm53 stage: session " + std::to_string(id) + " is not open");
  return uint64_t(it->second->pos);
}

void Glm53StageModel::check_room(const Glm53Session& s, uint32_t n) const {
  if (n < 1 || n > max_rows_) throw std::invalid_argument("glm53 stage: 1 to max_chunk rows per run");
  if (s.pos + int64_t(n) > max_context_) {
    throw std::length_error("context of " + std::to_string(max_context_) + " tokens exceeded at " +
                            std::to_string(s.pos + n));
  }
}

void Glm53StageModel::run_tokens(uint32_t id, const uint32_t* tokens, uint32_t n) {
  if (!embed_) throw std::logic_error("glm53 stage: tokens into a stage without the embedding");
  Glm53Session& s = session(id);
  check_room(s, n);
  for (uint32_t i = 0; i < n; ++i) {
    if (tokens[i] >= uint32_t(vocab_)) throw std::invalid_argument("token " + std::to_string(tokens[i]) + " >= vocab");
  }
  check(gpu::memcpy_sync(tokens_, tokens, n * sizeof(int), gpu::kH2D), "tokens");
  auto* x = static_cast<gpu::bf16*>(streams_);
  m_->embed(tokens_, int(n), x, nullptr);
  m_->forward(x, int(n), s, nullptr);
  check(gpu::last_error(), "forward");
  last_n_ = n;
}

void Glm53StageModel::run_rows(uint32_t id, const uint8_t* rows, uint32_t n) {
  if (embed_) throw std::logic_error("glm53 stage: rows into the stage with the embedding");
  Glm53Session& s = session(id);
  check_room(s, n);
  check(gpu::memcpy_sync(streams_, rows, size_t(n) * row_bytes_, gpu::kH2D), "rows in");
  m_->forward(static_cast<gpu::bf16*>(streams_), int(n), s, nullptr);
  check(gpu::last_error(), "forward");
  last_n_ = n;
}

void Glm53StageModel::read_rows(uint8_t* rows) {
  check(gpu::memcpy_sync(rows, streams_, size_t(last_n_) * row_bytes_, gpu::kD2H), "rows out");
}

Pick Glm53StageModel::pick() {
  if (!head_ || last_n_ == 0) throw std::logic_error("glm53 stage: pick() needs the head and a run");
  const auto* last = static_cast<const gpu::bf16*>(streams_) + size_t(last_n_ - 1) * (row_bytes_ / 2);
  m_->head(last, 1, logits_, nullptr);
  check(gpu::memcpy_sync(host_logits_.data(), logits_, host_logits_.size() * 4, gpu::kD2H), "logits");
  return pick_of(host_logits_.data(), host_logits_.size());
}

}  // namespace ragon::advisor
