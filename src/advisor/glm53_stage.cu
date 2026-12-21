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

Glm53StageModel::Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                 int draft)
    : max_context_(max_context), draft_(draft) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  if (first < 0 || last < first || last >= cfg.layers) {
    throw std::invalid_argument("layers " + std::to_string(first) + "-" + std::to_string(last) + " of a model with " +
                                std::to_string(cfg.layers));
  }
  // The largest message is 64 MiB (link.hpp): 2,048 rows of 32,768 bytes.
  if (max_chunk < 1 || size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 > (64u << 20)) {
    throw std::invalid_argument("max_chunk " + std::to_string(max_chunk) + ": 1 to 2,048 rows");
  }
  if (draft < 0 || draft + 1 > max_chunk) throw std::invalid_argument("draft: 0 to max_chunk - 1 tokens");
  embed_ = first == 0;
  head_ = last == cfg.layers - 1;
  const ragon::Glm53Stage st{embed_ ? 0 : 1, first, last + 1, embed_, head_, head_ && draft > 0};
  w_ = std::make_unique<Glm53Weights>(dir, cfg, st);
  m_ = std::make_unique<Glm53Model>(*w_, max_chunk, max_context, draft > 0 ? draft + 1 : 0);
  row_bytes_ = uint32_t(cfg.hc_mult) * cfg.hidden * 2;
  max_rows_ = uint32_t(max_chunk);
  vocab_ = cfg.vocab;
  streams_ = device<uint8_t>(size_t(max_rows_) * row_bytes_, "streams");
  tokens_ = device<int>(max_rows_, "tokens");
  if (head_) logits_ = device<float>(size_t(draft + 1) * vocab_, "logits");
  if (head_ && draft > 0) hidden_ = device<uint8_t>(size_t(max_rows_) * cfg.hidden * 2, "hidden");
  host_logits_.resize(head_ ? size_t(draft + 1) * vocab_ : 0);
}

size_t Glm53StageModel::plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                   int sessions, int draft) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  const bool head = last == cfg.layers - 1;
  const ragon::Glm53Stage st{first == 0 ? 0 : 1, first, last + 1, first == 0, head, head && draft > 0};
  const Glm53LoadPlan lp = Glm53Weights::plan(dir, cfg, st);
  const size_t rows = size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 + size_t(max_chunk) * sizeof(int);
  return lp.held + lp.transient + Glm53Model::scratch_plan(cfg, st, max_chunk, max_context) +
         size_t(sessions) * Glm53Model::session_plan(cfg, st, max_context, draft > 0 ? draft + 1 : 0) + rows +
         // The head's logits twice: logits_ on the device and host_logits_ (unified memory counts against the same pool).
         (st.head ? 2 * size_t(draft + 1) * cfg.vocab * 4 : 0) +
         (st.draft ? size_t(max_chunk) * cfg.hidden * 2 : 0);
}

Glm53StageModel::~Glm53StageModel() {
  for (auto& [id, s] : sessions_) m_->close_session(*s);
  gpu::device_free(streams_);
  gpu::device_free(tokens_);
  if (logits_) gpu::device_free(logits_);
  if (hidden_) gpu::device_free(hidden_);
}

int Glm53StageModel::layers() const { return w_->config().layers; }
size_t Glm53StageModel::session_bytes() const { return m_->session_bytes(); }

void Glm53StageModel::open(uint32_t id) {
  close(id);
  const auto it = sessions_.emplace(id, std::make_unique<Glm53Session>()).first;
  try {
    *it->second = m_->open_session();
  } catch (...) {
    sessions_.erase(it);  // a failed OPEN leaves no entry: the server's cleanup closes what the map holds
    throw;
  }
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

std::vector<Pick> Glm53StageModel::picks(uint32_t n) {
  if (!head_ || n == 0 || n > last_n_) throw std::logic_error("glm53 stage: picks() needs the head and a run's rows");
  if (n > uint32_t(draft_ + 1)) throw std::logic_error("glm53 stage: picks of more rows than a drafted batch");
  const auto* first = static_cast<const gpu::bf16*>(streams_) + size_t(last_n_ - n) * (row_bytes_ / 2);
  m_->head(first, int(n), logits_, nullptr);
  const size_t V = size_t(vocab_);
  check(gpu::memcpy_sync(host_logits_.data(), logits_, n * V * 4, gpu::kD2H), "logits");
  std::vector<Pick> p;
  for (uint32_t r = 0; r < n; ++r) p.push_back(pick_of(host_logits_.data() + r * V, V));
  return p;
}

void Glm53StageModel::rewind(uint32_t id, uint64_t pos) {
  Glm53Session& s = session(id);
  m_->rewind(s, int(pos), nullptr);
  check(gpu::last_error(), "rewind");
  last_n_ = 0;  // the run's rows are no longer what the conversation holds
}

void Glm53StageModel::draft(uint32_t id, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) {
  if (!w_->draft()) throw std::logic_error("glm53 stage: no draft layer (draft 0, or not the last stage)");
  if (rows == 0 || rows > last_n_) throw std::logic_error("glm53 stage: draft over rows the last run did not have");
  Glm53Session& s = session(id);
  const int start = s.pos - int(last_n_);
  auto* hid = static_cast<gpu::bf16*>(hidden_);
  m_->final_hidden(static_cast<const gpu::bf16*>(streams_), int(rows), hid, nullptr);
  const size_t V = size_t(vocab_);
  auto argmax = [&]() {
    check(gpu::memcpy_sync(host_logits_.data(), logits_, V * 4, gpu::kD2H), "draft logits");
    return pick_of(host_logits_.data(), V).token;
  };
  m_->draft(hid, next, int(rows), start, s, logits_, nullptr);
  if (k == 0) return;
  m_->draft_mark(s, nullptr);  // the steps below are drafts: the next draft() starts again here
  out[0] = argmax();
  for (uint32_t i = 1; i < k; ++i) {
    const int n = i == 1 ? int(rows) : 1;  // the last output row is the next step's hidden
    m_->draft(m_->draft_out() + size_t(n - 1) * w_->config().hidden, &out[i - 1], 1, s.draft_pos, s, logits_,
              nullptr);
    out[i] = argmax();
  }
  check(gpu::last_error(), "draft");
}

}  // namespace ragon::advisor
