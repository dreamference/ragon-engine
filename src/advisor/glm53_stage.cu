#include "advisor/glm53_stage.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "backend/error.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

namespace ragon::advisor {
namespace {

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) gpu::throw_error(e, "glm53 stage: " + what);
}

template <typename T>
T* device(size_t count, const char* what) {
  T* p = nullptr;
  check(gpu::device_alloc(&p, count * sizeof(T)), what);
  return p;
}

// The same, held by `own`: a constructor that throws later frees it.
template <typename T>
T* device(gpu::DeviceBlocks& own, size_t count, const char* what) {
  void* p = nullptr;
  check(own.add(&p, count * sizeof(T)), what);
  return static_cast<T*>(p);
}

}  // namespace

Glm53StageModel::Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                 Glm53WeightFormat format, int index, const std::vector<std::string>& local_shards,
                                 int draft, bool reuse, int sessions)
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
  if (sessions < 1) throw std::invalid_argument("sessions: at least 1");
  embed_ = first == 0;
  head_ = last == cfg.layers - 1;
  const ragon::Glm53Stage st{index < 0 ? int(!embed_) : index, first, last + 1, embed_, head_, head_ && draft > 0};
  w_ = std::make_unique<Glm53Weights>(dir, cfg, st, format, local_shards);
  m_ = std::make_unique<Glm53Model>(*w_, max_chunk, max_context, draft > 0 ? draft + 1 : 0, reuse);
  row_bytes_ = uint32_t(cfg.hc_mult) * cfg.hidden * 2;
  max_rows_ = uint32_t(max_chunk);
  vocab_ = cfg.vocab;
  streams_ = device<uint8_t>(rows_, size_t(max_rows_) * row_bytes_, "streams");
  tokens_ = device<int>(rows_, max_rows_, "tokens");
  if (head_) logits_ = device<float>(rows_, size_t(draft + 1) * vocab_, "logits");
  if (head_ && draft > 0) hidden_ = device<uint8_t>(rows_, size_t(max_rows_) * cfg.hidden * 2, "hidden");
  host_logits_.resize(head_ ? size_t(draft + 1) * vocab_ : 0);
  // The conversations last: after them nothing here throws, and what a failed one leaves is closed.
  idle_.reserve(size_t(sessions));
  try {
    while (idle_.size() < size_t(sessions)) {
      auto s = std::make_unique<Glm53Session>();
      *s = m_->open_session();
      idle_.push_back(std::move(s));
    }
  } catch (...) {
    for (auto& s : idle_) m_->close_session(*s);
    throw;
  }
}

void Glm53StageModel::check_split(int layers, const std::vector<int>& cuts, int stage, int first, int last) {
  const auto stages = glm53_stages(layers, cuts);
  if (stage < 0 || size_t(stage) >= stages.size() || stages[stage].layer_begin != first ||
      stages[stage].layer_end - 1 != last)
    throw std::invalid_argument("local stage and layer range disagree with the ordered cuts");
}

size_t Glm53StageModel::plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                   int sessions, Glm53WeightFormat format, int index,
                                   const std::vector<std::string>& local_shards, int draft, bool reuse) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  const bool head = last == cfg.layers - 1;
  const ragon::Glm53Stage st{index < 0 ? int(first != 0) : index, first, last + 1, first == 0, head, head && draft > 0};
  const Glm53LoadPlan lp = Glm53Weights::plan(dir, cfg, st, format, local_shards);
  const size_t rows = size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 + size_t(max_chunk) * sizeof(int);
  return lp.held + lp.transient + Glm53Model::scratch_plan(cfg, st, max_chunk, max_context, draft > 0 ? draft + 1 : 0) +
         size_t(sessions) * Glm53Model::session_plan(cfg, st, max_context, draft > 0 ? draft + 1 : 0, reuse) + rows +
         // The head's logits twice: logits_ on the device and host_logits_ (unified memory counts against the same pool).
         (st.head ? 2 * size_t(draft + 1) * cfg.vocab * 4 : 0) +
         (st.draft ? size_t(max_chunk) * cfg.hidden * 2 : 0);
}

size_t Glm53StageModel::runtime_bytes(size_t device) { return gpu::runtime_bytes(device); }

#ifdef _WIN32
void Glm53StageModel::dedicated_memory(long* free_mb, long* total_mb) {
  size_t free = 0, total = 0;
  *free_mb = *total_mb = -1;
  if (gpu::own_memory(&free, &total) != gpu::kSuccess || !total) return;
  *free_mb = static_cast<long>(free >> 20);
  *total_mb = static_cast<long>(total >> 20);
}
#endif

Glm53StageModel::~Glm53StageModel() {
  for (auto& [id, s] : sessions_) m_->close_session(*s);
  for (auto& s : idle_) m_->close_session(*s);
  if (reuse_region_) gpu::device_free(reuse_region_);
}

int Glm53StageModel::layers() const { return w_->config().layers; }
size_t Glm53StageModel::session_bytes() const { return m_->session_bytes(); }

void Glm53StageModel::open(uint32_t id) {
  check(release(id), "a request's work");
  if (idle_.empty())
    throw gpu::MemoryError("glm53 stage: every conversation it has memory for is open (" +
                           std::to_string(sessions_.size()) + ")");
  const auto it = sessions_.emplace(id, nullptr).first;
  it->second = std::move(idle_.back());
  idle_.pop_back();
  try {
    m_->reset_session(*it->second);
  } catch (...) {
    close(id);  // a failed OPEN leaves no entry: the server's cleanup closes what the map holds
    throw;
  }
}

void Glm53StageModel::put_back(uint32_t id) {
  const auto it = sessions_.find(id);
  if (it == sessions_.end()) return;
  idle_.push_back(std::move(it->second));
  sessions_.erase(it);
}

gpu::Error Glm53StageModel::release(uint32_t id) {
  if (!knows(id)) return gpu::kSuccess;
  put_back(id);
  const gpu::Error e = gpu::stream_sync(nullptr), kept = gpu::last_error();
  return e == gpu::kSuccess ? kept : e;
}

const char* Glm53StageModel::close(uint32_t id) {
  const gpu::Error e = release(id);
  return e == gpu::kSuccess ? nullptr : gpu::error_name(e);
}

void Glm53StageModel::settle() {
  check(gpu::stream_sync(nullptr), "a request's work");
  check(gpu::last_error(), "a request's work");
}

void Glm53StageModel::end(uint32_t id) {
  settle();
  put_back(id);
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
  m_->keep_hidden(hid, int(rows), s, nullptr);
  if (k == 0) return check(gpu::last_error(), "draft");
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

namespace ragon::advisor {

Glm53StageModel::ReuseSizes Glm53StageModel::reuse_sizes() const {
  const Glm53Config& cfg = w_->config();
  const Glm53Stage& st = w_->stage();
  ReuseSizes z;
  for (int i = st.layer_begin; i < st.layer_end; ++i) (cfg.mixer[i] == Glm53Mixer::kKda ? z.kda : z.dsa) += 1;
  z.kpool = uint32_t(cfg.index_kpool);
  z.latent_row = size_t(cfg.kv_lora_rank) * 2;
  z.key_row = size_t(cfg.index_head_dim) * 2;
  z.kda_state = size_t(cfg.kda_heads) * cfg.kda_head_dim * cfg.kda_head_dim * 4;
  z.kda_conv = size_t(3) * (cfg.conv_kernel - 1) * cfg.kda_heads * cfg.kda_head_dim * 4;
  z.dsa_tail = size_t(2) * cfg.index_kpool * cfg.index_head_dim * 2;
  z.draft = st.draft ? 1 : 0;
  z.hidden = size_t(z.draft) * cfg.index_kpool * cfg.hidden * 2;
  return z;
}

size_t Glm53StageModel::reuse_kv_bytes() const {
  const ReuseSizes z = reuse_sizes();
  return size_t(z.dsa + z.draft) * (z.latent_row + z.key_row);
}

size_t Glm53StageModel::reuse_state_bytes() const {
  const ReuseSizes z = reuse_sizes();
  return size_t(z.kda) * (z.kda_state + z.kda_conv) + size_t(z.dsa) * z.dsa_tail + z.hidden;
}

uint32_t Glm53StageModel::reuse_align() const { return reuse_sizes().kpool; }

void* Glm53StageModel::reuse_region(size_t bytes) {
  if (reuse_region_) throw std::logic_error("glm53 stage: the reuse region is taken once");
  if (w_->draft() && !m_->keeps_hidden()) throw std::logic_error("glm53 stage: a drafting stage loaded without reuse");
  reuse_region_ = device<uint8_t>(bytes, "reuse region");
  return reuse_region_;
}

// The groups whose last position p (p % kpool == kpool - 1) lies in [from, to): the first such p and their count.
static void key_positions(int from, int to, int kpool, int* first, int* count) {
  int p = from / kpool * kpool + kpool - 1;
  if (p < from) p += kpool;
  *first = p;
  *count = p < to ? (to - 1 - p) / kpool + 1 : 0;
}

void Glm53StageModel::reuse_copy(const ReuseSizes& z, Glm53Session& s, uint8_t* buf, int buf_start, int buf_len,
                                 int from, int to, bool store) {
  const int layers = z.dsa + z.draft, kpool = int(z.kpool);
  for (int d = 0; d < layers; ++d) {
    // Layer d's block: latents [buf_len][512], then keys [buf_len][128] (only the groups' last positions written).
    uint8_t* lat = buf + size_t(d) * size_t(buf_len) * (z.latent_row + z.key_row);
    uint8_t* key = lat + size_t(buf_len) * z.latent_row;
    // The layer's rows [a, b) are those filed under [from, to): the draft layer's row p under p + kpool.
    const int shift = d < z.dsa ? 0 : kpool, a = std::max(from - shift, 0), b = to - shift;
    if (a >= b) continue;
    const size_t slot = size_t(a + shift - buf_start);
    uint8_t *held = reinterpret_cast<uint8_t*>(s.dsa[d].latent) + size_t(a) * z.latent_row,
            *filed = lat + slot * z.latent_row;
    check(gpu::memcpy_sync(store ? filed : held, store ? held : filed, size_t(b - a) * z.latent_row, gpu::kD2D),
          "reuse latents");
    int first = 0, count = 0;
    key_positions(a, b, kpool, &first, &count);
    if (!count) continue;
    held = reinterpret_cast<uint8_t*>(s.dsa[d].pooled) + size_t(first / kpool) * z.key_row;
    filed = key + size_t(first + shift - buf_start) * z.key_row;
    const size_t apart = kpool * z.key_row;  // a filed key every kpool positions, the cache's side by side
    check(gpu::memcpy_2d_async(store ? filed : held, store ? apart : z.key_row, store ? held : filed,
                               store ? z.key_row : apart, z.key_row, size_t(count), gpu::kD2D, nullptr),
          "reuse keys");
  }
}

void Glm53StageModel::reuse_store_kv(uint32_t id, void* buf, int buf_start, int buf_len, int from, int to) {
  Glm53Session& s = session(id);
  if (from < buf_start || to > buf_start + buf_len || from >= to || to > s.pos) {
    throw std::logic_error("glm53 stage: reuse store of [" + std::to_string(from) + ", " + std::to_string(to) + ")");
  }
  reuse_copy(reuse_sizes(), s, static_cast<uint8_t*>(buf), buf_start, buf_len, from, to, true);
  check(gpu::device_sync(), "reuse store");
}

bool Glm53StageModel::reuse_complete(uint32_t id) const {
  const Glm53Session& s = *sessions_.at(id);
  return !w_->draft() || s.draft_done == s.pos;
}

void Glm53StageModel::reuse_store_state(uint32_t id, void* dst) {
  const ReuseSizes z = reuse_sizes();
  const Glm53Session& s = session(id);
  if (s.pos % int(z.kpool) != 0) throw std::logic_error("glm53 stage: a state inside a group of the indexer");
  auto* o = static_cast<uint8_t*>(dst);
  for (size_t k = 0; k < s.kda_state.size(); ++k) {
    check(gpu::memcpy_sync(o, s.kda_state[k], z.kda_state, gpu::kD2D), "reuse store state");
    check(gpu::memcpy_sync(o + z.kda_state, s.kda_conv[k], z.kda_conv, gpu::kD2D), "reuse store conv");
    o += z.kda_state + z.kda_conv;
  }
  for (int d = 0; d < z.dsa; ++d) {
    check(gpu::memcpy_sync(o, s.dsa[d].tail, z.dsa_tail, gpu::kD2D), "reuse store tail");
    o += z.dsa_tail;
  }
  // The draft layer's own tail is not kept: its replay starts at n - kpool, where no group is unfinished.
  if (z.draft) check(gpu::memcpy_sync(o, s.draft_hidden, z.hidden, gpu::kD2D), "reuse store hidden");
}

void Glm53StageModel::reuse_restore(uint32_t id, const std::vector<PrefixKvTree::Segment>& segments, int n,
                                    const void* state, const std::vector<uint32_t>& prompt) try {
  const ReuseSizes z = reuse_sizes();
  Glm53Session& s = session(id);
  if (s.pos != 0 || n <= 0 || n % int(z.kpool) != 0 || n > max_context_ || size_t(n) >= prompt.size()) {
    throw std::logic_error("glm53 stage: reuse restore of " + std::to_string(n) + " positions into a session at " +
                           std::to_string(s.pos));
  }
  int covered = 0;
  for (const PrefixKvTree::Segment& g : segments) {
    if (g.from != covered || g.to <= g.from || g.to > n) throw std::logic_error("glm53 stage: reuse segments");
    covered = g.to;
    // The copy's direction decides which side is written: the store's buffer is only read here.
    reuse_copy(z, s, static_cast<uint8_t*>(const_cast<void*>(g.buf)), g.buf_start, g.buf_len, g.from, g.to, false);
  }
  // A stage without DSA layers or the draft layer keeps no cache: its state alone is the prefix.
  if (z.dsa + z.draft > 0 && covered != n) throw std::logic_error("glm53 stage: reuse segments end at " + std::to_string(covered));
  const auto* in = static_cast<const uint8_t*>(state);
  for (size_t k = 0; k < s.kda_state.size(); ++k) {
    check(gpu::memcpy_sync(s.kda_state[k], in, z.kda_state, gpu::kD2D), "reuse restore state");
    check(gpu::memcpy_sync(s.kda_conv[k], in + z.kda_state, z.kda_conv, gpu::kD2D), "reuse restore conv");
    in += z.kda_state + z.kda_conv;
  }
  for (int d = 0; d < z.dsa; ++d) {
    check(gpu::memcpy_sync(s.dsa[d].tail, in, z.dsa_tail, gpu::kD2D), "reuse restore tail");
    in += z.dsa_tail;
  }
  if (z.draft) {
    // The draft layer's rows [0, n - kpool) are back; the last kpool run again, with the new prompt's tokens: row
    // n - 1 reads the token at n, which the stored prompt may not share. A run takes at most max_rows_ rows.
    const int kpool = int(z.kpool);
    auto* rows = reinterpret_cast<const gpu::bf16*>(in);
    s.draft_pos = n - kpool;
    s.draft_mark_pos = -1;
    for (int at = 0; at < kpool; at += int(max_rows_)) {
      const int m = std::min(int(max_rows_), kpool - at);
      const gpu::bf16* hidden = rows + size_t(at) * w_->config().hidden;
      m_->draft(hidden, prompt.data() + s.draft_pos + 1, m, s.draft_pos, s, logits_, nullptr);
      m_->keep_hidden(hidden, m, s, nullptr);
    }
  }
  check(gpu::device_sync(), "reuse restore");
  check(gpu::last_error(), "reuse restore");  // a failure that no call above returned
  s.pos = n;
} catch (...) {
  // The caller closes the session: no copy may still write to it. The runtime also keeps a failed call as the thread's
  // last error, which the next run's forward check would take for its own. A lost device fails that run by itself.
  (void)gpu::device_sync();
  (void)gpu::last_error();
  throw;
}

}  // namespace ragon::advisor
