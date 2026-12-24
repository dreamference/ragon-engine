#include "advisor/glm53_stage.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "advisor/glm53_picks.hpp"
#include "backend/call_error.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

namespace ragon::advisor {
namespace {

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) gpu::call_failed(e, "glm53 stage: " + what);
}
// Also for the reuse store's copies: a restore that fails, for lack of memory too, reads the prompt from its start.
void check_start(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) gpu::start_failed(e, "glm53 stage: " + what);
}


}  // namespace

Glm53StageModel::Glm53StageModel(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                 Glm53WeightFormat format, int index, const std::vector<std::string>& local_shards,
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
  const ragon::Glm53Stage st{index < 0 ? int(!embed_) : index, first, last + 1, embed_, head_, head_ && draft > 0};
  w_ = std::make_unique<Glm53Weights>(dir, cfg, st, format, local_shards);
  m_ = std::make_unique<Glm53Model>(*w_, max_chunk, max_context, draft > 0 ? draft + 1 : 0);
  row_bytes_ = uint32_t(cfg.hc_mult) * cfg.hidden * 2;
  max_rows_ = uint32_t(max_chunk);
  vocab_ = cfg.vocab;
  streams_ = device(size_t(max_rows_) * row_bytes_, "streams");
  tokens_ = static_cast<int*>(device(max_rows_ * sizeof(int), "tokens"));
  if (head_) logits_ = static_cast<float*>(device(size_t(draft + 1) * vocab_ * sizeof(float), "logits"));
  if (head_ && draft > 0) hidden_ = device(size_t(max_rows_) * cfg.hidden * 2, "hidden");
  if (head_) picks_ = std::make_unique<Glm53Picks>(*m_, uint32_t(draft + 1), uint32_t(vocab_));
}

void Glm53StageModel::check_split(int layers, const std::vector<int>& cuts, int stage, int first, int last) {
  const auto stages = glm53_stages(layers, cuts);
  if (stage < 0 || size_t(stage) >= stages.size() || stages[stage].layer_begin != first ||
      stages[stage].layer_end - 1 != last)
    throw std::invalid_argument("local stage and layer range disagree with the ordered cuts");
}

size_t Glm53StageModel::plan_bytes(const std::string& dir, int first, int last, int max_chunk, int max_context,
                                   int sessions, Glm53WeightFormat format, int index,
                                   const std::vector<std::string>& local_shards, int draft) {
  const Glm53Config cfg = Glm53Config::from_file(dir + "/config.json");
  const bool head = last == cfg.layers - 1;
  const ragon::Glm53Stage st{index < 0 ? int(first != 0) : index, first, last + 1, first == 0, head, head && draft > 0};
  const Glm53LoadPlan lp = Glm53Weights::plan(dir, cfg, st, format, local_shards);
  const size_t rows = size_t(max_chunk) * cfg.hc_mult * cfg.hidden * 2 + size_t(max_chunk) * sizeof(int);
  return lp.held + lp.transient + Glm53Model::scratch_plan(cfg, st, max_chunk, max_context) +
         size_t(sessions) * Glm53Model::session_plan(cfg, st, max_context, draft > 0 ? draft + 1 : 0) + rows +
         // The head's logits twice: logits_ on the device and picks_'s copy (unified memory counts against the same pool).
         (st.head ? 2 * size_t(draft + 1) * cfg.vocab * 4 : 0) +
         (st.draft ? size_t(max_chunk) * cfg.hidden * 2 : 0);
}

#ifdef _WIN32
void Glm53StageModel::dedicated_memory(long* free_mb, long* total_mb) {
  size_t free = 0, total = 0;
  *free_mb = *total_mb = -1;
  if (gpu::own_memory(&free, &total, true) != gpu::kSuccess || !total) return;
  *free_mb = static_cast<long>(free >> 20);
  *total_mb = static_cast<long>(total >> 20);
}
#endif

Glm53StageModel::~Glm53StageModel() {
  for (auto& [id, s] : sessions_) m_->close_session(*s);
}

void* Glm53StageModel::device(size_t bytes, const char* what) {
  owned_.emplace_back();  // the owner's place first, as Glm53Model::alloc
  void* p = nullptr;
  check_start(gpu::device_alloc(&p, bytes), what);
  owned_.back().reset(p);
  return p;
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

gpu::Error Glm53StageModel::release(uint32_t id) {
  const auto it = sessions_.find(id);
  if (it == sessions_.end()) return gpu::kSuccess;
  const gpu::Error e = m_->close_session(*it->second);
  sessions_.erase(it);
  return e;
}

void Glm53StageModel::close(uint32_t id) {
  if (const gpu::Error e = release(id); e != gpu::kSuccess)
    std::fprintf(stderr, "glm53 stage %d: conversation %u: release failed (%s): its memory may not be back\n",
                 w_->stage().index, id, gpu::error_name(e));
}

void Glm53StageModel::settle() {
  check(gpu::stream_sync(nullptr), "a request's work");
  check(gpu::last_error(), "a request's work");
}

void Glm53StageModel::end(uint32_t id) {
  settle();
  check(release(id), "a request's memory");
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
  gpu::calls([&] {
    m_->embed(tokens_, int(n), x, nullptr);
    m_->forward(x, int(n), s, nullptr);
    check(gpu::last_error(), "forward");
  });
  last_n_ = n;
}

void Glm53StageModel::run_rows(uint32_t id, const uint8_t* rows, uint32_t n) {
  if (embed_) throw std::logic_error("glm53 stage: rows into the stage with the embedding");
  Glm53Session& s = session(id);
  check_room(s, n);
  check(gpu::memcpy_sync(streams_, rows, size_t(n) * row_bytes_, gpu::kH2D), "rows in");
  gpu::calls([&] {
    m_->forward(static_cast<gpu::bf16*>(streams_), int(n), s, nullptr);
    check(gpu::last_error(), "forward");
  });
  last_n_ = n;
}

void Glm53StageModel::read_rows(uint8_t* rows) {
  check(gpu::memcpy_sync(rows, streams_, size_t(last_n_) * row_bytes_, gpu::kD2H), "rows out");
}

std::vector<Pick> Glm53StageModel::picks(uint32_t n) {
  if (!head_ || n == 0 || n > last_n_) throw std::logic_error("glm53 stage: picks() needs the head and a run's rows");
  if (n > uint32_t(draft_ + 1)) throw std::logic_error("glm53 stage: picks of more rows than a drafted batch");
  const auto* first = static_cast<const gpu::bf16*>(streams_) + size_t(last_n_ - n) * (row_bytes_ / 2);
  gpu::calls([&] { m_->head(first, int(n), logits_, nullptr); });
  return picks_->start(logits_, n);
}

void Glm53StageModel::digests(std::vector<Pick>* picks) { picks_->finish(picks); }

void Glm53StageModel::rewind(uint32_t id, uint64_t pos) {
  Glm53Session& s = session(id);
  gpu::calls([&] {
    m_->rewind(s, int(pos), nullptr);
    check(gpu::last_error(), "rewind");
  });
  last_n_ = 0;  // the run's rows are no longer what the conversation holds
}

void Glm53StageModel::draft(uint32_t id, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) {
  if (!w_->draft()) throw std::logic_error("glm53 stage: no draft layer (draft 0, or not the last stage)");
  if (rows == 0 || rows > last_n_) throw std::logic_error("glm53 stage: draft over rows the last run did not have");
  Glm53Session& s = session(id);
  const int start = s.pos - int(last_n_);
  auto* hid = static_cast<gpu::bf16*>(hidden_);
  gpu::calls([&] {
    m_->final_hidden(static_cast<const gpu::bf16*>(streams_), int(rows), hid, nullptr);
    m_->draft(hid, next, int(rows), start, s, logits_, nullptr);
    if (k == 0) return check(gpu::last_error(), "draft");
    m_->draft_mark(s, nullptr);  // the steps below are drafts: the next draft() starts again here
    out[0] = m_->draft_token(logits_);
    for (uint32_t i = 1; i < k; ++i) {
      const int n = i == 1 ? int(rows) : 1;  // the last output row is the next step's hidden
      m_->draft(m_->draft_out() + size_t(n - 1) * w_->config().hidden, &out[i - 1], 1, s.draft_pos, s, logits_,
                nullptr);
      out[i] = m_->draft_token(logits_);
    }
    check(gpu::last_error(), "draft");
  });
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
  return z;
}

size_t Glm53StageModel::reuse_kv_bytes() const {
  const ReuseSizes z = reuse_sizes();
  return size_t(z.dsa) * (z.latent_row + z.key_row);
}

size_t Glm53StageModel::reuse_state_bytes() const {
  const ReuseSizes z = reuse_sizes();
  return size_t(z.kda) * (z.kda_state + z.kda_conv) + size_t(z.dsa) * z.dsa_tail;
}

uint32_t Glm53StageModel::reuse_align() const { return reuse_sizes().kpool; }

void* Glm53StageModel::reuse_region(size_t bytes) {
  if (reuse_region_) throw std::logic_error("glm53 stage: the reuse region is taken once");
  reuse_region_ = device(bytes, "reuse region");
  return reuse_region_;
}

// The groups whose last position p (p % kpool == kpool - 1) lies in [from, to): the first such p and their count.
static void key_positions(int from, int to, int kpool, int* first, int* count) {
  int p = from / kpool * kpool + kpool - 1;
  if (p < from) p += kpool;
  *first = p;
  *count = p < to ? (to - 1 - p) / kpool + 1 : 0;
}

void Glm53StageModel::reuse_store_kv(uint32_t id, void* buf, int buf_start, int buf_len, int from, int to) {
  const ReuseSizes z = reuse_sizes();
  const Glm53Session& s = session(id);
  if (from < buf_start || to > buf_start + buf_len || from >= to || to > s.pos) {
    throw std::logic_error("glm53 stage: reuse store of [" + std::to_string(from) + ", " + std::to_string(to) + ")");
  }
  int kfirst = 0, kcount = 0;
  key_positions(from, to, int(z.kpool), &kfirst, &kcount);
  auto* base = static_cast<uint8_t*>(buf);
  for (size_t d = 0; d < s.dsa.size(); ++d) {
    // Layer d's block: latents [buf_len][512], then keys [buf_len][128] (only the groups' last positions written).
    uint8_t* lat = base + d * size_t(buf_len) * (z.latent_row + z.key_row);
    uint8_t* key = lat + size_t(buf_len) * z.latent_row;
    check_start(gpu::memcpy_sync(lat + size_t(from - buf_start) * z.latent_row,
                           reinterpret_cast<const uint8_t*>(s.dsa[d].latent) + size_t(from) * z.latent_row,
                           size_t(to - from) * z.latent_row, gpu::kD2D),
          "reuse store latents");
    if (kcount) {
      check_start(gpu::memcpy_2d_async(key + size_t(kfirst - buf_start) * z.key_row, z.kpool * z.key_row,
                                 reinterpret_cast<const uint8_t*>(s.dsa[d].pooled) + size_t(kfirst / z.kpool) * z.key_row,
                                 z.key_row, z.key_row, size_t(kcount), gpu::kD2D, nullptr),
            "reuse store keys");
    }
  }
  check_start(gpu::device_sync(), "reuse store");
}

void Glm53StageModel::reuse_store_state(uint32_t id, void* dst) {
  const ReuseSizes z = reuse_sizes();
  const Glm53Session& s = session(id);
  if (s.pos % int(z.kpool) != 0) throw std::logic_error("glm53 stage: a state inside a group of the indexer");
  auto* o = static_cast<uint8_t*>(dst);
  for (size_t k = 0; k < s.kda_state.size(); ++k) {
    check_start(gpu::memcpy_sync(o, s.kda_state[k], z.kda_state, gpu::kD2D), "reuse store state");
    check_start(gpu::memcpy_sync(o + z.kda_state, s.kda_conv[k], z.kda_conv, gpu::kD2D), "reuse store conv");
    o += z.kda_state + z.kda_conv;
  }
  for (const auto& c : s.dsa) {
    check_start(gpu::memcpy_sync(o, c.tail, z.dsa_tail, gpu::kD2D), "reuse store tail");
    o += z.dsa_tail;
  }
}

void Glm53StageModel::reuse_restore(uint32_t id, const std::vector<PrefixKvTree::Segment>& segments, int n,
                                    const void* state) try {
  const ReuseSizes z = reuse_sizes();
  Glm53Session& s = session(id);
  if (s.pos != 0 || n <= 0 || n % int(z.kpool) != 0 || n > max_context_) {
    throw std::logic_error("glm53 stage: reuse restore of " + std::to_string(n) + " positions into a session at " +
                           std::to_string(s.pos));
  }
  int covered = 0;
  for (const PrefixKvTree::Segment& g : segments) {
    if (g.from != covered || g.to <= g.from || g.to > n) throw std::logic_error("glm53 stage: reuse segments");
    covered = g.to;
    int kfirst = 0, kcount = 0;
    key_positions(g.from, g.to, int(z.kpool), &kfirst, &kcount);
    const auto* base = static_cast<const uint8_t*>(g.buf);
    for (size_t d = 0; d < s.dsa.size(); ++d) {
      const uint8_t* lat = base + d * size_t(g.buf_len) * (z.latent_row + z.key_row);
      const uint8_t* key = lat + size_t(g.buf_len) * z.latent_row;
      check_start(gpu::memcpy_sync(reinterpret_cast<uint8_t*>(s.dsa[d].latent) + size_t(g.from) * z.latent_row,
                             lat + size_t(g.from - g.buf_start) * z.latent_row, size_t(g.to - g.from) * z.latent_row,
                             gpu::kD2D),
            "reuse restore latents");
      if (kcount) {
        check_start(gpu::memcpy_2d_async(
                              reinterpret_cast<uint8_t*>(s.dsa[d].pooled) + size_t(kfirst / z.kpool) * z.key_row,
                                   z.key_row, key + size_t(kfirst - g.buf_start) * z.key_row, z.kpool * z.key_row,
                                   z.key_row, size_t(kcount), gpu::kD2D, nullptr),
              "reuse restore keys");
      }
    }
  }
  // A stage without DSA layers keeps no cache: its state alone is the prefix.
  if (z.dsa > 0 && covered != n) throw std::logic_error("glm53 stage: reuse segments end at " + std::to_string(covered));
  const auto* in = static_cast<const uint8_t*>(state);
  for (size_t k = 0; k < s.kda_state.size(); ++k) {
    check_start(gpu::memcpy_sync(s.kda_state[k], in, z.kda_state, gpu::kD2D), "reuse restore state");
    check_start(gpu::memcpy_sync(s.kda_conv[k], in + z.kda_state, z.kda_conv, gpu::kD2D), "reuse restore conv");
    in += z.kda_state + z.kda_conv;
  }
  for (const auto& c : s.dsa) {
    check_start(gpu::memcpy_sync(c.tail, in, z.dsa_tail, gpu::kD2D), "reuse restore tail");
    in += z.dsa_tail;
  }
  check_start(gpu::device_sync(), "reuse restore");
  s.pos = n;
} catch (...) {
  // The caller closes the session: no copy may still write to it. The runtime also keeps a failed call as the thread's
  // last error, which the next run's forward check would take for its own. A lost device fails that run by itself.
  (void)gpu::device_sync();
  (void)gpu::last_error();
  throw;
}

}  // namespace ragon::advisor
