#include "core/glm53_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

#include "backend/error.hpp"
#include "backend/runtime.hpp"
#include "core/glm53/draft.cuh"
#include "core/glm53/kda.cuh"
#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.cuh"
#include "core/glm53/mhc.cuh"
#include "core/glm53/moe.cuh"
#include "core/kernels.cuh"

namespace ragon {
namespace k = kernels::glm53;
namespace {

constexpr int kStreams = 4;

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) gpu::throw_error(e, "glm53 model: " + what);
}

// One DSA layer's cache for one session: latents [ctx][512], pooled keys [ctx/4 + 1][128], tail [2][4][128] (BF16).
size_t dsa_cache_bytes(const Glm53Config& c, int ctx) {
  return (size_t(ctx) * c.kv_lora_rank + size_t(ctx / c.index_kpool + 1) * c.index_head_dim +
          size_t(2) * c.index_kpool * c.index_head_dim) * 2;
}

// The states a run of draft_rows rows leaves for rewind() in one KDA layer: one after each row but the last.
size_t kda_steps_bytes(const Glm53Config& c, int draft_rows) {
  return size_t(draft_rows - 1) * kernels::glm53::kda_step_floats(c.kda_heads) * 4;
}

size_t top2_bytes(int rows) { return (size_t(rows) * 4 + kernels::topk_scratch_floats(rows, 2)) * sizeof(float); }
// The kept hidden rows of a session with the draft layer: one group of the indexer, 32 KiB.
size_t draft_hidden_bytes(const Glm53Config& c) { return size_t(c.index_kpool) * c.hidden * 2; }

// The DSA scratch is shared by every DSA layer and the draft layer (a DSA layer too): a stage needs it when one of its
// target layers is DSA or it holds the draft layer, which a stage of KDA layers alone can (layer 44 of 45 is KDA).
bool needs_dsa(const Glm53Config& c, const Glm53Stage& st) {
  if (st.draft) return true;
  for (int i = st.layer_begin; i < st.layer_end; ++i)
    if (c.mixer[i] == Glm53Mixer::kDsa) return true;
  return false;
}

k::ExpertSet expert_set(const Glm53ExpertSet& e) { return {e.blocks, e.scale2, e.a13, e.a2, e.width}; }

// A layer's projection by the form its matrix is held in. The blocked kernel reads BF16 alone: 8-bit matrices stay on
// linear.cuh's.
void project(const gpu::bf16* x, int M, const Glm53Matrix& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  std::visit([&](const auto& m) { k::project(x, M, m, N, K, y, s); }, w);
}

}  // namespace

void* Glm53Model::alloc(size_t bytes) {
  void* p = nullptr;
  check(owned_.add(&p, bytes), "alloc " + std::to_string(bytes));
  return p;
}

Glm53Model::Glm53Model(const Glm53Weights& w, int max_chunk, int max_context, int draft_rows, bool reuse)
    : w_(w), max_chunk_(max_chunk), max_context_(max_context), draft_rows_(draft_rows),
      keeps_hidden_(w.stage().draft && reuse) {
  if (draft_rows < 0 || draft_rows > max_chunk) throw std::invalid_argument("glm53 model: 0 <= draft_rows <= max_chunk");
  const Glm53Config& c = w.config();
  const size_t M = max_chunk, D = c.hidden;
  const size_t kda_w = size_t(c.kda_heads) * c.kda_head_dim;  // 8192
  const size_t attn_w = size_t(c.heads) * c.v_head_dim;       // 16384
  auto bf = [&](size_t n) {
    scratch_bytes_ += n * 2;
    return static_cast<gpu::bf16*>(alloc(n * 2));
  };
  post_ = static_cast<float*>(alloc(M * kStreams * 4));
  comb_ = static_cast<float*>(alloc(M * kStreams * kStreams * 4));
  hc_parts_ = static_cast<float*>(alloc(M * k::kHcParts * 4));
  scratch_bytes_ += M * (kStreams + kStreams * kStreams + k::kHcParts) * 4;
  col_ = bf(M * D);
  h_ = bf(M * D);
  h2_ = bf(M * D);
  y_ = bf(M * D);
  m_ = bf(M * D);
  proj_ = bf(M * std::max(5 * kda_w + 2 * c.kda_head_dim + c.kda_heads, size_t(c.heads) * c.qk_nope_dim));
  o_ = bf(M * std::max(kda_w, attn_w));
  if (max_chunk > k::kMoeMaxRows) throw std::invalid_argument("glm53 model: max_chunk > kMoeMaxRows");
  const size_t mb = k::moe_scratch_bytes(max_chunk);
  moe_scratch_ = alloc(mb);
  scratch_bytes_ += mb;
  if (needs_dsa(c, w.stage())) {
    const size_t IH = c.index_heads, Id = c.index_head_dim;
    qa_ = bf(M * c.q_lora_rank);
    qr_ = bf(M * c.q_lora_rank);
    kv_ = bf(M * c.kv_lora_rank);
    ik_ = bf(M * Id);
    ig_ = bf(M * Id);
    qi_ = bf(M * IH * Id);
    wi_ = bf(M * IH);
    const size_t sel = M * k::kDsaMaxAttend * sizeof(int), sb = k::dsa_select_scratch_bytes(max_context, max_chunk),
                 ab = k::dsa_scratch_bytes(max_chunk, c.heads);
    sel_ = static_cast<int*>(alloc(sel));
    select_scratch_ = alloc(sb);
    attend_scratch_ = alloc(ab);
    scratch_bytes_ += sel + sb + ab;
  }
  if (w.draft()) {
    cat_ = bf(M * 2 * D);
    dx_ = bf(M * D);
    dout_ = bf(M * D);
  }
  if (w.stage().head) {
    top2_ = static_cast<float*>(alloc(top2_bytes(max_chunk)));
    scratch_bytes_ += top2_bytes(max_chunk);
  }
  for (const Glm53Layer& L : w.layers()) {
    if (!w.stage().head || draft_rows == 0 || L.mixer != Glm53Mixer::kKda) continue;
    const size_t steps = kda_steps_bytes(c, draft_rows);
    kda_steps_.push_back(steps ? static_cast<float*>(alloc(steps)) : nullptr);
    scratch_bytes_ += steps;
  }
  if (scratch_bytes_ != scratch_plan(c, w.stage(), max_chunk, max_context, draft_rows))
    throw std::logic_error("glm53 model: the scratch differs from scratch_plan()");
}

size_t Glm53Model::scratch_plan(const Glm53Config& c, const Glm53Stage& st, int max_chunk, int max_context,
                                int draft_rows) {
  const size_t M = max_chunk, D = c.hidden;
  const size_t kda_w = size_t(c.kda_heads) * c.kda_head_dim, attn_w = size_t(c.heads) * c.v_head_dim;
  size_t bf = 5 * M * D + M * std::max(5 * kda_w + 2 * c.kda_head_dim + c.kda_heads, size_t(c.heads) * c.qk_nope_dim) +
              M * std::max(kda_w, attn_w);
  size_t n = M * (kStreams + kStreams * kStreams + k::kHcParts) * 4 + k::moe_scratch_bytes(max_chunk);
  if (st.draft) bf += 4 * M * D;  // the draft layer's input [M][2D], residual and output
  if (st.head) n += top2_bytes(max_chunk);
  if (needs_dsa(c, st)) {
    const size_t IH = c.index_heads, Id = c.index_head_dim;
    bf += M * (2 * size_t(c.q_lora_rank) + c.kv_lora_rank + 2 * Id + IH * Id + IH);
    n += M * k::kDsaMaxAttend * sizeof(int) + k::dsa_select_scratch_bytes(max_context, max_chunk) +
         k::dsa_scratch_bytes(max_chunk, c.heads);
  }
  for (int i = st.layer_begin; st.head && draft_rows > 0 && i < st.layer_end; ++i)
    if (c.mixer[i] == Glm53Mixer::kKda) n += kda_steps_bytes(c, draft_rows);
  return n + bf * 2;
}

Glm53Model::~Glm53Model() = default;

void* Glm53Model::session_alloc(Glm53Session& s, size_t bytes, const char* what) {
  s.blocks.emplace_back(nullptr, bytes);  // its place first: this can throw, and nothing is held yet
  void* p = nullptr;
  check(session_mem_ ? session_mem_->alloc(&p, bytes) : gpu::device_alloc(&p, bytes), what);
  s.blocks.back().first = p;
  check(gpu::memset_sync(p, 0, bytes), what);
  return p;
}

// Rule: every allocation is in the session the moment it exists, so a failure at any later one closes what the OPEN
// took: a KDA layer's state alone is 4 MiB, and a pressured box fails late allocations first.
Glm53Session Glm53Model::open_session() {
  const Glm53Config& c = w_.config();
  Glm53Session s;
  try {
    const size_t layers = w_.layers().size(), spec = draft_rows_ > 0 ? layers : 0;
    s.kda_state.reserve(layers);
    s.kda_conv.reserve(layers);
    s.dsa.reserve(layers + 1);
    s.dsa_keep.reserve(spec);
    s.kda_steps = kda_steps_;
    s.kda_steps.reserve(spec);
    const size_t state = size_t(c.kda_heads) * c.kda_head_dim * c.kda_head_dim * 4;
    const size_t conv = size_t(3) * (c.conv_kernel - 1) * c.kda_heads * c.kda_head_dim * 4;
    const size_t latent = size_t(max_context_) * c.kv_lora_rank,
                 pooled = size_t(max_context_ / c.index_kpool + 1) * c.index_head_dim;
    auto dsa_cache = [&](const char* what) {
      auto* p = static_cast<gpu::bf16*>(session_alloc(s, dsa_cache_bytes(c, max_context_), what));
      s.dsa.push_back({p, p + latent, p + latent + pooled});
    };
    for (const Glm53Layer& L : w_.layers()) {
      if (L.mixer == Glm53Mixer::kKda) {
        s.kda_state.push_back(static_cast<float*>(session_alloc(s, state, "session state")));
        s.kda_conv.push_back(static_cast<float*>(session_alloc(s, conv, "session conv")));
        if (draft_rows_ > 0 && !w_.stage().head) {
          const size_t steps = kda_steps_bytes(c, draft_rows_);
          s.kda_steps.push_back(steps ? static_cast<float*>(session_alloc(s, steps, "session KDA steps")) : nullptr);
        }
      } else {
        dsa_cache("session DSA cache");
      }
    }
    if (draft_rows_ > 0) {
      for (size_t i = 0; i < s.dsa.size(); ++i)
        s.dsa_keep.push_back(static_cast<gpu::bf16*>(
            session_alloc(s, k::kDsaTailBytes + size_t(draft_rows_) * k::kDsaKeyRowBytes, "session DSA keep")));
    }
    if (w_.draft()) {  // the draft layer's cache after the target layers'
      dsa_cache("session draft cache");
      s.draft_mark_tail = static_cast<gpu::bf16*>(session_alloc(s, k::kDsaTailBytes, "session draft mark"));
      if (keeps_hidden_)
        s.draft_hidden = static_cast<gpu::bf16*>(session_alloc(s, draft_hidden_bytes(c), "session draft hidden"));
    }
  } catch (...) {
    close_session(s);
    throw;
  }
  return s;
}

void Glm53Model::reset_session(Glm53Session& s) {
  for (const auto& [p, bytes] : s.blocks) check(gpu::memset_sync(p, 0, bytes), "session reset");
  const Glm53Session fresh;
  s.pos = fresh.pos;
  s.run_start = fresh.run_start, s.run_rows = fresh.run_rows;
  s.draft_pos = fresh.draft_pos, s.draft_mark_pos = fresh.draft_mark_pos, s.draft_done = fresh.draft_done;
}

void Glm53Model::close_session(Glm53Session& s) {
  for (const auto& [p, bytes] : s.blocks) {
    if (!p) continue;
    if (session_mem_) session_mem_->free(p); else gpu::device_free(p);
  }
  s = Glm53Session{};
}

size_t Glm53Model::session_bytes() const {
  return session_plan(w_.config(), w_.stage(), max_context_, draft_rows_, keeps_hidden_);
}

size_t Glm53Model::session_plan(const Glm53Config& c, const Glm53Stage& st, int max_context, int draft_rows,
                                bool reuse) {
  size_t n = 0;
  for (int i = st.layer_begin; i < st.layer_end; ++i) {
    n += c.mixer[i] == Glm53Mixer::kKda
             ? size_t(c.kda_heads) * c.kda_head_dim * c.kda_head_dim * 4 +
                   size_t(3) * (c.conv_kernel - 1) * c.kda_heads * c.kda_head_dim * 4
             : dsa_cache_bytes(c, max_context);
    if (draft_rows > 0 && !st.head && c.mixer[i] == Glm53Mixer::kKda) n += kda_steps_bytes(c, draft_rows);
    if (draft_rows > 0 && c.mixer[i] != Glm53Mixer::kKda) n += k::kDsaTailBytes + size_t(draft_rows) * k::kDsaKeyRowBytes;
  }
  if (st.draft) n += dsa_cache_bytes(c, max_context) + k::kDsaTailBytes + (reuse ? draft_hidden_bytes(c) : 0);
  return n;
}

void Glm53Model::embed(const int* tokens, int M, gpu::bf16* streams, gpu::Stream s) const {
  if (!w_.stage().embed) throw std::logic_error("glm53 model: embed() on a stage without the embedding");
  std::visit([&](const auto& e) { k::embed_streams(tokens, M, e, w_.config().hidden, streams, s); }, w_.embed());
}

void Glm53Model::kda(const Glm53Layer& L, int kda_i, const gpu::bf16* x, int M, Glm53Session& ses, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  const int D = c.hidden, H = c.kda_heads, Kd = c.kda_head_dim, C = H * Kd;
  const Glm53Kda& W = L.kda;
  gpu::bf16 *q = proj_, *kk = q + size_t(M) * C, *v = kk + size_t(M) * C, *f = v + size_t(M) * C,
            *gate = f + size_t(M) * C, *fa = gate + size_t(M) * C, *ga = fa + size_t(M) * Kd, *b = ga + size_t(M) * Kd;
  project(x, M, W.q, C, D, q, s);
  project(x, M, W.k, C, D, kk, s);
  project(x, M, W.v, C, D, v, s);
  project(x, M, W.f_a, Kd, D, fa, s);
  project(fa, M, W.f_b, C, Kd, f, s);
  project(x, M, W.g_a, Kd, D, ga, s);
  project(ga, M, W.g_b, C, Kd, gate, s);
  project(x, M, W.b, H, D, b, s);
  k::kda_core(q, kk, v, f, b, gate, W.q_conv, W.k_conv, W.v_conv, W.dt_bias, W.A_log, W.o_norm,
              ses.kda_state[kda_i], ses.kda_conv[kda_i], M, H, o_, s, trace_, keep_ ? ses.kda_steps[kda_i] : nullptr,
              keep_ ? M - 1 : 0);
  project(o_, M, W.o, D, C, y_, s);
}

void Glm53Model::dsa(const Glm53Layer& L, int dsa_i, const gpu::bf16* x, int M, int pos, Glm53Session& ses,
                     gpu::Stream s) {
  const Glm53Config& c = w_.config();
  if (pos + M > max_context_) throw std::logic_error("glm53 model: past the session's context");
  const Glm53Dsa& W = L.dsa;
  const int D = c.hidden, Rq = c.q_lora_rank, H = c.heads, IH = c.index_heads, Id = c.index_head_dim;
  const k::DsaCache& cache = ses.dsa[dsa_i];
  project(x, M, W.q_a, Rq, D, qa_, s);
  k::rmsnorm(qa_, W.q_a_norm, M, Rq, c.eps, qr_, s);
  project(qr_, M, W.q_b, H * c.qk_nope_dim, Rq, proj_, s);
  project(x, M, W.kv_a, c.kv_lora_rank, D, kv_, s);
  project(x, M, W.wk, Id, D, ik_, s);
  project(x, M, W.compress_gate, Id, D, ig_, s);
  gpu::bf16* keys = nullptr;
  if (keep_) {  // the tail before the batch, then each row's key and gate (rewind() rebuilds the tail from them)
    check(gpu::memcpy_async(ses.dsa_keep[dsa_i], cache.tail, k::kDsaTailBytes, gpu::kD2D, s), "DSA keep");
    keys = ses.dsa_keep[dsa_i] + k::kDsaTailBytes / 2;
  }
  std::visit(
      [&](const auto& ape) {
        k::dsa_append(cache, pos, M, kv_, W.kv_a_norm, ik_, W.k_norm_w, W.k_norm_b, ig_, ape, s, keys);
      },
      W.ape);
  project(qr_, M, W.wq_b, IH * Id, Rq, qi_, s);
  project(x, M, W.weights_proj, IH, D, wi_, s);
  k::dsa_select(cache, pos, M, qi_, wi_, IH, select_scratch_, sel_, s);
  std::visit([&](const auto& kv_b) { k::dsa_attend(proj_, cache, sel_, kv_b, M, H, attend_scratch_, o_, s, trace_); },
             W.kv_b);
  project(o_, M, W.o, D, H * c.v_head_dim, y_, s);
}

void Glm53Model::mlp(const Glm53Layer& L, const gpu::bf16* x, int M, gpu::Stream s) {
  const k::MoeScratch t = k::moe_scratch(moe_scratch_, max_chunk_);
  if (L.mlp == Glm53Mlp::kMoe) {
    const Glm53Experts& e = L.moe;
    std::visit(
        [&](const auto& gate) {  // the three matrices of a stage have one form
          using WT = std::decay_t<decltype(gate)>;
          k::moe_forward(x, M,
                         k::MoeWeightsOf<WT>{expert_set(e.routed), gate, e.bias, std::get<WT>(e.shared_gu),
                                             std::get<WT>(e.shared_down)},
                         t, m_, s);
        },
        e.gate);
    moe_rows_ = M;
    return;
  }
  k::dense_mlp_forward(x, M, expert_set(L.dense), t, m_, s);
}

void Glm53Model::last_experts(std::vector<int>* experts, std::vector<float>* weights) const {
  const k::MoeScratch t = k::moe_scratch(moe_scratch_, max_chunk_);
  const size_t n = size_t(moe_rows_) * k::kTopK;
  experts->resize(n);
  weights->resize(n);
  check(gpu::device_sync(), "sync");
  check(gpu::memcpy_sync(experts->data(), t.idx, n * sizeof(int), gpu::kD2H), "experts");
  check(gpu::memcpy_sync(weights->data(), t.w, n * sizeof(float), gpu::kD2H), "expert weights");
}

int Glm53Model::mixer_index(int i) const {
  int kda_i = 0, dsa_i = 0;
  for (int j = 0; j < i; ++j) (w_.layers()[j].mixer == Glm53Mixer::kKda ? kda_i : dsa_i) += 1;
  return w_.layers().at(i).mixer == Glm53Mixer::kKda ? kda_i : dsa_i;
}

void Glm53Model::mixer_from(int i, const gpu::bf16* x, int M, Glm53Session& ses, gpu::Stream s) {
  if (M < 1 || M > max_chunk_) throw std::invalid_argument("glm53 model: 1 <= M <= max_chunk");
  const Glm53Layer& L = w_.layers().at(i);
  if (L.mixer == Glm53Mixer::kKda) kda(L, mixer_index(i), x, M, ses, s);
  else dsa(L, mixer_index(i), x, M, ses.pos, ses, s);
}

void Glm53Model::mlp_from(int i, const gpu::bf16* x, int M, gpu::Stream s) {
  if (M < 1 || M > max_chunk_) throw std::invalid_argument("glm53 model: 1 <= M <= max_chunk");
  mlp(w_.layers().at(i), x, M, s);
}

void Glm53Model::layer(int i, gpu::bf16* streams, int M, Glm53Session& ses, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  const int D = c.hidden;
  const Glm53Layer& L = w_.layers().at(i);
  const auto pre = [&](const Glm53Hc& hc) {
    std::visit(
        [&](const auto& fn) {
          k::mhc_pre(streams, fn, hc.base, hc.scale, M, D, c.eps, hc_parts_, post_, comb_, col_, s);
        },
        hc.fn);
  };
  pre(L.attn_hc);
  k::rmsnorm(col_, L.input_norm, M, D, c.eps, h_, s);
  mixer_from(i, h_, M, ses, s);
  k::mhc_post(y_, post_, comb_, streams, streams, M, D, s);
  pre(L.ffn_hc);
  k::rmsnorm(col_, L.post_norm, M, D, c.eps, h2_, s);
  mlp(L, h2_, M, s);
  k::mhc_post(m_, post_, comb_, streams, streams, M, D, s);
}

void Glm53Model::forward(gpu::bf16* streams, int M, Glm53Session& ses, gpu::Stream s,
                         const std::function<void(int, const Glm53Taps&)>& after_layer) {
  keep_ = draft_rows_ > 0 && M <= draft_rows_;
  if (keep_) kept_ = nullptr;  // from here on its states are written over, also when a layer throws
  try {
    for (int i = 0; i < static_cast<int>(w_.layers().size()); ++i) {
      layer(i, streams, M, ses, s);
      if (after_layer) after_layer(i, taps());
    }
  } catch (...) {
    keep_ = false;
    throw;
  }
  ses.run_start = keep_ ? ses.pos : -1;
  if (keep_) kept_ = &ses;
  ses.run_rows = M;
  keep_ = false;
  ses.pos += M;
}

void Glm53Model::rewind(Glm53Session& ses, int pos, gpu::Stream s) {
  if (ses.run_start < 0 || pos <= ses.run_start || pos > ses.pos)
    throw std::logic_error("glm53 model: rewind to " + std::to_string(pos) + " outside the last kept run");
  if (w_.stage().head && kept_ != &ses) throw std::logic_error("glm53 model: rewind after another session's run");
  if (pos == ses.pos) return;
  const int keep = pos - ses.run_start;  // rows kept: the state after row keep - 1
  const size_t step = k::kda_step_floats(w_.config().kda_heads);
  const size_t state = size_t(w_.config().kda_heads) * w_.config().kda_head_dim * w_.config().kda_head_dim;
  for (size_t i = 0; i < ses.kda_state.size(); ++i) {
    const float* from = ses.kda_steps[i] + size_t(keep - 1) * step;
    check(gpu::memcpy_async(ses.kda_state[i], from, state * 4, gpu::kD2D, s), "rewind KDA state");
    check(gpu::memcpy_async(ses.kda_conv[i], from + state, (step - state) * 4, gpu::kD2D, s), "rewind KDA window");
  }
  for (size_t i = 0; i < ses.dsa_keep.size(); ++i)
    k::dsa_rewind_tail(ses.dsa[i], ses.dsa_keep[i], ses.dsa_keep[i] + k::kDsaTailBytes / 2, ses.run_start, pos, s);
  ses.pos = pos;
  ses.run_start = -1;  // once: the kept steps describe the run as it was
}

void Glm53Model::final_hidden(const gpu::bf16* streams, int M, gpu::bf16* out, gpu::Stream s) {
  if (!w_.stage().head) throw std::logic_error("glm53 model: the final hidden on a stage without the head");
  const Glm53Config& c = w_.config();
  k::stream_mean(streams, M, c.hidden, col_, s);
  k::rmsnorm(col_, w_.norm(), M, c.hidden, c.eps, out, s);
}

void Glm53Model::head(const gpu::bf16* streams, int M, float* logits, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  final_hidden(streams, M, h_, s);
  // One row of 154,880 columns: the row kernel, called by name so project()'s limits never decide it.
  std::visit([&](const auto& h) { k::linear_bf16_f32out(h_, M, h, c.vocab, c.hidden, logits, s); }, w_.lm_head());
}

std::vector<Glm53Top2> Glm53Model::top2(const float* logits, int rows) {
  if (!top2_) throw std::logic_error("glm53 model: top2() on a stage without the head");
  if (rows < 1 || rows > max_chunk_) throw std::invalid_argument("glm53 model: top2 of 1 to max_chunk rows");
  const size_t n = size_t(rows) * 2;
  kernels::topk_rows(logits, rows, w_.config().vocab, 2, top2_ + 2 * n, top2_, reinterpret_cast<int*>(top2_ + n),
                     nullptr);
  check(gpu::last_error(), "top 2");
  std::vector<uint32_t> host(2 * n);
  check(gpu::memcpy_sync(host.data(), top2_, host.size() * 4, gpu::kD2H), "top 2");
  std::vector<Glm53Top2> out(rows);
  for (size_t r = 0; r < out.size(); ++r) {
    std::memcpy(out[r].value, &host[2 * r], 8);
    std::memcpy(out[r].token, &host[n + 2 * r], 8);
  }
  return out;
}

uint32_t Glm53Model::draft_token(const float* logits) {
  if (!top2_) throw std::logic_error("glm53 model: draft_token() on a stage without the head");
  // The top k passes over a NaN and a negative infinity, so the row is searched for them beside it. Token and index
  // come back in one copy: the index takes the place after the token, where the k = 1 lists begin and are read by then.
  const int V = w_.config().vocab;
  int* found = reinterpret_cast<int*>(top2_ + 1);
  kernels::topk_rows(logits, 1, V, 1, top2_ + 2, top2_, found, nullptr);
  k::first_nonfinite(logits, V, found + 1, nullptr);
  check(gpu::last_error(), "draft pick");
  int host[2];  // the token, the first logit that is no number
  check(gpu::memcpy_sync(host, found, sizeof host, gpu::kD2H), "draft pick");
  if (host[1] < V) {
    float bad;
    check(gpu::memcpy_sync(&bad, logits + host[1], sizeof bad, gpu::kD2H), "draft pick");
    throw std::domain_error("logit " + std::to_string(host[1]) + " is " + std::to_string(bad) + ": no greedy pick");
  }
  return uint32_t(host[0]);
}

void Glm53Model::draft_mark(Glm53Session& ses, gpu::Stream s) {
  if (!w_.draft()) throw std::logic_error("glm53 model: draft_mark() without the draft layer");
  check(gpu::memcpy_async(ses.draft_mark_tail, ses.dsa.back().tail, k::kDsaTailBytes, gpu::kD2D, s), "draft mark");
  ses.draft_mark_pos = ses.draft_pos;
}

void Glm53Model::keep_hidden(const gpu::bf16* hidden, int n, Glm53Session& ses, gpu::Stream s) {
  if (!keeps_hidden_) return;
  const int K = w_.config().index_kpool, D = w_.config().hidden, start = ses.draft_pos - n;
  for (int i = std::max(0, n - K); i < n; ++i) {
    check(gpu::memcpy_async(ses.draft_hidden + size_t((start + i) % K) * D, hidden + size_t(i) * D, size_t(D) * 2,
                            gpu::kD2D, s), "draft hidden");
  }
  ses.draft_done = ses.draft_pos;
}

void Glm53Model::draft(const gpu::bf16* hidden, const uint32_t* next, int n, int pos, Glm53Session& ses,
                       float* logits, gpu::Stream s) {
  const Glm53Draft* d = w_.draft();
  if (!d) throw std::logic_error("glm53 model: draft() without the draft layer");
  if (n < 1 || n > max_chunk_) throw std::invalid_argument("glm53 model: draft of 1 to max_chunk rows");
  const Glm53Config& c = w_.config();
  const int D = c.hidden;
  if (pos != ses.draft_pos) {  // the steps after the mark were drafts: their tail slots go back to the mark's
    if (pos != ses.draft_mark_pos || pos > ses.draft_pos)
      throw std::logic_error("glm53 model: draft at " + std::to_string(pos) + ", its cache is at " +
                             std::to_string(ses.draft_pos));
    check(gpu::memcpy_async(ses.dsa.back().tail, ses.draft_mark_tail, k::kDsaTailBytes, gpu::kD2D, s), "draft back");
    ses.draft_mark_pos = -1;  // only a restore uses the mark up: the draft steps after it keep it
  }
  for (int i = 0; i < n; ++i) {  // the next tokens' embedding rows
    if (next[i] >= uint32_t(c.vocab)) throw std::invalid_argument("glm53 model: draft token past the vocabulary");
    check(gpu::memcpy_async(col_ + size_t(i) * D, d->embed + size_t(next[i]) * D, size_t(D) * 2, gpu::kD2D, s),
          "draft embed");
  }
  // x = eh_proj([enorm(e), hnorm(hidden)]): the two normed halves side by side, the embedding first.
  k::rmsnorm(col_, d->enorm, n, D, c.eps, h2_, s);
  k::rmsnorm(hidden, d->hnorm, n, D, c.eps, m_, s);
  check(gpu::memcpy_2d_async(cat_, size_t(4) * D, h2_, size_t(2) * D, size_t(2) * D, n, gpu::kD2D, s), "draft cat");
  check(gpu::memcpy_2d_async(cat_ + D, size_t(4) * D, m_, size_t(2) * D, size_t(2) * D, n, gpu::kD2D, s), "draft cat");
  k::linear_bf16(cat_, n, d->eh_proj, D, 2 * D, dx_, s);
  const Glm53Layer& L = d->layer;
  k::rmsnorm(dx_, L.input_norm, n, D, c.eps, h_, s);
  dsa(L, int(ses.dsa.size()) - 1, h_, n, pos, ses, s);
  k::add_bf16(dx_, y_, size_t(n) * D, s);
  k::rmsnorm(dx_, L.post_norm, n, D, c.eps, h2_, s);
  mlp(L, h2_, n, s);
  k::add_bf16(dx_, m_, size_t(n) * D, s);
  k::rmsnorm(dx_, d->head_norm, n, D, c.eps, dout_, s);
  std::visit([&](const auto& h) { k::linear_bf16_f32out(dout_ + size_t(n - 1) * D, 1, h, c.vocab, D, logits, s); },
             w_.lm_head());
  ses.draft_pos = pos + n;
}

}  // namespace ragon
