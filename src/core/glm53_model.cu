#include "core/glm53_model.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

#include "backend/runtime.hpp"
#include "core/glm53/kda.cuh"
#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.cuh"
#include "core/glm53/mhc.cuh"
#include "core/glm53/moe.cuh"

namespace ragon {
namespace k = kernels::glm53;
namespace {

constexpr int kStreams = 4;

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) throw std::runtime_error("glm53 model: " + what + ": " + gpu::error_string(e));
}

// One DSA layer's cache for one session: latents [ctx][512], pooled keys [ctx/4 + 1][128], tail [2][4][128] (BF16).
size_t dsa_cache_bytes(const Glm53Config& c, int ctx) {
  return (size_t(ctx) * c.kv_lora_rank + size_t(ctx / c.index_kpool + 1) * c.index_head_dim +
          size_t(2) * c.index_kpool * c.index_head_dim) * 2;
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
  check(gpu::device_alloc(&p, bytes), "alloc " + std::to_string(bytes));
  owned_.push_back(p);
  return p;
}

Glm53Model::Glm53Model(const Glm53Weights& w, int max_chunk, int max_context)
    : w_(w), max_chunk_(max_chunk), max_context_(max_context) {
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
  for (const Glm53Layer& L : w.layers()) {
    if (L.mixer != Glm53Mixer::kDsa) continue;
    const size_t H = c.heads, IH = c.index_heads, Id = c.index_head_dim;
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
    break;
  }
  if (scratch_bytes_ != scratch_plan(c, w.stage(), max_chunk, max_context))
    throw std::logic_error("glm53 model: the scratch differs from scratch_plan()");
}

size_t Glm53Model::scratch_plan(const Glm53Config& c, const Glm53Stage& st, int max_chunk, int max_context) {
  const size_t M = max_chunk, D = c.hidden;
  const size_t kda_w = size_t(c.kda_heads) * c.kda_head_dim, attn_w = size_t(c.heads) * c.v_head_dim;
  size_t bf = 5 * M * D + M * std::max(5 * kda_w + 2 * c.kda_head_dim + c.kda_heads, size_t(c.heads) * c.qk_nope_dim) +
              M * std::max(kda_w, attn_w);
  size_t n = M * (kStreams + kStreams * kStreams + k::kHcParts) * 4 + k::moe_scratch_bytes(max_chunk);
  for (int i = st.layer_begin; i < st.layer_end; ++i) {
    if (c.mixer[i] != Glm53Mixer::kDsa) continue;
    const size_t IH = c.index_heads, Id = c.index_head_dim;
    bf += M * (2 * size_t(c.q_lora_rank) + c.kv_lora_rank + 2 * Id + IH * Id + IH);
    n += M * k::kDsaMaxAttend * sizeof(int) + k::dsa_select_scratch_bytes(max_context, max_chunk) +
         k::dsa_scratch_bytes(max_chunk, c.heads);
    break;
  }
  return n + bf * 2;
}

Glm53Model::~Glm53Model() {
  for (void* p : owned_) gpu::device_free(p);
}

Glm53Session Glm53Model::open_session() {
  const Glm53Config& c = w_.config();
  Glm53Session s;
  const size_t state = size_t(c.kda_heads) * c.kda_head_dim * c.kda_head_dim * 4;
  const size_t conv = size_t(3) * (c.conv_kernel - 1) * c.kda_heads * c.kda_head_dim * 4;
  for (const Glm53Layer& L : w_.layers()) {
    if (L.mixer == Glm53Mixer::kKda) {
      void *a = nullptr, *b = nullptr;
      check(gpu::device_alloc(&a, state), "session state");
      check(gpu::device_alloc(&b, conv), "session conv");
      check(gpu::memset_sync(a, 0, state), "session state");
      check(gpu::memset_sync(b, 0, conv), "session conv");
      s.kda_state.push_back(static_cast<float*>(a));
      s.kda_conv.push_back(static_cast<float*>(b));
    } else {
      const size_t bytes = dsa_cache_bytes(c, max_context_);
      void* a = nullptr;
      check(gpu::device_alloc(&a, bytes), "session DSA cache");
      check(gpu::memset_sync(a, 0, bytes), "session DSA cache");
      auto* p = static_cast<gpu::bf16*>(a);
      const size_t latent = size_t(max_context_) * c.kv_lora_rank, pooled = size_t(max_context_ / c.index_kpool + 1) * c.index_head_dim;
      s.dsa.push_back({p, p + latent, p + latent + pooled});
    }
  }
  return s;
}

void Glm53Model::close_session(Glm53Session& s) {
  for (float* p : s.kda_state) gpu::device_free(p);
  for (float* p : s.kda_conv) gpu::device_free(p);
  for (const k::DsaCache& d : s.dsa) gpu::device_free(d.latent);
  s = Glm53Session{};
}

size_t Glm53Model::session_bytes() const { return session_plan(w_.config(), w_.stage(), max_context_); }

size_t Glm53Model::session_plan(const Glm53Config& c, const Glm53Stage& st, int max_context) {
  size_t n = 0;
  for (int i = st.layer_begin; i < st.layer_end; ++i)
    n += c.mixer[i] == Glm53Mixer::kKda
             ? size_t(c.kda_heads) * c.kda_head_dim * c.kda_head_dim * 4 +
                   size_t(3) * (c.conv_kernel - 1) * c.kda_heads * c.kda_head_dim * 4
             : dsa_cache_bytes(c, max_context);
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
              ses.kda_state[kda_i], ses.kda_conv[kda_i], M, H, o_, s, trace_);
  project(o_, M, W.o, D, C, y_, s);
}

void Glm53Model::dsa(const Glm53Layer& L, int dsa_i, const gpu::bf16* x, int M, Glm53Session& ses, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  if (ses.pos + M > max_context_) throw std::logic_error("glm53 model: past the session's context");
  const Glm53Dsa& W = L.dsa;
  const int D = c.hidden, Rq = c.q_lora_rank, H = c.heads, IH = c.index_heads, Id = c.index_head_dim;
  const k::DsaCache& cache = ses.dsa[dsa_i];
  project(x, M, W.q_a, Rq, D, qa_, s);
  k::rmsnorm(qa_, W.q_a_norm, M, Rq, c.eps, qr_, s);
  project(qr_, M, W.q_b, H * c.qk_nope_dim, Rq, proj_, s);
  project(x, M, W.kv_a, c.kv_lora_rank, D, kv_, s);
  project(x, M, W.wk, Id, D, ik_, s);
  project(x, M, W.compress_gate, Id, D, ig_, s);
  std::visit(
      [&](const auto& ape) {
        k::dsa_append(cache, ses.pos, M, kv_, W.kv_a_norm, ik_, W.k_norm_w, W.k_norm_b, ig_, ape, s);
      },
      W.ape);
  project(qr_, M, W.wq_b, IH * Id, Rq, qi_, s);
  project(x, M, W.weights_proj, IH, D, wi_, s);
  k::dsa_select(cache, ses.pos, M, qi_, wi_, IH, select_scratch_, sel_, s);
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
  else dsa(L, mixer_index(i), x, M, ses, s);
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
  for (int i = 0; i < static_cast<int>(w_.layers().size()); ++i) {
    layer(i, streams, M, ses, s);
    if (after_layer) after_layer(i, taps());
  }
  ses.pos += M;
}

void Glm53Model::head(const gpu::bf16* streams, int M, float* logits, gpu::Stream s) {
  if (!w_.stage().head) throw std::logic_error("glm53 model: head() on a stage without the head");
  const Glm53Config& c = w_.config();
  k::stream_mean(streams, M, c.hidden, col_, s);
  k::rmsnorm(col_, w_.norm(), M, c.hidden, c.eps, h_, s);
  // One row of 154,880 columns: the row kernel, called by name so project()'s limits never decide it.
  std::visit([&](const auto& h) { k::linear_bf16_f32out(h_, M, h, c.vocab, c.hidden, logits, s); }, w_.lm_head());
}

}  // namespace ragon
