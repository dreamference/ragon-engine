#include "core/glm53_model.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"
#include "core/glm53/kda.cuh"
#include "core/glm53/linear.cuh"
#include "core/glm53/mhc.cuh"
#include "core/glm53/mla.cuh"
#include "core/glm53/mlp.cuh"
#include "core/glm53/moe.cuh"

namespace ragon {
namespace k = kernels::glm53;
namespace {

constexpr int kStreams = 4;

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) throw std::runtime_error("glm53 model: " + what + ": " + gpu::error_string(e));
}

k::Nvfp4Linear op(const Glm53Nvfp4& w) { return {w.tiled, w.input_scale, w.scale2, w.N, w.K}; }

k::MoeWeights moe_weights(const Glm53Config& c, const Glm53Experts& x, const std::vector<k::Nvfp4Linear>& ops) {
  k::MoeWeights w;
  const int E = c.experts;
  w.router = x.gate, w.bias = x.bias;
  w.gate = ops.data(), w.up = ops.data() + E, w.down = ops.data() + 2 * E;
  w.shared_gate = x.shared_gate, w.shared_up = x.shared_up, w.shared_down = x.shared_down;
  w.E = E, w.H = c.hidden, w.I = c.moe_intermediate, w.Is = c.moe_intermediate * c.shared_experts;
  w.topk = c.experts_per_token, w.scale = c.routed_scale, w.limit = c.swiglu_limit;
  return w;
}

k::MlaWeights mla_weights(const Glm53Config& c, const Glm53Dsa& d) {
  k::MlaWeights w;
  w.q_a = d.q_a, w.q_a_norm = d.q_a_norm, w.q_b = d.q_b, w.kv_a = d.kv_a, w.kv_a_norm = d.kv_a_norm, w.kv_b = d.kv_b;
  w.o = d.o;
  w.D = c.hidden, w.Rq = c.q_lora_rank, w.R = c.kv_lora_rank, w.H = c.heads, w.dn = c.qk_nope_dim, w.dv = c.v_head_dim;
  w.eps = c.eps;
  return w;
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
  scratch_bytes_ += M * (kStreams + kStreams * kStreams) * 4;
  col_ = bf(M * D);
  h_ = bf(M * D);
  h2_ = bf(M * D);
  y_ = bf(M * D);
  m_ = bf(M * D);
  proj_ = bf(M * (5 * kda_w + 2 * c.kda_head_dim + c.kda_heads));
  o_ = bf(M * std::max(kda_w, attn_w));
  const size_t mb = k::MlpScratch::bytes(max_chunk, c.hidden, std::max(c.intermediate, c.moe_intermediate));
  mlp_scratch_ = alloc(mb);
  scratch_bytes_ += mb;
  for (const Glm53Layer& L : w.layers())
    if (L.mixer == Glm53Mixer::kDsa && !mla_scratch_) {
      const size_t b = k::MlaScratch::bytes(max_chunk, max_context, mla_weights(c, L.dsa));
      mla_scratch_ = alloc(b);
      scratch_bytes_ += b;
    }
  experts_ops_.resize(w.layers().size());
  for (size_t i = 0; i < w.layers().size(); ++i) {
    const Glm53Layer& L = w.layers()[i];
    if (L.mlp != Glm53Mlp::kMoe) continue;
    for (const auto* v : {&L.moe.gate_proj, &L.moe.up_proj, &L.moe.down_proj})
      for (const Glm53Nvfp4& e : *v) experts_ops_[i].push_back(op(e));
    if (!moe_scratch_) {
      const size_t b = k::MoeScratch::bytes(max_chunk, moe_weights(c, L.moe, experts_ops_[i]));
      moe_scratch_ = alloc(b);
      scratch_bytes_ += b;
    }
  }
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
      void* a = nullptr;
      check(gpu::device_alloc(&a, size_t(max_context_) * c.kv_lora_rank * 2), "session latent");
      s.latent.push_back(static_cast<gpu::bf16*>(a));
    }
  }
  return s;
}

void Glm53Model::close_session(Glm53Session& s) {
  for (float* p : s.kda_state) gpu::device_free(p);
  for (float* p : s.kda_conv) gpu::device_free(p);
  for (gpu::bf16* p : s.latent) gpu::device_free(p);
  s = Glm53Session{};
}

size_t Glm53Model::session_bytes() const {
  const Glm53Config& c = w_.config();
  size_t n = 0;
  for (const Glm53Layer& L : w_.layers())
    n += L.mixer == Glm53Mixer::kKda
             ? size_t(c.kda_heads) * c.kda_head_dim * c.kda_head_dim * 4 +
                   size_t(3) * (c.conv_kernel - 1) * c.kda_heads * c.kda_head_dim * 4
             : size_t(max_context_) * c.kv_lora_rank * 2;
  return n;
}

void Glm53Model::embed(const int* tokens, int M, gpu::bf16* streams, gpu::Stream s) const {
  if (!w_.embed()) throw std::logic_error("glm53 model: embed() on a stage without the embedding");
  k::embed_streams(tokens, M, w_.embed(), w_.config().hidden, streams, s);
}

void Glm53Model::kda(const Glm53Layer& L, int kda_i, const gpu::bf16* x, int M, Glm53Session& ses, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  const int D = c.hidden, H = c.kda_heads, Kd = c.kda_head_dim, C = H * Kd;
  const Glm53Kda& W = L.kda;
  gpu::bf16 *q = proj_, *kk = q + size_t(M) * C, *v = kk + size_t(M) * C, *f = v + size_t(M) * C,
            *gate = f + size_t(M) * C, *fa = gate + size_t(M) * C, *ga = fa + size_t(M) * Kd, *b = ga + size_t(M) * Kd;
  k::linear_bf16(x, M, W.q, C, D, q, s);
  k::linear_bf16(x, M, W.k, C, D, kk, s);
  k::linear_bf16(x, M, W.v, C, D, v, s);
  k::linear_bf16(x, M, W.f_a, Kd, D, fa, s);
  k::linear_bf16(fa, M, W.f_b, C, Kd, f, s);
  k::linear_bf16(x, M, W.g_a, Kd, D, ga, s);
  k::linear_bf16(ga, M, W.g_b, C, Kd, gate, s);
  k::linear_bf16(x, M, W.b, H, D, b, s);
  k::kda_core(q, kk, v, f, b, gate, W.q_conv, W.k_conv, W.v_conv, W.dt_bias, W.A_log, W.o_norm,
              ses.kda_state[kda_i], ses.kda_conv[kda_i], M, H, o_, s);
  k::linear_bf16(o_, M, W.o, D, C, y_, s);
}

void Glm53Model::dsa(const Glm53Layer& L, int dsa_i, const gpu::bf16* x, int M, Glm53Session& ses, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  if (ses.pos + M > std::min(c.dense_dsa_context(), max_context_))
    throw std::logic_error("glm53 model: past the dense DSA context (the indexer is not built yet)");
  const auto mw = mla_weights(c, L.dsa);
  k::mla_dense_layer(x, M, ses.pos, mw, ses.latent[dsa_i], k::MlaScratch::carve(mla_scratch_, max_chunk_, max_context_, mw),
                     y_, s);
}

void Glm53Model::mlp(const Glm53Layer& L, const gpu::bf16* x, int M, gpu::Stream s) {
  const Glm53Config& c = w_.config();
  if (L.mlp == Glm53Mlp::kMoe) {
    const auto mw = moe_weights(c, L.moe, experts_ops_.at(&L - w_.layers().data()));
    k::moe_nvfp4(x, M, mw, k::MoeScratch::carve(moe_scratch_, max_chunk_, mw), m_, s, &experts_, &expert_w_);
    return;
  }
  const auto t = k::MlpScratch::carve(mlp_scratch_, M, c.hidden, std::max(c.intermediate, c.moe_intermediate));
  k::mlp_nvfp4(x, M, op(L.dense[0]), op(L.dense[1]), op(L.dense[2]), t, m_, s, c.swiglu_limit);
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
  k::mhc_pre(streams, L.attn_hc.fn, L.attn_hc.base, L.attn_hc.scale, M, D, c.eps, post_, comb_, col_, s);
  k::rmsnorm(col_, L.input_norm, M, D, c.eps, h_, s);
  mixer_from(i, h_, M, ses, s);
  k::mhc_post(y_, post_, comb_, streams, streams, M, D, s);
  k::mhc_pre(streams, L.ffn_hc.fn, L.ffn_hc.base, L.ffn_hc.scale, M, D, c.eps, post_, comb_, col_, s);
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
  if (!w_.lm_head()) throw std::logic_error("glm53 model: head() on a stage without the head");
  const Glm53Config& c = w_.config();
  k::stream_mean(streams, M, c.hidden, col_, s);
  k::rmsnorm(col_, w_.norm(), M, c.hidden, c.eps, h_, s);
  k::linear_bf16_f32out(h_, M, w_.lm_head(), c.vocab, c.hidden, logits, s);
}

}  // namespace ragon
