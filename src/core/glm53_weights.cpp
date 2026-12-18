// GLM-5.3-Flash: one stage's weights on the device (glm53_weights.hpp). Rule: every tensor is checked against the
// shape the model's config implies before it is uploaded, so a changed checkpoint fails at load, not in a kernel.
#include "core/glm53_weights.hpp"

#include <cstring>
#include <stdexcept>

#include "backend/runtime.hpp"
#include "core/model.hpp"
#include "core/safetensors.hpp"

namespace ragon {
namespace {

const std::string kPrefix = "model.language_model.";

std::string shape_text(const std::vector<int64_t>& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
  return t + "]";
}

}  // namespace

Glm53Weights::Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage)
    : cfg_(cfg), stage_(stage) {
  const Checkpoint ck(dir);
  up_ = std::make_unique<Uploader>(allocations_);
  const int D = cfg.hidden, V = cfg.vocab, Hc = cfg.hc_mult, NW = (2 + Hc) * Hc;
  const int KD = cfg.kda_heads * cfg.kda_head_dim;  // 8192
  const int QH = cfg.heads * cfg.qk_nope_dim, OH = cfg.heads * cfg.v_head_dim;
  if (stage.embed) embed_ = bf16(ck, kPrefix + "embed_tokens.weight", {V, D});
  if (stage.head) {
    norm_ = bf16(ck, kPrefix + "norm.weight", {D});
    lm_head_ = bf16(ck, "lm_head.weight", {V, D});
  }
  for (int i = stage.layer_begin; i < stage.layer_end; ++i) {
    const std::string p = kPrefix + "layers." + std::to_string(i) + ".";
    Glm53Layer L;
    L.index = i;
    L.mixer = cfg.mixer[i];
    L.mlp = cfg.mlp[i];
    for (auto [hc, w] : {std::pair{&L.attn_hc, "attn"}, std::pair{&L.ffn_hc, "ffn"}}) {
      hc->fn = bf16(ck, p + "hc_" + w + "_fn", {NW, Hc * D});
      hc->base = f32(ck, p + "hc_" + w + "_base", {NW});
      hc->scale = f32(ck, p + "hc_" + w + "_scale", {3});
    }
    L.input_norm = bf16(ck, p + "input_layernorm.weight", {D});
    L.post_norm = bf16(ck, p + "post_attention_layernorm.weight", {D});
    const std::string a = p + "self_attn.";
    if (L.mixer == Glm53Mixer::kKda) {
      Glm53Kda& k = L.kda;
      const int R = cfg.kda_head_dim;  // the gates' bottleneck rank (128)
      k.q = bf16(ck, a + "q_proj.weight", {KD, D});
      k.k = bf16(ck, a + "k_proj.weight", {KD, D});
      k.v = bf16(ck, a + "v_proj.weight", {KD, D});
      k.q_conv = f32(ck, a + "q_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.k_conv = f32(ck, a + "k_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.v_conv = f32(ck, a + "v_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.f_a = bf16(ck, a + "f_a_proj.weight", {R, D});
      k.f_b = bf16(ck, a + "f_b_proj.weight", {KD, R});
      k.g_a = bf16(ck, a + "g_a_proj.weight", {R, D});
      k.g_b = bf16(ck, a + "g_b_proj.weight", {KD, R});
      k.b = bf16(ck, a + "b_proj.weight", {cfg.kda_heads, D});
      k.dt_bias = f32(ck, a + "dt_bias", {KD});
      k.A_log = f32(ck, a + "A_log", {cfg.kda_heads});
      k.o_norm = bf16(ck, a + "o_norm.weight", {cfg.kda_head_dim});
      k.o = bf16(ck, a + "o_proj.weight", {D, KD});
    } else {
      Glm53Dsa& s = L.dsa;
      const int QR = cfg.q_lora_rank, KR = cfg.kv_lora_rank, IH = cfg.index_heads * cfg.index_head_dim;
      s.q_a = bf16(ck, a + "q_a_proj.weight", {QR, D});
      s.q_a_norm = bf16(ck, a + "q_a_layernorm.weight", {QR});
      s.q_b = bf16(ck, a + "q_b_proj.weight", {QH, QR});
      s.kv_a = bf16(ck, a + "kv_a_proj_with_mqa.weight", {KR, D});
      s.kv_a_norm = bf16(ck, a + "kv_a_layernorm.weight", {KR});
      s.kv_b = bf16(ck, a + "kv_b_proj.weight", {QH + OH, KR});
      s.o = bf16(ck, a + "o_proj.weight", {D, OH});
      const std::string x = a + "indexer.";
      s.wq_b = bf16(ck, x + "wq_b.weight", {IH, QR});
      s.wk = bf16(ck, x + "wk.weight", {cfg.index_head_dim, D});
      s.k_norm_w = bf16(ck, x + "k_norm.weight", {cfg.index_head_dim});
      s.k_norm_b = bf16(ck, x + "k_norm.bias", {cfg.index_head_dim});
      s.compress_gate = bf16(ck, x + "index_kpool_compress_gate", {cfg.index_head_dim, D});
      s.ape = bf16(ck, x + "index_kpool_compress_ape", {cfg.index_kpool, cfg.index_head_dim});
      s.weights_proj = bf16(ck, x + "weights_proj.weight", {cfg.index_heads, D});
    }
    const std::string m = p + "mlp.";
    if (L.mlp == Glm53Mlp::kDense) {
      L.dense[0] = nvfp4(ck, m + "gate_proj", cfg.intermediate, D);
      L.dense[1] = nvfp4(ck, m + "up_proj", cfg.intermediate, D);
      L.dense[2] = nvfp4(ck, m + "down_proj", D, cfg.intermediate);
    } else {
      Glm53Experts& e = L.moe;
      const int I = cfg.moe_intermediate;
      e.gate = bf16(ck, m + "gate.weight", {cfg.experts, D});
      e.bias = f32(ck, m + "gate.e_score_correction_bias", {cfg.experts});
      for (int j = 0; j < cfg.experts; ++j) {
        const std::string x = m + "experts." + std::to_string(j) + ".";
        e.gate_proj.push_back(nvfp4(ck, x + "gate_proj", I, D));
        e.up_proj.push_back(nvfp4(ck, x + "up_proj", I, D));
        e.down_proj.push_back(nvfp4(ck, x + "down_proj", D, I));
      }
      const int SI = I * cfg.shared_experts;
      e.shared_gate = bf16(ck, m + "shared_experts.gate_proj.weight", {SI, D});
      e.shared_up = bf16(ck, m + "shared_experts.up_proj.weight", {SI, D});
      e.shared_down = bf16(ck, m + "shared_experts.down_proj.weight", {D, SI});
    }
    layers_.push_back(std::move(L));
  }
  up_->done();
  up_.reset();
}

Glm53Weights::~Glm53Weights() {
  for (void* p : allocations_) gpu::device_free(p);
}

const void* Glm53Weights::put(const Checkpoint& ck, const std::string& name, const char* dtype,
                              std::initializer_list<int64_t> shape) {
  const TensorView& t = ck.get(name);
  if (t.dtype != dtype || t.shape != std::vector<int64_t>(shape))
    throw std::runtime_error("glm53: " + name + " is " + t.dtype + " " + shape_text(t.shape) + ", expected " + dtype +
                             " " + shape_text(std::vector<int64_t>(shape)));
  void* d = up_->alloc(t.bytes);
  up_->put(d, t);
  bytes_ += t.bytes;
  return d;
}

const gpu::bf16* Glm53Weights::bf16(const Checkpoint& ck, const std::string& name,
                                    std::initializer_list<int64_t> shape) {
  return static_cast<const gpu::bf16*>(put(ck, name, "BF16", shape));
}

const float* Glm53Weights::f32(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape) {
  return static_cast<const float*>(put(ck, name, "F32", shape));
}

Glm53Nvfp4 Glm53Weights::nvfp4(const Checkpoint& ck, const std::string& prefix, int N, int K) {
  Glm53Nvfp4 w;
  w.N = N;
  w.K = K;
  const TensorView& v = ck.get(prefix + ".weight");
  const TensorView& sc = ck.get(prefix + ".weight_scale");
  if (v.dtype != "U8" || v.shape != std::vector<int64_t>{N, K / 2} || sc.dtype != "F8_E4M3" ||
      sc.shape != std::vector<int64_t>{N, K / 16})
    throw std::runtime_error("glm53: " + prefix + " is " + v.dtype + " " + shape_text(v.shape) + " / " + sc.dtype +
                             " " + shape_text(sc.shape) + ", expected U8 " + shape_text({N, K / 2}) +
                             " / F8_E4M3 " + shape_text({N, K / 16}));
  w.tiled = upload_tiled(*up_, v, &sc, N, K, &bytes_);
  for (auto [dst, name] : {std::pair{&w.scale2, ".weight_scale_2"}, std::pair{&w.input_scale, ".input_scale"}}) {
    const TensorView& t = ck.get(prefix + name);
    if (t.dtype != "F32" || t.bytes != 4) throw std::runtime_error("glm53: " + prefix + name + " is not an F32 scalar");
    t.read(0, 4, dst);
  }
  return w;
}

}  // namespace ragon
