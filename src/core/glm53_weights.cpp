// GLM-5.3-Flash: one stage's weights on the device (glm53_weights.hpp). Rule: every tensor is checked against the
// shape the model's config implies before it is uploaded, so a changed checkpoint fails at load, not in a kernel.
#include "core/glm53_weights.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backend/runtime.hpp"
#include "core/model.hpp"
#include "core/safetensors.hpp"
#include "core/glm53/draft.cuh"
#include "core/glm53/moe.cuh"
#include "core/glm53/w2.cuh"
#include "core/glm53/w8.cuh"

namespace ragon {
namespace {

const std::string kPrefix = "model.language_model.";

std::string shape_text(const std::vector<int64_t>& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
  return t + "]";
}

size_t element_bytes(const std::string& dtype) {
  if (dtype == "F32") return 4;
  if (dtype == "BF16") return 2;
  if (dtype == "U8" || dtype == "F8_E4M3") return 1;
  throw std::logic_error("glm53: no element size for " + dtype);
}

void check(gpu::Error e, const std::string& what) {
  if (e != gpu::kSuccess) throw std::runtime_error("glm53: " + what + ": " + gpu::error_string(e));
}

}  // namespace

// Rule: the uploader is told the exact bytes the load will take (one walk below, run twice: plan, then load), so the
// stage is one device block. Without it every slice went into 64 MiB blocks; 13.5 MiB experts fill four of them per
// block, and layers 0-23 (88.2 GiB) held 106.8 GiB, past what a 128 GB box has with the model server stopped.
Glm53Weights::Glm53Weights(const Glm53Config& cfg, const Glm53Stage& stage, Glm53WeightFormat format)
    : cfg_(cfg), stage_(stage), format_(format) {}

Glm53Weights::Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
                           Glm53WeightFormat format, const std::vector<std::string>& local_shards)
    : Glm53Weights(cfg, stage, format) {
  const Checkpoint ck(dir, local_shards);
  const Glm53LoadPlan plan = Glm53Weights(ck, cfg, stage, format).plan_;
  // Rule: the weight block, and the run buffers taken after this, find no cached page of the checkpoint. A large block
  // that has to reclaim file cache makes the kernel raise its watermarks for a second or two, and it then reports up to
  // 4.6 GiB less available memory than there is: enough for the memory watchdog to stop a stage that fits.
  ck.release_cache();
  up_ = std::make_unique<Uploader>(allocations_);
  up_->expect(plan.held);
  walk(ck);
  up_->done();
  ck.release_cache();
  for (const Packed& p : packed_) {
    std::vector<float> s(p.rows);
    check(gpu::memcpy_sync(s.data(), p.scales, s.size() * sizeof(float), gpu::kD2H), "scales of " + p.name);
    kernels::glm53::w8_refuse_nonfinite(s.data(), p.rows, p.name);
  }
  packed_.clear();
  held_ = up_->held();
  up_.reset();
  if (plan_.held != plan.held) throw std::logic_error("glm53: the load took other slices than its plan");
}

Glm53Weights::Glm53Weights(const Checkpoint& ck, const Glm53Config& cfg, const Glm53Stage& stage,
                           Glm53WeightFormat format)
    : Glm53Weights(cfg, stage, format) {
  planning_ = true;
  walk(ck);
  plan_.transient = Uploader::staging_bytes() + scratch_[0] + scratch_[1] + scratch_[2];
}

Glm53Weights::Glm53Weights(const Glm53Config& cfg, const Glm53Stage& stage)
    : Glm53Weights(cfg, stage, kGlm53DefaultWeights) {
  for (int i = stage.layer_begin; i < stage.layer_end; ++i) {
    Glm53Layer L;
    L.index = i;
    L.mixer = cfg.mixer[i];
    L.mlp = cfg.mlp[i];
    layers_.push_back(L);
  }
}

Glm53Weights Glm53Weights::shape_only(const Glm53Config& cfg, const Glm53Stage& stage) {
  return Glm53Weights(cfg, stage);
}

Glm53LoadPlan Glm53Weights::plan(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
                                 Glm53WeightFormat format, const std::vector<std::string>& local_shards) {
  return Glm53Weights(Checkpoint(dir, local_shards), cfg, stage, format).plan_;
}

// Every tensor of the stage in load order; while planning only the slices and the scratch sizes are counted.
void Glm53Weights::walk(const Checkpoint& ck) {
  const Glm53Config& cfg = cfg_;
  const Glm53Stage& stage = stage_;
  const int D = cfg.hidden, V = cfg.vocab;
  if (stage.embed) embed_ = matrix(ck, kPrefix + "embed_tokens.weight", {V, D});
  if (stage.head) {
    norm_ = bf16(ck, kPrefix + "norm.weight", {D});
    lm_head_ = matrix(ck, "lm_head.weight", {V, D});
    if (stage.low_head) pack_low_head();
  } else if (stage.low_head) {
    throw std::invalid_argument("glm53: the 2-bit head is packed on the stage that holds the head");
  }
  for (int i = stage.layer_begin; i < stage.layer_end; ++i) layers_.push_back(layer(ck, i));
  if (stage.draft) {
    if (!stage.head || stage.layer_end != cfg.layers || cfg.mtp_layers < 1 || layers_.empty())
      throw std::invalid_argument("glm53: the draft layer loads on the last stage of a checkpoint that has one");
    const std::string p = kPrefix + "layers." + std::to_string(cfg.layers) + ".";
    draft_.embed = bf16(ck, kPrefix + "embed_tokens.weight", {V, D});
    draft_.eh_proj = bf16(ck, p + "eh_proj.weight", {D, 2 * D});
    draft_.enorm = bf16(ck, p + "enorm.weight", {D});
    draft_.hnorm = bf16(ck, p + "hnorm.weight", {D});
    draft_.head_norm = bf16(ck, p + "shared_head.norm.weight", {D});
    draft_.layer = layer(ck, cfg.layers);
  }
}

Glm53Layer Glm53Weights::layer(const Checkpoint& ck, int i) {
  const Glm53Config& cfg = cfg_;
  const int D = cfg.hidden, Hc = cfg.hc_mult, NW = (2 + Hc) * Hc;
  const int KD = cfg.kda_heads * cfg.kda_head_dim;  // 8192
  const int QH = cfg.heads * cfg.qk_nope_dim, OH = cfg.heads * cfg.v_head_dim;
  const bool draft = i == cfg.layers;  // DSA + MoE, no hyper-connections, BF16 experts
  {
    const std::string p = kPrefix + "layers." + std::to_string(i) + ".";
    Glm53Layer L;
    L.index = i;
    L.mixer = draft ? Glm53Mixer::kDsa : cfg.mixer[i];
    L.mlp = draft ? Glm53Mlp::kMoe : cfg.mlp[i];
    for (auto [hc, w] : {std::pair{&L.attn_hc, "attn"}, std::pair{&L.ffn_hc, "ffn"}}) {
      if (draft) break;
      hc->fn = matrix(ck, p + "hc_" + w + "_fn", {NW, Hc * D});
      hc->base = f32(ck, p + "hc_" + w + "_base", {NW});
      hc->scale = f32(ck, p + "hc_" + w + "_scale", {3});
    }
    L.input_norm = bf16(ck, p + "input_layernorm.weight", {D});
    L.post_norm = bf16(ck, p + "post_attention_layernorm.weight", {D});
    const std::string a = p + "self_attn.";
    if (L.mixer == Glm53Mixer::kKda) {
      Glm53Kda& k = L.kda;
      const int R = cfg.kda_head_dim;  // the gates' bottleneck rank (128)
      k.q = matrix(ck, a + "q_proj.weight", {KD, D});
      k.k = matrix(ck, a + "k_proj.weight", {KD, D});
      k.v = matrix(ck, a + "v_proj.weight", {KD, D});
      k.q_conv = f32(ck, a + "q_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.k_conv = f32(ck, a + "k_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.v_conv = f32(ck, a + "v_conv1d.weight", {KD, 1, cfg.conv_kernel});
      k.f_a = matrix(ck, a + "f_a_proj.weight", {R, D});
      k.f_b = matrix(ck, a + "f_b_proj.weight", {KD, R});
      k.g_a = matrix(ck, a + "g_a_proj.weight", {R, D});
      k.g_b = matrix(ck, a + "g_b_proj.weight", {KD, R});
      k.b = matrix(ck, a + "b_proj.weight", {cfg.kda_heads, D});
      k.dt_bias = f32(ck, a + "dt_bias", {KD});
      k.A_log = f32(ck, a + "A_log", {cfg.kda_heads});
      k.o_norm = bf16(ck, a + "o_norm.weight", {cfg.kda_head_dim});
      k.o = matrix(ck, a + "o_proj.weight", {D, KD});
    } else {
      Glm53Dsa& s = L.dsa;
      const int QR = cfg.q_lora_rank, KR = cfg.kv_lora_rank, IH = cfg.index_heads * cfg.index_head_dim;
      s.q_a = matrix(ck, a + "q_a_proj.weight", {QR, D});
      s.q_a_norm = bf16(ck, a + "q_a_layernorm.weight", {QR});
      s.q_b = matrix(ck, a + "q_b_proj.weight", {QH, QR});
      s.kv_a = matrix(ck, a + "kv_a_proj_with_mqa.weight", {KR, D});
      s.kv_a_norm = bf16(ck, a + "kv_a_layernorm.weight", {KR});
      s.kv_b = matrix(ck, a + "kv_b_proj.weight", {QH + OH, KR});
      s.o = matrix(ck, a + "o_proj.weight", {D, OH});
      const std::string x = a + "indexer.";
      s.wq_b = matrix(ck, x + "wq_b.weight", {IH, QR});
      s.wk = matrix(ck, x + "wk.weight", {cfg.index_head_dim, D});
      s.k_norm_w = bf16(ck, x + "k_norm.weight", {cfg.index_head_dim});
      s.k_norm_b = bf16(ck, x + "k_norm.bias", {cfg.index_head_dim});
      s.compress_gate = matrix(ck, x + "index_kpool_compress_gate", {cfg.index_head_dim, D});
      s.ape = matrix(ck, x + "index_kpool_compress_ape", {cfg.index_kpool, cfg.index_head_dim});
      s.weights_proj = matrix(ck, x + "weights_proj.weight", {cfg.index_heads, D});
    }
    const std::string m = p + "mlp.";
    if (L.mlp == Glm53Mlp::kDense) {
      L.dense = expert_set(ck, {m}, cfg.intermediate);
    } else {
      Glm53Experts& e = L.moe;
      const int I = cfg.moe_intermediate, SI = I * cfg.shared_experts;
      e.gate = matrix(ck, m + "gate.weight", {cfg.experts, D});
      e.bias = f32(ck, m + "gate.e_score_correction_bias", {cfg.experts});
      std::vector<std::string> experts;
      for (int j = 0; j < cfg.experts; ++j) experts.push_back(m + "experts." + std::to_string(j) + ".");
      if (draft) {
        const Glm53ExpertSet& last = layers_.back().moe.routed;  // layer 44's calibrated activation scales
        e.routed = expert_set_bf16(ck, experts, I, last.a13, last.a2);
      } else {
        e.routed = expert_set(ck, experts, I);
      }
      const std::string sh = m + "shared_experts.";
      e.shared_gu = matrix(ck, {sh + "gate_proj.weight", sh + "up_proj.weight"}, {SI, D});
      e.shared_down = matrix(ck, sh + "down_proj.weight", {D, SI});
    }
    return L;
  }
}

void* Glm53Weights::take(size_t bytes) {
  plan_.held += Uploader::slice(bytes);
  return planning_ ? nullptr : up_->alloc(bytes);
}

Glm53Weights::~Glm53Weights() {
  up_.reset();  // a load that threw: its copies into the blocks end first
  for (void* p : allocations_) gpu::device_free(p);
}

const TensorView& Glm53Weights::checked(const Checkpoint& ck, const std::string& name, const char* dtype,
                                       std::initializer_list<int64_t> shape) const {
  const TensorView& t = ck.get(name);
  if (t.dtype != dtype || t.shape != std::vector<int64_t>(shape))
    throw std::runtime_error("glm53: " + name + " is " + t.dtype + " " + shape_text(t.shape) + ", expected " + dtype +
                             " " + shape_text(std::vector<int64_t>(shape)));
  // The kernels read numel elements whatever the payload holds: a short one would hand them the next tensor's bytes.
  const size_t want = size_t(t.numel()) * element_bytes(t.dtype);
  if (t.bytes != want)
    throw std::runtime_error("glm53: " + name + " holds " + std::to_string(t.bytes) + " bytes, its shape " +
                             shape_text(t.shape) + " " + t.dtype + " needs " + std::to_string(want));
  return t;
}

// One F32 value; checkpoints write its shape as [] or as [1].
float Glm53Weights::scalar(const Checkpoint& ck, const std::string& name) const {
  const TensorView& t = ck.get(name).shape.empty() ? checked(ck, name, "F32", {}) : checked(ck, name, "F32", {1});
  float v = 0.f;
  t.read(0, sizeof v, &v);
  return v;
}

const void* Glm53Weights::put(const Checkpoint& ck, const std::string& name, const char* dtype,
                              std::initializer_list<int64_t> shape) {
  const TensorView& t = checked(ck, name, dtype, shape);
  void* d = take(t.bytes);
  if (!planning_) up_->put(d, t);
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

// Rule: kBf16 keeps the checkpoint's bytes. kW8 holds one byte a weight plus one F32 scale a row (glm53/w8.cuh: the
// Windows pair's packing, so a verdict on the DGX Spark holds there); the stage's 8.87 GB of front matrices take
// 4.44 GB. The BF16 bytes pass through scratch slot 0 (the largest: the embedding or the head) and are packed on the
// stream; the constructor refuses a non-finite matrix once the stream has run.
Glm53Matrix Glm53Weights::matrix(const Checkpoint& ck, std::initializer_list<std::string> names,
                                 std::initializer_list<int64_t> shape) {
  if (shape.size() != 2) throw std::logic_error("glm53: " + *names.begin() + ": a matrix is rank 2");
  const int64_t rows = shape.begin()[0], K = shape.begin()[1];
  const size_t n = names.size() * size_t(rows) * K;  // elements in all
  if (format_ == Glm53WeightFormat::kBf16) {
    auto* d = static_cast<gpu::bf16*>(take(n * 2));
    bytes_ += n * 2;
    int64_t row = 0;
    for (const std::string& name : names) {
      const TensorView& t = checked(ck, name, "BF16", shape);
      if (!planning_) up_->put(d + row * K, t);
      row += rows;
    }
    return d;
  }
  auto* q = static_cast<int8_t*>(take(n));
  auto* s = static_cast<float*>(take(names.size() * rows * sizeof(float)));
  bytes_ += n + names.size() * rows * sizeof(float);
  int64_t row = 0;
  for (const std::string& name : names) {
    const TensorView& t = checked(ck, name, "BF16", shape);
    if (planning_) {
      scratch_[0] = std::max(scratch_[0], Uploader::scratch_slot_bytes(0, t.bytes));
      continue;
    }
    uint8_t* d = up_->scratch(0, t.bytes);
    up_->put(d, t);
    kernels::glm53::w8_pack(reinterpret_cast<const gpu::bf16*>(d), rows, K, q + row * K, s + row, up_->stream());
    check(gpu::last_error(), "pack " + name);
    packed_.push_back({name, s + row, rows});
    row += rows;
  }
  return W8{q, s};
}

// Rule: the copy is made from the head's 16-bit bytes in both forms, so it is the same copy. kBf16 holds them; kW8 has
// just packed them from scratch slot 0, where they stay until the next upload into that slot. 170 MiB beside the head.
void Glm53Weights::pack_low_head() {
  namespace k = kernels::glm53;
  const int64_t V = cfg_.vocab, D = cfg_.hidden;
  const size_t words = k::w2_words(V, D);
  auto* q = static_cast<k::W2Word*>(take(words * sizeof(k::W2Word)));
  auto* s = static_cast<uint8_t*>(take(words));
  bytes_ += k::w2_bytes(V, D);
  if (planning_) {
    scratch_[2] = std::max(scratch_[2], Uploader::scratch_slot_bytes(2, sizeof(uint32_t)));
    return;
  }
  const auto* held = std::get_if<const gpu::bf16*>(&lm_head_);
  const auto* w = held ? *held : reinterpret_cast<const gpu::bf16*>(up_->scratch(0, size_t(V) * D * 2));
  auto* top = reinterpret_cast<uint32_t*>(up_->scratch(2, sizeof(uint32_t)));
  k::w2_top(w, V, D, top, up_->stream());
  uint32_t bits = 0;
  check(gpu::stream_sync(up_->stream()), "2-bit head");
  check(gpu::memcpy_sync(&bits, top, sizeof bits, gpu::kD2H), "2-bit head");
  const float factor = k::w2_factor(bits, "lm_head.weight");
  k::w2_pack(w, V, D, factor, q, s, up_->stream());
  check(gpu::last_error(), "2-bit head");
  low_head_ = {q, s, factor};
}

// Rule: the kernels take ONE activation scale per set for the gate/up products and one for the down product (x is
// quantized once per token for all its experts); the checkpoint was calibrated that way (one gate_up and one down
// input quantizer per MoE layer), and the plan refuses a checkpoint that is not, instead of using a wrong scale. Both
// scalars of a projection are read by the plan too (4 bytes each), so no such checkpoint reaches the device.
Glm53ExpertSet Glm53Weights::expert_set(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width) {
  namespace k = kernels::glm53;
  const int D = cfg_.hidden, n = static_cast<int>(prefixes.size());
  const int shape[3][2] = {{width, D}, {width, D}, {D, width}};
  const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
  std::vector<const uint8_t*> blocks(n);
  std::vector<float> scale2(size_t(n) * 3);
  float input[3] = {0.f, 0.f, 0.f};
  for (int e = 0; e < n; ++e) {
    size_t off = 0;
    auto* block = static_cast<uint8_t*>(take(2 * k::expert_tiled_bytes(width, D) + k::expert_tiled_bytes(D, width)));
    blocks[e] = block;
    for (int j = 0; j < 3; ++j) {
      const int N = shape[j][0], K = shape[j][1];
      const std::string x = prefixes[e] + proj[j];
      const TensorView& v = checked(ck, x + ".weight", "U8", {N, K / 2});
      const TensorView& sc = checked(ck, x + ".weight_scale", "F8_E4M3", {N, K / 16});
      const float in = scalar(ck, x + ".input_scale");
      scale2[size_t(e) * 3 + j] = scalar(ck, x + ".weight_scale_2");
      if (e == 0 && j != 1) input[j] = in;
      if (in != input[j == 1 ? 0 : j])
        throw std::runtime_error("glm53: " + x + ".input_scale differs from the set's (one per set expected)");
      uint8_t* const out = block + off;
      off += k::expert_tiled_bytes(N, K);
      if (planning_) {  // slots 0 and 1 grow to the largest values and scales (Uploader::scratch)
        scratch_[0] = std::max(scratch_[0], Uploader::scratch_slot_bytes(0, v.bytes));
        scratch_[1] = std::max(scratch_[1], Uploader::scratch_slot_bytes(1, sc.bytes));
        continue;
      }
      uint8_t* dv = up_->scratch(0, v.bytes);
      up_->put(dv, v);
      uint8_t* ds = up_->scratch(1, sc.bytes);
      up_->put(ds, sc);
      k::retile_expert_nvfp4(dv, ds, out, N, K, up_->stream());
      check(gpu::last_error(), "retile " + x);
    }
    bytes_ += off;
  }
  Glm53ExpertSet set;
  auto* table = static_cast<const uint8_t**>(take(n * sizeof(void*)));
  auto* s2 = static_cast<float*>(take(scale2.size() * 4));
  if (!planning_) {
    up_->put(table, blocks.data(), n * sizeof(void*));
    up_->put(s2, scale2.data(), scale2.size() * 4);
  }
  set.blocks = table;
  set.scale2 = s2;
  set.a13 = input[0];
  set.a2 = input[2];
  set.n = n;
  set.width = width;
  return set;
}

Glm53ExpertSet Glm53Weights::expert_set_bf16(const Checkpoint& ck, const std::vector<std::string>& prefixes,
                                             int width, float a13, float a2) {
  namespace k = kernels::glm53;
  const int D = cfg_.hidden, n = static_cast<int>(prefixes.size());
  const int shape[3][2] = {{width, D}, {width, D}, {D, width}};
  const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
  std::vector<const uint8_t*> blocks(n);
  std::vector<float> scale2(size_t(n) * 3);
  for (int e = 0; e < n; ++e) {
    size_t off = 0;
    auto* block = static_cast<uint8_t*>(take(2 * k::expert_tiled_bytes(width, D) + k::expert_tiled_bytes(D, width)));
    blocks[e] = block;
    for (int j = 0; j < 3; ++j) {
      const int N = shape[j][0], K = shape[j][1];
      const std::string x = prefixes[e] + proj[j] + ".weight";
      const TensorView& w = checked(ck, x, "BF16", {N, K});
      const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
      uint8_t* const out = block + off;
      off += k::expert_tiled_bytes(N, K);
      if (planning_) {  // slot 0: the BF16 projection; slot 1: its codes and scales; slot 2: the amax
        scratch_[0] = std::max(scratch_[0], Uploader::scratch_slot_bytes(0, w.bytes));
        scratch_[1] = std::max(scratch_[1], Uploader::scratch_slot_bytes(1, qb + sb));
        scratch_[2] = std::max(scratch_[2], Uploader::scratch_slot_bytes(2, sizeof(float)));
        continue;
      }
      auto* dw = reinterpret_cast<gpu::bf16*>(up_->scratch(0, w.bytes));
      up_->put(dw, w);
      auto* amax = reinterpret_cast<float*>(up_->scratch(2, sizeof(float)));
      k::amax_bf16(dw, size_t(N) * K, amax, up_->stream());
      float a = 0.f;
      check(gpu::stream_sync(up_->stream()), "amax " + x);
      check(gpu::memcpy_sync(&a, amax, sizeof(float), gpu::kD2H), "amax " + x);
      const float s2 = a > 0.f ? a / (6.f * 448.f) : 1.f;
      uint8_t* q = up_->scratch(1, qb + sb);
      k::quant_rows_nvfp4(dw, N, K, s2, q, q + qb, up_->stream());
      k::retile_expert_nvfp4(q, q + qb, out, N, K, up_->stream());
      check(gpu::last_error(), "quantize " + x);
      scale2[size_t(e) * 3 + j] = s2;
    }
    bytes_ += off;
  }
  Glm53ExpertSet set;
  auto* table = static_cast<const uint8_t**>(take(n * sizeof(void*)));
  auto* s2 = static_cast<float*>(take(scale2.size() * 4));
  if (!planning_) {
    up_->put(table, blocks.data(), n * sizeof(void*));
    up_->put(s2, scale2.data(), scale2.size() * 4);
  }
  set.blocks = table;
  set.scale2 = s2;
  set.a13 = a13;
  set.a2 = a2;
  set.n = n;
  set.width = width;
  return set;
}

}  // namespace ragon
