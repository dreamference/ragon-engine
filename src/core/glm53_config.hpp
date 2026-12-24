// GLM-5.3-Flash (glm5_next) shape and the two-stage split of the network pair (docs/glm53-advisor-seq.md).
// Host only. A separate type from ModelConfig: no Qwen field is reused with a GLM meaning.
#pragma once
#include <string>
#include <vector>

namespace ragon {

enum class Glm53Mixer { kKda, kDsa };
enum class Glm53Mlp { kDense, kMoe };

struct Glm53Config {
  int hidden = 0;              // 4096
  int layers = 0;              // 45 target layers (layer `layers` is the MTP draft layer)
  int mtp_layers = 0;          // 1
  int vocab = 0;               // 154880
  float eps = 0.f;             // 1e-5, every RMSNorm of the text model
  // Hyper-connections: hc_mult streams of `hidden`, Sinkhorn iterations on the hc_mult x hc_mult mix.
  int hc_mult = 0;             // 4
  int hc_sinkhorn_iters = 0;   // 20
  float hc_eps = 0.f;          // 1e-6
  // KDA
  int kda_heads = 0;           // 64
  int kda_head_dim = 0;        // 128
  int conv_kernel = 0;         // 4
  float kda_gate_lower = 0.f;  // -5: the forget gate is lower * sigmoid(...)
  // DSA (NoPE MLA + indexer)
  int heads = 0;               // 64
  int q_lora_rank = 0;         // 1536
  int kv_lora_rank = 0;        // 512
  int qk_nope_dim = 0;         // 256
  int v_head_dim = 0;          // 256
  int index_heads = 0;         // 32
  int index_head_dim = 0;      // 128
  int index_topk = 0;          // 2048 tokens
  int index_kpool = 0;         // 4 tokens pooled into one indexer key
  // MLPs
  int intermediate = 0;        // 12288 (dense layers)
  int moe_intermediate = 0;    // 2048
  int experts = 0;             // 288
  int experts_per_token = 0;   // 8
  int shared_experts = 0;      // 1
  float routed_scale = 0.f;    // 2.5
  float swiglu_limit = 0.f;    // 10
  std::vector<Glm53Mixer> mixer;  // per target layer
  std::vector<Glm53Mlp> mlp;      // per target layer
  std::vector<int> eos_tokens;    // 154820, 154827, 154829

  // The longest context whose DSA selection is every causal token: top-k groups cover all complete groups and
  // the unfinished tail (at most kpool - 1 tokens) is always added: 2048 + 3 = 2051.
  int dense_dsa_context() const { return index_topk + index_kpool - 1; }
  int kda_layers() const;
  int dsa_layers() const;

  // Parses config.json text (the text_config object when present). Throws std::runtime_error naming the first
  // missing or inconsistent field, and refuses an architecture this engine does not implement.
  static Glm53Config parse(const std::string& config_json_text);
  static Glm53Config from_file(const std::string& path);
};

// How a stage holds the checkpoint's BF16 matrices: at 8 bits a weight (core/glm53/w8.cuh), or as stored. The two give
// different answers, so one launch setting picks it for both stages of a pair.
enum class Glm53WeightFormat { kW8, kBf16 };
constexpr const char* glm53_weight_format_name(Glm53WeightFormat f) {
  return f == Glm53WeightFormat::kW8 ? "w8" : "bf16";
}
// What a pair holds without --weights. bf16 has the blocked prompt kernel (core/glm53/linear_blocked.hpp), w8 has not:
// 41,236 prompt tokens take 120 s against 211 s.
inline constexpr Glm53WeightFormat kGlm53DefaultWeights = Glm53WeightFormat::kBf16;
// "w8" or "bf16"; throws std::invalid_argument on anything else.
Glm53WeightFormat glm53_weight_format(const std::string& name);

// One stage of the sequential pair: target layers [layer_begin, layer_end), plus the embedding (stage 0) or the
// final norm, the head and the MTP layer (last stage).
struct Glm53Stage {
  int index = 0;
  int layer_begin = 0;
  int layer_end = 0;
  bool embed = false;
  bool head = false;
  bool draft = false;  // the last stage also holds the draft layer (layer `layers`) and a copy of the embedding
  bool low_head = false;  // a stage with the head also holds its 2-bit copy (glm53/w2.hpp), which draft() ranks with
};

// The split at `cut` (24 for the network pair: equal weight bytes within 3 %, design note section 4).
std::vector<Glm53Stage> glm53_stages(const Glm53Config& c, int cut);
std::vector<Glm53Stage> glm53_stages(int layers, const std::vector<int>& cuts);

// The stage whose box loads tensor `name`, or -1 for tensors no stage loads (the vision tower).
int glm53_stage_of(const std::string& name, const std::vector<Glm53Stage>& stages, const Glm53Config& c);

}  // namespace ragon
