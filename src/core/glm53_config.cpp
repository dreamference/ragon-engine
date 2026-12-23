#include "core/glm53_config.hpp"

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace ragon {

namespace {

template <typename T>
T need(const nlohmann::json& t, const char* key) {
  if (!t.contains(key) || t[key].is_null()) throw std::runtime_error(std::string("glm53 config: no ") + key);
  return t[key].get<T>();
}

void expect_eq(const char* what, long long got, long long want) {
  if (got != want) {
    throw std::runtime_error(std::string("glm53 config: ") + what + " is " + std::to_string(got) + ", this engine implements " +
                             std::to_string(want));
  }
}

}  // namespace

int Glm53Config::kda_layers() const {
  int n = 0;
  for (Glm53Mixer m : mixer) n += m == Glm53Mixer::kKda;
  return n;
}

int Glm53Config::dsa_layers() const { return static_cast<int>(mixer.size()) - kda_layers(); }

Glm53Config Glm53Config::parse(const std::string& text) {
  const nlohmann::json root = nlohmann::json::parse(text);
  const nlohmann::json& t = root.contains("text_config") ? root["text_config"] : root;
  if (need<std::string>(t, "model_type") != "glm5_next_text") throw std::runtime_error("glm53 config: not glm5_next_text");
  Glm53Config c;
  c.hidden = need<int>(t, "hidden_size");
  c.layers = need<int>(t, "num_hidden_layers");
  c.mtp_layers = need<int>(t, "num_nextn_predict_layers");
  c.vocab = need<int>(t, "vocab_size");
  c.eps = need<float>(t, "rms_norm_eps");
  c.hc_mult = need<int>(t, "hc_mult");
  c.hc_sinkhorn_iters = need<int>(t, "hc_sinkhorn_iters");
  c.hc_eps = need<float>(t, "hc_eps");
  c.kda_heads = need<int>(t, "linear_num_heads");
  c.kda_head_dim = need<int>(t, "linear_head_dim");
  c.conv_kernel = need<int>(t, "linear_conv_kernel_dim");
  c.kda_gate_lower = need<float>(t, "linear_lower_bound");
  c.heads = need<int>(t, "num_attention_heads");
  c.q_lora_rank = need<int>(t, "q_lora_rank");
  c.kv_lora_rank = need<int>(t, "kv_lora_rank");
  c.qk_nope_dim = need<int>(t, "qk_nope_head_dim");
  c.v_head_dim = need<int>(t, "v_head_dim");
  c.index_heads = need<int>(t, "index_n_heads");
  c.index_head_dim = need<int>(t, "index_head_dim");
  c.index_topk = need<int>(t, "index_topk");
  c.index_kpool = need<int>(t, "index_kpool");
  c.intermediate = need<int>(t, "intermediate_size");
  c.moe_intermediate = need<int>(t, "moe_intermediate_size");
  c.experts = need<int>(t, "n_routed_experts");
  c.experts_per_token = need<int>(t, "num_experts_per_tok");
  c.shared_experts = need<int>(t, "n_shared_experts");
  c.routed_scale = need<float>(t, "routed_scaling_factor");
  c.swiglu_limit = need<float>(t, "swiglu_limit");
  for (const auto& s : need<std::vector<std::string>>(t, "layer_types")) {
    if (s == "linear_attention") c.mixer.push_back(Glm53Mixer::kKda);
    else if (s == "deepseek_sparse_attention") c.mixer.push_back(Glm53Mixer::kDsa);
    else throw std::runtime_error("glm53 config: unknown layer type " + s);
  }
  for (const auto& s : need<std::vector<std::string>>(t, "mlp_layer_types")) {
    if (s == "dense") c.mlp.push_back(Glm53Mlp::kDense);
    else if (s == "sparse") c.mlp.push_back(Glm53Mlp::kMoe);
    else throw std::runtime_error("glm53 config: unknown mlp type " + s);
  }
  const nlohmann::json& eos = t["eos_token_id"];
  if (eos.is_array()) c.eos_tokens = eos.get<std::vector<int>>();
  else c.eos_tokens = {need<int>(t, "eos_token_id")};

  // What the kernels assume; a checkpoint that differs is refused here, not computed wrongly later.
  expect_eq("layer_types length", static_cast<long long>(c.mixer.size()), c.layers);
  expect_eq("mlp_layer_types length", static_cast<long long>(c.mlp.size()), c.layers);
  expect_eq("qk_rope_head_dim", need<int>(t, "qk_rope_head_dim"), 0);
  expect_eq("mhc", need<bool>(t, "mhc"), 1);
  expect_eq("n_group", need<int>(t, "n_group"), 1);
  expect_eq("norm_topk_prob", need<bool>(t, "norm_topk_prob"), 1);
  expect_eq("index_kpool_always_select_tail", need<bool>(t, "index_kpool_always_select_tail"), 1);
  if (need<std::string>(t, "scoring_func") != "sigmoid") throw std::runtime_error("glm53 config: router is not sigmoid");
  for (const auto& s : need<std::vector<std::string>>(t, "indexer_types")) {
    if (s != "full") throw std::runtime_error("glm53 config: shared indexer layers are not implemented");
  }
  if (c.index_topk % c.index_kpool) throw std::runtime_error("glm53 config: index_topk not a multiple of index_kpool");
  return c;
}

Glm53Config Glm53Config::from_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

Glm53WeightFormat glm53_weight_format(const std::string& name) {
  for (const Glm53WeightFormat f : {Glm53WeightFormat::kW8, Glm53WeightFormat::kBf16}) {
    if (name == glm53_weight_format_name(f)) return f;
  }
  throw std::invalid_argument("glm53 weights: w8 or bf16, not \"" + name + "\"");
}

std::vector<Glm53Stage> glm53_stages(const Glm53Config& c, int cut) {
  return glm53_stages(c.layers, {cut});
}

std::vector<Glm53Stage> glm53_stages(int layers, const std::vector<int>& cuts) {
  if (cuts.empty()) throw std::invalid_argument("the stage split needs at least one cut");
  std::vector<Glm53Stage> stages;
  int first = 0;
  for (int end : cuts) {
    if (end <= first || end >= layers) throw std::runtime_error("glm53 stages: overlapping or out-of-range cut");
    stages.push_back({int(stages.size()), first, end, first == 0, false});
    first = end;
  }
  stages.push_back({int(stages.size()), first, layers, false, true});
  return stages;
}

int glm53_stage_of(const std::string& name, const std::vector<Glm53Stage>& stages, const Glm53Config& c) {
  if (name.rfind("model.visual.", 0) == 0 || name.rfind("visual.", 0) == 0) return -1;
  static const std::regex layer_re(R"(layers\.(\d+)\.)");
  std::smatch m;
  if (std::regex_search(name, m, layer_re)) {
    const int layer = std::stoi(m[1].str());
    for (const Glm53Stage& s : stages) {
      if (layer >= s.layer_begin && layer < s.layer_end) return s.index;
    }
    // The MTP layer(s) follow the head: the draft reads the last target layer's output on the same box.
    if (layer >= c.layers && layer < c.layers + c.mtp_layers) return stages.back().index;
    throw std::runtime_error("glm53: tensor of layer " + std::to_string(layer) + " beyond the model: " + name);
  }
  if (name.size() >= 19 && name.compare(name.size() - 19, 19, "embed_tokens.weight") == 0) return stages.front().index;
  return stages.back().index;  // norm.weight, lm_head.weight
}

}  // namespace ragon
