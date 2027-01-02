// A small text model of noise with a drafter, its sparse head and a tokenizer, in the formats the Mac's model loads: every
// path of the published one (NVFP4, FP8 and BF16 weights, attention and gated-delta layers), nothing it says means anything.
// No weight is zero, so a wrong position, row or state changes what comes out.
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vision_reference.hpp"

namespace made_text_model {

constexpr int kHidden = 1024, kVocab = 640, kLayers = 4, kTurns = 32;  // kTurns: a head's rotary frequencies
constexpr double kTheta = 10000;
constexpr int kImEnd = 257;

class Weights {
 public:
  explicit Weights(uint32_t seed) : rng_(seed) {}
  using Shape = std::vector<int64_t>;
  void bf16(const std::string& name, Shape shape, float deviation, float mean = 0) {
    const auto v = vision_reference::noise(count(shape), deviation, uint32_t(rng_()), mean);
    put(name, "BF16", shape, v.data(), v.size() * 2);
  }
  void i32(const std::string& name, const std::vector<int32_t>& v) { put(name, "I32", {int64_t(v.size())}, v.data(), v.size() * 4); }
  // N x K projections that keep the size of what goes through them.
  void fp8(const std::string& name, int N, int K) {  // e4m3 codes of 0.25 .. 1.875, about 1 in the mean square
    std::vector<uint8_t> w(size_t(N) * K);
    for (uint8_t& c : w) c = uint8_t((rng_() & 0x80) | (5 + rng_() % 3) << 3 | (rng_() & 7));
    put(name + ".weight", "F8_E4M3", {N, K}, w.data(), w.size());
    f32(name + ".weight_scale", 1 / std::sqrt(float(K)));
  }
  void nvfp4(const std::string& name, int N, int K, float size = 1) {  // e2m1 codes, 2.9 in the root mean square
    std::vector<uint8_t> w(size_t(N) * K / 2), s(size_t(N) * K / 16);
    for (uint8_t& c : w) c = uint8_t(rng_());
    for (uint8_t& c : s) c = uint8_t(0x34 + rng_() % 8);  // 0.75 .. 1.375
    put(name + ".weight", "U8", {N, K / 2}, w.data(), w.size());
    put(name + ".weight_scale", "F8_E4M3", {N, K / 16}, s.data(), s.size());
    f32(name + ".weight_scale_2", size / (2.9f * std::sqrt(float(K))));
  }
  void write(const std::string& dir) const {
    std::string text = header_.dump();
    while ((8 + text.size()) % 16) text += ' ';
    const uint64_t n = text.size();
    std::ofstream f(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << text << data_;
  }

 private:
  static size_t count(const Shape& s) {
    size_t n = 1;
    for (int64_t d : s) n *= size_t(d);
    return n;
  }
  void f32(const std::string& name, float v) { put(name, "F32", {1}, &v, 4); }
  void put(const std::string& name, const char* type, const Shape& shape, const void* p, size_t bytes) {
    data_.resize((data_.size() + 15) / 16 * 16);
    header_[name] = {{"dtype", type}, {"shape", shape}, {"data_offsets", {data_.size(), data_.size() + bytes}}};
    data_.append(static_cast<const char*>(p), bytes);
  }
  std::mt19937 rng_;
  nlohmann::json header_;
  std::string data_;
};

inline void json(const std::string& path, const nlohmann::json& j) { std::ofstream(path, std::ios::trunc) << j.dump(); }

inline void mlp(Weights& w, const std::string& p) {
  w.nvfp4(p + "mlp.gate_proj", 1024, kHidden);
  w.nvfp4(p + "mlp.up_proj", 1024, kHidden);
  w.nvfp4(p + "mlp.down_proj", kHidden, 1024);
}

// The target in dir, the drafter in dir/draft, the sparse head in dir/sparse-head.
inline void write(const std::string& dir, int context, int draft_window = 256) {
  namespace fs = std::filesystem;
  fs::create_directories(dir + "/draft");
  fs::create_directories(dir + "/sparse-head");
  const int heads = 6, dim = 256, lin = 8, ld = 128;
  const std::vector<std::string> types = {"full_attention", "linear_attention", "linear_attention", "full_attention"};
  json(dir + "/config.json",
       {{"hidden_size", kHidden}, {"intermediate_size", 1024}, {"num_hidden_layers", kLayers}, {"vocab_size", kVocab},
        {"num_attention_heads", heads}, {"num_key_value_heads", 1}, {"head_dim", dim}, {"linear_num_key_heads", lin},
        {"linear_num_value_heads", lin}, {"linear_key_head_dim", ld}, {"linear_value_head_dim", ld}, {"linear_conv_kernel_dim", 4},
        {"layer_types", types}, {"eos_token_id", kImEnd}, {"max_position_embeddings", context}, {"rms_norm_eps", 1e-6},
        {"rope_parameters", {{"rope_theta", kTheta}}}});
  Weights t(4689);
  const std::string top = "model.language_model.";
  t.bf16(top + "embed_tokens.weight", {kVocab, kHidden}, 1);
  t.bf16(top + "norm.weight", {kHidden}, 0.1f, 1);
  t.nvfp4("lm_head", kVocab, kHidden, 4);
  for (int i = 0; i < kLayers; ++i) {
    const std::string p = top + "layers." + std::to_string(i) + ".";
    t.bf16(p + "input_layernorm.weight", {kHidden}, 0.1f, 1);
    t.bf16(p + "post_attention_layernorm.weight", {kHidden}, 0.1f, 1);
    mlp(t, p);
    if (types[size_t(i)] == "full_attention") {
      const std::string a = p + "self_attn.";
      t.fp8(a + "q_proj", 2 * heads * dim, kHidden);  // the query and its gate
      t.fp8(a + "k_proj", dim, kHidden);
      t.fp8(a + "v_proj", dim, kHidden);
      t.fp8(a + "o_proj", kHidden, heads * dim);
      t.bf16(a + "q_norm.weight", {dim}, 0.1f, 2);
      t.bf16(a + "k_norm.weight", {dim}, 0.1f, 2);
    } else {
      const std::string a = p + "linear_attn.";
      const int qkv = 3 * lin * ld;
      t.fp8(a + "in_proj_qkv", qkv, kHidden);
      t.fp8(a + "in_proj_z", lin * ld, kHidden);
      t.fp8(a + "out_proj", kHidden, lin * ld);
      t.bf16(a + "in_proj_a.weight", {lin, kHidden}, 1 / 32.f);
      t.bf16(a + "in_proj_b.weight", {lin, kHidden}, 1 / 32.f);
      t.bf16(a + "conv1d.weight", {qkv, 1, 4}, 0.5f);
      t.bf16(a + "A_log", {lin}, 0.5f, 1);
      t.bf16(a + "dt_bias", {lin}, 0.5f, -3);
      t.bf16(a + "norm.weight", {ld}, 0.1f, 1);
    }
  }
  t.write(dir);

  const int dheads = 4, rank = 256, groups = kHidden / 16;
  json(dir + "/draft/config.json",
       {{"hidden_size", kHidden}, {"intermediate_size", 1024}, {"num_hidden_layers", 1}, {"num_attention_heads", dheads},
        {"num_key_value_heads", 1}, {"head_dim", ld}, {"sliding_window", draft_window}, {"is_causal", false}, {"rms_norm_eps", 1e-6},
        {"rope_theta", kTheta}, {"layer_types", {"sliding_attention"}},
        {"dflash_config", {{"block_size", 8}, {"mask_token_id", 262}, {"conv_kernel_size", 2}, {"conv_group_size", 16},
                           {"selector_rank", rank}, {"selector_top_k", 16}, {"target_layer_ids", {1}}}}});
  Weights d(4690);
  d.bf16("fc.weight", {kHidden, kHidden}, 1 / 32.f);
  d.bf16("hidden_norm.weight", {kHidden}, 0.1f, 1);
  d.bf16("norm.weight", {kHidden}, 0.1f, 1);
  const std::string p = "layers.0.";
  d.bf16(p + "input_layernorm.weight", {kHidden}, 0.1f, 1);
  d.bf16(p + "post_attention_layernorm.weight", {kHidden}, 0.1f, 1);
  d.bf16(p + "self_attn.q_norm.weight", {ld}, 0.1f, 1);
  d.bf16(p + "self_attn.k_norm.weight", {ld}, 0.1f, 1);
  d.nvfp4(p + "self_attn.q_proj", dheads * ld, kHidden);
  d.nvfp4(p + "self_attn.k_proj", ld, kHidden);
  d.nvfp4(p + "self_attn.v_proj", ld, kHidden);
  d.nvfp4(p + "self_attn.o_proj", kHidden, dheads * ld);
  mlp(d, p);
  for (const char* c : {"attention_conv", "mlp_conv"}) {
    d.bf16(p + c + ".kernel_projection.weight", {4 * groups, kHidden}, 1 / 64.f);
    d.bf16(p + c + ".base_kernel", {2, 2, kHidden}, 0.3f);
  }
  d.bf16("candidate_selector.hidden_projection.weight", {rank, kHidden}, 1 / 32.f);
  d.bf16("candidate_selector.predecessor_codebook", {kVocab, rank}, 0.1f);
  d.bf16("candidate_selector.successor_codebook", {kVocab, rank}, 0.1f);
  d.write(dir + "/draft");

  Weights s(4691);
  s.bf16("us", {kVocab, rank}, 0.1f);
  s.bf16("vt", {rank, kHidden}, 1 / 32.f);
  std::vector<int32_t> fixed;
  for (int i = 0; i < 128; ++i) fixed.push_back(i);
  s.i32("fixed", fixed);
  s.write(dir + "/sparse-head");
}

// Bytes as ids 0 .. 255, then special tokens up to the vocabulary's end.
inline void write_tokenizer(const std::string& dir) {
  nlohmann::json bytes, added = nlohmann::json::array();
  int other = 256;
  for (int b = 0; b < 256; ++b) {  // GPT-2's alphabet: a byte that does not print stands as a character of its own
    const bool direct = (b >= 33 && b < 127) || (b >= 161 && b < 173) || b >= 174;
    const int c = direct ? b : other++;
    bytes[c < 128 ? std::string(1, char(c)) : std::string{char(0xC0 | c >> 6), char(0x80 | (c & 63))}] = b;
  }
  const std::vector<std::string> named = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>", "<|endoftext|>"};
  for (int id = 256; id < kVocab; ++id)
    added.push_back({{"id", id}, {"content", size_t(id) < 256 + named.size() ? named[size_t(id - 256)] : "<x" + std::to_string(id) + ">"},
                     {"special", true}});
  json(dir + "/tokenizer.json", {{"model", {{"type", "BPE"}, {"vocab", bytes}, {"merges", nlohmann::json::array()}}},
                                 {"added_tokens", added},
                                 {"pre_tokenizer", {{"type", "Split"}, {"pattern", {{"Regex", "(?s).+"}}}}}});
}

}  // namespace made_text_model
