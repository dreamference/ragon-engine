// ragon-metal-equal-prompts-tests: equal prompts give equal bits, in one model and from one load of it to the next.
// The model is four layers of noise in the checkpoint's formats (FP8 projections, converted to Q4 at load as by default,
// NVFP4 feed-forward, BF16 norms), with attention rows wider than the gated-delta rows (6 heads of 256 against 8 of
// 128): a buffer sized for one and written with the other then shows as logits or K/V rows that change with the place
// the model's buffers got in that load. Each load reads one 600-token prompt (five chunks of 128) a few times; every
// reading's logits and K/V rows must equal the first load's. 48 loads by default (--loads N, --reads N); exits 0 when
// all are equal.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "backend/metal/device.hpp"
#include "backend/metal/model.hpp"

using namespace ragon::metal;

namespace {

constexpr int kHidden = 1024, kVocab = 640, kHeads = 6, kDim = 256, kLin = 8, kLinDim = 128, kPrompt = 600, kChunk = 128;

class Weights {
 public:
  void bf16(const std::string& name, std::vector<int> shape, float deviation, float mean = 0) {
    size_t n = 1;
    for (int d : shape) n *= size_t(d);
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) {
      const float f = mean + deviation * (float(int(rng_() % 2001)) / 1000 - 1);
      uint32_t u;
      std::memcpy(&u, &f, 4);
      x = uint16_t(u >> 16);
    }
    put(name, "BF16", shape, v.data(), n * 2);
  }
  void fp8(const std::string& name, int N, int K) {  // e4m3 codes of 0.25 .. 1.875
    std::vector<uint8_t> w(size_t(N) * K);
    for (uint8_t& c : w) c = uint8_t((rng_() & 0x80) | (5 + rng_() % 3) << 3 | (rng_() & 7));
    put(name + ".weight", "F8_E4M3", {N, K}, w.data(), w.size());
    f32(name + ".weight_scale", 1 / std::sqrt(float(K)));
  }
  void nvfp4(const std::string& name, int N, int K, float size = 1) {
    std::vector<uint8_t> w(size_t(N) * K / 2), s(size_t(N) * K / 16);
    for (uint8_t& c : w) c = uint8_t(rng_());
    for (uint8_t& c : s) c = uint8_t(0x34 + rng_() % 8);  // 0.75 .. 1.375
    put(name + ".weight", "U8", {N, K / 2}, w.data(), w.size());
    put(name + ".weight_scale", "F8_E4M3", {N, K / 16}, s.data(), s.size());
    f32(name + ".weight_scale_2", size / (2.9f * std::sqrt(float(K))));
  }
  void write(const std::string& path) const {
    std::string text = "{" + header_ + "}";
    while ((8 + text.size()) % 16) text += ' ';
    const uint64_t n = text.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << text << data_;
  }

 private:
  void f32(const std::string& name, float v) { put(name, "F32", {1}, &v, 4); }
  void put(const std::string& name, const char* type, const std::vector<int>& shape, const void* p, size_t bytes) {
    data_.resize((data_.size() + 15) / 16 * 16);
    std::string dims;
    for (int d : shape) dims += (dims.empty() ? "" : ",") + std::to_string(d);
    header_ += std::string(header_.empty() ? "" : ",") + "\"" + name + "\":{\"dtype\":\"" + type + "\",\"shape\":[" + dims +
               "],\"data_offsets\":[" + std::to_string(data_.size()) + "," + std::to_string(data_.size() + bytes) + "]}";
    data_.append(static_cast<const char*>(p), bytes);
  }
  std::mt19937 rng_{7179};
  std::string header_, data_;
};

void write_model(const std::string& dir) {
  const char* types[4] = {"full_attention", "linear_attention", "linear_attention", "full_attention"};
  std::ofstream(dir + "/config.json")
      << "{\"hidden_size\":" << kHidden << ",\"intermediate_size\":1024,\"num_hidden_layers\":4,\"vocab_size\":" << kVocab
      << ",\"num_attention_heads\":" << kHeads << ",\"num_key_value_heads\":1,\"head_dim\":" << kDim
      << ",\"linear_num_key_heads\":" << kLin << ",\"linear_num_value_heads\":" << kLin << ",\"linear_key_head_dim\":" << kLinDim
      << ",\"linear_value_head_dim\":" << kLinDim << ",\"linear_conv_kernel_dim\":4,\"layer_types\":[\"" << types[0] << "\",\""
      << types[1] << "\",\"" << types[2] << "\",\"" << types[3]
      << "\"],\"eos_token_id\":257,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-6,\"rope_parameters\":{\"rope_theta\":10000}}";
  Weights t;
  const std::string top = "model.language_model.";
  t.bf16(top + "embed_tokens.weight", {kVocab, kHidden}, 1);
  t.bf16(top + "norm.weight", {kHidden}, 0.1f, 1);
  t.nvfp4("lm_head", kVocab, kHidden, 4);
  for (int i = 0; i < 4; ++i) {
    const std::string p = top + "layers." + std::to_string(i) + ".";
    t.bf16(p + "input_layernorm.weight", {kHidden}, 0.1f, 1);
    t.bf16(p + "post_attention_layernorm.weight", {kHidden}, 0.1f, 1);
    t.nvfp4(p + "mlp.gate_proj", 1024, kHidden);
    t.nvfp4(p + "mlp.up_proj", 1024, kHidden);
    t.nvfp4(p + "mlp.down_proj", kHidden, 1024);
    if (types[i][0] == 'f') {
      const std::string a = p + "self_attn.";
      t.fp8(a + "q_proj", 2 * kHeads * kDim, kHidden);  // the query and its gate
      t.fp8(a + "k_proj", kDim, kHidden);
      t.fp8(a + "v_proj", kDim, kHidden);
      t.fp8(a + "o_proj", kHidden, kHeads * kDim);
      t.bf16(a + "q_norm.weight", {kDim}, 0.1f, 2);
      t.bf16(a + "k_norm.weight", {kDim}, 0.1f, 2);
    } else {
      const std::string a = p + "linear_attn.";
      const int qkv = 3 * kLin * kLinDim;
      t.fp8(a + "in_proj_qkv", qkv, kHidden);
      t.fp8(a + "in_proj_z", kLin * kLinDim, kHidden);
      t.fp8(a + "out_proj", kHidden, kLin * kLinDim);
      t.bf16(a + "in_proj_a.weight", {kLin, kHidden}, 1 / 32.f);
      t.bf16(a + "in_proj_b.weight", {kLin, kHidden}, 1 / 32.f);
      t.bf16(a + "conv1d.weight", {qkv, 1, 4}, 0.5f);
      t.bf16(a + "A_log", {kLin}, 0.5f, 1);
      t.bf16(a + "dt_bias", {kLin}, 0.5f, -3);
      t.bf16(a + "norm.weight", {kLinDim}, 0.1f, 1);
    }
  }
  t.write(dir + "/model.safetensors");
}

uint64_t reading(Model& m, const std::vector<uint32_t>& ids) {
  m.reset();
  m.prefill(ids.data(), int(ids.size()));
  uint64_t h = 1469598103934665603ull;
  const auto add = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  };
  add(m.logits(), size_t(m.vocab()) * 4);
  for (const auto& b : m.kv_bytes(0, 0, int(ids.size()))) add(b.p, b.n);
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  int loads = 48, reads = 3;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--loads") && i + 1 < argc) loads = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--reads") && i + 1 < argc) reads = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "usage: %s [--loads N] [--reads N]\n", argv[0]);
      return 2;
    }
  }
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("ragon-equal-prompts-" + std::to_string(getpid()));
  fs::create_directories(dir);
  write_model(dir.string());
  std::mt19937 rng(1);
  std::vector<uint32_t> ids(kPrompt);
  for (uint32_t& id : ids) id = rng() % 250;
  uint64_t first = 0;
  int bad_loads = 0, bad_reads = 0;
  for (int k = 0; k < loads; ++k) {
    Queue q;
    q.open();
    Model m;
    m.load(q, dir.string(), 1024, kChunk);
    m.slots_init(1, 1);
    int bad = 0;
    for (int r = 0; r < reads; ++r) {
      const uint64_t h = reading(m, ids);
      if (k == 0 && r == 0) first = h;
      bad += h != first;
    }
    bad_reads += bad;
    bad_loads += bad != 0;
  }
  fs::remove_all(dir);
  std::printf("%s equal prompts: %d of %d loads hold a reading that differs from the first (%d of %d readings)\n",
              bad_loads ? "FAIL" : "ok", bad_loads, loads, bad_reads, loads * reads);
  return bad_loads ? 1 : 0;
}
