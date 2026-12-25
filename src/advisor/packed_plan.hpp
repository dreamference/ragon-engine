// What one half's check needs, verified before anything is allocated: the reference, the geometry the shapes imply, the
// prompt's coverage, the workspace and the host memory.
#pragma once
#include <algorithm>
#include <fstream>
#include <string_view>

#include "advisor/packed_layers.hpp"
#include "advisor/packed_router_check.hpp"
#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"

namespace ragon::advisor::packed {
using Json = nlohmann::json;
namespace fs = std::filesystem;
inline void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

constexpr int kReplay = 8;  // the last tokens, repeated one at a time as decode steps

// The same pack's independent CPU reference (tests/glm53/packed_reference.py). Each file is hashed before it is read.
class Reference {
 public:
  Reference(const fs::path& dir, const std::string& pin, const std::string& pack) : dir_(dir) {
    auto file = dir_ / "reference.json";
    check(fs::file_size(file) <= (1 << 20) && file_sha256(file) == pin, "unrecognized reference digest");
    std::ifstream input(file);
    metadata_ = Json::parse(input);
    check(metadata_.at("pack") == pack, "reference belongs to a different pack");
    tokens = metadata_.at("tokens").get<std::vector<int>>();
    check(tokens.size() >= 2 && tokens.size() <= 4096, "a reference holds 2-4096 tokens: one is replayed at least");
  }
  bool has(const std::string& name) const { return metadata_.at("arrays").contains(name); }
  void verify(const std::string& name, size_t bytes) const {
    const auto path = dir_ / name;
    check(has(name) && fs::file_size(path) == bytes &&
              file_sha256(path) == metadata_.at("arrays").at(name).get<std::string>(),
          "incorrect reference bytes for " + name);
  }
  template <class T>
  std::vector<T> array(const std::string& name, size_t count) const {
    verify(name, count * sizeof(T));
    std::vector<T> values(count);
    std::ifstream in(dir_ / name, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(values.data()), count * sizeof(T))), "short reference " + name);
    return values;
  }
  // How far the reference itself moves, per token. One value that is not finite refuses the file, whether or not a row
  // needs its allowance.
  std::vector<float> placebo(const std::string& name) const {
    auto values = array<float>(name, tokens.size());
    check(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
          "the reference holds a placebo that is not finite: " + name);
    return values;
  }
  std::vector<int> tokens;  // the token ids; a back half reads its rows from input.bf16 and only counts them

 private:
  fs::path dir_;
  Json metadata_;
};

// A fixture is a small pack without the model's sizes. A box check runs the model itself on a prompt that reaches every
// path. Both are judged by the same rules.
enum class Scope { fixture, box };

// How far the reference's own router input ("routed") or query projection ("q") of layer `l` moves per token.
inline std::string placebo_name(const std::string& row, int l) {
  return "placebo_" + row + "_" + std::to_string(l) + ".f32";
}
inline std::string layer_prefix(int l) { return "model.language_model.layers." + std::to_string(l) + "."; }

struct HalfShape {
  std::vector<int> layers;
  int width = 0;
  explicit HalfShape(const PackedHalf& half) {
    const std::string prefix = "model.language_model.layers.", norm = ".input_layernorm.weight";
    for (const auto& [name, t] : half.tensors)
      if (name.starts_with(prefix) && name.ends_with(norm)) {
        layers.push_back(std::stoi(name.substr(prefix.size())));
        width = int(t.shape.at(0));
      }
    std::sort(layers.begin(), layers.end());
    check(!layers.empty(), "the half holds no layer");
  }
};

// Every size a kernel derives from one tensor must hold in the others, because no kernel checks an index.
class ShapeCheck {
 public:
  ShapeCheck(const PackedHalf& half, const Geometry& geometry) : half_(half), g_(geometry) {
    const HalfShape shape(half);
    const int width = shape.width;
    for (int l : shape.layers) layer(layer_prefix(l), width);
    if (half.stage) {
      matrix("lm_head.weight", rows("lm_head.weight"), width);
      vector("model.language_model.norm.weight", "BF16", width);
    } else {
      const std::string embed = "model.language_model.embed_tokens.weight";
      matrix(embed, rows(embed), width);
    }
  }

 private:
  const PackedTensor& at(const std::string& n) const {
    const auto it = half_.tensors.find(n);
    check(it != half_.tensors.end(), "the pack has no " + n);
    return it->second;
  }
  int rows(const std::string& n) const { return int(at(n).shape.at(0)); }
  int columns(const std::string& n) const { return int(at(n).shape.at(1) * (at(n).type == "U8" ? 2 : 1)); }
  void matrix(const std::string& n, int r, int c) const {
    check(r > 0 && c > 0 && at(n).shape.size() == 2 && rows(n) == r && columns(n) == c,
          "the geometry does not fit " + n);
  }
  void vector(const std::string& n, const std::string& type, size_t size) const {
    check(size > 0 && at(n).type == type && at(n).bytes == size * (type == "F32" ? 4 : 2),
          "the geometry does not fit " + n);
  }
  void layer(const std::string& p, int width) const {
    for (const std::string which : {"attn", "ffn"}) {
      const auto hc = p + "hc_" + which + "_";
      matrix(hc + "fn", 24, 4 * width);
      vector(hc + "base", "F32", 24);
      vector(hc + "scale", "F32", 3);
    }
    for (const std::string norm : {"input_layernorm", "post_attention_layernorm"})
      vector(p + norm + ".weight", "BF16", width);
    if (half_.tensors.contains(p + "self_attn.A_log"))
      recurrent(p + "self_attn.", width);
    else
      sparse(p + "self_attn.", width);
    const bool routed = half_.tensors.contains(p + "mlp.gate.weight");
    size_t experts = 1;
    if (routed) {
      const auto gate = p + "mlp.gate.weight", shared = p + "mlp.shared_experts.";
      experts = rows(gate);
      check(at(gate).type == "I8" && size_t(g_.chosen) <= experts, "the geometry chooses more experts than " + gate);
      matrix(gate, int(experts), width);
      vector(p + "mlp.gate.e_score_correction_bias", "F32", experts);
      mlp(shared, width, rows(shared + "gate_proj.weight"));
    }
    const auto group = std::find_if(half_.groups.begin(), half_.groups.end(),
                                    [&](const auto& g) { return g.prefixes.front().starts_with(p + "mlp."); });
    check(group != half_.groups.end() && group->prefixes.size() == experts, "wrong number of experts in " + p);
    const int inner = rows(group->prefixes.front() + "gate_proj.weight");
    check(inner % 16 == 0 && width % 16 == 0, "partial activation block in " + p);
    for (const auto& e : group->prefixes) mlp(e, width, inner);
  }
  void mlp(const std::string& p, int width, int inner) const {
    matrix(p + "gate_proj.weight", inner, width);
    matrix(p + "up_proj.weight", inner, width);
    matrix(p + "down_proj.weight", width, inner);
  }
  void recurrent(const std::string& a, int width) const {
    const int heads = rows(a + "A_log"), dim = rows(a + "o_norm.weight"), channels = heads * dim;
    vector(a + "A_log", "F32", heads);
    vector(a + "o_norm.weight", "BF16", dim);
    vector(a + "dt_bias", "F32", channels);
    for (const std::string k : {"q", "k", "v"}) {
      matrix(a + k + "_proj.weight", channels, width);
      vector(a + k + "_conv1d.weight", "F32", size_t(4) * channels);
    }
    for (const std::string k : {"f", "g"}) {
      const int rank = rows(a + k + "_a_proj.weight");
      matrix(a + k + "_a_proj.weight", rank, width);
      matrix(a + k + "_b_proj.weight", channels, rank);
    }
    matrix(a + "b_proj.weight", heads, width);
    matrix(a + "o_proj.weight", width, channels);
  }
  void sparse(const std::string& a, int width) const {
    const auto ix = a + "indexer.";
    const int rank = rows(a + "q_a_proj.weight"), latent = rows(a + "kv_a_layernorm.weight");
    const int dim = rows(a + "q_b_proj.weight") / g_.heads, index = rows(ix + "k_norm.weight");
    const int readers = rows(ix + "weights_proj.weight");
    matrix(a + "q_a_proj.weight", rank, width);
    vector(a + "q_a_layernorm.weight", "BF16", rank);
    matrix(a + "q_b_proj.weight", g_.heads * dim, rank);
    matrix(a + "kv_a_proj_with_mqa.weight", latent, width);
    vector(a + "kv_a_layernorm.weight", "BF16", latent);
    matrix(a + "kv_b_proj.weight", 2 * g_.heads * dim, latent);
    matrix(a + "o_proj.weight", width, g_.heads * dim);
    vector(ix + "k_norm.weight", "BF16", index);
    vector(ix + "k_norm.bias", "BF16", index);
    matrix(ix + "wk.weight", index, width);
    matrix(ix + "wq_b.weight", readers * index, rank);
    matrix(ix + "weights_proj.weight", readers, width);
    matrix(ix + "index_kpool_compress_gate", index, width);
    matrix(ix + "index_kpool_compress_ape", kPool, index);
  }

  const PackedHalf& half_;
  const Geometry& g_;
};

struct SkipLaunch {
  template <class Op>
  void operator()(int, Op) const {}
};

// One session's memory: every layer's full-context state at once, as in serving, so that the peak is the plan's.
struct Session {
  std::vector<LayerState> states;
  Bf* streams = nullptr;
  uint8_t* saved = nullptr;
  Workspace scratch{};
  Session(const Weights& weights, const Geometry& geometry, const HalfShape& shape, Workspace memory, size_t context,
          int chunk) {
    size_t moving = 0;
    for (int l : shape.layers) {
      states.push_back(Layer<int>{weights, geometry, 0, layer_prefix(l), shape.width}.state(memory, context));
      moving = std::max(moving, states.back().moving_bytes);
    }
    streams = memory.take<Bf>(size_t(chunk) * 4 * shape.width);
    saved = memory.take<uint8_t>(moving);
    scratch = memory;
  }
};

// Lays the longest call of every layer out in a workspace of the real size, without running a kernel.
inline void check_extents(const PackedHalf& half, const Geometry& geometry, size_t context, int chunk) {
  struct Nowhere final : PackedDestination {
    uint8_t* host(size_t) override { return nullptr; }
    uintptr_t address(size_t offset) const override { return 4096 + offset; }
    void copy(size_t, const void*, size_t) override {}
    void tiles(size_t, const void*, const void*, size_t) override {}
  } nowhere;
  const Weights weights{half, nowhere};
  const HalfShape shape(half);
  Session s(weights, geometry, shape, {reinterpret_cast<uint8_t*>(4096), half.runtime()}, context, chunk);
  for (size_t i = 0; i < shape.layers.size(); ++i)
    Layer<SkipLaunch>{weights, geometry, {}, layer_prefix(shape.layers[i]), shape.width}.run(
        s.streams, chunk, int(context) - chunk, s.states[i], s.scratch);
  if (half.stage) {
    s.scratch.take<Bf>(shape.width);
    s.scratch.take<float>(weights.rows("lm_head.weight"));
  }
}

// A check of the model itself, not of a small pack. The indexer leaves its first group out once a query sees budget + 1
// complete groups. The prompt must get there before its replayed tokens, so that prompt chunks and decode steps prune.
inline void require_model_run(const Geometry& geometry, size_t tokens) {
  const size_t least = size_t(geometry.budget + 1) * kPool + kReplay;
  check(tokens >= least, "the reference has " + std::to_string(tokens) + " tokens; a box check needs " +
                             std::to_string(least) + " to leave a group out and replay it");
  check(geometry.heads == 64 && geometry.budget == 512 && geometry.chosen == 8, "config.json is not the model's");
}

// How a half runs: checked against the pack before anything is allocated.
struct StagePlan {
  // The longest prompt chunk. Windows resets a GPU whose kernel runs for 2 seconds. On a DGX Spark all kernels of one
  // real-width layer take about 0.6 seconds together for 32 rows.
  static constexpr int kChunk = 32;

  Geometry geometry;
  size_t context;
  int chunk;

  StagePlan(const PackedHalf& half, const Json& config, size_t context, int chunk)
      : geometry(Geometry::read(config)), context(context), chunk(chunk) {
    check(chunk >= 1 && chunk <= kChunk && size_t(chunk) <= context, "invalid chunk or context");
    const ShapeCheck shapes(half, geometry);
    check_extents(half, geometry, context, chunk);
  }
};

struct HalfPlan : StagePlan {
  size_t host_bytes = 0;  // rows, reference arrays and router tables held in host memory at once

  HalfPlan(const PackedHalf& half, const Json& config, const Reference& ref, size_t context, int chunk, Scope scope)
      : StagePlan(half, config, context, chunk) {
    const size_t tokens = ref.tokens.size();
    check(tokens <= context, "invalid chunk or context");
    if (scope == Scope::box) require_model_run(geometry, tokens);
    if (!half.stage) {
      const int vocabulary = int(half.tensors.at("model.language_model.embed_tokens.weight").shape.at(0));
      for (int t : ref.tokens) check(t >= 0 && t < vocabulary, "token outside vocabulary");
    }
    arrays(half, ref);
  }

 private:
  void arrays(const PackedHalf& half, const Reference& ref) {
    const HalfShape shape(half);
    const size_t tokens = ref.tokens.size(), rows = tokens * 4 * shape.width * sizeof(Bf);
    size_t largest = 0;
    for (int l : shape.layers) {
      const auto n = std::to_string(l), p = layer_prefix(l);
      size_t held = 0;
      auto need = [&](const std::string& name, size_t bytes) {
        ref.verify(name, bytes);
        held += bytes;
      };
      if (!half.tensors.contains(p + "self_attn.A_log")) {
        need("groups_" + n + ".u16", tokens * geometry.budget * 2);
        need("groups_scores_" + n + ".f32", tokens * (tokens / kPool) * sizeof(float));
      }
      if (half.tensors.contains(p + "mlp.gate.weight")) {
        need("picks_" + n + ".u16", tokens * geometry.chosen * 2);
        need("routed_" + n + ".bf16", tokens * shape.width * sizeof(Bf));
        held += RouterCheck::host_bytes(half.tensors.at(p + "mlp.gate.weight").shape.at(0), shape.width);
      } else {
        need("q_" + n + ".bf16", tokens * half.tensors.at(p + "self_attn.dt_bias").shape.at(0) * sizeof(Bf));
      }
      for (const std::string row : {"routed", "q"})
        if (const auto placebo = placebo_name(row, l); ref.has(placebo))
          held += ref.placebo(placebo).size() * sizeof(float);
      ref.verify("layer_" + n + ".bf16", rows);
      largest = std::max(largest, held);
    }
    if (half.stage) {
      const size_t count = std::min(size_t(kReplay), tokens), vocabulary = half.tensors.at("lm_head.weight").shape.at(0);
      ref.verify("input.bf16", rows);
      ref.verify("normed.bf16", count * shape.width * sizeof(Bf));
      ref.verify("logits.f32", count * vocabulary * sizeof(float));
      largest = std::max(largest, (count + 1) * vocabulary * sizeof(float));
    }
    if (ref.has("placebo.f32")) ref.placebo("placebo.f32");
    // The free run's rows, the forced run's, the replayed copy and the reference's, plus 16 MiB for one chunk's reads.
    host_bytes = 4 * rows + largest + (16 << 20);
  }
};
}  // namespace ragon::advisor::packed
