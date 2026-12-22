// The admission of a stage of the three-Mac advisor chain (src/advisor/mac_stage.hpp), without weights: the byte sums
// of the three stages from shard headers with the names, types and shapes of Qwen3.8-Flash-Next-NVFP4 at revision
// 6c01ac378d22f6652c9f392c87700496eca8e5dc (its data is a hole in the file, never read), the headers and indexes that
// must not be summed, and every cap and limit at its bound and one past it, the node's own defaults included.
// `ragon-mac-stage-tests DIR` prints the three sums of a checkpoint instead.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "advisor/mac_stage.hpp"
#include "advisor/pair.hpp"
#include "serve/host_memory.hpp"

namespace fs = std::filesystem;
using namespace ragon::advisor::mac;
using nlohmann::json;

namespace {

int failures = 0;
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                 \
    }                                                             \
  } while (0)

struct T {
  std::string name, dtype;
  std::vector<uint64_t> shape;
};

uint64_t bytes_of(const T& t) {
  uint64_t n = t.dtype == "I64" ? 8 : t.dtype == "F32" ? 4 : t.dtype == "BF16" ? 2 : 1;
  for (const uint64_t d : t.shape) n *= d;
  return n;
}

// An FP8 matrix in MXFP8: one scale byte per 32 columns.
void fp8(std::vector<T>& out, const std::string& p, uint64_t rows, uint64_t cols) {
  out.push_back({p + ".weight", "F8_E4M3", {rows, cols}});
  out.push_back({p + ".weight_scale", "U8", {rows, cols / 32}});
}

// A 4-bit matrix in NVFP4: two values a byte, one scale byte per 16 columns.
void fp4(std::vector<T>& out, const std::string& p, uint64_t rows, uint64_t cols) {
  out.push_back({p + ".input_scale", "F32", {}});
  out.push_back({p + ".weight", "U8", {rows, cols / 2}});
  out.push_back({p + ".weight_scale", "F8_E4M3", {rows, cols / 16}});
  out.push_back({p + ".weight_scale_2", "F32", {}});
}

void mixer(std::vector<T>& out, const std::string& p) {
  out.push_back({p + ".hc_norm.weight", "F32", {10240}});
  out.push_back({p + ".input_mix_weight_down.weight", "BF16", {320, 10240}});
  out.push_back({p + ".input_mix_weight_up.weight", "BF16", {10240, 320}});
}

// The checkpoint's language model, and one tensor each of the vision tower and the draft layer.
std::vector<T> flash_next() {
  const std::string lm = "model.language_model.";
  std::vector<T> out{{"lm_head.weight", "BF16", {248320, 2560}},
                     {lm + "embed_tokens.weight", "BF16", {248320, 2560}},
                     {"model.visual.pos_embed.weight", "BF16", {2304, 1152}},
                     {"mtp.layers.0.mlp.gate.weight", "BF16", {512, 2560}}};
  mixer(out, lm + "hyper_connection_mixer");
  for (int l = 0; l < 48; ++l) {
    const std::string p = lm + "layers." + std::to_string(l) + ".";
    for (const char* hc : {"attn_hyper_connection", "mlp_hyper_connection"}) {
      mixer(out, p + hc);
      out.push_back({p + hc + ".block_inject_weight.weight", "BF16", {4, 10240}});
    }
    if (l % 4 == 3) {  // sparse attention
      const std::string a = p + "self_attn.";
      fp8(out, a + "q_proj", 12288, 2560), fp8(out, a + "k_proj", 512, 2560), fp8(out, a + "v_proj", 512, 2560);
      fp8(out, a + "o_proj", 2560, 6144), fp8(out, a + "indexer.index_qk_proj", 640, 2560);
      for (const char* n : {"q_norm", "k_norm"}) out.push_back({a + n + ".weight", "BF16", {256}});
      for (const char* n : {"q_layernorm", "k_layernorm"})
        out.push_back({a + "indexer." + n + ".weight", "BF16", {128}});
    } else {  // gated DeltaNet
      const std::string a = p + "linear_attn.";
      fp8(out, a + "in_proj_qkv", 10240, 2560), fp8(out, a + "in_proj_z", 6144, 2560);
      fp8(out, a + "in_proj_a", 48, 2560), fp8(out, a + "in_proj_b", 48, 2560), fp8(out, a + "out_proj", 2560, 6144);
      out.push_back({a + "A_log", "BF16", {48}}), out.push_back({a + "dt_bias", "BF16", {48}});
      out.push_back({a + "conv1d.weight", "BF16", {10240, 1, 4}}), out.push_back({a + "norm.weight", "BF16", {128}});
    }
    const std::string m = p + "mlp.";
    out.push_back({m + "gate.weight", "BF16", {512, 2560}});
    out.push_back({m + "shared_expert_gate.weight", "BF16", {1, 2560}});
    fp8(out, m + "shared_expert.gate_proj", 640, 2560), fp8(out, m + "shared_expert.up_proj", 640, 2560);
    fp8(out, m + "shared_expert.down_proj", 2560, 640);
    for (int e = 0; e < 512; ++e) {
      const std::string x = m + "experts." + std::to_string(e) + ".";
      fp4(out, x + "gate_proj", 640, 2560), fp4(out, x + "up_proj", 640, 2560), fp4(out, x + "down_proj", 2560, 640);
    }
  }
  const std::string t = lm + "layers.1.ple.";
  out.push_back({t + "conv1d.weight", "BF16", {10240, 1, 4}});
  out.push_back({t + "key_proj.weight", "BF16", {10240, 2560}});
  out.push_back({t + "value_proj.weight", "BF16", {2560, 2560}});
  for (const char* n : {"norm_conv", "norm_key", "norm_query"}) out.push_back({t + n + ".weight", "F32", {10240}});
  out.push_back({t + "ple_embedding.layer_multipliers", "I64", {3}});
  for (const char* n : {"ngram_heads_offsets", "ngram_heads_vocab_sizes"})
    out.push_back({t + "ple_embedding." + n, "I64", {16}});
  out.push_back({t + "ple_embedding.ngram_embedding.weight_scale_2", "F32", {1}});
  for (int s = 0; s < 128; ++s) {
    const std::string x = t + "ple_embedding.ngram_embedding.shard_" + std::to_string(s);
    out.push_back({x + ".weight", "U8", {2500012, 80}}), out.push_back({x + ".weight_scale", "F8_E4M3", {2500012, 10}});
  }
  return out;
}

// One 2-byte tensor a layer and at each end, and a 6-byte table: a whole model small enough to spoil in every way.
std::vector<T> tiny(
    const std::string& table_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") {
  const std::string lm = "model.language_model.";
  std::vector<T> out{{lm + "embed_tokens.weight", "BF16", {1}},
                     {"lm_head.weight", "BF16", {1}},
                     {lm + "hyper_connection_mixer.hc_norm.weight", "BF16", {1}},
                     {"mtp.fc_hidden.weight", "BF16", {1}},
                     {table_key, "U8", {3, 2}}};
  for (int l = 0; l < 48; ++l) out.push_back({lm + "layers." + std::to_string(l) + ".mlp.gate.weight", "BF16", {1}});
  return out;
}

struct Dir {
  fs::path path;
  Dir() {
    std::random_device r;
    path = fs::temp_directory_path() / ("ragon-mac-stage-" + std::to_string(r()) + std::to_string(r()));
    fs::create_directories(path);
  }
  ~Dir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

using Edit = std::function<void(json& index, std::vector<json>& headers)>;

// Writes the tensors over `n` shards in turn, with an index; the data is a hole. `edit` changes both before they are
// written. Each file is as long as the tensors it was given need.
void write(const fs::path& dir, const std::vector<T>& tensors, int n, const Edit& edit = {}) {
  std::vector<json> headers(size_t(n), json{{"__metadata__", {{"format", "pt"}}}});
  std::vector<uint64_t> sizes(size_t(n), 0);
  json index;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const T& t = tensors[i];
    const size_t s = i % size_t(n);
    headers[s][t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {sizes[s], sizes[s] + bytes_of(t)}}};
    sizes[s] += bytes_of(t);
    index["weight_map"][t.name] = std::to_string(s) + ".safetensors";
  }
  if (edit) edit(index, headers);
  std::ofstream(dir / "model.safetensors.index.json") << index;
  for (size_t s = 0; s < headers.size(); ++s) {
    const fs::path file = dir / (std::to_string(s) + ".safetensors");
    const std::string text = headers[s].dump();
    std::string len(8, '\0');
    for (int i = 0; i < 8; ++i) len[size_t(i)] = char(uint64_t(text.size()) >> (8 * i));
    std::ofstream(file, std::ios::binary) << len << text;
    fs::resize_file(file, 8 + text.size() + sizes[s]);
  }
}

std::string sum_error(const fs::path& dir, int stage) {
  try {
    read_stage_weights(dir, stage);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

constexpr uint64_t kStage0 = 25463002648, kStage1 = 24125863168, kStage2 = 25410409728, kTable = 28800138244;

// A quiet 64 GB mini: its Metal working set (51.84 GiB) and room for any plan.
StageHost mini() { return {64 * kGiB, uint64_t(51.84 * double(kGiB)), 64000}; }

void pinned_sums() {
  Dir d;
  write(d.path, flash_next(), 5);
  const uint64_t want[] = {kStage0, kStage1, kStage2};
  for (int s = 0; s < kStages; ++s) {
    const auto w = read_stage_weights(d.path, s);
    EXPECT(w.bytes == want[s]);
    EXPECT(w.table == (s == 0 ? kTable : 0));
    EXPECT(refuse_stage(StageLoad::at_caps(s), d.path, mini()).empty());
  }
  // The table resident would be 50.5 GiB on stage 0.
  EXPECT(has(refuse_stage(StageLoad::at_caps(0), kStage0 + kTable, mini()), "over its cap of 30.00 GiB"));
}

void names() {
  const std::string l = "model.language_model.layers.";
  EXPECT(tensor_stage(l + "0.mlp.gate.weight") == 0 && tensor_stage(l + "15.mlp.gate.weight") == 0);
  EXPECT(tensor_stage(l + "16.mlp.gate.weight") == 1 && tensor_stage(l + "31.mlp.gate.weight") == 1);
  EXPECT(tensor_stage(l + "32.mlp.gate.weight") == 2 && tensor_stage(l + "47.mlp.gate.weight") == 2);
  EXPECT(tensor_stage("model.language_model.embed_tokens.weight") == 0);
  EXPECT(tensor_stage("lm_head.weight") == 2);
  EXPECT(tensor_stage("model.language_model.hyper_connection_mixer.hc_norm.weight") == 2);
  EXPECT(tensor_stage("model.visual.merger.norm.bias") == kNotLoaded);
  EXPECT(tensor_stage("mtp.layers.0.mlp.gate.weight") == kNotLoaded);
  for (const char* bad : {"model.language_model.layers.48.mlp.gate.weight", "model.language_model.layers.x.weight",
                          "model.language_model.layers.100.weight", "model.layers.0.mlp.gate.weight", "extra.weight"}) {
    bool threw = false;
    try {
      tensor_stage(bad);
    } catch (const std::exception&) {
      threw = true;
    }
    EXPECT(threw);
  }
}

void bad_checkpoints() {
  const std::string lm = "model.language_model.", gate5 = lm + "layers.5.mlp.gate.weight";
  const auto spoiled = [&](const Edit& edit, int stage = 0) {
    Dir d;
    write(d.path, tiny(), 1, edit);
    const auto why = sum_error(d.path, stage);
    // The admission says the same, as a refusal.
    EXPECT(why.empty() || has(refuse_stage(StageLoad::at_caps(stage), d.path, mini()), why.c_str()));
    return why;
  };
  {
    Dir d;
    write(d.path, tiny(), 3);
    EXPECT(read_stage_weights(d.path, 0).bytes == 34 && read_stage_weights(d.path, 0).table == 6);
    EXPECT(read_stage_weights(d.path, 1).bytes == 32 && read_stage_weights(d.path, 2).bytes == 36);
  }
  EXPECT(spoiled({}).empty());
  const auto gone = [](const std::string& name) {
    return [name](json& i, std::vector<json>& h) { i["weight_map"].erase(name), h[0].erase(name); };
  };
  EXPECT(has(spoiled(gone(gate5)), "15 of the 16 layers"));
  EXPECT(spoiled(gone(gate5), 1).empty());  // another stage's layer
  EXPECT(has(spoiled(gone(lm + "embed_tokens.weight")), "lacks the embeddings"));
  EXPECT(has(spoiled(gone(lm + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")), "n-gram table"));
  EXPECT(has(spoiled(gone("lm_head.weight"), 2), "output head"));
  EXPECT(has(spoiled(gone(lm + "hyper_connection_mixer.hc_norm.weight"), 2), "final mixer"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0].erase(gate5); }), "lacks 1 tensors"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0][lm + "layers.5.more"] = h[0][gate5]; }), "does not place there"));
  EXPECT(has(spoiled([&](json& i, auto&) { i["weight_map"]["other.weight"] = "0.safetensors"; }), "no stage"));
  EXPECT(has(spoiled([&](json& i, auto&) { i["weight_map"][gate5] = "../0.safetensors"; }), "outside the checkpoint"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0][gate5]["shape"] = {2}; }), "does not match its shape"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0][gate5]["shape"] = {uint64_t(1) << 63, 2}; }), "larger than its shard"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0][gate5]["dtype"] = "Q9"; }), "unknown dtype"));
  EXPECT(has(spoiled([&](json&, auto& h) { h[0][gate5]["data_offsets"] = {4, 2}; }), "bad byte range"));
  EXPECT(!spoiled([&](json&, auto& h) { h[0][gate5].erase("data_offsets"); }).empty());
  EXPECT(!spoiled([](json& i, auto&) { i = json::object(); }).empty());

  Dir d;
  EXPECT(has(sum_error(d.path, 0), "cannot open model.safetensors.index.json"));
  write(d.path, tiny(), 1);
  const fs::path file = d.path / "0.safetensors";
  const auto whole = fs::file_size(file);
  fs::resize_file(file, whole - 1);  // stage 2 holds the last tensor: a download cut short
  EXPECT(has(sum_error(d.path, 2), "bad byte range"));
  fs::resize_file(file, 40);
  EXPECT(has(sum_error(d.path, 0), "bad header length"));
  fs::resize_file(file, 7);
  EXPECT(has(sum_error(d.path, 0), "truncated shard"));
  fs::remove(file);
  EXPECT(has(sum_error(d.path, 0), "cannot open 0.safetensors"));

  // Only the shards that hold the stage's tensors are needed.
  Dir one;
  write(one.path, tiny(), 1, [&](json& i, auto&) {
    for (auto& [name, shard] : i["weight_map"].items())
      if (tensor_stage(name) != 1) shard = "elsewhere.safetensors";
  });
  EXPECT(read_stage_weights(one.path, 1).bytes == 32);
  EXPECT(has(sum_error(one.path, 0), "cannot open elsewhere.safetensors"));
}

void checkpoint_table_keys() {
  const std::string layers = "model.language_model.layers.";
  const std::string table = ".ple.ple_embedding.ngram_embedding.";
  const std::string weight = "shard_0.weight";
  const auto admission = [](const std::vector<T>& tensors) {
    Dir d;
    write(d.path, tensors, 1);
    return refuse_stage(StageLoad::at_caps(0), d.path, mini());
  };
  EXPECT(admission(tiny()).empty());
  EXPECT(has(admission(tiny(layers + "2" + table + weight)), "unexpected n-gram table tensor"));
  EXPECT(has(admission(tiny(layers + "1" + table + "weight_scale_2")), "lacks the embeddings or the n-gram table"));

  // A real table is present beside each lookalike, in both the index and the shard.
  for (const std::string& name : {layers + "2" + table + weight, layers + "1.extra" + table + weight,
                                  layers + "1" + table + "shard_00.weight", layers + "1" + table + "shard_128.weight",
                                  layers + "1" + table + "shard_0.weight.extra"}) {
    auto tensors = tiny();
    tensors.push_back({name, "U8", {1}});
    EXPECT(has(admission(tensors), "unexpected n-gram table tensor"));
  }
}

#ifndef _WIN32  // the payload is a 30 GiB hole
void checkpoint_weight_cap() {
  auto tensors = tiny();
  Dir d;
  write(d.path, tensors, 1);
  const uint64_t resident = read_stage_weights(d.path, 0).bytes;
  tensors.push_back({"model.language_model.layers.1.ple.key_proj.weight", "U8", {kWeightCap - resident}});
  const auto load = StageLoad::at_caps(0);
  write(d.path, tensors, 1);
  EXPECT(refuse_stage(load, d.path, mini()).empty());
  ++tensors.back().shape[0];
  write(d.path, tensors, 1);
  EXPECT(has(refuse_stage(load, d.path, mini()), "of weights, over its cap of 30.00 GiB"));
}
#endif

void limits() {
  const auto refused = [](const std::function<void(StageLoad&)>& set, int stage = 0) {
    auto l = StageLoad::at_caps(stage);
    set(l);
    return refuse_stage(l, kStage1, mini());
  };
  EXPECT(refused([](auto&) {}).empty());
  EXPECT(refused([](auto& l) { l.sessions = 1, l.context = 65536, l.chunk = 512; }).empty());
  EXPECT(refused([](auto& l) { l.context = 1, l.chunk = 1; }).empty());
  EXPECT(has(refused([](auto& l) { l.context = 65537; }), "1 to 65536 tokens of context, not 65537"));
  EXPECT(has(refused([](auto& l) { l.chunk = 513; }), "1 to 512 rows a chunk, not 513"));
  EXPECT(has(refused([](auto& l) { l.sessions = 2; }), "1 to 1 session(s), not 2"));
  EXPECT(has(refused([](auto& l) { l.draft = true; }), "target model only"));
  EXPECT(has(refused([](auto& l) { l.sessions = 0; }), "session"));
  EXPECT(has(refused([](auto& l) { l.context = 0; }), "context"));
  EXPECT(has(refused([](auto& l) { l.chunk = 0; }), "chunk"));
  EXPECT(has(refused([](auto& l) { l.stage = 3; }), "stages 0 to 2"));
  EXPECT(has(refused([](auto& l) { l.stage = -1; }), "stages 0 to 2"));
  // What a 64 GB node starts with, and what the two-box pair's back stage admits.
  const int sessions = ragon::serve::metal_tier_sessions(64 * kGiB);
  const int context = ragon::serve::metal_default_context(64 * kGiB);
  EXPECT(has(refused([&](auto& l) { l.sessions = sessions; }), "session"));
  EXPECT(has(refused([&](auto& l) { l.context = context; }), "context"));
  EXPECT(has(refused([](auto& l) { l.sessions = int(ragon::advisor::StageServer::kMaxSessions); }), "session"));
  // A refused session is refused before the checkpoint is opened.
  auto l = StageLoad::at_caps(0);
  l.sessions = sessions;
  EXPECT(has(refuse_stage(l, fs::path("no such directory"), mini()), "session"));
}

void caps() {
  for (int s = 0; s < kStages; ++s) {
    const auto at = StageLoad::at_caps(s);
    EXPECT(refuse_stage(at, kWeightCap, mini()).empty());
    EXPECT(has(refuse_stage(at, kWeightCap + 1, mini()), "of weights, over its cap of 30.00 GiB"));
    auto l = at;
    l.state = kStateCap + 1;
    EXPECT(has(refuse_stage(l, kStage1, mini()), "of session state, over its cap of 4.00 GiB"));
    l = at, l.scratch = kScratchCap + 1;
    EXPECT(has(refuse_stage(l, kStage1, mini()), "of scratch, over its cap of 3.00 GiB"));
    l = at, l.table_windows += 1;
    EXPECT(has(refuse_stage(l, kStage1, mini()), s ? "over its cap of 0.00 GiB" : "over its cap of 2.00 GiB"));
    l = at, l.scratch = UINT64_MAX;
    EXPECT(!refuse_stage(l, kStage1, mini()).empty());
    // A part nobody planned is not a part that costs nothing.
    l = at, l.state = 0;
    EXPECT(has(refuse_stage(l, kStage1, mini()), "plans no session state"));
    l = at, l.scratch = 0;
    EXPECT(has(refuse_stage(l, kStage1, mini()), "plans no scratch"));
    EXPECT(has(refuse_stage(at, 0, mini()), "plans no weights"));
  }
  auto l = StageLoad::at_caps(0);
  l.table_windows = 0;
  EXPECT(has(refuse_stage(l, kStage0, mini()), "plans no n-gram table windows"));
}

void host_bounds() {
  // At the caps stage 0 holds 39 GiB, the others 37.
  for (int s = 0; s < kStages; ++s) {
    const auto l = StageLoad::at_caps(s);
    const uint64_t peak = (s == 0 ? 39 : 37) * kGiB;
    auto h = mini();
    h.working_set = peak;
    EXPECT(refuse_stage(l, kWeightCap, h).empty());
    h.working_set = peak - 1;
    EXPECT(has(refuse_stage(l, kWeightCap, h), "may hold for the GPU"));
    h = mini(), h.avail_mb = long(peak >> 20) + 16384;
    EXPECT(refuse_stage(l, kWeightCap, h).empty());
    h.avail_mb -= 1;
    EXPECT(has(refuse_stage(l, kWeightCap, h), "short by 1 MiB"));
    // One byte into the next MiB counts as that MiB.
    h.avail_mb = long(kGiB * uint64_t(s == 0 ? 33 : 31) >> 20) + 16384;
    EXPECT(refuse_stage(l, 24 * kGiB, h).empty());
    EXPECT(has(refuse_stage(l, 24 * kGiB + 1, h), "short by 1 MiB"));
  }
  const auto l = StageLoad::at_caps(1);
  for (const auto& set : std::vector<std::function<void(StageHost&)>>{
           [](auto& h) { h.memsize = 0; }, [](auto& h) { h.working_set = 0; }, [](auto& h) { h.avail_mb = -1; }}) {
    auto h = mini();
    set(h);
    EXPECT(has(refuse_stage(l, kStage1, h), "cannot read"));
  }
  // A smaller Mac still keeps 16 GiB; a larger one keeps the node's share, 24 GiB of 128.
  StageHost h{48 * kGiB, 48 * kGiB, 37 * 1024 + 16383};
  EXPECT(has(refuse_stage(l, kWeightCap, h), "leave 16384 MiB"));
  h = {128 * kGiB, 100 * kGiB, 37 * 1024 + 24575};
  EXPECT(has(refuse_stage(l, kWeightCap, h), "leave 24576 MiB"));
  // The caps add up to less than what a 64 GB Mac may wire, so no plan within them reaches that ceiling.
  static_assert(kWeightCap + kTableCap + kStateCap + kScratchCap == 39 * kGiB && 39 * kGiB < kWiredCeiling);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    for (int s = 0; s < kStages; ++s) {
      const auto w = read_stage_weights(argv[1], s);
      std::printf("stage %d: %llu bytes, table %llu\n", s, (unsigned long long)w.bytes, (unsigned long long)w.table);
    }
    return 0;
  }
  names();
  limits();
  caps();
  host_bounds();
  bad_checkpoints();
  checkpoint_table_keys();
#ifndef _WIN32  // 106 GB of files that are holes, which NTFS would allocate
  checkpoint_weight_cap();
  pinned_sums();
#endif
  std::printf(failures ? "%d failures\n" : "mac_stage: all checks passed\n", failures);
  return failures ? 1 : 0;
}
