// A small checkpoint with the shape of the 48-layer advisor's, for the tests of a Mac stage: every layer, the n-gram
// table's 128 shards, and one matrix of each packed format.
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/metal/stage_ranges.hpp"

namespace mac_stage_fixture {

struct T {
  std::string name, dtype;
  std::vector<uint64_t> shape;
  std::string data;
};

inline std::string f32(float f) { return std::string(reinterpret_cast<const char*>(&f), 4); }

inline const std::string kLm = "model.language_model.";
// The matrix of a stage's first projection.
inline std::string expert(int stage) { return kLm + "layers." + std::to_string(16 * stage) + ".mlp.experts.0.gate_proj"; }
inline const std::string kExpert = expert(0);
inline const std::string kFp8 = kLm + "layers.0.linear_attn.in_proj_a";
inline const std::string kTable = kLm + "layers.1.ple.ple_embedding.ngram_embedding.";
inline constexpr uint64_t kRows = 9;

inline uint8_t table_byte(int shard, uint64_t row, size_t i, bool scale) {
  return uint8_t((shard * 31 + int(row) * 7 + int(i) * 3 + (scale ? 5 : 0)) % 113);
}

// All 48 layers as one small tensor each, an NVFP4 matrix in each stage's first layer, an MXFP8 one in layer 0, and a
// table of 128 x 9 rows.
inline std::vector<T> model() {
  std::vector<T> out{{kLm + "embed_tokens.weight", "BF16", {4}, "embedded"},
                     {"lm_head.weight", "BF16", {2}, "head"},
                     {kLm + "hyper_connection_mixer.hc_norm.weight", "F32", {1}, f32(1)}};
  for (int l = 0; l < 48; ++l)
    out.push_back({kLm + "layers." + std::to_string(l) + ".mlp.gate.weight", "BF16", {8}, std::string(16, char('A' + l))});
  for (const std::string& e : {kExpert, expert(1), expert(2)}) {
    out.push_back({e + ".weight", "U8", {2, 16}, "0123456789abcdef0123456789ABCDEF"});
    out.push_back({e + ".weight_scale", "F8_E4M3", {2, 2}, "\x5B\x7E\x01\x60"});
    out.push_back({e + ".weight_scale_2", "F32", {}, f32(6.6e-5f)});
    out.push_back({e + ".input_scale", "F32", {}, f32(3.5e-3f)});
  }
  out.push_back({kFp8 + ".weight", "F8_E4M3", {2, 32}, std::string(64, 'w')});
  out.push_back({kFp8 + ".weight_scale", "U8", {2, 1}, "\x2F\xA7"});
  out.push_back({kTable + "weight_scale_2", "F32", {1}, f32(0.25f)});
  for (int s = 0; s < ragon::metal::TableWindows::kShards; ++s) {
    std::string w, c;
    for (uint64_t r = 0; r < kRows; ++r) {
      for (size_t i = 0; i < 80; ++i) w += char(table_byte(s, r, i, false));
      for (size_t i = 0; i < 10; ++i) c += char(table_byte(s, r, i, true));
    }
    out.push_back({kTable + "shard_" + std::to_string(s) + ".weight", "U8", {kRows, 80}, w});
    out.push_back({kTable + "shard_" + std::to_string(s) + ".weight_scale", "F8_E4M3", {kRows, 10}, c});
  }
  return out;
}

struct Dir {
  std::filesystem::path path;
  explicit Dir(const std::filesystem::path& in = std::filesystem::temp_directory_path()) {
    std::random_device r;
    path = in / ("ragon-stage-load-" + std::to_string(r()) + std::to_string(r()));
    std::filesystem::create_directories(path);
  }
  ~Dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

// Two shards in turn. The header is padded so that the data starts at `mod` past a 16-byte boundary.
inline void write(const std::filesystem::path& dir, const std::vector<T>& tensors, size_t mod = 8) {
  nlohmann::json index, headers[2];
  std::string data[2];
  for (size_t i = 0; i < tensors.size(); ++i) {
    const T& t = tensors[i];
    const size_t s = i % 2;
    headers[s][t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {data[s].size(), data[s].size() + t.data.size()}}};
    data[s] += t.data;
    index["weight_map"][t.name] = std::to_string(s) + ".safetensors";
  }
  std::ofstream(dir / "model.safetensors.index.json") << index;
  for (int s = 0; s < 2; ++s) {
    std::string text = headers[s].dump();
    while ((8 + text.size()) % 16 != mod) text += ' ';
    const uint64_t n = text.size();
    std::ofstream(dir / (std::to_string(s) + ".safetensors"), std::ios::binary)
        << std::string(reinterpret_cast<const char*>(&n), 8) << text << data[s];
  }
}

inline double e2m1(uint8_t v) {
  static const double m[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (v & 8 ? -1 : 1) * m[v & 7];
}
inline double e4m3(uint8_t b) {
  const int e = b >> 3 & 15, m = b & 7;
  return e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}

// Row n of y = W x in double precision, from an NVFP4 matrix's bytes; `size` gets the sum of |W||x|.
inline double nvfp4_row(const uint8_t* w, const uint8_t* s, float global, uint32_t K, uint32_t n, const float* x,
                        double* size = nullptr) {
  double y = 0, all = 0;
  for (uint32_t k = 0; k < K; ++k) {
    const uint8_t b = w[uint64_t(n) * K / 2 + k / 2];
    const double v = e2m1(k % 2 ? b >> 4 : b & 15) * e4m3(s[uint64_t(n) * K / 16 + k / 16]) * global * x[k];
    y += v, all += std::fabs(v);
  }
  if (size) *size = all;
  return y;
}

}  // namespace mac_stage_fixture
