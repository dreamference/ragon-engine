// The vision tower in plain C++, written from the rules of core/vision.cu and the specification (§20.1, §20.9) for the
// Metal tower's tests: one value after the other, sums in double, and a rounding to BF16 or FP32 wherever the CUDA tower
// rounds. It reads the same checkpoint file as the tower under test. Also makes that file: a small tower, or some layers of
// the published one's width, with weights from a fixed seed.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/safetensors.hpp"
#include "core/vision_config.hpp"

namespace vision_reference {

using Row = std::vector<uint16_t>;  // BF16 values

inline uint16_t bf16(float f) {  // to nearest, ties to even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float f32(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float rb(double x) { return f32(bf16(float(x))); }

inline Row noise(size_t n, float deviation, uint32_t seed, float mean = 0) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(mean, deviation);
  Row v(n);
  for (uint16_t& x : v) x = bf16(nd(rng));
  return v;
}

// A checkpoint of the tower `c` whose data starts `shift` bytes past a multiple of 16. A layer's weights have the deviation
// that keeps the size of what goes through it.
inline void write_tower(const std::string& dir, const ragon::VisionConfig& c, size_t shift = 0, uint32_t seed = 4689) {
  using Shape = std::vector<int64_t>;
  std::map<std::string, std::pair<Shape, Row>> t;
  const auto add = [&](const std::string& name, Shape shape, float deviation, float mean = 0) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    t["model.visual." + name] = {shape, noise(n, deviation, ++seed, mean)};
  };
  const auto affine = [&](const std::string& name, Shape shape, int in) {
    add(name + ".weight", shape, 1 / std::sqrt(float(in)));
    add(name + ".bias", {shape[0]}, 0.1f);
  };
  const auto norm = [&](const std::string& name) {
    add(name + ".weight", {c.hidden}, 0.1f, 1);
    add(name + ".bias", {c.hidden}, 0.1f);
  };
  affine("patch_embed.proj", {c.hidden, c.channels, c.temporal, c.patch, c.patch}, c.patch_dim());
  add("pos_embed.weight", {c.pos_side * c.pos_side, c.hidden}, 0.5f);
  for (int i = 0; i < c.depth; ++i) {
    const std::string b = "blocks." + std::to_string(i) + ".";
    norm(b + "norm1");
    norm(b + "norm2");
    affine(b + "attn.qkv", {3 * c.hidden, c.hidden}, c.hidden);
    affine(b + "attn.proj", {c.hidden, c.hidden}, c.hidden);
    affine(b + "mlp.linear_fc1", {c.inter, c.hidden}, c.hidden);
    affine(b + "mlp.linear_fc2", {c.hidden, c.inter}, c.inter);
  }
  norm("merger.norm");
  affine("merger.linear_fc1", {c.merged(), c.merged()}, c.merged());
  affine("merger.linear_fc2", {c.out, c.merged()}, c.merged());

  nlohmann::json header, index;
  size_t at = 0;
  for (const auto& [name, v] : t) {
    header[name] = {{"dtype", "BF16"}, {"shape", v.first}, {"data_offsets", {at, at + v.second.size() * 2}}};
    index["weight_map"][name] = "model.safetensors";
    at += v.second.size() * 2;
  }
  std::string text = header.dump();
  while ((8 + text.size()) % 16 != shift) text += ' ';
  const uint64_t n = text.size();
  std::ofstream f(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << text;
  for (const auto& [name, v] : t) f.write(reinterpret_cast<const char*>(v.second.data()), std::streamsize(v.second.size() * 2));
  std::ofstream i(dir + "/model.safetensors.index.json", std::ios::trunc);
  i << index.dump();
  f.close();
  i.close();
  if (!f || !i) throw std::runtime_error("cannot write the made tower in " + dir);
}

// out[m][n] = bf16(sum_k x[m][k] w[n][k] + b[n]); the sum is an FP32 value before the bias is added.
inline Row linear(const Row& x, const Row& w, const Row& b) {
  const size_t N = b.size(), K = w.size() / N, M = x.size() / K;
  std::vector<float> wf(w.size()), xf(x.size());
  for (size_t i = 0; i < w.size(); ++i) wf[i] = f32(w[i]);
  for (size_t i = 0; i < x.size(); ++i) xf[i] = f32(x[i]);
  Row out(M * N);
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      double s = 0;
      for (size_t k = 0; k < K; ++k) s += double(xf[m * K + k]) * wf[n * K + k];
      out[m * N + n] = bf16(float(s) + f32(b[n]));
    }
  return out;
}

inline Row norm(const Row& x, const Row& w, const Row& b) {
  const size_t C = w.size();
  Row out(x.size());
  for (size_t r = 0; r < x.size(); r += C) {
    double mean = 0, v = 0;
    for (size_t c = 0; c < C; ++c) mean += f32(x[r + c]);
    mean /= double(C);
    for (size_t c = 0; c < C; ++c) v += (f32(x[r + c]) - mean) * (f32(x[r + c]) - mean);
    const double scale = 1 / std::sqrt(v / double(C) + 1e-6);
    for (size_t c = 0; c < C; ++c) out[r + c] = bf16(float((f32(x[r + c]) - mean) * scale * f32(w[c]) + f32(b[c])));
  }
  return out;
}

// Row and column of patch p on a grid of gw columns: the 2 x 2 windows row by row, and each window's four row by row.
inline void place(int p, int gw, int& row, int& col) {
  const int window = p / 4;
  row = window / (gw / 2) * 2 + p % 4 / 2;
  col = window % (gw / 2) * 2 + p % 2;
}

// Where sample i of n lies on a side of the learned table: cell and FP32 fraction, both ends of the grid on the table's.
inline void sample(int i, int n, int side, int& cell, float& fraction) {
  const float step = float(side - 1) / float(n - 1);
  const float at = i < n / 2 ? step * float(i) : float(side - 1) - step * float(n - 1 - i);
  cell = int(at);
  fraction = at - float(cell);
}

inline Row add_positions(const Row& x, const Row& table, int gh, int gw, int side, int first = 0) {
  const size_t C = table.size() / size_t(side * side);
  Row out(x.size());
  for (size_t i = 0; i < x.size() / C; ++i) {
    int row, col, r0, c0;
    float fr, fc;
    place(first + int(i), gw, row, col);
    sample(row, gh, side, r0, fr);
    sample(col, gw, side, c0, fc);
    const int r1 = std::min(r0 + 1, side - 1), c1 = std::min(c0 + 1, side - 1);
    const float both = fr * fc, lower = fr - both, right = fc - both, here = 1.f - fr - right;
    const int cell[4] = {r0 * side + c0, r0 * side + c1, r1 * side + c0, r1 * side + c1};
    const float weight[4] = {rb(here), rb(right), rb(lower), rb(both)};
    for (size_t c = 0; c < C; ++c) {
      float s = 0;
      for (int k = 0; k < 4; ++k) s += rb(f32(table[size_t(cell[k]) * C + c]) * weight[k]);
      out[i * C + c] = bf16(f32(x[i * C + c]) + rb(s));
    }
  }
  return out;
}

class Tower {
 public:
  Tower(const std::string& dir, const ragon::VisionConfig& c) : c(c), ck_(dir) {}
  Row get(const std::string& name) const {
    const ragon::TensorView& t = ck_.get("model.visual." + name);
    Row v(t.bytes / 2);
    std::memcpy(v.data(), t.data, t.bytes);
    return v;
  }
  Row affine(const Row& x, const std::string& layer) const { return linear(x, get(layer + ".weight"), get(layer + ".bias")); }
  // `patches`: all of them, or the rows from `first` on.
  Row embed(const Row& patches, int gh, int gw, int first = 0) const {
    return add_positions(affine(patches, "patch_embed.proj"), get("pos_embed.weight"), gh, gw, c.pos_side, first);
  }
  const ragon::VisionConfig c;

 private:
  ragon::Checkpoint ck_;
};

}  // namespace vision_reference
