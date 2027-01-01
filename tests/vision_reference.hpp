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

// Turns each head's q and k by the patch's row (dimensions 0-17 with 36-53) and column (18-35 with 54-71). The angle is an
// FP32 value.
inline Row rotate(Row qkv, int heads, int gw) {
  const size_t H = size_t(heads) * 72;
  for (size_t p = 0; p < qkv.size() / (3 * H); ++p) {
    int at[2];
    place(int(p), gw, at[0], at[1]);
    for (size_t h = 0; h < 2 * size_t(heads); ++h)
      for (size_t d = 0; d < 36; ++d) {
        const float turn = float(at[d / 18]) * (1.f / std::pow(10000.f, float(2 * (d % 18)) / 36.f));
        uint16_t* v = &qkv[p * 3 * H + h * 72 + d];
        const double a = f32(v[0]), b = f32(v[36]), c = std::cos(double(turn)), s = std::sin(double(turn));
        v[0] = bf16(float(a * c - b * s));
        v[36] = bf16(float(b * c + a * s));
      }
  }
  return qkv;
}

// Every patch sees every patch: the softmax of q . k / sqrt(72), 64 keys at a time with the largest so far as its base; a
// weight is rounded to BF16 where it multiplies v, not where the weights are summed. Of the patches `rows`. `exact`: the
// results before their rounding; `allowed`: how far from these a rounded one may be, half a step and 2^-9 of the sum of
// |weight x v| for a weight that rounds the other way.
inline Row attend(const Row& qkv, int heads, const std::vector<size_t>& rows, std::vector<double>* exact = nullptr,
                  std::vector<double>* allowed = nullptr) {
  const size_t H = size_t(heads) * 72, n = qkv.size() / (3 * H);
  std::vector<float> f(qkv.size());
  for (size_t i = 0; i < f.size(); ++i) f[i] = f32(qkv[i]);
  Row out(rows.size() * H);
  if (exact) exact->resize(out.size()), allowed->resize(out.size());
  const double scale = 1 / std::sqrt(72.0) / std::log(2.0);
  for (size_t i = 0; i < rows.size(); ++i)
    for (size_t h = 0; h < H; h += 72) {
      const float* q = &f[rows[i] * 3 * H + h];
      double base = -INFINITY, l = 0, o[72] = {}, size[72] = {}, s[64];
      for (size_t j0 = 0; j0 < n; j0 += 64) {
        const size_t m = std::min<size_t>(64, n - j0);
        double most = base;
        for (size_t j = 0; j < m; ++j) {
          const float* k = &f[(j0 + j) * 3 * H + H + h];
          s[j] = 0;
          for (size_t d = 0; d < 72; ++d) s[j] += double(q[d]) * k[d];
          s[j] *= scale;
          most = std::max(most, s[j]);
        }
        const double c = std::exp2(base - most);
        base = most;
        l *= c;
        for (size_t d = 0; d < 72; ++d) o[d] *= c, size[d] *= c;
        for (size_t j = 0; j < m; ++j) {
          const float* v = &f[(j0 + j) * 3 * H + 2 * H + h];
          const double p = std::exp2(s[j] - base);
          const float pb = rb(p);
          l += p;
          for (size_t d = 0; d < 72; ++d) o[d] += double(pb) * v[d], size[d] += std::fabs(double(pb) * v[d]);
        }
      }
      for (size_t d = 0; d < 72; ++d) {
        out[i * H + h + d] = bf16(float(o[d] / l));
        if (exact) (*exact)[i * H + h + d] = o[d] / l;
        if (exact) (*allowed)[i * H + h + d] = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o[d] / l), 1e-30)) - 8) + std::ldexp(size[d] / l, -9);
      }
    }
  return out;
}

// GELU of each BF16 value, by tanh or by erf, from the exact functions.
inline Row gelu(Row v, bool erf) {
  for (uint16_t& b : v) {
    const double x = f32(b);
    b = bf16(float(erf ? 0.5 * x * std::erfc(-x / std::sqrt(2.0))
                       : x / (1 + std::exp(-2 * std::sqrt(2 / M_PI) * (x + 0.044715 * x * x * x)))));
  }
  return v;
}

inline Row plus(Row a, const Row& b) {
  for (size_t i = 0; i < a.size(); ++i) a[i] = bf16(f32(a[i]) + f32(b[i]));
  return a;
}

inline std::vector<size_t> all(size_t n) {
  std::vector<size_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = i;
  return v;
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
  // Block i's attention of the residual stream x, before its projection: of all patches, or of `rows` of a stream that
  // repeats x up to n patches.
  Row attention(const Row& x, int i, int gw, const std::vector<size_t>& rows = {}, size_t n = 0) const {
    const std::string b = "blocks." + std::to_string(i) + ".";
    Row qkv = affine(norm(x, get(b + "norm1.weight"), get(b + "norm1.bias")), b + "attn.qkv");
    const size_t once = qkv.size();
    if (n) qkv.resize(n * 3 * size_t(c.hidden));
    for (size_t j = once; j < qkv.size(); ++j) qkv[j] = qkv[j - once];
    qkv = rotate(std::move(qkv), c.heads, gw);
    return attend(qkv, c.heads, rows.empty() ? all(qkv.size() / (3 * size_t(c.hidden))) : rows);
  }
  // Block i's output, for the same rows.
  Row block(const Row& x, int i, int gw, const std::vector<size_t>& rows = {}, size_t n = 0) const {
    const std::string b = "blocks." + std::to_string(i) + ".";
    const size_t H = size_t(c.hidden), once = x.size() / H;
    Row mine;
    for (const size_t r : rows.empty() ? all(once) : rows)
      mine.insert(mine.end(), x.begin() + long(r % once * H), x.begin() + long((r % once + 1) * H));
    mine = plus(mine, affine(attention(x, i, gw, rows, n), b + "attn.proj"));
    return plus(mine, mlp(norm(mine, get(b + "norm2.weight"), get(b + "norm2.bias")), b + "mlp.linear_fc", false));
  }
  // Four consecutive patches of the stream x make one row: linear() reads the norm's output that wide.
  Row merge(const Row& x) const { return mlp(norm(x, get("merger.norm.weight"), get("merger.norm.bias")), "merger.linear_fc", true); }
  Row forward(const Row& patches, int gh, int gw) const {
    Row x = embed(patches, gh, gw);
    for (int i = 0; i < c.depth; ++i) x = block(x, i, gw);
    return merge(x);
  }
  const ragon::VisionConfig c;

 private:
  Row mlp(const Row& x, const std::string& layer, bool erf) const { return affine(gelu(affine(x, layer + "1"), erf), layer + "2"); }
  ragon::Checkpoint ck_;
};

}  // namespace vision_reference
