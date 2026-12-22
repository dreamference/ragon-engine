#pragma once
#include <fstream>
#include <iostream>

#include "advisor/packed_layers.hpp"
#include "advisor/pair_run.hpp"

namespace ragon::advisor::packed {
using Json = nlohmann::json;
namespace fs = std::filesystem;
inline void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

class Reference {
 public:
  Reference(const fs::path& dir, const std::string& pin, const std::string& pack) : dir_(dir) {
    auto file = dir_ / "reference.json";
    check(fs::file_size(file) <= 65536 && file_sha256(file) == pin, "unrecognized reference digest");
    std::ifstream input(file);
    metadata_ = Json::parse(input);
    check(metadata_.at("pack") == pack, "reference belongs to a different pack");
    tokens = metadata_.at("tokens").get<std::vector<int>>();
    check(!tokens.empty() && tokens.size() <= 512, "reference must hold 1-512 tokens");
  }
  std::vector<Bf> array(const std::string& name, size_t count) const {
    auto path = dir_ / (name + ".bf16");
    check(fs::file_size(path) == count * sizeof(Bf) && file_sha256(path) == metadata_.at("arrays").at(name).get<std::string>(),
          "incorrect reference bytes for " + name);
    std::vector<Bf> values(count);
    std::ifstream in(path, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(values.data()), count * sizeof(Bf))), "short reference " + name);
    return values;
  }
  std::vector<int> tokens;

 private:
  fs::path dir_;
  Json metadata_;
};

// Compare each token so that one short failing decode cannot disappear in a long prompt.
inline void compare(const std::string& name, const Bf* got, const Bf* want, size_t n) {
  double aa = 0, bb = 0, ab = 0, dd = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = real(got[i]), b = real(want[i]);
    check(std::isfinite(a) && std::isfinite(b), "nonfinite " + name);
    aa += a * a;
    bb += b * b;
    ab += a * b;
    dd += (a - b) * (a - b);
  }
  const double cosine = aa && bb ? ab / std::sqrt(aa * bb) : double(aa == bb);
  const double relative = bb ? std::sqrt(dd / bb) : (dd ? INFINITY : 0);
  std::cout << name << " cosine=" << cosine << " relative_l2=" << relative << "\n";
  check(cosine >= .9999 && relative <= .015, "parity failed: " + name);
}

template <class Launch, class Read, class Clear>
void compare_dense(const PackedHalf& half, const PackedDestination& dst, Workspace memory, Launch launch, Read read,
                   Clear clear, const Reference& ref, bool decode) {
  Weights w{half, dst};
  const std::string embed = "model.language_model.embed_tokens.weight", layers = "model.language_model.layers.";
  const auto embedding = w.matrix(embed);
  const int width = embedding.columns, rows = int(ref.tokens.size());
  auto streams = memory.take<Bf>(size_t(rows) * 4 * width);
  std::array<KdaState, 3> states{};
  std::array<std::vector<Bf>, 3> residuals, projections;
  std::array<int, 3> channels{};
  for (int l = 0; l < 3; ++l) {
    auto a = layers + std::to_string(l) + ".self_attn.";
    int heads = w.rows(a + "A_log"), dim = w.rows(a + "o_norm.weight");
    channels[l] = heads * dim;
    const size_t count = size_t(heads) * dim * dim;
    states[l] = {memory.take<float>(count), memory.take<float>(9 * channels[l])};
    clear(states[l].matrix, count * sizeof(float));
    clear(states[l].history, 9 * channels[l] * sizeof(float));
    residuals[l] = ref.array("layer_" + std::to_string(l), size_t(rows) * 4 * width);
    projections[l] = ref.array("q_" + std::to_string(l), size_t(rows) * channels[l]);
  }
  auto q = memory.take<Bf>(*std::max_element(channels.begin(), channels.end()));
  std::vector<Bf> got(std::max(4 * width, *std::max_element(channels.begin(), channels.end())));
  auto embed_token = [&](int t) {
    check(ref.tokens[t] >= 0 && ref.tokens[t] < w.rows(embed), "token outside vocabulary");
    launch(width, Lookup{embedding, ref.tokens[t], streams + size_t(t) * 4 * width, 4});
  };
  auto layer = [&](int l, int t) {
    auto x = streams + size_t(t) * 4 * width;
    DenseLayer<Launch>{w, launch, layers + std::to_string(l) + ".", width}.run(x, states[l], memory, q);
    auto label = " layer=" + std::to_string(l) + " token=" + std::to_string(t);
    read(got.data(), q, channels[l] * sizeof(Bf));
    compare("projection" + label, got.data(), projections[l].data() + size_t(t) * channels[l], channels[l]);
    read(got.data(), x, 4 * width * sizeof(Bf));
    compare("residual" + label, got.data(), residuals[l].data() + size_t(t) * 4 * width, 4 * width);
  };
  if (decode) {
    for (int t = 0; t < rows; ++t) {
      embed_token(t);
      for (int l = 0; l < 3; ++l) layer(l, t);
    }
  } else {
    for (int t = 0; t < rows; ++t) embed_token(t);
    for (int l = 0; l < 3; ++l)
      for (int t = 0; t < rows; ++t) layer(l, t);
  }
}
template <class Launch, class Read, class Write>
void projection_check(const PackedHalf& half, const PackedDestination& dst, Workspace memory, Launch launch, Read read,
                      Write write) {
  const Weights w{half, dst};
  const std::string name = half.stage ? "lm_head.weight" : "model.language_model.layers.0.self_attn.q_proj.weight";
  auto m = w.matrix(name);
  int n = w.rows(name);
  // Two impulses select opposite nibbles in different blocks. They exercise decode and a two-row prefill.
  const int cols[]{0, m.columns - 1};
  std::vector<Bf> x(size_t(2) * m.columns);
  x[cols[0]] = bf(-2.f);
  x[m.columns + cols[1]] = bf(3.f);
  auto input = memory.take<Bf>(x.size());
  auto logits = memory.take<float>(size_t(2) * n);
  write(input, x.data(), x.size() * sizeof(Bf));
  launch(2 * n, Linear{m, input, nullptr, logits, n});
  std::vector<float> out(size_t(2) * n);
  read(out.data(), logits, out.size() * sizeof(float));
  auto scalar = [&](const std::string& key, size_t off, void* ptr, size_t len) {
    const auto& t = half.tensors.at(key);
    check(len <= t.bytes && off <= t.bytes - len, "invalid projection fixture extent");
    std::ifstream in(t.shard, std::ios::binary);
    check(bool(in.seekg(t.file_offset + off).read(static_cast<char*>(ptr), len)), "short projection fixture read");
  };
  constexpr float mag[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int row : {0, n / 2, n - 1})
    for (int i = 0; i < 2; ++i) {
      size_t pos = size_t(row) * m.columns + cols[i];
      float scale, weight;
      if (half.stage) {
        int8_t v;
        scalar(name, pos, &v, 1);
        scalar(name + ".ragon_row_scale", row * sizeof(float), &scale, 4);
        weight = float(v);
      } else {
        uint8_t pair, b;
        scalar(name, pos / 2, &pair, 1);
        scalar(name + "_scale", pos / 16, &b, 1);
        scalar(name + "_scale_2", 0, &scale, 4);
        unsigned code = (pair >> (4 * (pos & 1))) & 15;
        double block = (b >> 3) ? std::ldexp(double(8 + (b & 7)), int(b >> 3) - 10) : double(b) / 512.;
        weight = float(block * mag[code & 7] * (code & 8 ? -1 : 1));
      }
      check(out[i * n + row] == (i ? 3.f : -2.f) * weight * scale, "packed projection impulse mismatch");
    }
  std::cout << "projection pass rows=" << n << " inputs=2\n";
}

}  // namespace ragon::advisor::packed
