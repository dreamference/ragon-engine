#pragma once
#include <algorithm>
#include <array>
#include <stdexcept>

#include "advisor/packed_half.hpp"
#include "advisor/packed_ops.hpp"

namespace ragon::advisor::packed {
struct Workspace {
  uint8_t* data;
  size_t available;
  template <class T>
  T* take(size_t n) {
    if (n > available / sizeof(T)) throw std::runtime_error("packed layer exceeds its workspace");
    const size_t bytes = (n * sizeof(T) + 15) & ~size_t(15);
    if (bytes > available) throw std::runtime_error("packed layer alignment exceeds workspace");
    T* p = reinterpret_cast<T*>(data);
    data += bytes;
    available -= bytes;
    return p;
  }
};

struct Weights {
  const PackedHalf& half;
  const PackedDestination& device;
  template <class T>
  const T* at(const std::string& n) const {
    return reinterpret_cast<const T*>(device.address(half.tensors.at(n).offset));
  }
  Matrix matrix(const std::string& n) const {
    const auto& t = half.tensors.at(n);
    if (t.type == "I8") return {at<uint8_t>(n), nullptr, at<float>(n + ".ragon_row_scale"), int(t.shape.at(1)), false};
    if (t.type != "U8") throw std::runtime_error("expected packed matrix: " + n);
    const auto& s = half.tensors.at(n + "_scale");
    return {at<uint8_t>(n), s.block_scale ? nullptr : at<uint8_t>(n + "_scale"), at<float>(n + "_scale_2"),
            int(t.shape.at(1) * 2), s.block_scale};
  }
  int rows(const std::string& n) const { return int(half.tensors.at(n).shape.at(0)); }
};

// One layer's persistent state outlives the prompt and all following decode calls.
struct KdaState {
  float* matrix;
  float* history;
};

template <class Launch>
struct DenseLayer {
  const Weights& w;
  Launch launch;
  std::string p;
  int width;
  void run(Bf* streams, KdaState state, Workspace scratch, Bf* projection = nullptr) const {
    auto h = scratch.take<Bf>(width), y = scratch.take<Bf>(width);
    auto inv = scratch.take<float>(1), f = scratch.take<float>(24);
    auto pre = scratch.take<float>(4), post = scratch.take<float>(4), comb = scratch.take<float>(16);
    auto begin = [&](const std::string& which, const std::string& norm) {
      auto hc = p + "hc_" + which + "_";
      launch(1, Norm{streams, nullptr, nullptr, 4 * width, inv});
      launch(24, HcProject{w.matrix(hc + "fn"), streams, inv, f});
      launch(1, HcMix{f, w.at<float>(hc + "scale"), w.at<float>(hc + "base"), pre, post, comb});
      launch(width, Collapse{streams, pre, h, width});
      launch(1, Norm{h, w.at<Bf>(p + norm + ".weight"), h, width, inv});
    };
    begin("attn", "input_layernorm");
    attention(h, y, state, scratch, projection);
    launch(width, HcPost{streams, y, post, comb, width});
    begin("ffn", "post_attention_layernorm");
    mlp(h, y, scratch);
    launch(width, HcPost{streams, y, post, comb, width});
  }
  void attention(const Bf* x, Bf* out, KdaState state, Workspace scratch, Bf* projection) const {
    const auto a = p + "self_attn.";
    const int dim = w.rows(a + "o_norm.weight"), heads = w.rows(a + "A_log"), channels = dim * heads;
    auto project = [&](const std::string& key, const Bf* input, Bf* dst = nullptr) {
      const auto n = a + key + "_proj.weight";
      const auto rows = w.rows(n);
      auto y = dst ? dst : scratch.take<Bf>(rows);
      launch(rows, Linear{w.matrix(n), input, y, nullptr});
      return y;
    };
    auto q = project("q", x, projection), k = project("k", x), v = project("v", x);
    auto f = project("f_b", project("f_a", x)), g = project("g_b", project("g_a", x)), b = project("b", x);
    // Keep the projection tap before the convolution, including during incremental decode.
    auto conv_q = scratch.take<Bf>(channels);
    launch(channels, CopyRow{q, conv_q});
    const std::array<Bf*, 3> rows{conv_q, k, v};
    const std::array<std::string, 3> names{"q", "k", "v"};
    for (int i = 0; i < 3; ++i)
      launch(channels,
             Conv{rows[i], state.history + i * 3 * channels, w.at<float>(a + names[i] + "_conv1d.weight"), channels});
    auto qn = scratch.take<float>(heads), kn = scratch.take<float>(heads);
    auto o = scratch.take<Bf>(channels);
    launch(heads, KdaNorm{conv_q, k, qn, kn, dim});
    launch(channels, KdaUpdate{conv_q, k, v, f, b, w.at<float>(a + "dt_bias"), w.at<float>(a + "A_log"), qn, kn,
                               state.matrix, o, dim});
    launch(heads, KdaGate{o, g, w.at<Bf>(a + "o_norm.weight"), dim});
    project("o", o, out);
  }
  void mlp(const Bf* x, Bf* out, Workspace scratch) const {
    const auto prefix = p + "mlp.";
    const auto it = std::find_if(w.half.groups.begin(), w.half.groups.end(),
                                 [&](const auto& g) { return g.prefixes.size() == 1 && g.prefixes.front() == prefix; });
    if (it == w.half.groups.end()) throw std::runtime_error("missing dense expert");
    const int inner = w.rows(prefix + "gate_proj.weight");
    auto gate = scratch.take<Bf>(inner), up = scratch.take<Bf>(inner);
    auto tiles = scratch.take<uint8_t>(size_t(std::max(inner, width)) / 16 * 9);
    launch(width / 16, Quantize{x, it->input[0], tiles});
    launch(inner, DenseProject{w.matrix(prefix + "gate_proj.weight"), tiles, it->input[0], gate});
    launch(inner, DenseProject{w.matrix(prefix + "up_proj.weight"), tiles, it->input[0], up});
    launch(inner, SwiGlu{gate, up});
    launch(inner / 16, Quantize{gate, it->input[1], tiles});
    launch(width, DenseProject{w.matrix(prefix + "down_proj.weight"), tiles, it->input[1], out});
  }
};
}  // namespace ragon::advisor::packed
