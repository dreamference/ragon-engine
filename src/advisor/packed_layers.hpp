#pragma once
#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "advisor/packed_expert_ops.hpp"
#include "advisor/packed_half.hpp"
#include "advisor/packed_ops.hpp"
#include "advisor/packed_sparse_ops.hpp"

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
  bool has(const std::string& n) const { return half.tensors.contains(n); }
};

// What the tensor shapes do not say, from the pack's signed config.json.
struct Geometry {
  int heads, budget, chosen;
  static Geometry read(const nlohmann::json& document) {
    const auto& c = document.contains("text_config") ? document.at("text_config") : document;
    const int topk = c.at("index_topk").get<int>();  // in tokens; the indexer chooses whole groups
    const Geometry g{c.at("num_attention_heads").get<int>(), topk / kPool,
                     c.at("num_experts_per_tok").get<int>()};
    if (g.heads < 1 || g.budget < 1 || topk % kPool || g.chosen < 1 || c.at("index_kpool").get<int>() != kPool ||
        c.at("routed_scaling_factor").get<double>() != 2.5 || c.at("swiglu_limit").get<double>() != 10)
      throw std::runtime_error("packed advisor: config.json describes another model");
    return g;
  }
  int limit() const { return budget * kPool + kPool - 1; }  // the most tokens one query attends
};

// One layer's persistent state outlives the prompt and all following decode calls. Its mixer uses one of the two.
struct LayerState {
  float* matrix = nullptr;
  float* history = nullptr;
  SparseState sparse{};
  // The part a token changes in place. Latents and pooled keys are only appended.
  uint8_t* moving = nullptr;
  size_t moving_bytes = 0;
};

// Where one run left the values a check reads, valid until the next run.
struct Taps {
  Bf* projection = nullptr;  // [M][channels], the recurrent mixer's query before its convolution
  int* tokens = nullptr;     // [M][limit], sparse mixer only
  int* counts = nullptr;     // [M]
  int* picks = nullptr;      // [M][chosen], routed layers only
  float* group_scores = nullptr;  // [M][groups + 1], what the indexer chose by, sparse mixer only
  double* logits = nullptr;  // [M][experts], the router's, routed layers only
  double* scores = nullptr;  // [M][experts], the scores it chose by, before the bias, routed layers only
  Bf* routed = nullptr;      // [M][width], the rows the router received
};

// One layer on M rows of four streams. All layer kinds and both phases take this path.
template <class Launch>
struct Layer {
  const Weights& w;
  const Geometry& geometry;
  Launch launch;
  std::string p;
  int width;

  bool sparse() const { return !w.has(p + "self_attn.A_log"); }
  int channels() const { return w.rows(p + "self_attn.A_log") * w.rows(p + "self_attn.o_norm.weight"); }

  // Clears what the tokens from position `start` to `end` append, so that a repeated token reads only what it wrote.
  template <class Clear>
  void forget(const LayerState& state, int start, int end, Clear clear) const {
    if (!sparse()) return;
    const auto a = p + "self_attn.";
    const size_t latent = w.rows(a + "kv_a_layernorm.weight"), index = w.rows(a + "indexer.k_norm.weight");
    clear(state.sparse.latent + start * latent, (end - start) * latent * sizeof(Bf));
    const int first = start / kPool, groups = end / kPool - first;
    if (groups) clear(state.sparse.pooled + first * index, groups * index * sizeof(Bf));
  }

  // The caller clears the moving part before the first token.
  LayerState state(Workspace& memory, size_t context) const {
    LayerState s;
    const auto a = p + "self_attn.";
    if (sparse()) {
      const size_t latent = w.rows(a + "kv_a_layernorm.weight"), index = w.rows(a + "indexer.k_norm.weight");
      s.sparse.latent = memory.take<Bf>(context * latent);
      s.sparse.pooled = memory.take<Bf>((context / kPool + 1) * index);
      s.moving = memory.data;
      s.sparse.tail = memory.take<Bf>(2 * kPool * index);
    } else {
      s.moving = memory.data;
      s.matrix = memory.take<float>(size_t(channels()) * w.rows(a + "o_norm.weight"));
      s.history = memory.take<float>(size_t(9) * channels());
    }
    s.moving_bytes = memory.data - s.moving;
    return s;
  }

  // Rows at positions start .. start + M - 1.
  Taps run(Bf* streams, int M, int start, const LayerState& state, Workspace scratch) const {
    Taps taps;
    const int cells = M * width;
    auto h = scratch.take<Bf>(cells), y = scratch.take<Bf>(cells);
    auto inv = scratch.take<float>(M), f = scratch.take<float>(24 * M);
    auto pre = scratch.take<float>(4 * M), post = scratch.take<float>(4 * M), comb = scratch.take<float>(16 * M);
    auto begin = [&](const std::string& which, const std::string& norm) {
      auto hc = p + "hc_" + which + "_";
      launch(M, Norm{streams, nullptr, nullptr, 4 * width, inv});
      launch(24 * M, HcProject{w.matrix(hc + "fn"), streams, inv, f});
      launch(M, HcMix{f, w.at<float>(hc + "scale"), w.at<float>(hc + "base"), pre, post, comb});
      launch(cells, Collapse{streams, pre, h, width});
      launch(M, Norm{h, w.at<Bf>(p + norm + ".weight"), h, width, nullptr});
    };
    // A check reads the taps after the run, so they are taken before the two halves share the rest.
    const bool routed = w.has(p + "mlp.gate.weight");
    if (sparse()) {
      taps.tokens = scratch.take<int>(size_t(M) * geometry.limit());
      taps.counts = scratch.take<int>(M);
      taps.group_scores = scratch.take<float>(size_t(M) * ((start + M) / kPool + 1));
    } else {
      taps.projection = scratch.take<Bf>(size_t(M) * channels());
    }
    taps.picks = scratch.take<int>(M * (routed ? geometry.chosen : 1));
    if (routed) {
      const size_t scores = size_t(M) * w.rows(p + "mlp.gate.weight");
      taps.logits = scratch.take<double>(scores), taps.scores = scratch.take<double>(scores), taps.routed = h;
    }
    begin("attn", "input_layernorm");
    if (sparse())
      attend(h, y, M, start, state.sparse, scratch, taps);
    else
      recur(h, y, M, state, scratch, taps.projection);
    launch(cells, HcPost{streams, y, post, comb, width});
    begin("ffn", "post_attention_layernorm");
    if (routed)
      moe(h, y, M, scratch, taps);
    else
      dense(h, y, M, scratch, taps.picks);
    launch(cells, HcPost{streams, y, post, comb, width});
    return taps;
  }

  Bf* project(const std::string& n, const Bf* x, int M, Workspace& scratch, Bf* out = nullptr) const {
    const auto rows = w.rows(n);
    if (!out) out = scratch.take<Bf>(size_t(M) * rows);
    launch(M * rows, Linear{w.matrix(n), x, out, nullptr, rows});
    return out;
  }

  void recur(const Bf* x, Bf* out, int M, const LayerState& state, Workspace scratch, Bf* projection) const {
    const auto a = p + "self_attn.";
    const int dim = w.rows(a + "o_norm.weight"), heads = w.rows(a + "A_log"), channels = dim * heads;
    auto of = [&](const std::string& key, const Bf* input, Bf* to = nullptr) {
      return project(a + key + "_proj.weight", input, M, scratch, to);
    };
    of("q", x, projection);
    auto k = of("k", x), v = of("v", x);
    auto f = of("f_b", of("f_a", x)), g = of("g_b", of("g_a", x)), b = of("b", x);
    // Keep the projection tap before the convolution, including during incremental decode.
    auto q = scratch.take<Bf>(size_t(M) * channels);
    launch(M * channels, CopyRow{projection, q});
    const std::array<Bf*, 3> rows{q, k, v};
    const std::array<std::string, 3> names{"q", "k", "v"};
    for (int i = 0; i < 3; ++i)
      launch(channels, Conv{rows[i], state.history + i * 3 * channels, w.at<float>(a + names[i] + "_conv1d.weight"),
                            channels, M});
    auto qn = scratch.take<float>(M * heads), kn = scratch.take<float>(M * heads);
    auto o = scratch.take<Bf>(size_t(M) * channels);
    launch(M * heads, KdaNorm{q, k, qn, kn, dim});
    launch(channels, KdaUpdate{q, k, v, f, b, w.at<float>(a + "dt_bias"), w.at<float>(a + "A_log"), qn, kn,
                               state.matrix, o, dim, heads, M});
    launch(M * heads, KdaGate{o, g, w.at<Bf>(a + "o_norm.weight"), dim});
    of("o", o, out);
  }

  void attend(const Bf* x, Bf* out, int M, int start, const SparseState& cache, Workspace scratch,
              const Taps& taps) const {
    const auto a = p + "self_attn.", ix = a + "indexer.";
    const int heads = geometry.heads, limit = geometry.limit();
    const auto kv = w.matrix(a + "kv_b_proj.weight");
    const int latent = kv.columns, dim = w.rows(a + "kv_b_proj.weight") / (2 * heads);
    const int index = w.rows(ix + "k_norm.weight"), index_heads = w.rows(ix + "weights_proj.weight");
    auto residual = project(a + "q_a_proj.weight", x, M, scratch);
    const int rank = w.rows(a + "q_a_proj.weight");
    launch(M, Norm{residual, w.at<Bf>(a + "q_a_layernorm.weight"), residual, rank, nullptr});
    auto q = project(a + "q_b_proj.weight", residual, M, scratch);
    // Append the chunk to the cache.
    auto row = project(a + "kv_a_proj_with_mqa.weight", x, M, scratch, cache.latent + size_t(start) * latent);
    launch(M, Norm{row, w.at<Bf>(a + "kv_a_layernorm.weight"), row, latent, nullptr});
    auto keys = project(ix + "wk.weight", x, M, scratch), gates = project(ix + "index_kpool_compress_gate", x, M, scratch);
    launch(M, IndexKey{keys, w.at<Bf>(ix + "k_norm.weight"), w.at<Bf>(ix + "k_norm.bias"), keys, index});
    const int complete = (start + M) / kPool - start / kPool;
    if (complete)
      launch(complete * index, PoolKeys{keys, gates, w.matrix(ix + "index_kpool_compress_ape"), cache, start, index});
    if (const int open = (start + M) % kPool)
      launch(open * index, KeepTail{keys, gates, cache.tail, start, M, index});
    // Choose each query's tokens, then attend them in latent space.
    auto queries = project(ix + "wq_b.weight", residual, M, scratch);
    auto weights = project(ix + "weights_proj.weight", x, M, scratch);
    const int stride = (start + M) / kPool + 1;
    launch(M * stride, GroupScore{queries, weights, cache.pooled, taps.group_scores, start, stride, index_heads, index});
    launch(M, SelectTokens{taps.group_scores, start, stride, geometry.budget, taps.tokens, taps.counts});
    auto absorbed = scratch.take<Bf>(size_t(M) * heads * latent), mixed = scratch.take<Bf>(size_t(M) * heads * latent);
    auto scores = scratch.take<float>(size_t(M) * heads * limit);
    auto o = scratch.take<Bf>(size_t(M) * heads * dim);
    launch(M * heads * latent, Absorb{kv, q, absorbed, heads, dim});
    launch(M * heads * limit,
           AttendScore{absorbed, cache.latent, taps.tokens, taps.counts, scores, heads, dim, latent, limit});
    launch(M * heads, AttendSoftmax{taps.counts, scores, heads, limit});
    launch(M * heads * latent,
           AttendValue{cache.latent, taps.tokens, taps.counts, scores, mixed, heads, latent, limit});
    launch(M * heads * dim, Expand{kv, mixed, o, heads, dim});
    project(a + "o_proj.weight", o, M, scratch, out);
  }

  // `picks` names each pair's expert. Gate and up read one activation row per token, down one per pair.
  void experts(const Bf* x, Bf* out, int M, int chosen, const int* picks, Workspace scratch) const {
    const auto prefix = p + "mlp.";
    const auto it = std::find_if(w.half.groups.begin(), w.half.groups.end(),
                                 [&](const auto& g) { return g.prefixes.front().starts_with(prefix); });
    if (it == w.half.groups.end()) throw std::runtime_error("missing experts: " + prefix);
    const auto& first = it->prefixes.front();
    const int inner = w.rows(first + "gate_proj.weight"), pairs = M * chosen;
    const size_t projection = size_t(inner) * width / 16 * 9;
    auto order = scratch.take<int>(pairs);
    launch(pairs, GroupPairs{picks, pairs, order});
    auto gate = scratch.take<Bf>(size_t(pairs) * inner), up = scratch.take<Bf>(size_t(pairs) * inner);
    auto tiles = scratch.take<uint8_t>(size_t(M) * width / 16 * 9);
    auto inner_tiles = scratch.take<uint8_t>(size_t(pairs) * inner / 16 * 9);
    ExpertProject op{reinterpret_cast<const uint64_t*>(w.device.address(it->pointers)),
                     reinterpret_cast<const float*>(w.device.address(it->scales)),
                     picks,
                     order,
                     tiles,
                     gate,
                     0,
                     it->input[0],
                     0,
                     pairs,
                     inner,
                     width,
                     chosen};
    launch(M * (width / 16), Quantize{x, it->input[0], tiles});
    launch(pairs * inner, op);
    op.y = up, op.skip = projection, op.projection = 1;
    launch(pairs * inner, op);
    launch(pairs * inner, SwiGlu{gate, up});
    launch(pairs * (inner / 16), Quantize{gate, it->input[1], inner_tiles});
    op.x = inner_tiles, op.y = out, op.skip = 2 * projection, op.projection = 2, op.input = it->input[1];
    op.rows = width, op.columns = inner, op.slots = 1;
    launch(pairs * width, op);
  }
  void dense(const Bf* x, Bf* out, int M, Workspace scratch, int* picks) const {
    launch(M, Fill{picks, 0});
    experts(x, out, M, 1, picks, scratch);
  }
  void moe(const Bf* x, Bf* out, int M, Workspace scratch, const Taps& taps) const {
    const auto prefix = p + "mlp.", shared = prefix + "shared_experts.";
    const int count = w.rows(prefix + "gate.weight"), chosen = geometry.chosen;
    auto weights = scratch.take<float>(M * chosen);
    auto routed = scratch.take<Bf>(size_t(M) * chosen * width), common = scratch.take<Bf>(size_t(M) * width);
    launch(M * count, RouterLogits{w.matrix(prefix + "gate.weight"), x, taps.logits, count});
    launch(M, Route{taps.logits, w.at<float>(prefix + "gate.e_score_correction_bias"), count, chosen, taps.picks, weights,
                    taps.scores});
    experts(x, routed, M, chosen, taps.picks, scratch);
    auto gate = project(shared + "gate_proj.weight", x, M, scratch), up = project(shared + "up_proj.weight", x, M, scratch);
    launch(M * w.rows(shared + "gate_proj.weight"), SwiGlu{gate, up});
    project(shared + "down_proj.weight", gate, M, scratch, common);
    launch(M * width, Combine{routed, weights, common, out, width, chosen});
  }
};

// The last stage's logits [vocabulary] for one row of streams. `normed` [width] is the head's input.
template <class Launch>
void read_head(const Weights& w, Launch launch, const Bf* streams, Bf* normed, float* logits) {
  const auto head = w.matrix("lm_head.weight");
  launch(head.columns, StreamMean{streams, normed, head.columns});
  launch(1, Norm{normed, w.at<Bf>("model.language_model.norm.weight"), normed, head.columns, nullptr});
  launch(w.rows("lm_head.weight"), Linear{head, normed, nullptr, logits});
}
}  // namespace ragon::advisor::packed
