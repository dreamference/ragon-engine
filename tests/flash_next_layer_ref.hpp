// The CPU reference of whole Qwen3.8-Flash-Next layers: the n-gram table's injection, sparse attention and the mixture
// of experts, one plain function beside each Metal kernel; the DeltaNet block and the streams' mixing are
// flash_next_ref.hpp's. flash_next_layer_tests.cpp holds it to the published model code's values,
// metal_flash_next_layer_tests.mm holds the kernels to it. The bounds are flash_next_ref.hpp's, and set before the first
// kernel ran: the experts chosen and the key groups chosen are the same numbers, ties going to the lower one.
#pragma once

#include <memory>
#include <numeric>
#include <optional>

#include "flash_next_ref.hpp"

namespace flash_next {

constexpr size_t kExpertsPerToken = 10, kGroup = 4, kIndexDim = 128, kHeadDim = 256, kRopePairs = 32;

// Faults the tests put into the reference to see that the bounds catch them.
enum class LayerFault {
  kNone,
  // experts
  kExpertsUnrounded, kLargestInputScale, kNotRenormalised, kNineExperts, kSharedUngated, kGateUpSwapped,
  // sparse attention
  kDense, kNoTail, kNoRelu, kGroupLastPosition, kNormBeforeMean, kAttentionUngated, kRopeOff,
  // table
  kNoTable, kNoShortConv, kConvUndilated, kConvUnnormed, kNoRoot, kFirstStreamGate
};

template <class R>
R silu(R v) { return v * sigmoid(v); }

inline double round_e4m3(double v) {  // v >= 0, saturating
  if (v == 0) return 0;
  const int step = std::max(std::ilogb(v), -6) - 3;
  return std::min(448.0, std::ldexp(std::nearbyint(std::ldexp(v, -step)), step));
}
// A row's values at NVFP4 precision: 16 values share an E4M3 multiple of `scale` near a sixth of their largest, and
// are 0, 0.5, 1, 1.5, 2, 3, 4 or 6 times it.
template <class R>
void round_nvfp4(const R* x, size_t n, R scale, R* y) {
  for (size_t b = 0; b < n; b += 16) {
    R top = 0;
    for (size_t i = b; i < b + 16; ++i) top = std::max(top, std::fabs(x[i]));
    const R s = R(round_e4m3(double(top / R(6) / scale))) * scale;
    for (size_t i = b; i < b + 16; ++i) {
      const R a = s > 0 ? std::fabs(x[i]) / s : R(0), step = a < 2 ? R(0.5) : a < 4 ? R(1) : R(2);
      y[i] = std::copysign(std::min(R(6), R(std::nearbyint(a / step)) * step) * s, x[i]);
    }
  }
}

// The weights are exact: a code, a scale byte and the global scale have 31 significant bits together. Rounded to a float
// they would depend on the order of the two products, and the last bit of a weight can move an activation to its other neighbour.
inline Matrix nvfp4(const Tensors& t, const std::string& prefix) {
  const Tensor& i = t.at(prefix + ".weight");
  Matrix m{size_t(i.shape[0]), size_t(i.shape[1]) * 2, {}, false};
  const auto b = t.raw(prefix + ".weight"), s = t.raw(prefix + ".weight_scale");
  const double scale = t.floats(prefix + ".weight_scale_2")[0];
  m.w.resize(b.size() * 2);
  for (size_t j = 0; j < m.w.size(); ++j) m.w[j] = e2m1(j % 2 ? b[j / 2] >> 4 : b[j / 2] & 15) * e4m3(s[j / 16]) * scale;
  return m;
}

// The k largest of n values, the lower number first among equals; in the order of their values.
template <class R>
std::vector<uint32_t> largest(const R* v, size_t n, size_t k) {
  std::vector<uint32_t> i(n);
  std::iota(i.begin(), i.end(), 0u);
  std::partial_sort(i.begin(), i.begin() + long(k), i.end(), [&](uint32_t a, uint32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
  i.resize(k);
  return i;
}

// The streams' mixing before a block and the shares after it (flash_next::Block has its own).
struct Residual {
  Shape shape;
  std::vector<float> norm;
  Matrix down, up, inj;
  Residual() = default;
  Residual(const Tensors& t, const std::string& r, bool injects = true) {
    norm = t.floats(r + "hc_norm.weight");
    down = matrix(t, r + "input_mix_weight_down.weight"), up = matrix(t, r + "input_mix_weight_up.weight");
    if (injects) inj = matrix(t, r + "block_inject_weight.weight");
    shape.S = 4, shape.D = norm.size() / 4, shape.L = down.N;
  }
  template <class R>
  std::vector<R> mixed(const std::vector<R>& h, std::vector<R>* raw = nullptr) const {
    const auto n = stream_norm(shape, norm, h);
    auto low = product(down, n);
    low_rank_silu(shape, low);
    if (raw) *raw = product(inj, n);
    return mix(shape, product(up, low), n);
  }
};

// The router's choice for each token: kExpertsPerToken experts and their softmax weights, scaled to a sum of 1.
template <class R>
struct Routes {
  std::vector<uint32_t> experts;
  std::vector<R> weights;
};
template <class R>
Routes<R> route(const std::vector<R>& logits, size_t experts, LayerFault f = LayerFault::kNone) {
  Routes<R> r;
  const size_t k = kExpertsPerToken;
  for (size_t at = 0; at < logits.size(); at += experts) {
    const R* v = &logits[at];
    const auto top = largest(v, experts, k);
    R sum = 0;
    const size_t of = f == LayerFault::kNotRenormalised ? experts : k;
    for (size_t i = 0; i < of; ++i) sum += std::exp(v[of == k ? top[i] : i] - v[top[0]]);
    for (size_t i = 0; i < k; ++i) {
      r.experts.push_back(top[i]);
      r.weights.push_back(f == LayerFault::kNineExperts && i == k - 1 ? R(0) : std::exp(v[top[i]] - v[top[0]]) / sum);
    }
  }
  return r;
}

struct Moe {
  const Tensors* t = nullptr;
  std::string prefix;
  size_t D = 0, M = 0, E = 0;
  Matrix router, shared_gate, gate, up, down;  // the last three are the shared expert's
  std::vector<float> in_scale;                 // [E][gate, up, down]

  Moe() = default;
  Moe(const Tensors& tensors, const std::string& p) : t(&tensors), prefix(p) {
    router = matrix(tensors, p + "gate.weight"), shared_gate = matrix(tensors, p + "shared_expert_gate.weight");
    gate = matrix(tensors, p + "shared_expert.gate_proj.weight"), up = matrix(tensors, p + "shared_expert.up_proj.weight");
    down = matrix(tensors, p + "shared_expert.down_proj.weight");
    E = router.N, D = router.K, M = gate.N;
    for (size_t e = 0; e < E; ++e)
      for (const char* n : kParts) in_scale.push_back(tensors.floats(name(e, n) + ".input_scale")[0]);
  }
  static constexpr const char* kParts[3] = {"gate_proj", "up_proj", "down_proj"};
  std::string name(size_t e, const char* part) const { return prefix + "experts." + std::to_string(e) + "." + part; }

  // The chosen experts' weighted sum for x [T][D].
  template <class R>
  std::vector<R> experts(const std::vector<R>& x, const Routes<R>& r, LayerFault f = LayerFault::kNone) const {
    const size_t k = kExpertsPerToken, T = x.size() / D;
    std::vector<std::vector<size_t>> pairs(E);
    for (size_t i = 0; i < T * k; ++i) pairs[r.experts[i]].push_back(i);
    std::vector<R> each(T * k * D), out(T * D);
    float widest = 0;
    for (size_t e = 0; e < E; ++e) widest = std::max(widest, in_scale[e * 3 + 2]);
    parallel(E, [&](size_t e) {
      if (pairs[e].empty()) return;
      const auto rounded = [&](const std::vector<R>& v, size_t width, float scale) {
        std::vector<R> y(v.size());
        for (size_t i = 0; i < v.size(); i += width) round_nvfp4(&v[i], width, R(scale), &y[i]);
        return f == LayerFault::kExpertsUnrounded ? v : y;
      };
      std::vector<R> in;
      for (const size_t p : pairs[e]) in.insert(in.end(), x.begin() + long(p / k * D), x.begin() + long((p / k + 1) * D));
      const auto g = serial(nvfp4(*t, name(e, "gate_proj")), rounded(in, D, in_scale[e * 3]));
      const auto u = serial(nvfp4(*t, name(e, "up_proj")), rounded(in, D, in_scale[e * 3 + 1]));
      std::vector<R> z(g.size());
      for (size_t i = 0; i < z.size(); ++i) z[i] = f == LayerFault::kGateUpSwapped ? g[i] * silu(u[i]) : silu(g[i]) * u[i];
      const auto y = serial(nvfp4(*t, name(e, "down_proj")), rounded(z, M, f == LayerFault::kLargestInputScale ? widest : in_scale[e * 3 + 2]));
      for (size_t i = 0; i < pairs[e].size(); ++i) std::copy_n(&y[i * D], D, &each[pairs[e][i] * D]);
    });
    for (size_t i = 0; i < T * k; ++i)
      for (size_t d = 0; d < D; ++d) out[i / k * D + d] += r.weights[i] * each[i * D + d];
    return out;
  }
  template <class R>
  std::vector<R> operator()(const std::vector<R>& x, LayerFault f = LayerFault::kNone, std::vector<uint32_t>* chosen = nullptr) const {
    const auto r = route(product(router, x), E, f);
    if (chosen) chosen->insert(chosen->end(), r.experts.begin(), r.experts.end());
    auto y = experts(x, r, f);
    auto z = product(gate, x);
    const auto u = product(up, x), open = product(shared_gate, x);
    for (size_t i = 0; i < z.size(); ++i) z[i] = silu(z[i]) * u[i];
    const auto s = product(down, z);
    for (size_t i = 0; i < y.size(); ++i) y[i] += s[i] * (f == LayerFault::kSharedUngated ? R(1) : sigmoid(open[i / D]));
    return y;
  }
  // product() on the calling thread.
  template <class R>
  static std::vector<R> serial(const Matrix& m, const std::vector<R>& x) {
    std::vector<R> y(x.size() / m.K * m.N);
    for (size_t i = 0; i < y.size(); ++i) {
      const double* w = &m.w[i % m.N * m.K];
      const R* v = &x[i / m.N * m.K];
      y[i] = sum<R>(m.K, [&](size_t k) { return R(w[k]) * v[k]; });
    }
    return y;
  }
};

// The rotation's angle of pair i at a position, in float32 as the published code multiplies it.
inline float rope_angle(size_t position, size_t i) { return float(position) * (1.0f / std::pow(1e7f, float(2 * i) / 64.0f)); }
template <class R>
void rotate(R* v, size_t position) {
  for (size_t i = 0; i < kRopePairs; ++i) {
    const R c = std::cos(R(rope_angle(position, i))), s = std::sin(R(rope_angle(position, i))), a = v[i], b = v[i + kRopePairs];
    v[i] = a * c - b * s, v[i + kRopePairs] = b * c + a * s;
  }
}
// Rows of w.size() values to unit rms, times 1 + w.
template <class R>
void head_norm(const std::vector<float>& w, std::vector<R>& x) {
  for (size_t r = 0; r < x.size(); r += w.size()) {
    const R scale = R(1) / std::sqrt(sum<R>(w.size(), [&](size_t d) { return x[r + d] * x[r + d]; }) / R(w.size()) + R(1e-6));
    for (size_t d = 0; d < w.size(); ++d) x[r + d] *= scale * (R(1) + R(w[d]));
  }
}

template <class R>
struct SparseState {
  std::vector<R> k, v;   // [tokens][KV D]
  std::vector<R> raw;    // [tokens][kIndexDim], the index keys before they are grouped (the kernels keep four)
  std::vector<R> index;  // [groups][kIndexDim]
  size_t tokens() const { return raw.size() / kIndexDim; }
};

struct Sparse {
  size_t D = 0, H = 0, KV = 2, budget = 0;  // budget: groups a token may choose
  Matrix q, k, v, o, index;
  std::vector<float> q_norm, k_norm, iq_norm, ik_norm;

  Sparse() = default;
  Sparse(const Tensors& t, const std::string& a, size_t budget_tokens) : budget(budget_tokens / kGroup) {
    q = matrix(t, a + "q_proj.weight"), k = matrix(t, a + "k_proj.weight"), v = matrix(t, a + "v_proj.weight"), o = matrix(t, a + "o_proj.weight");
    index = matrix(t, a + "indexer.index_qk_proj.weight");
    q_norm = t.floats(a + "q_norm.weight"), k_norm = t.floats(a + "k_norm.weight");
    iq_norm = t.floats(a + "indexer.q_layernorm.weight"), ik_norm = t.floats(a + "indexer.k_layernorm.weight");
    D = q.K, H = o.K / kHeadDim;
  }

  // The index keys of the groups that fill up with rows raw [T][kIndexDim]: the mean of four, normed, turned to the
  // position of the group's first token.
  template <class R>
  void group_keys(SparseState<R>& s, LayerFault f = LayerFault::kNone) const {
    for (size_t g = s.index.size() / kIndexDim; (g + 1) * kGroup <= s.tokens(); ++g) {
      std::vector<R> key(kIndexDim), four(s.raw.begin() + long(g * kGroup * kIndexDim), s.raw.begin() + long((g + 1) * kGroup * kIndexDim));
      if (f == LayerFault::kNormBeforeMean) head_norm(ik_norm, four);
      for (size_t i = 0; i < four.size(); ++i) key[i % kIndexDim] += four[i] / R(kGroup);
      if (f != LayerFault::kNormBeforeMean) head_norm(ik_norm, key);
      rotate(key.data(), g * kGroup + (f == LayerFault::kGroupLastPosition ? kGroup - 1 : 0));
      s.index.insert(s.index.end(), key.begin(), key.end());
    }
  }
  // The groups that token n - 1 reads besides the unfinished one, ascending: all when the budget has room.
  template <class R>
  std::vector<uint32_t> choose(const R* iq, const std::vector<R>& index_keys, size_t n, LayerFault f = LayerFault::kNone) const {
    const size_t groups = n / kGroup;
    std::vector<uint32_t> all(groups);
    std::iota(all.begin(), all.end(), 0u);
    if (groups <= budget || f == LayerFault::kDense) return all;
    std::vector<R> score(groups);
    for (size_t g = 0; g < groups; ++g)
      for (size_t h = 0; h < index.N / kIndexDim - 1; ++h) {
        const R d = sum<R>(kIndexDim, [&](size_t i) { return iq[h * kIndexDim + i] * index_keys[g * kIndexDim + i]; });
        score[g] += f == LayerFault::kNoRelu ? d : std::max(d, R(0));
      }
    auto top = largest(score.data(), groups, budget);
    std::sort(top.begin(), top.end());
    return top;
  }
  // Softmax attention of the H rotated queries q [H][2 D] over the tokens of `groups` and those after the last whole
  // group, times the sigmoid of the queries' gates.
  template <class R>
  void attend(const R* query, const SparseState<R>& s, const std::vector<uint32_t>& groups, size_t n, R* out, LayerFault f = LayerFault::kNone) const {
    std::vector<size_t> tokens;
    for (const uint32_t g : groups)
      for (size_t j = 0; j < kGroup; ++j) tokens.push_back(g * kGroup + j);
    if (f != LayerFault::kNoTail)
      for (size_t j = n / kGroup * kGroup; j < n; ++j) tokens.push_back(j);
    for (size_t h = 0; h < H; ++h) {
      const R* qh = query + h * 2 * kHeadDim;
      const size_t at = h / (H / KV) * kHeadDim, W = KV * kHeadDim;
      std::vector<R> p(tokens.size());
      R top = -INFINITY, all = 0;
      for (size_t i = 0; i < p.size(); ++i) {
        p[i] = sum<R>(kHeadDim, [&](size_t d) { return qh[d] * s.k[tokens[i] * W + at + d]; }) / R(16);
        top = std::max(top, p[i]);
      }
      for (R& x : p) all += x = std::exp(x - top);
      std::vector<R> y(kHeadDim);
      for (size_t i = 0; i < p.size(); ++i)
        for (size_t d = 0; d < kHeadDim; ++d) y[d] += p[i] * s.v[tokens[i] * W + at + d];
      for (size_t d = 0; d < kHeadDim; ++d) out[h * kHeadDim + d] = y[d] / all * (f == LayerFault::kAttentionUngated ? R(1) : sigmoid(qh[kHeadDim + d]));
    }
  }
  // The rows between the products, for the kernels' test.
  template <class R>
  struct Rows {
    std::vector<R> q, k, iq, raw;  // before their norms
    std::vector<R> gated;
    std::vector<std::vector<uint32_t>> groups;
  };
  template <class R>
  std::vector<R> operator()(const std::vector<R>& x, SparseState<R>& s, LayerFault f = LayerFault::kNone, std::vector<std::vector<uint32_t>>* chosen = nullptr) const {
    const size_t T = x.size() / D, from = s.tokens(), IH = index.N / kIndexDim - 1;
    auto qg = product(q, x), kr = product(k, x), vr = product(v, x), iqk = product(index, x);
    std::vector<R> heads, iq;
    for (size_t i = 0; i < T * H; ++i) heads.insert(heads.end(), qg.begin() + long(i * 512), qg.begin() + long(i * 512 + 256));
    for (size_t t = 0; t < T; ++t) {
      const auto row = iqk.begin() + long(t * index.N);
      iq.insert(iq.end(), row, row + long(IH * kIndexDim)), s.raw.insert(s.raw.end(), row + long(IH * kIndexDim), row + long(index.N));
    }
    head_norm(q_norm, heads), head_norm(k_norm, kr), head_norm(iq_norm, iq);
    for (size_t i = 0; i < T * H; ++i) {
      if (f != LayerFault::kRopeOff) rotate(&heads[i * 256], from + i / H);
      std::copy_n(&heads[i * 256], 256, &qg[i * 512]);
    }
    for (size_t i = 0; i < T * KV; ++i)
      if (f != LayerFault::kRopeOff) rotate(&kr[i * 256], from + i / KV);
    for (size_t i = 0; i < T * IH; ++i) rotate(&iq[i * kIndexDim], from + i / IH);
    s.k.insert(s.k.end(), kr.begin(), kr.end()), s.v.insert(s.v.end(), vr.begin(), vr.end());
    group_keys(s, f);
    std::vector<R> y(T * H * kHeadDim);
    std::vector<std::vector<uint32_t>> picks(T);
    parallel(T, [&](size_t t) {
      picks[t] = choose(&iq[t * IH * kIndexDim], s.index, from + t + 1, f);
      attend(&qg[t * H * 512], s, picks[t], from + t + 1, &y[t * H * kHeadDim], f);
    });
    if (chosen) chosen->insert(chosen->end(), picks.begin(), picks.end());
    return product(o, y);
  }
};

// The n-gram table's injection: a token's 16 rows give one value and a key for each stream; a stream takes as much of
// the value as its key and the stream agree, and a short convolution adds the tokens 3, 6 and 9 before.
struct TableInjection {
  static constexpr size_t kReach = 9;  // rows of history: three taps back, three tokens apart
  Shape shape;
  Matrix key, value;
  std::vector<float> key_norm, query_norm, conv_norm, conv_w;

  TableInjection() = default;
  TableInjection(const Tensors& t, const std::string& p) {
    key = matrix(t, p + "key_proj.weight"), value = matrix(t, p + "value_proj.weight");
    key_norm = t.floats(p + "norm_key.weight"), query_norm = t.floats(p + "norm_query.weight"), conv_norm = t.floats(p + "norm_conv.weight");
    conv_w = t.floats(p + "conv1d.weight");
    shape.D = value.N, shape.S = key.N / value.N;
  }
  // [T][S]: how far each stream opens, from normed keys and streams.
  template <class R>
  std::vector<R> open(const std::vector<R>& k, const std::vector<R>& q, LayerFault f = LayerFault::kNone) const {
    std::vector<R> g(k.size() / shape.D);
    for (size_t i = 0; i < g.size(); ++i) {
      const R v = sum<R>(shape.D, [&](size_t d) { return k[i * shape.D + d] * q[i * shape.D + d]; }) / std::sqrt(R(shape.D));
      g[i] = sigmoid(f == LayerFault::kNoRoot ? v : v == 0 ? R(0) : std::copysign(std::sqrt(std::max(std::fabs(v), R(1e-6))), v));
    }
    return g;
  }
  // gated [T][S D] plus silu of the four taps over normed [T][S D]; history [kReach][S D], oldest first.
  template <class R>
  void taps(std::vector<R>& gated, const std::vector<R>& normed, std::vector<R>& history, LayerFault f = LayerFault::kNone) const {
    const size_t W = shape.S * shape.D, T = gated.size() / W, apart = f == LayerFault::kConvUndilated ? 1 : 3;
    std::vector<R> all = history;
    all.insert(all.end(), normed.begin(), normed.end());
    for (size_t i = 0; i < gated.size() && f != LayerFault::kNoShortConv; ++i) {
      const size_t at = kReach * W + i;
      R o = 0;
      for (size_t k = 0; k < 4; ++k) o += R(conv_w[i % W * 4 + k]) * all[at - (3 - k) * apart * W];
      gated[i] += silu(o);
    }
    history.assign(all.begin() + long(T * W), all.end());
  }
  template <class R>
  void operator()(std::vector<R>& h, const std::vector<R>& rows, std::vector<R>& history, LayerFault f = LayerFault::kNone) const {
    if (f == LayerFault::kNoTable) return;
    const auto g = open(stream_norm(shape, key_norm, product(key, rows)), stream_norm(shape, query_norm, h), f);
    const auto v = product(value, rows);
    std::vector<R> gated(h.size());
    const size_t W = shape.S * shape.D;
    for (size_t i = 0; i < h.size(); ++i)
      gated[i] = v[i / W * shape.D + i % shape.D] * g[f == LayerFault::kFirstStreamGate ? i / W * shape.S : i / shape.D];
    taps(gated, f == LayerFault::kConvUnnormed ? std::vector<R>(gated) : stream_norm(shape, conv_norm, gated), history, f);
    for (size_t i = 0; i < h.size(); ++i) h[i] += gated[i];
  }
};

// One decoder layer: the table's injection where the layer has one, DeltaNet or sparse attention, the experts.
struct Layer {
  std::optional<TableInjection> table;
  std::optional<Block> delta;
  std::optional<Sparse> sparse;
  Residual before_sparse, before_experts;
  Moe moe;

  Layer(const Tensors& t, const std::string& p, size_t budget = 2048) {
    if (t.all().contains(p + "ple.key_proj.weight")) table.emplace(t, p + "ple.");
    if (t.all().contains(p + "linear_attn.A_log")) delta.emplace(t, p);
    else sparse.emplace(t, p + "self_attn.", budget), before_sparse = Residual(t, p + "attn_hyper_connection.");
    before_experts = Residual(t, p + "mlp_hyper_connection."), moe = Moe(t, p + "mlp.");
  }
  template <class R>
  struct State {
    std::optional<flash_next::State<R>> delta;
    SparseState<R> sparse;
    std::vector<R> history;
  };
  template <class R>
  State<R> state() const {
    State<R> s;
    if (delta) s.delta.emplace(delta->shape);
    if (table) s.history.resize(TableInjection::kReach * table->shape.S * table->shape.D);
    return s;
  }
  // h [T][S D] becomes the streams after the layer. rows [T][K]: the tokens' table rows, for a layer with the injection.
  template <class R>
  void operator()(std::vector<R>& h, const std::vector<R>& rows, State<R>& s, LayerFault f = LayerFault::kNone,
                  std::vector<uint32_t>* experts = nullptr, std::vector<std::vector<uint32_t>>* groups = nullptr) const {
    if (table) (*table)(h, rows, s.history, f);
    std::vector<R> raw;
    if (delta) {
      (*delta)(h, *s.delta);
    } else {
      const auto x = before_sparse.mixed(h, &raw);
      inject(before_sparse.shape, raw, (*sparse)(x, s.sparse, f, groups), h);
    }
    const auto x = before_experts.mixed(h, &raw);
    inject(before_experts.shape, raw, moe(x, f, experts), h);
  }
};

}  // namespace flash_next
