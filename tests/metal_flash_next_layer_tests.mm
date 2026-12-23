// ragon-metal-flash-next-layer-tests FIXTURES [CHECKPOINT RANGE]: the Metal operators of whole Qwen3.8-Flash-Next layers
// (src/backend/metal/flash_next_{moe,table,sparse,stage}.mm), each against its CPU reference (flash_next_layer_ref.hpp)
// on the same inputs and within its bound, and against a reference with one fault, which must leave it; then layers
// against the published model code's streams, experts and key groups. Weights: the two small layers of
// tiny_layers.safetensors, and with a checkpoint's directory (and its table_rows.safetensors) the layers of RANGE, a file
// of double_layers.py; a range without the rounding of activations is for kernels built without theirs. Needs a Metal
// device.
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "backend/metal/flash_next_stage.hpp"
#include "flash_next_layer_ref.hpp"
#include "flash_next_range_rule.hpp"
#include "metal_flash_next_common.hpp"

using ref::LayerFault;
using Ids = std::vector<uint32_t>;

namespace {

const std::string kRoot = "model.language_model.", kLayers = kRoot + "layers.";
std::mt19937 rng(11);
Floats random(size_t n, float size = 1) {
  std::normal_distribution<float> normal;
  Floats v(n);
  for (float& x : v) x = size * normal(rng);
  return v;
}
Ids ids(View v, size_t n) { return {v.host<uint32_t>(), v.host<uint32_t>() + n}; }
void fill(View to, const Floats& v) { std::memcpy(to.host<float>(), v.data(), v.size() * 4); }
double largest(const Floats& got, const Doubles& want, size_t width) { return ref::worst(got, want, width, true); }
std::string tokens(const std::string& where, size_t T) { return where + ", " + std::to_string(T) + (T == 1 ? " token, " : " tokens, "); }

// The experts' kernels on rows x [T][D], each on the reference's own intermediate rows.
void experts(Queue& q, const Stage& stage, const ref::Moe& m, const Floats& x, const std::string& where) {
  const size_t D = m.D, M = m.M, T = x.size() / D, P = T * ref::kExpertsPerToken;
  const uint32_t n = uint32_t(T);
  const std::string at = tokens(where, T);
  const fn::MoeBlock block(q, *stage.weights, *stage.buffers, m.prefix);
  const fn::MoeScratch t(q, block.shape(), n);

  const Doubles logits = ref::product(m.router, up(x));
  const auto want = ref::route(logits, m.E);
  block.encode_route(q, put(q, down(logits)), t.expert, t.weight, n);
  q.sync();
  check(ids(t.expert, P) == want.experts, at + "ten experts a token: the reference's");
  judge(at + "their weights", ref::kOperator, largest(get(t.weight, P), want.weights, 10), "not scaled to 1",
        largest(get(t.weight, P), ref::route(logits, m.E, LayerFault::kNotRenormalised).weights, 10));

  block.encode_plan(q, t, n);
  q.sync();
  const Ids order = ids(t.order, P), batches = ids(t.batches, 3 * P), groups = ids(t.groups, 6);
  Ids seen(P);
  size_t next = 0, most = T == 1 ? 1 : 8, shared = 0;
  bool right = groups[0] == (M + 7) / 8 && groups[3] == (D + 7) / 8 && groups[1] == groups[4] && groups[2] * groups[5] == 1 && groups[1] <= P;
  for (size_t b = 0; right && b < groups[1]; ++b) {
    const uint32_t expert = batches[3 * b], first = batches[3 * b + 1], rows = batches[3 * b + 2];
    right = first == next && rows > 0 && rows <= most && next + rows <= P;
    for (size_t i = 0; right && i < rows; ++i) right = order[first + i] < P && !seen[order[first + i]]++ && want.experts[order[first + i]] == expert;
    next += rows, shared += rows > 1;
  }
  check(right && next == P, at + "the plan: every pair once, in batches of one expert");
  if (T >= 19) check(shared > 0, at + "the plan: " + std::to_string(P) + " pairs in " + std::to_string(groups[1]) + " batches");

  // The reference's products of each pair, an expert at a time.
  Floats rounded(x.size()), z(P * M), other(P * M), zr(P * M), zw(P * M);
  Doubles y(P * D);
  for (size_t i = 0; i < T; ++i) ref::round_nvfp4(&x[i * D], D, block.input_scale(), &rounded[i * D]);
  fn::encode_nvfp4_round(q, put(q, x), t.rounded, block.input_scale(), n, uint32_t(D));
  q.sync();
  check(ref::same_bits(get(t.rounded, x.size()), rounded), at + "the experts' input rounded to NVFP4: the reference's bits");
  check(rounded != x, at + "the experts' input, caught: not rounded");
  float widest = 0;
  for (size_t e = 0; e < m.E; ++e) widest = std::max(widest, m.in_scale[e * 3 + 2]);
  std::map<uint32_t, std::vector<size_t>> pairs;
  for (size_t p = 0; p < P; ++p) pairs[want.experts[p]].push_back(p);
  std::vector<std::pair<uint32_t, std::vector<size_t>>> each(pairs.begin(), pairs.end());
  ref::parallel(each.size(), [&](size_t i) {
    const auto& [e, rows] = each[i];
    const auto gate = ref::nvfp4(*m.t, m.name(e, "gate_proj")), upper = ref::nvfp4(*m.t, m.name(e, "up_proj")), lower = ref::nvfp4(*m.t, m.name(e, "down_proj"));
    for (const size_t p : rows) {
      const Doubles in(rounded.begin() + long(p / 10 * D), rounded.begin() + long((p / 10 + 1) * D));
      const Doubles g = ref::Moe::serial(gate, in), u = ref::Moe::serial(upper, in);
      for (size_t j = 0; j < M; ++j) z[p * M + j] = float(ref::silu(g[j]) * u[j]), other[p * M + j] = float(g[j] * ref::silu(u[j]));
      ref::round_nvfp4(&z[p * M], M, m.in_scale[e * 3 + 2], &zr[p * M]);
      ref::round_nvfp4(&z[p * M], M, widest, &zw[p * M]);
      const Doubles out = ref::Moe::serial(lower, Doubles(zr.begin() + long(p * M), zr.begin() + long((p + 1) * M)));
      std::copy(out.begin(), out.end(), y.begin() + long(p * D));
    }
  });
  block.encode_gate_up(q, t, n);
  q.sync();
  judge(at + "the gate and up products", ref::kOperator, largest(get(t.z, P * M), up(z), M), "silu on the other product", largest(get(t.z, P * M), up(other), M));
  fill(t.z, z);
  block.encode_down_round(q, t, n);
  q.sync();
  check(ref::same_bits(get(t.z, P * M), zr), at + "the down products' inputs rounded to NVFP4: the reference's bits");
  check(zw != zr, at + "the down products' inputs, caught: one input scale for all experts");
  fill(t.z, zr);
  block.encode_down(q, t, n);
  q.sync();
  Doubles moved = y;
  std::rotate(moved.begin(), moved.begin() + long(D), moved.end());
  judge(at + "the down products", ref::kOperator, largest(get(t.y, P * D), y, D), "the next pair's", largest(get(t.y, P * D), moved, D));

  const Floats part = random(T * D, 0.3f), open = random(T);
  const auto summed = [&](bool gated, bool weighted) {
    Doubles s(T * D);
    for (size_t p = 0; p < P; ++p)
      for (size_t d = 0; d < D; ++d) s[p / 10 * D + d] += (weighted ? double(float(want.weights[p])) : 0.1) * double(float(y[p * D + d]));
    for (size_t i = 0; i < s.size(); ++i) s[i] += double(part[i]) * (gated ? ref::sigmoid(double(open[i / D])) : 1);
    return s;
  };
  const View out = q.alloc(T * D * 4);
  block.encode_sum(q, put(q, down(y)), put(q, down(want.weights)), put(q, part), put(q, open), out, n);
  q.sync();
  const Floats got = get(out, T * D);
  judge(at + "the experts' sum", ref::kOperator, largest(got, summed(true, true), D), "the shared expert without its gate", largest(got, summed(false, true), D));
  check(largest(got, summed(true, false), D) > ref::kOperator, at + "the experts' sum, caught: equal weights");
}

void routing(Queue& q, const fn::MoeBlock& block) {
  const size_t E = block.shape().E;
  Floats x(4 * E, 0.5f);  // all equal; then rising, falling, pairs of equals
  for (size_t e = 0; e < E; ++e) x[E + e] = float(e), x[2 * E + e] = -float(e), x[3 * E + e] = float(e / 2 % 7);
  const View expert = q.alloc(40 * 4), weight = q.alloc(40 * 4);
  block.encode_route(q, put(q, x), expert, weight, 4);
  q.sync();
  check(ids(expert, 40) == ref::route(up(x), E).experts, "equal router values: the lower expert first");
  Ids reversed = ids(expert, 40);
  for (size_t i = 0; i < 10; ++i) reversed[i] = uint32_t(E - 1 - i);
  check(reversed != ref::route(up(x), E).experts, "equal router values, caught: the higher expert first");
}

// The table injection's kernels on T random tokens.
void injection(Queue& q, const Stage& stage, const ref::TableInjection& r, const std::string& prefix, size_t T, const std::string& where) {
  const fn::TableInjection table(q, *stage.weights, *stage.buffers, prefix);
  const size_t D = r.shape.D, S = r.shape.S, W = S * D;
  const uint32_t n = uint32_t(T);
  const std::string at = tokens(where, T);
  const Floats key = random(T * W), h = random(T * W), value = random(T * D);
  const View open = q.alloc(T * S * 4), gated = q.alloc(T * W * 4);
  table.encode_open(q, put(q, key), put(q, h), open, n);
  q.sync();
  const Doubles g = r.open(up(key), up(h));
  judge(at + "how far a stream opens", ref::kOperator, largest(get(open, T * S), g, S), "without the root", largest(get(open, T * S), r.open(up(key), up(h), LayerFault::kNoRoot), S));
  const View zero = q.alloc(T * W * 4);
  table.encode_open(q, zero, zero, open, n);
  q.sync();
  check(get(open, T * S) == Floats(T * S, 0.5f), at + "a stream that agrees in nothing opens half");
  table.encode_gate(q, put(q, value), put(q, down(g)), gated, n);
  q.sync();
  Doubles want(T * W), one(T * W);
  for (size_t i = 0; i < T * W; ++i) {
    const double v = value[i / W * D + i % D];
    want[i] = v * double(float(g[i / D])), one[i] = v * g[i / W * S];
  }
  judge(at + "the gated value", ref::kOperator, largest(get(gated, T * W), want, D), "one stream's gate for all", largest(get(gated, T * W), one, D));
  const Floats normed = random(T * W), before = random(ref::TableInjection::kReach * W);
  const View history = put(q, before), streams = put(q, h);
  table.encode_taps(q, put(q, down(want)), put(q, normed), history, streams, n);
  q.sync();
  Doubles sum = up(down(want)), wrong = sum, kept = up(before), kept2 = kept;
  r.taps(sum, up(normed), kept), r.taps(wrong, up(normed), kept2, LayerFault::kConvUndilated);
  for (size_t i = 0; i < sum.size(); ++i) sum[i] += h[i], wrong[i] += h[i];
  judge(at + "the short convolution", ref::kOperator, largest(get(streams, T * W), sum, D), "its taps one token apart", largest(get(streams, T * W), wrong, D));
  check(ref::same_bits(get(history, before.size()), down(kept)), at + "the convolution's history: the last nine rows");
}

// The sparse attention's kernels for tokens pos .. pos + T - 1 of a session with random keys and values.
void attention(Queue& q, const Stage& stage, const ref::Sparse& r, const std::string& prefix, size_t pos, size_t T, const std::string& where) {
  const fn::SparseAttention a(q, *stage.weights, *stage.buffers, prefix, uint32_t(r.budget));
  const size_t H = r.H, KV = r.KV, K = ref::kHeadDim, I = ref::kIndexDim, IH = a.shape().IH, L = (IH + 1) * I, G = ref::kGroup;
  const uint32_t n = uint32_t(T), p = uint32_t(pos), cap = uint32_t(pos + T);
  const std::string at = where + ", " + std::to_string(T) + " at " + std::to_string(pos) + ", ";
  const fn::Rotation turn(q, cap);
  const fn::SparseScratch t(q, a.shape(), n, cap);
  const fn::SparseState s = a.state(q, cap);

  // Norms and rotation.
  const Floats qg = random(T * H * 2 * K), key = random(T * KV * K), iq = random(T * L);
  const auto turned = [&](const Floats& x, const Floats& w, size_t heads, size_t width, size_t ldh, size_t ld, bool rotates) {
    Doubles out = up(x);
    for (size_t i = 0; i < T * heads; ++i) {
      const size_t from = i / heads * ld + i % heads * ldh;
      Doubles row(out.begin() + long(from), out.begin() + long(from + width));
      ref::head_norm(w, row);
      if (rotates) ref::rotate(row.data(), pos + i / heads);
      std::copy(row.begin(), row.end(), out.begin() + long(from));
    }
    return out;
  };
  const View gq = put(q, qg), gk = put(q, key), gi = put(q, iq);
  a.encode_heads(q, gq, gk, gi, turn, p, n);
  q.sync();
  const Doubles query = turned(qg, r.q_norm, H, K, 2 * K, H * 2 * K, true), keys = turned(key, r.k_norm, KV, K, K, KV * K, true), index_q = turned(iq, r.iq_norm, IH, I, I, L, true);
  // A lone first token is turned by nothing: there the fault is the norm's weights left out.
  const bool turns = pos + T > 1;
  const Doubles wrong = turns ? turned(qg, r.q_norm, H, K, 2 * K, H * 2 * K, false) : turned(qg, Floats(K), H, K, 2 * K, H * 2 * K, true);
  judge(at + "the queries", ref::kOperator, largest(get(gq, qg.size()), query, K), turns ? "not turned" : "no norm weights", largest(get(gq, qg.size()), wrong, K));
  check(largest(get(gk, key.size()), keys, K) <= ref::kOperator, at + "the keys: " + sci(largest(get(gk, key.size()), keys, K)));
  check(largest(get(gi, iq.size()), index_q, I) <= ref::kOperator, at + "the index queries: " + sci(largest(get(gi, iq.size()), index_q, I)));

  // Index keys of the groups that fill up; the rest of the session's are random, or few and equal so that scores tie.
  ref::SparseState<double> past;
  past.k = up(random(pos * KV * K)), past.v = up(random((pos + T) * KV * K)), past.raw = up(random(pos * I));
  past.k.insert(past.k.end(), keys.begin(), keys.end());
  past.index = up(random(pos / G * I));
  for (size_t i = pos / G * G; i < pos; ++i) fill(s.tail.at(i % G * I * 4), down({past.raw.begin() + long(i * I), past.raw.begin() + long((i + 1) * I)}));
  for (size_t i = 0; i < T; ++i) past.raw.insert(past.raw.end(), iq.begin() + long(i * L + IH * I), iq.begin() + long((i + 1) * L));
  ref::SparseState<double> late = past, early = past;
  r.group_keys(past), r.group_keys(late, LayerFault::kGroupLastPosition), r.group_keys(early, LayerFault::kNormBeforeMean);
  a.encode_groups(q, put(q, iq), s, turn, p, n);
  q.sync();
  const size_t old = pos / G * I, fresh = past.index.size() - old;
  if (fresh) {
    const Floats got = get(s.index.at(old * 4), fresh);
    const auto part = [&](const Doubles& v) { return largest(got, {v.begin() + long(old), v.end()}, I); };
    judge(at + "the index keys of " + std::to_string(fresh / I) + " groups", ref::kOperator, part(past.index), "at a group's last position", part(late.index));
    check(part(early.index) > ref::kOperator, at + "the index keys, caught: the norm before the mean");
  }
  bool tail = true;
  for (size_t i = (pos + T) / G * G; i < pos + T; ++i) tail = tail && get(s.tail.at(i % G * I * 4), I) == down({past.raw.begin() + long(i * I), past.raw.begin() + long((i + 1) * I)});
  check(tail, at + "the unfinished group's raw keys");

  // The groups each token reads.
  fill(t.index_q, down(index_q));
  std::vector<std::vector<uint32_t>> picks(T);
  for (const bool ties : {true, false}) {
    ref::SparseState<double> k = past;
    if (ties)
      for (size_t i = 7 * I; i < k.index.size(); ++i) k.index[i] = k.index[i % (7 * I)];
    fill(s.index, down(k.index));
    a.encode_choose(q, s, t, p, n);
    q.sync();
    size_t bad = 0, dense = 0, rectified = 0, over = 0;
    for (size_t i = 0; i < T; ++i) {
      const Floats row = down({index_q.begin() + long(i * L), index_q.begin() + long(i * L + IH * I)});
      const Doubles row2 = up(row), index = up(down(k.index));
      picks[i] = r.choose(row2.data(), index, pos + i + 1);
      const Ids got = ids(t.chosen.at(i * r.budget * 4), picks[i].size());
      bad += got != picks[i], dense += got != r.choose(row2.data(), index, pos + i + 1, LayerFault::kDense);
      rectified += got != r.choose(row2.data(), index, pos + i + 1, LayerFault::kNoRelu), over += (pos + i + 1) / G > r.budget;
    }
    check(bad == 0, at + (ties ? "equal scores: " : "") + "the groups read, " + std::to_string(over) + " tokens past the budget: the reference's");
    if (over) check(dense == over, at + (ties ? "equal scores" : "the groups read") + ", caught: every group");
    // One group too many is often the same one with and without relu: this fault shows over many tokens.
    if (over >= 19) check(rectified > 0, at + (ties ? "equal scores" : "the groups read") + ", caught: scores without relu");
  }

  // The attention over them.
  fill(t.q, down(query)), fill(s.k, down(past.k)), fill(s.v, down(past.v));
  a.encode_attend(q, s, t, p, n);
  q.sync();
  const auto attended = [&](LayerFault f) {
    Doubles y(T * H * K);
    ref::parallel(T, [&](size_t i) { r.attend(&query[i * H * 2 * K], past, picks[i], pos + i + 1, &y[i * H * K], f); });
    return y;
  };
  const Floats got = get(t.y, T * H * K);
  judge(at + "the attention", ref::kOperator, largest(got, attended(LayerFault::kNone), K), "no output gate", largest(got, attended(LayerFault::kAttentionUngated), K));
  if (pos + T > G && (pos + T) % G) check(largest(got, attended(LayerFault::kNoTail), K) > ref::kOperator, at + "the attention, caught: the unfinished group not read");
}

struct Passed {
  std::map<uint32_t, Floats> streams;  // after a layer
  std::map<uint32_t, Ids> experts, groups;
};
// Called behind each layer of a pass, the GPU at rest: the layer, the pass's first token and their number, the streams.
using Look = std::function<void(uint32_t, size_t, size_t, View)>;
// Tokens through a range in chunks, keeping what each layer leaves. `carry` false starts each chunk on an empty state.
Passed run(Queue& q, const fn::LayerRange& range, const Floats& in, const Floats& rows, const std::vector<int64_t>& chunks, size_t W, size_t budget,
           const std::function<bool(uint32_t)>& keeps, bool carry = true, bool layers = true, const Look& look = {}) {
  Passed all;
  fn::RangeState state = range.state(q);
  size_t at = 0;
  const size_t R = range.table_width();
  for (const int64_t n : chunks) {
    if (!carry) state = range.state(q);
    const size_t T = size_t(n);
    const View h = put(q, Floats(in.begin() + long(at * W), in.begin() + long((at + T) * W)));
    const View table = R ? put(q, Floats(rows.begin() + long(at * R), rows.begin() + long((at + T) * R))) : View{};
    const auto after = [&](uint32_t i) {
      q.sync();
      const Ids e = ids(range.experts(), T * 10);
      all.experts[i].insert(all.experts[i].end(), e.begin(), e.end());
      if (!range.groups().empty()) {
        const Ids g = ids(range.groups(), T * budget);
        all.groups[i].insert(all.groups[i].end(), g.begin(), g.end());
      }
      if (look) look(i, at, T, h);
      if (!keeps(i)) return;
      const Floats part = get(h, T * W);
      all.streams[i].insert(all.streams[i].end(), part.begin(), part.end());
    };
    if (layers) {
      range.encode(q, h, table, state, uint32_t(T), after);
    } else {
      range.encode(q, h, table, state, uint32_t(T));
      q.sync();
      const Floats part = get(h, T * W);
      all.streams[0].insert(all.streams[0].end(), part.begin(), part.end());
    }
    at += T;
  }
  return all;
}
std::vector<int64_t> sorted(const Ids& experts) {
  std::vector<int64_t> v(experts.begin(), experts.end());
  for (size_t i = 0; i < v.size(); i += 10) std::sort(v.begin() + long(i), v.begin() + long(i) + 10);
  return v;
}

void small(Queue& q, const std::string& dir) {
  const ref::Tensors t(dir + "/tiny_layers.safetensors");
  const Stage stage(q, t, dir, kLayers);
  const uint32_t budget = uint32_t(t.ints("budget")[0]) / 4;
  const ref::Layer a(t, kLayers + "0.", budget * 4), b(t, kLayers + "1.", budget * 4);
  const size_t D = a.moe.D, W = 4 * D;
  const Floats in = t.floats("in.streams"), table = t.floats("in.table");
  const auto chunks = t.ints("chunks");

  const Floats x = t.floats("round4.x"), y = t.floats("round4.y");
  const View rounded = q.alloc(x.size() * 4);
  fn::encode_nvfp4_round(q, put(q, x), rounded, t.floats("round4.scale")[0], uint32_t(x.size() / D), uint32_t(D));
  q.sync();
  check(ref::same_bits(get(rounded, y.size()), y), "activations rounded to NVFP4: the values of the format's definition");
  routing(q, fn::MoeBlock(q, *stage.weights, *stage.buffers, a.moe.prefix));
  for (const size_t T : {1, 3, 19}) {
    const Floats h(in.begin() + long(5 * W), in.begin() + long((5 + T) * W));
    experts(q, stage, b.moe, down(b.before_experts.mixed(up(h))), "small experts");
    injection(q, stage, *a.table, kLayers + "0.ple.", T, "small table injection");
  }
  // Below, at and above the budget of 8 groups; a pass that starts inside a group; more rows than one step takes.
  const std::pair<size_t, size_t> passes[] = {{0, 1}, {0, 19}, {3, 1}, {30, 9}, {35, 1}, {61, 1}, {61, 19}, {130, 70}};
  for (const auto& [pos, T] : passes) attention(q, stage, *b.sparse, kLayers + "1.self_attn.", pos, T, "small sparse attention");

  const fn::LayerRange range(q, *stage.weights, *stage.buffers, kRoot, 0, 2, 37, 60, budget);
  const auto all = [](uint32_t) { return true; };
  const Passed got = run(q, range, in, table, chunks, W, budget, all), fresh = run(q, range, in, table, chunks, W, budget, all, false);
  for (uint32_t i = 0; i < 2; ++i) {
    const std::string n = std::to_string(i);
    const Floats want = t.floats("out.streams." + n);
    judge("small layer " + n + ", prefill and decode, against the published code", ref::kStreams, ref::worst(got.streams.at(i), want, D), "the state not carried",
          ref::worst(fresh.streams.at(i), want, D));
    check(sorted(got.experts.at(i)) == t.ints("out.experts." + n), "small layer " + n + ", the experts of 60 tokens");
  }
  const auto g = t.ints("out.groups.1");
  size_t bad = 0;
  for (size_t i = 0; i < 60 * budget; ++i) bad += g[i] >= 0 && int64_t(got.groups.at(1)[i]) != g[i];
  check(bad == 0, "small layer 1, the key groups of 60 tokens");
  const Passed whole = run(q, range, in, table, chunks, W, budget, all, true, false);
  check(ref::same_bits(whole.streams.at(0), got.streams.at(1)), "small layers, handed to the GPU layer by layer: the same bits");
  const Passed bare = run(q, range, in, Floats(table.size()), chunks, W, budget, all);
  check(ref::worst(bare.streams.at(0), t.floats("out.streams.0"), D) > ref::kStreams, "small layer 0, caught: empty table rows");

  fn::RangeState state = range.state(q);
  const View h = q.alloc(38 * W * 4), rows = q.alloc(38 * D * 4), row = q.alloc(D * 4);
  const auto refuse = [&](const std::string& what, const auto& call) { refused_untouched<std::length_error>(q, what, {h, rows, row, state.layers[1].sparse.k}, call); };
  refuse("more tokens than a pass takes", [&] { range.encode(q, h, rows, state, 38); });
  refuse("streams of fewer tokens", [&] { range.encode(q, h.at(2 * W * 4), rows, state, 37); });
  refuse("table rows of fewer tokens", [&] { range.encode(q, h, rows.at(2 * D * 4), state, 37); });
  state.pos = 60;
  refuse("a token past the session's end", [&] { range.encode(q, h, rows, state, 1); });
  const fn::LayerRange other(q, *stage.weights, *stage.buffers, kRoot, 0, 2, 1, 8, budget);
  fn::RangeState theirs = other.state(q);
  refuse("another range's state", [&] { range.encode(q, h, rows, theirs, 1); });
  // A later layer's state is judged before the first layer moves on.
  state.pos = 0;
  View& index = state.layers[1].sparse.index;
  const View right = index;
  index = q.alloc(16);
  refuse("a later layer's state that is too small", [&] { range.encode(q, h, rows, state, 1); });
  index = right;
  // A pass that breaks off has moved some layers on: its state is refused from then on.
  fn::RangeState broken = range.state(q);
  refused<std::runtime_error>("a pass that breaks off", [&] { range.encode(q, h, rows, broken, 1, [](uint32_t) { throw std::runtime_error("stop"); }); });
  q.sync();
  refuse("the state it leaves", [&] { range.encode(q, h, rows, broken, 1); });
  // The table's injection with one tensor left out is no layer without an injection.
  const auto without = [&](const std::string& part) {
    const Stage less(q, t, dir, [&](const std::string& name) { return name.starts_with(kLayers) && name.find(part) == std::string::npos; });
    fn::LayerRange(q, *less.weights, *less.buffers, kRoot, 0, 2, 1, 8, budget);
  };
  for (const char* part : {"key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"})
    refused<std::runtime_error>(std::string("the injection without its ") + part, [&] { without(std::string(".ple.") + part + "."); });
  without(".ple.");
  // Scratch rows and state made for a smaller shape, or a shorter session.
  const fn::MoeBlock moe(q, *stage.weights, *stage.buffers, a.moe.prefix);
  fn::MoeShape half = moe.shape();
  half.M /= 2;
  const fn::MoeScratch narrow(q, half, 1);
  refuse("the experts' scratch of a narrower layer", [&] { moe.encode(q, rows, row, narrow, 1); });
  const fn::TableInjection inject(q, *stage.weights, *stage.buffers, kLayers + "0.ple.");
  fn::Shape two = inject.shape();
  two.S = 2;
  const fn::TableInjection::Scratch few(q, two, 1);
  const View history = inject.history(q);
  refuse("the injection's scratch of fewer streams", [&] { inject.encode(q, h, rows, history, few, 1); });
  const fn::SparseAttention sparse(q, *stage.weights, *stage.buffers, kLayers + "1.self_attn.", budget);
  const fn::Rotation turn(q, 40);
  const fn::SparseScratch brief(q, sparse.shape(), 1, 8);
  fn::SparseState past = sparse.state(q, 40);
  refuse("the attention's scratch of a shorter session", [&] { sparse.encode(q, rows, row, past, turn, brief, 38, 1); });
  const fn::SparseScratch enough(q, sparse.shape(), 1, 60);
  past.capacity = 60;
  refuse("a session's keys for fewer tokens than it says", [&] { sparse.encode(q, rows, row, past, turn, enough, 38, 1); });
}

// What a range's layers did with every token of a file of double_layers.py, measured pass by pass (a Look).
class Compared {
 public:
  Compared(const fn::LayerRange& range, const ref::Tensors& f, uint32_t first, uint32_t last, size_t budget)
      : layers(last - first), range_(range), f_(f), first_(first), budget_(budget) {
    if (f.all().contains("unrounded"))
      for (uint32_t i = first; i < last; ++i) {  // at() throws: ties need the reference's values
        f.at("all.router." + std::to_string(i));
        if (f.all().contains("all.groups." + std::to_string(i))) f.at("all.scores." + std::to_string(i));
      }
  }
  void operator()(uint32_t i, size_t at, size_t T, View h) {
    const std::string n = std::to_string(i);
    ref::LayerResult& r = layers.at(i - first_);
    if (r.off.size() != at) throw std::runtime_error("layer " + n + ": its tokens are not measured in order");
    const Floats got = get(h, T * W), want = part<float>("all.streams." + n, at * W, T * W);
    r.strange += size_t(std::count_if(got.begin(), got.end(), [](float v) { return !std::isfinite(v); }));
    const auto ten = part<int64_t>("all.experts." + n, at * 10, T * 10);
    const Ids chosen = ids(range_.experts(), T * 10);
    const auto shares = [&](const std::string& name) {  // of each of the T tokens; none in a file with the rounding
      std::vector<Floats> v(T);
      const size_t N = f_.all().contains(name) ? size_t(f_.at(name).shape[1]) : 0;
      for (size_t k = 0; N && k < T; ++k) v[k] = part<float>(name, (at + k) * N, N);
      return v;
    };
    const auto router = shares("all.router." + n);
    for (size_t k = 0; k < T; ++k) {
      r.off.push_back(ref::worst(Floats(got.begin() + long(k * W), got.begin() + long((k + 1) * W)), Floats(want.begin() + long(k * W), want.begin() + long((k + 1) * W)), D));
      std::vector<int64_t> mine(chosen.begin() + long(k * 10), chosen.begin() + long(k * 10 + 10));
      std::sort(mine.begin(), mine.end());
      if (const auto o = ref::other(at + k, "expert", mine, {ten.begin() + long(k * 10), ten.begin() + long(k * 10 + 10)}, router[k])) r.others.push_back(*o);
    }
    if (!f_.all().contains("all.groups." + n)) return;
    const auto g = part<int64_t>("all.groups." + n, at * budget_, T * budget_);
    const auto scores = shares("all.scores." + n);
    const Ids read = ids(range_.groups(), T * budget_);
    for (size_t k = 0; k < T; ++k) {
      const size_t whole = (at + k + 1) / 4, n_mine = std::min(budget_, whole);
      std::vector<int64_t> want_g(g.begin() + long(k * budget_), g.begin() + long((k + 1) * budget_)), mine(read.begin() + long(k * budget_), read.begin() + long(k * budget_ + n_mine));
      std::erase(want_g, -1);
      std::sort(mine.begin(), mine.end());
      if (const auto o = ref::other(at + k, "group", mine, want_g, scores[k])) r.others.push_back(*o);
    }
    std::stable_sort(r.others.begin(), r.others.end(), [](const auto& a, const auto& b) { return a.token < b.token; });
  }
  std::vector<ref::LayerResult> layers;

 private:
  static constexpr size_t D = 2560, W = 4 * D;
  template <class V>
  std::vector<V> part(const std::string& name, size_t from, size_t n) const {
    const auto b = f_.raw(name, from * sizeof(V), n * sizeof(V));
    std::vector<V> v(n);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  }
  const fn::LayerRange& range_;
  const ref::Tensors& f_;
  uint32_t first_;
  size_t budget_;
};
std::string join(const std::vector<std::string>& why) {
  std::string s;
  for (size_t i = 0; i < std::min<size_t>(why.size(), 4); ++i) s += "; " + why[i];
  return why.size() > 4 ? s + "; and " + std::to_string(why.size() - 4) + " more" : s;
}

// Single layers of the checkpoint from given streams, every token, against the published code in float64. A float32 sum
// can round an activation the other way, a whole coarse step, so some tokens leave the bound; more of them than the
// published code's own float32 run has (`over`) is an error. Without that rounding flash_next_range_rule.hpp judges them.
void alone(Queue& q, const Stage& stage, const ref::Tensors& t, const ref::Tensors& f, uint32_t first, uint32_t last, const Floats& start, const Floats& table, const std::vector<int64_t>& chunks) {
  const size_t D = 2560, W = 4 * D, budget = 512;
  for (uint32_t i = first; i < last; ++i) {
    const std::string n = std::to_string(i);
    const bool rounded = f.all().contains("over." + n);
    const Floats in = rounded ? f.floats("in.streams." + n) : i == first ? start : f.floats("all.streams." + std::to_string(i - 1));
    const size_t T = in.size() / W;
    const fn::LayerRange layer(q, *stage.weights, *stage.buffers, kRoot, i, i + 1, budget, uint32_t(T));
    const auto measure = [&](bool carry) {
      Compared c(layer, f, i, i + 1, budget);
      run(q, layer, in, table, chunks, W, budget, [](uint32_t) { return false; }, carry, true, std::ref(c));
      if (c.layers[0].off.size() != T) throw std::runtime_error("layer " + n + ": " + std::to_string(c.layers[0].off.size()) + " of " + std::to_string(T) + " tokens compared");
      return c.layers[0];
    };
    const auto half = [&](const ref::LayerResult& r, bool say) {
      std::vector<double> off = r.off;
      std::sort(off.begin(), off.end());
      if (say) std::printf("     layer %u alone: a tenth of the tokens within %.1e, half %.1e, nine tenths %.1e, all %.1e\n", i, off[T / 10], off[T / 2], off[T * 9 / 10], off[T - 1]);
      return off[T / 2];
    };
    const ref::LayerResult r = measure(true);
    const std::string found = "layer " + n + " alone, of " + std::to_string(T) + " tokens " + std::to_string(r.outside()) + " outside the bound, " + std::to_string(r.tokens("expert")) +
                              " with another expert, " + std::to_string(r.tokens("group")) + " with other key groups, " + std::to_string(r.strange) + " values not finite";
    if (rounded) {
      const auto over = f.ints("over." + n);
      check(!r.strange && r.outside() <= size_t(over[0]) && r.tokens("expert") <= size_t(over[1]) && r.tokens("group") <= size_t(over[2]),
            found + "; allowed " + std::to_string(over[0]) + ", " + std::to_string(over[1]) + ", " + std::to_string(over[2]) + ", 0");
    } else {
      const auto why = ref::wrong_alone(r);
      check(why.empty(), found + join(why));
      for (const auto& o : r.others) std::printf("     layer %u alone, another choice: %s, bound %.1e; the token is off by %.1e\n", i, o.text().c_str(), ref::kTie, r.off[o.token]);
    }
    // Not by its count: rounding alone puts nine tenths of layer 1's tokens outside the bound.
    judge("layer " + n + " alone, the median token", rounded ? 2 * f.floats("half." + n)[0] : ref::kStreams, half(r, true), "the state not carried", half(measure(false), false));
  }
}

// The layers one after the other, from the first one's streams, every token behind every layer (judge_chain); then the rows
// that a pass without a stop behind each layer returns, held to the same rule in the place of the last layer's. Returns
// those rows. Each fault leaves the single layers as they are.
Floats chain(Queue& q, const Stage& stage, const ref::Tensors& f, uint32_t first, uint32_t last, const Floats& in, const Floats& table, const std::vector<int64_t>& chunks) {
  const size_t D = 2560, W = 4 * D, budget = 512;
  const uint32_t T = uint32_t(in.size() / W);
  const std::string at = "layers " + std::to_string(first) + " to " + std::to_string(last - 1) + " in a chain, ";
  const fn::LayerRange range(q, *stage.weights, *stage.buffers, kRoot, first, last, 512, T);
  const auto none = [](uint32_t) { return false; };
  const auto measure = [&](bool carry, uint32_t grown) {
    Compared c(range, f, first, last, budget);
    run(q, range, in, table, chunks, W, budget, none, carry, true, [&](uint32_t i, size_t from, size_t n, View h) {
      c(i, from, n, h);
      for (size_t k = 0; i == grown && k < n * W; ++k) h.host<float>()[k] *= 1.01f;
    });
    return c.layers;
  };
  const auto layers = measure(true, last);
  const auto right = [&](const ref::ChainResult& r) { return r.why.empty() && layers[0].off.size() == T; };
  const auto say = [&](const ref::ChainResult& r) {
    return std::to_string(r.before) + " of " + std::to_string(T) + " tokens before the first other choice, after the last layer within " + sci(r.worst) + ", bound " + sci(ref::kStreams) + join(r.why);
  };
  const ref::ChainResult r = ref::judge_chain(layers, first);
  check(right(r), at + say(r));
  for (const auto& [i, o] : r.ends) std::printf("     layer %zu in the chain, another choice ends those tokens: %s, bound %.1e\n", i, o.text().c_str(), ref::kTie);
  for (size_t i = 0; i < layers.size(); ++i) std::printf("     layer %zu in the chain: %zu tokens outside the bound, %zu other choices\n", first + i, layers[i].outside(), layers[i].others.size());

  const Floats want = f.floats("all.streams." + std::to_string(last - 1));
  const auto delivered = [&](const Floats& rows) {
    if (rows.size() != T * W) throw std::runtime_error(at + "it returns " + std::to_string(rows.size() / W) + " of " + std::to_string(T) + " rows");
    auto seen = layers;
    seen.back().strange = size_t(std::count_if(rows.begin(), rows.end(), [](float v) { return !std::isfinite(v); }));
    for (size_t k = 0; k < T; ++k) {
      const long a = long(k * W), b = long((k + 1) * W);
      seen.back().off[k] = ref::worst(Floats(rows.begin() + a, rows.begin() + b), Floats(want.begin() + a, want.begin() + b), D);
    }
    return ref::judge_chain(seen, first);
  };
  const Floats rows = run(q, range, in, table, chunks, W, budget, none, true, false).streams.at(0);
  const ref::ChainResult d = delivered(rows);
  check(right(d), at + "the rows it returns: " + say(d));

  const auto caught = [&](const char* fault, const ref::ChainResult& b) { check(!right(b), at + "caught: " + fault + (b.why.empty() ? "" : " (" + b.why[0] + ")")); };
  Floats grown = rows;
  for (float& v : grown) v *= 1.01f;
  caught("1 % too much in every row it returns", delivered(grown));
  caught("1 % too much between two layers", ref::judge_chain(measure(true, (first + last) / 2), first));
  caught("the state not carried", ref::judge_chain(measure(false, last), first));
  return rows;
}

void real(Queue& q, const std::string& dir, const std::string& file) {
  const ref::Tensors t(dir), f(file);
  uint32_t first = 48, last = 0;
  for (const auto& [name, _] : f.all())
    if (name.starts_with("out.experts.") || name.starts_with("all.experts.")) first = std::min(first, uint32_t(std::stoul(name.substr(12)))), last = std::max(last, uint32_t(std::stoul(name.substr(12))) + 1);
  const auto ours = [&](const std::string& name) {
    if (name.find(".ngram_embedding.") != std::string::npos || name.starts_with("mtp.")) return false;  // table_rows.safetensors has its rows
    if (name.starts_with(kLayers)) {
      const uint32_t i = uint32_t(std::stoul(name.substr(kLayers.size())));
      return i >= first && i < last;
    }
    return last == 48 && (name == "lm_head.weight" || name.starts_with(kRoot + "hyper_connection_mixer."));
  };
  if (first >= last) throw std::runtime_error(file + " has no layer to compare");
  const Stage stage(q, t, dir, ours);
  const size_t D = 2560, W = 4 * D;
  const auto ids64 = f.ints("tokens"), chunks = f.ints("chunks");
  Floats in, table;
  if (first == 0) {
    for (const int64_t id : ids64) {
      const auto e = t.raw(kRoot + "embed_tokens.weight", uint64_t(id) * D * 2, D * 2);
      for (size_t i = 0; i < W; ++i) {
        const uint32_t u = uint32_t(e[2 * (i % D)] | e[2 * (i % D) + 1] << 8) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        in.push_back(v);
      }
    }
    const ref::Tensors r(dir + "/table_rows.safetensors");
    const auto codes = r.raw("codes"), scales = r.raw("scales");
    const uint32_t rows = uint32_t(codes.size() / 80);
    const View w = q.alloc(codes.size()), s = q.alloc(scales.size()), out = q.alloc(size_t(rows) * 160 * 4);
    std::memcpy(w.host<uint8_t>(), codes.data(), codes.size()), std::memcpy(s.host<uint8_t>(), scales.data(), scales.size());
    fn::encode_table_rows(q, w, s, r.floats("scale")[0], rows, 160, out);
    q.sync();
    table = get(out, size_t(rows) * 160);
  } else {
    in = ref::Tensors(dir + "/streams.safetensors").floats("streams");
  }
  // The kernels on real weights: a layer's experts, the table's injection, and sparse attention at the published budget
  // of 512 groups, below it, across it and above it.
  const bool unrounded = f.all().contains("unrounded");  // kernels built without their rounding: only the streams count
  for (uint32_t i = first; !unrounded && i < std::min(last, first + 4); ++i) {
    const ref::Layer l(t, kLayers + std::to_string(i) + ".");
    const std::string where = "layer " + std::to_string(i);
    for (const size_t T : {1, 19}) {
      if (i == first || l.sparse) experts(q, stage, l.moe, down(l.before_experts.mixed(up(Floats(in.begin() + long(700 * W), in.begin() + long((700 + T) * W))))), where + "'s experts");
      if (l.table) injection(q, stage, *l.table, kLayers + std::to_string(i) + ".ple.", T, where + "'s table injection");
    }
    const std::pair<size_t, size_t> passes[] = {{0, 19}, {2045, 9}, {2599, 1}, {2500, 19}};
    if (l.sparse)
      for (const auto& [pos, T] : passes) attention(q, stage, *l.sparse, kLayers + std::to_string(i) + ".self_attn.", pos, T, where + "'s sparse attention");
  }

  alone(q, stage, t, f, first, last, in, table, chunks);
  if (!unrounded) return;
  const Floats streams = chain(q, stage, f, first, last, in, table, chunks);
  // The tokens behind a tie have no bound of their own: six of them may be as far off as the published code's float32 run gets.
  const auto pinned = f.ints("rows");
  const std::string at = "layers " + std::to_string(first) + " to " + std::to_string(last - 1);
  const auto pin = [&](const Floats& v, size_t width) {
    Floats r;
    for (const int64_t p : pinned) r.insert(r.end(), v.begin() + long(size_t(p) * width), v.begin() + long(size_t(p + 1) * width));
    return r;
  };
  const Floats worst = f.floats("worst"), end = pin(f.floats("all.streams." + std::to_string(last - 1)), W);
  const double bound = std::max<double>(ref::kStreams, *std::max_element(worst.begin(), worst.end()));
  const double err = ref::worst(pin(streams, W), end, D);
  check(err <= bound, at + " in a chain, six tokens' streams: " + sci(err) + ", bound " + sci(bound));
  if (last == 48) {
    const fn::Head head(q, *stage.weights, *stage.buffers, kRoot + "hyper_connection_mixer.", "lm_head.weight", uint32_t(pinned.size()));
    const View logits = q.alloc(pinned.size() * head.vocabulary() * 4);
    head.encode(q, put(q, pin(streams, W)), logits, uint32_t(pinned.size()));
    q.sync();
    const auto top = f.ints("out.logits.ids");
    const Floats values = f.floats("out.logits.values");
    const size_t k = top.size() / pinned.size();
    const double allowed = f.floats("out.logits.bound")[0];
    size_t first_ones = 0, strange = 0;
    for (size_t p = 0; p < pinned.size(); ++p) {
      const float* row = logits.host<float>() + p * head.vocabulary();
      first_ones += std::max_element(row, row + head.vocabulary()) - row == top[p * k];
      strange += size_t(std::count_if(row, row + head.vocabulary(), [](float v) { return !std::isfinite(v); }));
    }
    const auto off = [&](double times) {
      double worst = 0;
      for (size_t p = 0; p < pinned.size(); ++p)
        for (size_t i = 0; i < k; ++i)
          worst = std::max(worst, std::fabs(times * double(logits.host<float>()[p * head.vocabulary() + size_t(top[p * k + i])]) - double(values[p * k + i])) / std::fabs(double(values[p * k])));
      return worst;
    };
    check(first_ones == pinned.size() && strange == 0, "the logits: the same first token in " + std::to_string(first_ones) + " rows, " + std::to_string(strange) + " values not finite");
    judge("the 64 largest logits", allowed, strange ? INFINITY : off(1), "half of each", off(0.5));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) return std::fprintf(stderr, "usage: %s FIXTURES [CHECKPOINT RANGE]\n", argv[0]), 2;
  @autoreleasepool {
    try {
      Queue q;
      q.open();
      if (argc == 2) small(q, argv[1]);
      else real(q, argv[2], argv[3]);
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
