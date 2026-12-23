#include "backend/metal/flash_next_sparse.hpp"

#include <cmath>

#include "backend/metal/args.hpp"
#include "backend/metal/flash_next_encode.hpp"

namespace ragon::metal::flash_next {

namespace {

struct SparseArgs {  // kernels.metal's, field for field
  uint32_t H, KV, IH, budget, pos, T, first;
};
constexpr uint32_t kHead = SparseShape::kHead, kIndex = SparseShape::kIndex, kGroup = SparseShape::kGroup;

SparseArgs args(const SparseShape& s, uint32_t pos, uint32_t T, uint32_t first = 0) { return {s.H, s.KV, s.IH, s.budget, pos, T, first}; }

// The most tokens that a token before `n` reads.
uint32_t most(const SparseShape& s, uint32_t n) { return std::min(n, s.budget * kGroup + kGroup - 1); }

std::array<Width<SparseScratch>, 5> widths(const SparseShape& s) {
  using t = SparseScratch;
  return {{{&t::rounded, std::max(s.D, s.H * kHead)}, {&t::q, size_t(s.H) * 2 * kHead}, {&t::index_q, (s.IH + 1) * kIndex},
           {&t::chosen, s.budget}, {&t::y, size_t(s.H) * kHead}}};
}
// Those of the kStep tokens at a time, when the session holds up to `tokens`.
std::array<Width<SparseScratch>, 2> step_widths(const SparseShape& s, uint32_t tokens) {
  return {{{&SparseScratch::score, tokens / kGroup + 1}, {&SparseScratch::match, size_t(s.H) * most(s, tokens)}}};
}

// Norm and rotation of `heads` rows of `width` values a token, `ld` values apart from token to token, in place.
void encode_turned(Queue& q, View x, View w, uint32_t heads, uint32_t width, uint32_t ldh, uint32_t ld, const Rotation& turn, uint32_t pos, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "rmsnorm_rows", {x, w, x, x});
  bind_args(e, 4, NormArgs{width, heads, ld, ldh, ld, ldh, 1e-6f, 0, 1, 0, 0});
  [e setBuffer:x.buf offset:x.off atIndex:5];
  groups(q, e, size_t(T) * heads);
  e = start(q, "rope_rows", {x, turn.cs, turn.sn});
  bind_args(e, 3, RopeArgs{heads, ld, ldh, SparseShape::kPairs, pos});
  [e setBuffer:turn.cs.buf offset:turn.cs.off atIndex:4];  // a draft tree's rows, which this form does not read
  threads(q, e, MTLSizeMake(SparseShape::kPairs, size_t(T) * heads, 1));
}

}  // namespace

Rotation::Rotation(Queue& q, uint32_t capacity) : cs(q.alloc(size_t(capacity) * SparseShape::kPairs * 4)), sn(q.alloc(size_t(capacity) * SparseShape::kPairs * 4)) {
  for (uint32_t i = 0; i < SparseShape::kPairs; ++i) {
    const float step = 1.0f / std::pow(1e7f, float(2 * i) / 64.0f);  // the angles in f32, as the model's own code has them
    for (uint32_t p = 0; p < capacity; ++p) {
      const float angle = float(p) * step;
      cs.host<float>()[size_t(p) * SparseShape::kPairs + i] = std::cos(angle), sn.host<float>()[size_t(p) * SparseShape::kPairs + i] = std::sin(angle);
    }
  }
}

SparseScratch::SparseScratch(Queue& dev, const SparseShape& s, uint32_t rows, uint32_t capacity) {
  make(dev, *this, widths(s), rows), make(dev, *this, step_widths(s, capacity), std::min(rows, kStep));
}

SparseAttention::SparseAttention(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& attn, uint32_t budget) {
  SparseShape& s = shape_;
  s.D = dimension(w, attn + "o_proj.weight", 0), s.budget = budget;
  s.H = dimension(w, attn + "o_proj.weight", 1) / kHead, s.KV = dimension(w, attn + "k_proj.weight", 0) / kHead;
  const uint32_t rows = dimension(w, attn + "indexer.index_qk_proj.weight", 0);
  s.IH = std::max(rows / kIndex, 1u) - 1;
  if (!s.KV || !s.IH || !budget || s.D % 32 || s.H % s.KV || !s.H || s.H / s.KV > 16 ||
      s.D > kMxfp8Width || s.H * kHead > kMxfp8Width)
    throw std::runtime_error(attn + ": not a shape the sparse attention's kernels read");
  const auto mx = [&](const char* name, uint32_t N, uint32_t K) { return mxfp8(w, buffers, attn + name, N, K); };
  q_ = mx("q_proj.weight", s.H * 2 * kHead, s.D), k_ = mx("k_proj.weight", s.KV * kHead, s.D), v_ = mx("v_proj.weight", s.KV * kHead, s.D);
  o_ = mx("o_proj.weight", s.D, s.H * kHead), index_ = mx("indexer.index_qk_proj.weight", (s.IH + 1) * kIndex, s.D);
  q_norm_ = vector(q, w, attn + "q_norm.weight", {kHead}), k_norm_ = vector(q, w, attn + "k_norm.weight", {kHead});
  index_q_norm_ = vector(q, w, attn + "indexer.q_layernorm.weight", {kIndex}), index_k_norm_ = vector(q, w, attn + "indexer.k_layernorm.weight", {kIndex});
}

SparseState SparseAttention::state(Queue& q, uint32_t capacity) const {
  const size_t row = size_t(shape_.KV) * kHead * 4;
  return {capacity, q.alloc(capacity * row), q.alloc(capacity * row), q.alloc(size_t(capacity / kGroup + 1) * kIndex * 4), q.alloc(size_t(kGroup) * kIndex * 4)};
}

void SparseAttention::check(const SparseState& state, uint32_t pos, uint32_t T) const {
  if (T > state.capacity || pos > state.capacity - T) throw std::length_error("the session is full: its keys are for " + std::to_string(state.capacity) + " tokens");
  const uint64_t row = uint64_t(shape_.KV) * kHead * 4;
  need(state.k, state.capacity * row, "the session's keys"), need(state.v, state.capacity * row, "the session's values");
  need(state.index, uint64_t(state.capacity / kGroup) * kIndex * 4, "the session's index keys");
  need(state.tail, uint64_t(kGroup) * kIndex * 4, "the unfinished group's keys");
}

void SparseAttention::encode(Queue& q, View x, View out, const SparseState& state, const Rotation& turn, const SparseScratch& t, uint32_t pos, uint32_t T) const {
  const SparseShape& s = shape_;
  check(state, pos, T);
  fits(t, widths(s), T), fits(t, step_widths(s, pos + T), std::min(T, SparseScratch::kStep));
  for (const View& v : {turn.cs, turn.sn}) need(v, uint64_t(pos + T) * SparseShape::kPairs * 4, "the rotation's table");
  need(x, uint64_t(T) * s.D * 4, "the attention's input");
  need(out, uint64_t(T) * s.D * 4, "the attention's output");
  const size_t at = size_t(pos) * s.KV * kHead * 4;
  encode_round(q, x, t.rounded, T, s.D);
  encode_mxfp8(q, q_, t.rounded, t.q, T);
  encode_mxfp8(q, k_, t.rounded, state.k.at(at), T);
  encode_mxfp8(q, v_, t.rounded, state.v.at(at), T);
  encode_mxfp8(q, index_, t.rounded, t.index_q, T);
  encode_heads(q, t.q, state.k.at(at), t.index_q, turn, pos, T);
  encode_groups(q, t.index_q, state, turn, pos, T);
  encode_choose(q, state, t, pos, T);
  encode_attend(q, state, t, pos, T);
  encode_round(q, t.y, t.rounded, T, s.H * kHead);
  encode_mxfp8(q, o_, t.rounded, out, T);
}

void SparseAttention::encode_heads(Queue& q, View qg, View k, View index_q, const Rotation& turn, uint32_t pos, uint32_t T) const {
  const SparseShape& s = shape_;
  encode_turned(q, qg, q_norm_, s.H, kHead, 2 * kHead, s.H * 2 * kHead, turn, pos, T);
  encode_turned(q, k, k_norm_, s.KV, kHead, kHead, s.KV * kHead, turn, pos, T);
  encode_turned(q, index_q, index_q_norm_, s.IH, kIndex, kIndex, (s.IH + 1) * kIndex, turn, pos, T);
}

void SparseAttention::encode_groups(Queue& q, View index_q, const SparseState& state, const Rotation& turn, uint32_t pos, uint32_t T) const {
  const uint32_t whole = (pos + T) / kGroup;
  if (const uint32_t n = whole - pos / kGroup) {
    id<MTLComputeCommandEncoder> e = start(q, "sparse_group_keys", {index_q, state.tail, index_k_norm_, turn.cs, turn.sn, state.index});
    bind_args(e, 6, args(shape_, pos, T));
    [q.pre(e) dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
  const uint32_t from = std::max(pos, whole * kGroup) - pos;
  if (from == T) return;
  id<MTLComputeCommandEncoder> e = start(q, "sparse_tail", {index_q, state.tail});
  bind_args(e, 2, args(shape_, pos, T, from));
  threads(q, e, MTLSizeMake(kIndex, T - from, 1));
}

void SparseAttention::encode_choose(Queue& q, const SparseState& state, const SparseScratch& t, uint32_t pos, uint32_t T) const {
  for (uint32_t first = 0; first < T; first += SparseScratch::kStep) {
    const uint32_t rows = std::min(T - first, SparseScratch::kStep), ld = std::max((pos + first + rows) / kGroup, 1u);
    const SparseArgs a = args(shape_, pos, T, first);
    if (ld > shape_.budget) {
      id<MTLComputeCommandEncoder> e = start(q, "sparse_score", {t.index_q, state.index, t.score});
      bind_args(e, 3, a);
      threads(q, e, MTLSizeMake(ld, rows, 1));
    }
    id<MTLComputeCommandEncoder> e = start(q, "sparse_choose", {t.score, t.chosen});
    bind_args(e, 2, a), bind_args(e, 3, ld);
    groups(q, e, rows);
  }
}

void SparseAttention::encode_attend(Queue& q, const SparseState& state, const SparseScratch& t, uint32_t pos, uint32_t T) const {
  for (uint32_t first = 0; first < T; first += SparseScratch::kStep) {
    const uint32_t rows = std::min(T - first, SparseScratch::kStep), ld = most(shape_, pos + first + rows);
    const SparseArgs a = args(shape_, pos, T, first);
    id<MTLComputeCommandEncoder> e = start(q, "sparse_match", {t.q, state.k, t.chosen, t.match});
    bind_args(e, 4, a);
    threads(q, e, MTLSizeMake(ld, shape_.KV, rows));
    e = start(q, "sparse_read", {t.match, state.v, t.chosen, t.q, t.y});
    bind_args(e, 5, a), bind_args(e, 6, ld);
    [q.pre(e) dispatchThreadgroups:MTLSizeMake(shape_.KV, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

}  // namespace ragon::metal::flash_next
