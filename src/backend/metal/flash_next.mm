#include "backend/metal/flash_next.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "backend/metal/args.hpp"
#include "backend/metal/flash_next_encode.hpp"

namespace ragon::metal::flash_next {

namespace {

constexpr float kEps = 1e-6f;

// The scratch views and the f32 values a token each holds; none of the DeltaNet's for a shape without one.
std::array<Width<Scratch>, 12> widths(const Shape& s) {
  using t = Scratch;
  return {{{&t::normed, size_t(s.S) * s.D}, {&t::up, size_t(s.S) * s.D}, {&t::low, s.L}, {&t::inject, s.S},
           {&t::mixed, s.D}, {&t::out, s.D}, {&t::x, s.conv()}, {&t::z, s.values()}, {&t::y, s.values()},
           {&t::a, s.Hv}, {&t::b, s.Hv}, {&t::rounded, std::max(s.D, s.values())}}};
}

}  // namespace

Scratch::Scratch(Queue& q, const Shape& s, uint32_t rows) { make(q, *this, widths(s), rows); }

GatedResidual::GatedResidual(const StageWeights& w, const MetalStageBuffers& buffers, const std::string& prefix, bool injects) {
  Shape& s = shape_;
  const uint32_t token = dimension(w, prefix + "hc_norm.weight", 0);
  s.S = kStreams, s.D = token / s.S, s.L = dimension(w, prefix + "input_mix_weight_down.weight", 0);
  if (token % s.S || s.L % 8 || s.D % 32) throw std::runtime_error(prefix + ": not a shape the mixing kernels read");
  norm_ = buffers.view(tensor(w, prefix + "hc_norm.weight", "F32", {token}));
  down_ = bf16(w, buffers, prefix + "input_mix_weight_down.weight", s.L, token);
  up_ = bf16(w, buffers, prefix + "input_mix_weight_up.weight", token, s.L);
  if (injects) inject_ = bf16(w, buffers, prefix + "block_inject_weight.weight", s.S, token);
}

void GatedResidual::mix(Queue& q, View h, const Scratch& t, uint32_t T) const {
  const Shape& s = shape_;
  fits(t, widths(s), T);
  need(h, uint64_t(T) * s.S * s.D * 4, "the streams' buffer");
  const float per_stream = 1.0f / float(s.S);  // both gates read their products divided by the stream count
  encode_stream_norm(q, s, norm_, h, t.normed, T);
  if (inject_.N) encode_bf16(q, inject_, t.normed, t.inject, T, per_stream);
  encode_bf16(q, down_, t.normed, t.low, T, per_stream);
  encode_silu(q, t.low, T * s.L);
  encode_bf16(q, up_, t.low, t.up, T, 1);
  encode_stream_mean(q, s, t.up, t.normed, t.mixed, T);
}

void GatedResidual::inject(Queue& q, View out, View h, const Scratch& t, uint32_t T) const {
  encode_stream_inject(q, shape_, t.inject, out, h, T);
}

DeltaNetBlock::DeltaNetBlock(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& layer)
    : residual_(w, buffers, layer + "attn_hyper_connection.") {
  const std::string d = layer + "linear_attn.";
  Shape& s = shape_;
  s = residual_.shape(), s.Hv = dimension(w, d + "A_log", 0), s.Dv = dimension(w, d + "norm.weight", 0);
  const uint32_t C = dimension(w, d + "in_proj_qkv.weight", 0);
  s.Hk = (C - std::min(C, s.values())) / (2 * s.Dk);
  if (!s.Hk || s.conv() != C || s.Hv % s.Hk || s.values() % 32 || s.Dv % 4 || s.D > kMxfp8Width ||
      s.values() > kMxfp8Width)
    throw std::runtime_error(layer + ": not a shape the DeltaNet kernels read");
  const auto mx = [&](const char* name, uint32_t N, uint32_t K) { return mxfp8(w, buffers, d + name, N, K); };
  qkv_ = mx("in_proj_qkv.weight", C, s.D), z_ = mx("in_proj_z.weight", s.values(), s.D);
  a_ = mx("in_proj_a.weight", s.Hv, s.D), b_ = mx("in_proj_b.weight", s.Hv, s.D);
  out_ = mx("out_proj.weight", s.D, s.values());
  conv_w_ = vector(q, w, d + "conv1d.weight", {C, 1, 4});
  A_log_ = vector(q, w, d + "A_log", {s.Hv}), dt_bias_ = vector(q, w, d + "dt_bias", {s.Hv});
  out_norm_ = vector(q, w, d + "norm.weight", {s.Dv});
}

State DeltaNetBlock::state(Queue& q) const {
  return {q.alloc(size_t(3) * shape_.conv() * 4), q.alloc(size_t(shape_.values()) * shape_.Dk * 4)};
}

void DeltaNetBlock::check(const State& state) const {
  need(state.conv, uint64_t(3) * shape_.conv() * 4, "the taps' state");
  need(state.S, uint64_t(shape_.values()) * shape_.Dk * 4, "the recurrent state");
}

void DeltaNetBlock::encode(Queue& q, View h, const State& state, const Scratch& t, uint32_t T) const {
  const Shape& s = shape_;
  fits(t, widths(s), T);
  check(state);
  residual_.mix(q, h, t, T);
  encode_round(q, t.mixed, t.rounded, T, s.D);
  encode_mxfp8(q, qkv_, t.rounded, t.x, T);
  encode_mxfp8(q, z_, t.rounded, t.z, T);
  encode_mxfp8(q, a_, t.rounded, t.a, T);
  encode_mxfp8(q, b_, t.rounded, t.b, T);
  encode_conv(q, s, conv_w_, t.x, state.conv, T);
  encode_gates(q, s, A_log_, dt_bias_, t.a, t.b, T);
  encode_recurrence(q, s, t.x, t.a, t.b, state.S, t.y, T);
  encode_gated_norm(q, s, out_norm_, t.y, t.z, T);
  encode_round(q, t.y, t.rounded, T, s.values());
  encode_mxfp8(q, out_, t.rounded, t.out, T);
  residual_.inject(q, t.out, h, t, T);
}

void encode_embedding(Queue& q, const Shape& s, const Matrix& embedding, const uint32_t* tokens, uint32_t T, View ids, View h) {
  if (embedding.K != s.D) throw std::length_error("the embedding matrix is not as wide as a stream");
  for (uint32_t i = 0; i < T; ++i)
    if (tokens[i] >= embedding.N) throw std::out_of_range("token " + std::to_string(tokens[i]) + " is past the embedding matrix");
  need(embedding.w, uint64_t(embedding.N) * embedding.K * 2, "the embedding matrix's buffer");
  need(ids, uint64_t(T) * s.S * 4, "the ids' buffer");
  need(h, uint64_t(T) * s.S * s.D * 4, "the streams' buffer");
  for (uint32_t i = 0; i < T * s.S; ++i) ids.host<uint32_t>()[i] = tokens[i / s.S];
  id<MTLComputeCommandEncoder> e = start(q, "embed_bf16", {ids, embedding.w, h});
  bind_args(e, 3, s.D);
  threads(q, e, MTLSizeMake(s.D, T * s.S, 1));
}

void encode_table_rows(Queue& q, View packed, View scales, float scale, uint32_t rows, uint32_t K, View out) {
  if (K % 32) throw std::runtime_error("the kernel reads table rows of whole 32-value steps");
  check_table_scale("the n-gram table", scale);
  need(packed, uint64_t(rows) * (K / 2), "the packed rows' buffer");
  need(scales, uint64_t(rows) * (K / 16), "the rows' scales' buffer");
  need(out, uint64_t(rows) * K * 4, "the unpacked rows' buffer");
  id<MTLComputeCommandEncoder> e = start(q, "nvfp4_rows", {packed, scales, out});
  bind_args(e, 3, scale);
  threads(q, e, MTLSizeMake(size_t(rows) * (K / 32), 1, 1));
}

void encode_stream_norm(Queue& q, const Shape& s, View w, View h, View out, uint32_t T) {
  const uint32_t token = s.S * s.D;
  for (uint32_t k = 0; k < s.S; ++k) {  // a stream's rows with the stream's weights
    const View from = h.at(size_t(k) * s.D * 4), to = out.at(size_t(k) * s.D * 4);
    id<MTLComputeCommandEncoder> e = start(q, "rmsnorm_rows", {from, w.at(size_t(k) * s.D * 4), from, to});
    bind_args(e, 4, NormArgs{s.D, 1, token, 0, token, 0, kEps, 0, 1, 0, 0});
    [e setBuffer:to.buf offset:to.off atIndex:5];
    groups(q, e, T);
  }
}

void encode_bf16(Queue& q, const Matrix& m, View x, View y, uint32_t rows, float scale) {
  id<MTLComputeCommandEncoder> e = start(q, "gemv_bf16", {x, m.w, y}, rows == 1 ? 1 : 8, kPackedWeights);
  bind_args(e, 3, GemvArgs{m.N, m.K, m.K, m.N, rows, scale, 0, 0, 0});
  groups(q, e, (m.N + 7) / 8, (rows + 7) / 8);
}

void encode_round(Queue& q, View x, View y, uint32_t rows, uint32_t K) {
  threads(q, start(q, "mxfp8_round", {x, y}), MTLSizeMake(size_t(rows) * (K / 32), 1, 1));
}

void encode_mxfp8(Queue& q, const Matrix& m, View rounded, View y, uint32_t rows) {
  check_mxfp8_row(m.name, m.K);
  id<MTLComputeCommandEncoder> e = start(q, "gemv_mxfp8", {rounded, m.w, m.scales, y}, rows == 1 ? 1 : 8);
  bind_args(e, 4, GemvArgs{m.N, m.K, m.K, m.N, rows, 1, 0, 0, 0});
  groups(q, e, (m.N + 7) / 8, (rows + 7) / 8);
}

void encode_silu(Queue& q, View x, uint32_t n) { threads(q, start(q, "silu_rows", {x}), MTLSizeMake(n, 1, 1)); }

void encode_stream_mean(Queue& q, const Shape& s, View gate, View normed, View out, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "stream_mean", {gate, normed, out});
  const uint32_t a[2] = {s.D, s.S};
  bind_args(e, 3, a);
  threads(q, e, MTLSizeMake(s.D, T, 1));
}

void encode_conv(Queue& q, const Shape& s, View w, View x, View state, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "gdn_conv", {x, state, w});
  const uint32_t a[4] = {s.conv(), T, 0, 0};
  bind_args(e, 3, a);
  threads(q, e, MTLSizeMake(s.conv(), 1, 1));
}

void encode_gates(Queue& q, const Shape& s, View A_log, View dt_bias, View a, View b, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "gdn_gates_log1p", {a, b, A_log, dt_bias});
  bind_args(e, 4, s.Hv);
  threads(q, e, MTLSizeMake(size_t(T) * s.Hv, 1, 1));
}

void encode_recurrence(Queue& q, const Shape& s, View x, View a, View b, View S, View y, uint32_t T) {
  const bool four = T >= 16;  // four state rows a simdgroup for prompts, as the node
  id<MTLComputeCommandEncoder> e = start(q, four ? "gdn_recurrent4" : "gdn_recurrent", {x, a, b, S, y});
  bind_args(e, 5, GdnArgs{T, s.Hk, s.Hv, s.Dk, s.Dv, s.conv(), 0});
  groups(q, e, s.values() / (four ? 32 : 8));
}

void encode_gated_norm(Queue& q, const Shape& s, View w, View y, View z, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "rmsnorm_rows", {y, w, y, y});
  bind_args(e, 4, NormArgs{s.Dv, s.Hv, s.values(), s.Dv, s.values(), s.Dv, kEps, 3, 1, 0, 0});
  [e setBuffer:y.buf offset:y.off atIndex:5];
  groups(q, e, size_t(T) * s.Hv);
  threads(q, start(q, "sigmoid_mul", {y, z}), MTLSizeMake(size_t(T) * s.values(), 1, 1));
}

void encode_stream_inject(Queue& q, const Shape& s, View gate, View y, View h, uint32_t T) {
  id<MTLComputeCommandEncoder> e = start(q, "stream_inject", {gate, y, h});
  const uint32_t a[2] = {s.D, s.S};
  bind_args(e, 3, a);
  threads(q, e, MTLSizeMake(s.D, s.S, T));
}

}  // namespace ragon::metal::flash_next
