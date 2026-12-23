#include "backend/metal/flash_next.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backend/metal/args.hpp"

namespace ragon::metal::flash_next {

namespace {

constexpr float kEps = 1e-6f;

id<MTLComputeCommandEncoder> start(Queue& q, const char* kernel, std::initializer_list<View> views, uint32_t rows = 0,
                                   uint32_t variant = 0) {
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(kernel, rows, variant)];
  bind(e, views);
  return e;
}
void threads(Queue& q, id<MTLComputeCommandEncoder> e, MTLSize grid) {
  [q.pre(e) dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(grid.width, 256), 1, 1)];
}
void groups(Queue& q, id<MTLComputeCommandEncoder> e, NSUInteger x, NSUInteger y = 1) {
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void need(const View& v, uint64_t bytes, const char* what) {
  if (v.empty() || v.off > [v.buf length] || [v.buf length] - v.off < bytes) throw std::length_error(std::string(what) + " is too small");
}

using Dims = std::vector<uint64_t>;
const StagePlan::Place& tensor(const StageWeights& w, const std::string& name, const char* dtype, const Dims& shape) {
  const auto& p = w.at(name);
  if (p.tensor.dtype != dtype || p.tensor.shape != shape) throw std::runtime_error(name + " is not of the expected type and shape");
  return p;
}

// A short BF16 vector, in f32.
View vector(Queue& q, const StageWeights& w, const std::string& name, const Dims& shape) {
  const auto& p = tensor(w, name, "BF16", shape);
  const size_t n = size_t(p.tensor.bytes / 2);
  const View v = q.alloc(n * 4);
  for (size_t i = 0; i < n; ++i) {
    uint16_t half;
    std::memcpy(&half, w.host(p) + 2 * i, 2);
    const uint32_t bits = uint32_t(half) << 16;
    std::memcpy(v.host<uint32_t>() + i, &bits, 4);
  }
  return v;
}

// The scratch views and the f32 values a token each holds.
struct Width {
  View Scratch::*view;
  size_t values;
};
std::array<Width, 12> widths(const Shape& s) {
  using t = Scratch;
  return {{{&t::normed, size_t(s.S) * s.D}, {&t::up, size_t(s.S) * s.D}, {&t::low, s.L}, {&t::inject, s.S},
           {&t::mixed, s.D}, {&t::out, s.D}, {&t::x, s.conv()}, {&t::z, s.values()}, {&t::y, s.values()},
           {&t::a, s.Hv}, {&t::b, s.Hv}, {&t::rounded, std::max(s.D, s.values())}}};
}

}  // namespace

Scratch::Scratch(Queue& q, const Shape& s, uint32_t rows) {
  for (const auto& [view, width] : widths(s)) this->*view = q.alloc(rows * width * 4);
}

DeltaNetBlock::DeltaNetBlock(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& layer) {
  const std::string r = layer + "attn_hyper_connection.", d = layer + "linear_attn.";
  const auto dim = [&](const std::string& name, size_t i) {
    const auto& shape = w.at(name).tensor.shape;
    if (i >= shape.size()) throw std::runtime_error(name + " has too few dimensions");
    return uint32_t(shape[i]);
  };
  Shape& s = shape_;
  s.D = dim(d + "out_proj.weight", 0), s.S = dim(r + "block_inject_weight.weight", 0);
  s.L = dim(r + "input_mix_weight_down.weight", 0), s.Hv = dim(d + "A_log", 0), s.Dv = dim(d + "norm.weight", 0);
  const uint32_t C = dim(d + "in_proj_qkv.weight", 0);
  s.Hk = (C - std::min(C, s.values())) / (2 * s.Dk);
  if (!s.S || !s.Hk || s.conv() != C || s.Hv % s.Hk || s.L % 8 || s.D % 32 || s.values() % 32 || s.Dv % 4 ||
      s.D > kMxfp8Width || s.values() > kMxfp8Width)
    throw std::runtime_error(layer + ": not a shape the DeltaNet kernels read");
  const auto bf16 = [&](const std::string& name, uint32_t N, uint32_t K) {
    return Matrix{buffers.view(tensor(w, name, "BF16", {N, K})), {}, N, K};
  };
  const auto mxfp8 = [&](const std::string& name, uint32_t N, uint32_t K) {
    return Matrix{buffers.view(tensor(w, name, "F8_E4M3", {N, K})), buffers.view(tensor(w, name + "_scale", "U8", {N, K / 32})), N, K, name};
  };
  down_ = bf16(r + "input_mix_weight_down.weight", s.L, s.S * s.D);
  up_ = bf16(r + "input_mix_weight_up.weight", s.S * s.D, s.L);
  inject_ = bf16(r + "block_inject_weight.weight", s.S, s.S * s.D);
  qkv_ = mxfp8(d + "in_proj_qkv.weight", C, s.D), z_ = mxfp8(d + "in_proj_z.weight", s.values(), s.D);
  a_ = mxfp8(d + "in_proj_a.weight", s.Hv, s.D), b_ = mxfp8(d + "in_proj_b.weight", s.Hv, s.D);
  out_ = mxfp8(d + "out_proj.weight", s.D, s.values());
  norm_ = buffers.view(tensor(w, r + "hc_norm.weight", "F32", {s.S * s.D})), conv_w_ = vector(q, w, d + "conv1d.weight", {C, 1, 4});
  A_log_ = vector(q, w, d + "A_log", {s.Hv}), dt_bias_ = vector(q, w, d + "dt_bias", {s.Hv});
  out_norm_ = vector(q, w, d + "norm.weight", {s.Dv});
}

State DeltaNetBlock::state(Queue& q) const {
  return {q.alloc(size_t(3) * shape_.conv() * 4), q.alloc(size_t(shape_.values()) * shape_.Dk * 4)};
}

void DeltaNetBlock::encode(Queue& q, View h, const State& state, const Scratch& t, uint32_t T) const {
  const Shape& s = shape_;
  for (const auto& [view, width] : widths(s)) need(t.*view, uint64_t(T) * width * 4, "a scratch buffer of this block");
  need(h, uint64_t(T) * s.S * s.D * 4, "the streams' buffer");
  need(state.conv, uint64_t(3) * s.conv() * 4, "the taps' state");
  need(state.S, uint64_t(s.values()) * s.Dk * 4, "the recurrent state");
  const float per_stream = 1.0f / float(s.S);  // both gates read their products divided by the stream count
  encode_stream_norm(q, s, norm_, h, t.normed, T);
  encode_bf16(q, inject_, t.normed, t.inject, T, per_stream);
  encode_bf16(q, down_, t.normed, t.low, T, per_stream);
  encode_silu(q, t.low, T * s.L);
  encode_bf16(q, up_, t.low, t.up, T, 1);
  encode_stream_mean(q, s, t.up, t.normed, t.mixed, T);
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
  encode_stream_inject(q, s, t.inject, t.out, h, T);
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
