#include "backend/metal/flash_next_table.hpp"

#include "backend/metal/flash_next_encode.hpp"

namespace ragon::metal::flash_next {

namespace {

std::array<Width<TableInjection::Scratch>, 5> widths(const Shape& s) {
  using t = TableInjection::Scratch;
  const size_t token = size_t(s.S) * s.D;
  return {{{&t::key, token}, {&t::normed, token}, {&t::value, s.D}, {&t::open, s.S}, {&t::gated, token}}};
}

}  // namespace

TableInjection::Scratch::Scratch(Queue& q, const Shape& s, uint32_t rows) { make(q, *this, widths(s), rows); }

TableInjection::TableInjection(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& ple) {
  Shape& s = shape_;
  const uint32_t token = dimension(w, ple + "key_proj.weight", 0), K = dimension(w, ple + "key_proj.weight", 1);
  s.D = dimension(w, ple + "value_proj.weight", 0), s.S = s.D ? token / s.D : 0;
  if (!s.S || s.S * s.D != token || s.D % 32 || K % 32) throw std::runtime_error(ple + ": not a shape the injection's kernels read");
  key_ = bf16(w, buffers, ple + "key_proj.weight", token, K), value_ = bf16(w, buffers, ple + "value_proj.weight", s.D, K);
  const auto norm = [&](const char* name) { return buffers.view(tensor(w, ple + name, "F32", {token})); };
  key_norm_ = norm("norm_key.weight"), query_norm_ = norm("norm_query.weight"), conv_norm_ = norm("norm_conv.weight");
  conv_w_ = vector(q, w, ple + "conv1d.weight", {token, 1, 4});
}

void TableInjection::check(View history) const { need(history, uint64_t(kReach) * shape_.S * shape_.D * 4, "the injection's history"); }

void TableInjection::encode(Queue& q, View h, View rows, View history, const Scratch& t, uint32_t T) const {
  const Shape& s = shape_;
  const uint64_t row = uint64_t(s.S) * s.D * 4;
  fits(t, widths(s), T);
  need(h, T * row, "the streams' buffer");
  need(rows, uint64_t(T) * width() * 4, "the table rows' buffer");
  check(history);
  encode_bf16(q, key_, rows, t.key, T, 1);
  encode_bf16(q, value_, rows, t.value, T, 1);
  encode_stream_norm(q, s, key_norm_, t.key, t.key, T);
  encode_stream_norm(q, s, query_norm_, h, t.normed, T);
  encode_open(q, t.key, t.normed, t.open, T);
  encode_gate(q, t.value, t.open, t.gated, T);
  encode_stream_norm(q, s, conv_norm_, t.gated, t.normed, T);
  encode_taps(q, t.gated, t.normed, history, h, T);
}

void TableInjection::encode_open(Queue& q, View key, View normed, View open, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "table_open", {key, normed, open});
  bind_args(e, 3, shape_.D);
  groups(q, e, size_t(T) * shape_.S);
}

void TableInjection::encode_gate(Queue& q, View value, View open, View gated, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "table_gate", {value, open, gated});
  const uint32_t a[2] = {shape_.D, shape_.S};
  bind_args(e, 3, a);
  threads(q, e, MTLSizeMake(shape_.D, shape_.S, T));
}

void TableInjection::encode_taps(Queue& q, View gated, View normed, View history, View h, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "table_taps", {gated, normed, history, conv_w_, h});
  const uint32_t a[2] = {shape_.S * shape_.D, T};
  bind_args(e, 5, a);
  threads(q, e, MTLSizeMake(a[0], 1, 1));
}

}  // namespace ragon::metal::flash_next
