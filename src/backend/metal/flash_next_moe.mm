#include "backend/metal/flash_next_moe.hpp"

#include "backend/metal/flash_next_encode.hpp"

namespace ragon::metal::flash_next {

namespace {

// kernels.metal's structs, field for field.
struct Expert {
  uint64_t w[3], sc[3];
  float scale[3], down_in;
};
struct MoeArgs {
  uint32_t D, M, E, pairs, batch;
};

// One token takes an expert once: batches of one row.
MoeArgs args(const MoeShape& s, uint32_t T) { return {s.D, s.M, s.E, T * kPicks, T == 1 ? 1u : 8u}; }
uint64_t address(View v) { return [v.buf gpuAddress] + v.off; }

std::array<Width<MoeScratch>, 12> widths(const MoeShape& s) {
  using t = MoeScratch;
  return {{{&t::router, s.E}, {&t::expert, kPicks}, {&t::weight, kPicks}, {&t::order, kPicks}, {&t::batches, 3 * kPicks},
           {&t::rounded, s.D}, {&t::z, size_t(kPicks) * s.M}, {&t::y, size_t(kPicks) * s.D}, {&t::gate, s.M}, {&t::up, s.M},
           {&t::down, s.D}, {&t::open, 1}}};
}

}  // namespace

MoeScratch::MoeScratch(Queue& q, const MoeShape& s, uint32_t rows) : groups(q.alloc(6 * 4)), start(q.alloc((size_t(s.E) + 1) * 4)) {
  make(q, *this, widths(s), rows);
}

MoeBlock::MoeBlock(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& mlp) : buffers_(buffers) {
  MoeShape& s = shape_;
  s.E = dimension(w, mlp + "gate.weight", 0), s.D = dimension(w, mlp + "gate.weight", 1);
  s.M = dimension(w, mlp + "shared_expert.gate_proj.weight", 0);
  if (s.E < kPicks || s.D % 32 || s.M % 32 || s.D > kMxfp8Width || s.M > kMxfp8Width)
    throw std::runtime_error(mlp + ": not a shape the experts' kernels read");
  router_ = bf16(w, buffers, mlp + "gate.weight", s.E, s.D), open_ = bf16(w, buffers, mlp + "shared_expert_gate.weight", 1, s.D);
  gate_ = mxfp8(w, buffers, mlp + "shared_expert.gate_proj.weight", s.M, s.D);
  up_ = mxfp8(w, buffers, mlp + "shared_expert.up_proj.weight", s.M, s.D);
  down_ = mxfp8(w, buffers, mlp + "shared_expert.down_proj.weight", s.D, s.M);
  experts_ = q.alloc(size_t(s.E) * sizeof(Expert));
  for (uint32_t e = 0; e < s.E; ++e) {
    Expert& x = experts_.host<Expert>()[e];
    const std::string at = mlp + "experts." + std::to_string(e) + ".";
    const char* const parts[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int i = 0; i < 3; ++i) {
      const uint64_t N = i == 2 ? s.D : s.M, K = i == 2 ? s.M : s.D;
      const std::string name = at + parts[i];
      x.w[i] = address(buffers.view(tensor(w, name + ".weight", "U8", {N, K / 2})));
      x.sc[i] = address(buffers.view(tensor(w, name + ".weight_scale", "F8_E4M3", {N, K / 16})));
      if (x.w[i] % 4 || x.sc[i] % 2) throw std::runtime_error(name + " is not where the kernels can read it");
      x.scale[i] = w.scalar(name + ".weight_scale_2");
      const float in = w.scalar(name + ".input_scale");
      check_nvfp4_scale(name + ".weight_scale_2", x.scale[i]), check_nvfp4_scale(name + ".input_scale", in);
      if (i == 2) x.down_in = in;
      else if (e == 0 && i == 0) in_ = in;
      else if (in != in_) throw std::runtime_error(name + ".input_scale is not its layer's: the experts read one rounded row");
    }
  }
}

void MoeBlock::encode(Queue& q, View x, View out, const MoeScratch& t, uint32_t T) const {
  const MoeShape& s = shape_;
  fits(t, widths(s), T);
  need(t.start, (uint64_t(s.E) + 1) * 4, "the plan's counts");
  need(x, uint64_t(T) * s.D * 4, "the experts' input");
  need(out, uint64_t(T) * s.D * 4, "the experts' output");
  encode_bf16(q, router_, x, t.router, T, 1);
  encode_route(q, t.router, t.expert, t.weight, T);
  encode_plan(q, t, T);
  encode_nvfp4_round(q, x, t.rounded, in_, T, s.D);
  encode_gate_up(q, t, T);
  encode_down_round(q, t, T);
  encode_down(q, t, T);
  encode_bf16(q, open_, x, t.open, T, 1);
  encode_round(q, x, t.rounded, T, s.D);
  encode_mxfp8(q, gate_, t.rounded, t.gate, T);
  encode_mxfp8(q, up_, t.rounded, t.up, T);
  const uint32_t values = T * s.M;
  id<MTLComputeCommandEncoder> e = start(q, "silu_mul", {t.gate, t.up, t.up});
  bind_args(e, 3, values);
  threads(q, e, MTLSizeMake(values, 1, 1));
  encode_round(q, t.up, t.gate, T, s.M);
  encode_mxfp8(q, down_, t.gate, t.down, T);
  encode_sum(q, t.y, t.weight, t.down, t.open, out, T);
}

void MoeBlock::encode_route(Queue& q, View router, View expert, View weight, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "moe_route", {router, expert, weight});
  bind_args(e, 3, shape_.E);
  threads(q, e, MTLSizeMake(T, 1, 1));
}

void MoeBlock::encode_plan(Queue& q, const MoeScratch& t, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "moe_plan", {t.expert, t.order, t.batches, t.groups, t.start});
  bind_args(e, 5, args(shape_, T));
  threads(q, e, MTLSizeMake(1, 1, 1));
}

void MoeBlock::encode_batches(Queue& q, const char* kernel, View from, View to, size_t counts, const MoeScratch& t, uint32_t T) const {
  const MoeArgs a = args(shape_, T);
  id<MTLComputeCommandEncoder> e = start(q, kernel, {from, t.order, t.batches, experts_, to}, a.batch);
  bind_args(e, 5, a);
  buffers_.use(e);
  [q.pre(e) dispatchThreadgroupsWithIndirectBuffer:t.groups.buf indirectBufferOffset:t.groups.off + counts threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void MoeBlock::encode_gate_up(Queue& q, const MoeScratch& t, uint32_t T) const { encode_batches(q, "moe_gate_up", t.rounded, t.z, 0, t, T); }

void MoeBlock::encode_down_round(Queue& q, const MoeScratch& t, uint32_t T) const {
  const MoeArgs a = args(shape_, T);
  id<MTLComputeCommandEncoder> e = start(q, "moe_round", {t.z, t.expert, experts_});
  bind_args(e, 3, a);
  threads(q, e, MTLSizeMake(shape_.M / 16, a.pairs, 1));
}

void MoeBlock::encode_down(Queue& q, const MoeScratch& t, uint32_t T) const { encode_batches(q, "moe_down", t.z, t.y, 12, t, T); }

void MoeBlock::encode_sum(Queue& q, View y, View weight, View shared, View open, View out, uint32_t T) const {
  id<MTLComputeCommandEncoder> e = start(q, "moe_sum", {y, weight, shared, open, out});
  bind_args(e, 5, shape_.D);
  threads(q, e, MTLSizeMake(shape_.D, T, 1));
}

void encode_nvfp4_round(Queue& q, View x, View y, float scale, uint32_t rows, uint32_t K) {
  id<MTLComputeCommandEncoder> e = start(q, "nvfp4_round", {x, y});
  bind_args(e, 2, scale);
  threads(q, e, MTLSizeMake(size_t(rows) * (K / 16), 1, 1));
}

}  // namespace ragon::metal::flash_next
