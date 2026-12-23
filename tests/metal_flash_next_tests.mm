// ragon-metal-flash-next-tests FIXTURES [DIR]: the Metal operators of Qwen3.8-Flash-Next's DeltaNet block
// (src/backend/metal/flash_next.mm), each against its CPU reference (flash_next_ref.hpp) on the same inputs and within
// its bound, and against a reference with one fault, which must leave the bound; then the block's four streams against
// the published model code's. Weights: the small seeded block of tiny.safetensors, and with the checkpoint's directory
// layer 0's own. Needs a Metal device.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "backend/metal/flash_next.hpp"
#include "flash_next_ref.hpp"
#include "mac_stage_fixture.hpp"

namespace ref = flash_next;
namespace fn = ragon::metal::flash_next;
namespace fixture = mac_stage_fixture;
using namespace ragon::metal;
using ref::Fault;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++fails;
}
std::string sci(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2e", v);
  return b;
}
// `error` within the bound, and the error against a reference with a fault outside it.
void judge(const std::string& what, double bound, double error, const char* fault, double faulty) {
  check(error <= bound, what + ": " + sci(error) + ", bound " + sci(bound));
  check(faulty > bound, what + ", caught: " + fault + " (" + sci(faulty) + ")");
}

template <class E, class F>
bool refused(const std::string& what, const F& call) {
  bool right = false;
  try {
    call();
  } catch (const E&) {
    right = true;
  }
  check(right, "refused: " + what);
  return right;
}

Doubles up(const Floats& v) { return {v.begin(), v.end()}; }
Floats down(const Doubles& v) { return {v.begin(), v.end()}; }
View put(Queue& q, const Floats& v) {
  const View b = q.alloc(v.size() * 4);
  std::memcpy(b.host<float>(), v.data(), v.size() * 4);
  return b;
}
Floats get(View v, size_t n) { return {v.host<float>(), v.host<float>() + n}; }

// `call` throws `E` before it encodes or writes anything: `views` keep their bytes. The test ends if it does not throw:
// its work would run past the end of a buffer.
template <class E, class F>
void refused_untouched(Queue& q, const std::string& what, const std::vector<View>& views, const F& call) {
  const auto bytes = [&] {
    std::vector<uint8_t> all;
    for (const View& v : views) all.insert(all.end(), v.host<uint8_t>(), v.host<uint8_t>() + ([v.buf length] - v.off));
    return all;
  };
  const auto before = bytes();
  if (!refused<E>(what, call)) std::exit(1);
  check(!q.enc && !q.cb, "refused: " + what + ": nothing encoded");
  check(bytes() == before, "refused: " + what + ": the buffers keep their bytes");
}

// The tensors under `prefix`, where their files put them.
struct Stage {
  std::unique_ptr<StageWeights> weights;
  const MetalStageBuffers* buffers = nullptr;
  // Checked as the loader does it, before there is a buffer; `preflight` false is for what a later check refuses.
  Stage(Queue& q, const ref::Tensors& t, const std::string& dir, const std::string& prefix, bool preflight = true) {
    std::vector<StageTensor> tensors;
    for (const auto& [name, i] : t.all())
      if (name.starts_with(prefix)) tensors.push_back({name, i.file.substr(dir.size() + 1), i.dtype, i.shape, i.offset, i.bytes});
    if (preflight) check_scale_shapes(tensors);
    auto own = std::make_unique<MetalStageBuffers>(q);
    buffers = own.get();
    weights = std::make_unique<StageWeights>(dir, plan_stage(tensors, uint64_t(::getpagesize()), [q.dev maxBufferLength]), std::move(own));
  }
  fn::Matrix matrix(const std::string& name) const {
    const auto& p = weights->at(name);
    const bool mx = p.tensor.dtype == "F8_E4M3";
    return {buffers->view(p), mx ? buffers->view(weights->at(name + "_scale")) : View{}, uint32_t(p.tensor.shape[0]), uint32_t(p.tensor.shape[1]), name};
  }
};

fn::Shape shape(const ref::Shape& s) {
  return {uint32_t(s.D), uint32_t(s.S), uint32_t(s.L), uint32_t(s.Hk), uint32_t(s.Hv), uint32_t(s.Dk), uint32_t(s.Dv)};
}

// Every operator of the block on T tokens' streams. Each gets the reference's own intermediate rows, so an error is the
// operator's alone.
void operators(Queue& q, const Stage& stage, const ref::Block& b, const std::string& layer, const Floats& h, const std::string& where) {
  const ref::Shape& s = b.shape;
  const fn::Shape m = shape(s);
  const size_t W = s.D * s.S, C = s.conv(), V = s.values();
  const uint32_t T = uint32_t(h.size() / W);
  const std::string at = where + ", " + std::to_string(T) + (T == 1 ? " token, " : " tokens, ");
  const std::string r = layer + "attn_hyper_connection.", d = layer + "linear_attn.";

  // A product; the fault moves one weight scale, or for BF16 one weight, by a factor of two.
  const auto product = [&](const std::string& name, const ref::Matrix& w, const Floats& x, float scale) {
    const fn::Matrix g = stage.matrix(name);
    const View in = put(q, x), rounded = q.alloc(x.size() * 4), y = q.alloc(size_t(T) * w.N * 4);
    if (w.rounds) {
      fn::encode_round(q, in, rounded, T, g.K);
      fn::encode_mxfp8(q, g, rounded, y, T);
    } else {
      fn::encode_bf16(q, g, in, y, T, scale);
    }
    q.sync();
    const Floats got = get(y, size_t(T) * w.N);
    const auto error = [&](const ref::Matrix& by) {
      Doubles size;
      const Doubles want = ref::product(by, up(x), &size);
      double e = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        const double v = std::fabs(double(got[i]) / double(scale) - want[i]);
        e = std::max(e, v == 0 ? 0 : std::isnan(v) ? INFINITY : v / size[i]);
      }
      return e;
    };
    ref::Matrix wrong = w;
    size_t big = 0;  // the largest weight of the last row; with MXFP8, its block of 32
    const size_t row = (w.N - 1) * w.K;
    for (size_t k = 0; k < w.K; ++k)
      if (std::fabs(w.w[row + k]) > std::fabs(w.w[row + big])) big = k;
    if (w.rounds)
      for (size_t k = big / 32 * 32; k < big / 32 * 32 + 32; ++k) wrong.w[row + k] *= 2;
    else
      wrong.w[row + big] *= 2;
    judge(at + name.substr(layer.size()), ref::kProduct, error(w), w.rounds ? "a scale byte off by one" : "one weight doubled", error(wrong));
    return ref::product(w, up(x));
  };
  const auto largest = [](const Floats& got, const Doubles& want, size_t width) { return ref::worst(got, want, width, true); };

  // The four streams' norm.
  const View normed = q.alloc(h.size() * 4);
  fn::encode_stream_norm(q, m, put(q, b.norm), put(q, h), normed, T);
  q.sync();
  const Doubles n = ref::stream_norm(s, b.norm, up(h));
  judge(at + "the streams' norm", ref::kOperator, largest(get(normed, h.size()), n, s.D), "one stream's weights for all",
        largest(get(normed, h.size()), ref::stream_norm(s, b.norm, up(h), Fault::kSharedNormWeight), s.D));

  // The mixing gate and the injection weights.
  const float quarter = 1.0f / float(s.S);
  Doubles low = product(r + "input_mix_weight_down.weight", b.down, down(n), quarter);
  const Doubles raw = product(r + "block_inject_weight.weight", b.inj, down(n), quarter);
  Floats scaled = down(low);
  for (float& v : scaled) v *= quarter;
  const View silu = put(q, scaled);
  fn::encode_silu(q, silu, uint32_t(scaled.size()));
  q.sync();
  Doubles bare = low;
  ref::low_rank_silu(s, low), ref::low_rank_silu(s, bare, Fault::kNoQuarter);
  judge(at + "the gate's silu", ref::kOperator, largest(get(silu, low.size()), low, s.L), "no division by the stream count", largest(get(silu, low.size()), bare, s.L));
  const Doubles gate = product(r + "input_mix_weight_up.weight", b.up, down(low), 1);
  const View mean = q.alloc(size_t(T) * s.D * 4);
  fn::encode_stream_mean(q, m, put(q, down(gate)), put(q, down(n)), mean, T);
  q.sync();
  const Doubles mixed = ref::mix(s, gate, n);
  judge(at + "the gated mean", ref::kOperator, largest(get(mean, mixed.size()), mixed, s.D), "the sum",
        largest(get(mean, mixed.size()), ref::mix(s, gate, n, Fault::kSumStreams), s.D));

  // The DeltaNet.
  const Floats x = down(mixed);
  const View rounded = q.alloc(x.size() * 4);
  fn::encode_round(q, put(q, x), rounded, T, m.D);
  q.sync();
  Floats want(x.size());
  for (size_t t = 0; t < T; ++t) ref::round_mxfp8(&x[t * s.D], s.D, &want[t * s.D]);
  check(ref::same_bits(get(rounded, x.size()), want), at + "activations rounded to MXFP8: the reference's bits");
  check(!ref::same_bits(want, x), at + "activations rounded to MXFP8, caught: not rounded");
  Doubles qkv = product(d + "in_proj_qkv.weight", b.qkv, x, 1), a = product(d + "in_proj_a.weight", b.a, x, 1), bv = product(d + "in_proj_b.weight", b.b, x, 1);
  const Doubles z = product(d + "in_proj_z.weight", b.z, x, 1);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  Floats taps(3 * C), S(V * s.Dk);
  for (float& v : taps) v = normal(rng);
  for (float& v : S) v = 0.1f * normal(rng);
  {
    const View row = put(q, down(qkv)), state = put(q, taps);
    fn::encode_conv(q, m, put(q, b.conv_w), row, state, T);
    q.sync();
    Doubles wrong = qkv, kept = up(taps), kept2 = kept;
    ref::conv(b.conv_w, qkv, kept), ref::conv(b.conv_w, wrong, kept2, Fault::kConvOrder);
    judge(at + "the taps", ref::kOperator, largest(get(row, qkv.size()), qkv, C), "the taps in reverse", largest(get(row, qkv.size()), wrong, C));
    check(ref::same_bits(get(state, taps.size()), down(kept)), at + "the taps' state: the last three inputs");
  }
  {
    const View av = put(q, down(a)), b1 = put(q, down(bv));
    fn::encode_gates(q, m, put(q, b.A_log), put(q, b.dt_bias), av, b1, T);
    q.sync();
    Doubles a2 = a, b2 = bv;
    ref::gates(b.A_log, b.dt_bias, a, bv), ref::gates(b.A_log, Floats(s.Hv), a2, b2);
    judge(at + "the decay", ref::kOperator, largest(get(av, a.size()), a, s.Hv), "no time-step bias", largest(get(av, a.size()), a2, s.Hv));
    check(largest(get(b1, bv.size()), bv, s.Hv) <= ref::kOperator, at + "the write strength: " + sci(largest(get(b1, bv.size()), bv, s.Hv)));
  }
  const View y = q.alloc(size_t(T) * V * 4), state = put(q, S);
  fn::encode_recurrence(q, m, put(q, down(qkv)), put(q, down(a)), put(q, down(bv)), state, y, T);
  q.sync();
  Doubles kept = up(S), kept2 = kept;
  const Doubles read = ref::recurrence(s, qkv, a, bv, kept), read2 = ref::recurrence(s, qkv, a, bv, kept2, Fault::kHeadOrder);
  judge(at + "the recurrence", ref::kOperator, largest(get(y, read.size()), read, s.Dv), "key heads in turn", largest(get(y, read.size()), read2, s.Dv));
  judge(at + "the recurrent state", ref::kOperator, largest(get(state, S.size()), kept, s.Dv * s.Dk), "key heads in turn", largest(get(state, S.size()), kept2, s.Dv * s.Dk));
  const View o = put(q, down(read));
  fn::encode_gated_norm(q, m, put(q, b.out_norm), o, put(q, down(z)), T);
  q.sync();
  const Doubles gated = ref::gated_norm(b.out_norm, read, z);
  judge(at + "the output norm and gate", ref::kOperator, largest(get(o, gated.size()), gated, s.Dv), "a silu gate",
        largest(get(o, gated.size()), ref::gated_norm(b.out_norm, read, z, Fault::kSiluGate), s.Dv));
  const Doubles out = product(d + "out_proj.weight", b.out, down(gated), 1);

  // The streams' shares.
  Floats share = down(raw);
  for (float& v : share) v *= quarter;
  const View hv = put(q, h);
  fn::encode_stream_inject(q, m, put(q, share), put(q, down(out)), hv, T);
  q.sync();
  Doubles h1 = up(h), h2 = h1;
  ref::inject(s, raw, out, h1), ref::inject(s, raw, out, h2, Fault::kStreamOrder);
  judge(at + "the streams' shares", ref::kOperator, largest(get(hv, h.size()), h1, s.D), "the shares in reverse", largest(get(hv, h.size()), h2, s.D));
}

// The streams after the block, in chunks; `carry` false starts each chunk on an empty state.
Floats run(Queue& q, const fn::DeltaNetBlock& block, const Floats& in, const std::vector<int64_t>& chunks, fn::State& state, bool carry = true) {
  const size_t W = size_t(block.shape().D) * block.shape().S;
  const fn::Scratch scratch(q, block.shape(), uint32_t(*std::max_element(chunks.begin(), chunks.end())));
  Floats all;
  size_t at = 0;
  for (const int64_t n : chunks) {
    if (!carry) state = block.state(q);
    const View h = put(q, {in.begin() + long(at * W), in.begin() + long((at + size_t(n)) * W)});
    block.encode(q, h, state, scratch, uint32_t(n));
    q.sync();
    const Floats part = get(h, size_t(n) * W);
    all.insert(all.end(), part.begin(), part.end());
    at += size_t(n);
  }
  return all;
}

void small(Queue& q, const std::string& dir) {
  const std::string layer = "model.language_model.layers.0.";
  const ref::Tensors t(dir + "/tiny.safetensors");
  const Stage stage(q, t, dir, layer);
  const ref::Block b(t, layer);
  const size_t W = b.shape.D * b.shape.S;
  const Floats in = t.floats("in.streams"), want = t.floats("out.streams");
  Floats h;  // the fixture's rows, again at other sizes
  for (size_t i = 0; i < 19 * W; ++i) h.push_back(in[i % in.size()] * float(1 + i / in.size()));
  for (const size_t T : {1, 3, 19}) operators(q, stage, b, layer, {h.begin(), h.begin() + long(T * W)}, "small block");

  // Small values beside large ones, ties, zeros of both signs, a block just above the format's largest value, small scales.
  const Floats x = t.floats("round.x"), y = t.floats("round.y");
  const View rounded = q.alloc(x.size() * 4);
  fn::encode_round(q, put(q, x), rounded, uint32_t(x.size() / 64), 64);
  q.sync();
  check(ref::same_bits(get(rounded, y.size()), y), "activations rounded to MXFP8: the published bits");

  const fn::DeltaNetBlock block(q, *stage.weights, *stage.buffers, layer);
  fn::State state = block.state(q);
  const double e = ref::worst(run(q, block, in, {7, 1, 3, 1}, state), want, b.shape.D);
  check(e < ref::kStreams, "small block, four different streams, prefill and decode, against the published code: " + sci(e));
  const auto S = t.floats("out.state");
  check(ref::worst(get(state.S, S.size()), S, b.shape.Dv * b.shape.Dk) < ref::kStreams, "small block, the state it leaves");
  const double fresh = ref::worst(run(q, block, in, {7, 1, 3, 1}, state, false), want, b.shape.D);
  check(fresh > ref::kStreams, "small block, caught: the state not carried (" + sci(fresh) + ")");
  const fn::Scratch four(q, block.shape(), 4);
  const View rows = q.alloc(4 * W * 4), many = q.alloc(5 * W * 4);
  for (size_t i = 0; i < 5 * W; ++i) many.host<float>()[i] = in[i];
  const std::vector<View> kept{many, state.S, state.conv};
  refused_untouched<std::length_error>(q, "more tokens than the scratch rows hold", kept, [&] { block.encode(q, many, state, four, 5); });
  fn::Shape half = block.shape();
  half.D /= 2;
  const fn::Scratch narrow(q, half, 4);
  refused_untouched<std::length_error>(q, "the scratch of a narrower block", kept, [&] { block.encode(q, many, state, narrow, 4); });
  using Rows = fn::Scratch;
  const std::pair<const char*, View Rows::*> views[] = {
      {"normed", &Rows::normed}, {"low", &Rows::low}, {"up", &Rows::up}, {"inject", &Rows::inject}, {"mixed", &Rows::mixed},
      {"rounded", &Rows::rounded}, {"x", &Rows::x}, {"z", &Rows::z}, {"a", &Rows::a}, {"b", &Rows::b}, {"y", &Rows::y}, {"out", &Rows::out}};
  for (const auto& [name, view] : views) {
    fn::Scratch part = four;
    part.*view = (part.*view).at(4);
    refused_untouched<std::length_error>(q, std::string("a scratch one value short in ") + name, kept, [&] { block.encode(q, many, state, part, 4); });
  }
  refused<std::length_error>("streams of fewer tokens", [&] { block.encode(q, rows.at(4), state, four, 4); });
  refused<std::length_error>("a state of another size", [&] { block.encode(q, rows, {state.S.at(state.S.buf.length - 64), state.S}, four, 4); });
}

// Blocks of 32 at every size a float has, the smallest included: the reference's bits.
void rounding(Queue& q) {
  std::mt19937 rng(5);
  constexpr uint32_t kSizes = 254;  // the exponent field of a block's largest value; above 253 a value may round to infinity
  std::vector<float> x(size_t(kSizes) * 16 * 32), want(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const uint32_t size = uint32_t(i / 512), below = i % 512 < 256 ? rng() % 4 : rng() % 24;  // near the largest, or spread
    const uint32_t bits = (rng() & 0x807FFFFF) | (size > below ? size - below : 0) << 23;
    std::memcpy(&x[i], &bits, 4);
  }
  ref::round_mxfp8(x.data(), x.size(), want.data());
  const View y = q.alloc(x.size() * 4);
  fn::encode_round(q, put(q, x), y, kSizes * 16, 32);
  q.sync();
  const Floats got = get(y, x.size());
  size_t wrong = 0;
  for (size_t i = 0; i < x.size(); ++i) wrong += std::memcmp(&got[i], &want[i], 4) != 0;
  check(wrong == 0, "activations of every size rounded to MXFP8: " + std::to_string(wrong) + " of " + std::to_string(x.size()) + " not the reference's bits");
}

// MXFP8 products under every scale byte, on buffers of the test's own: a stage refuses the byte 255.
void scales(Queue& q) {
  // The product of x [T][K], which is at MXFP8 precision, one row a pass or all of them.
  const auto product = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& bytes, uint32_t K, const Floats& x, bool each) {
    const uint32_t N = uint32_t(codes.size() / K), T = uint32_t(x.size() / K);
    const View w = q.alloc(codes.size()), sc = q.alloc(bytes.size()), in = put(q, x), y = q.alloc(size_t(T) * N * 4);
    std::memcpy(w.host<uint8_t>(), codes.data(), codes.size());
    std::memcpy(sc.host<uint8_t>(), bytes.data(), bytes.size());
    const fn::Matrix m{w, sc, N, K};
    for (uint32_t t = 0; t < (each ? T : 1); ++t) fn::encode_mxfp8(q, m, in.at(size_t(t) * K * 4), y.at(size_t(t) * N * 4), each ? 1 : T);
    q.sync();
    return get(y, size_t(T) * N);
  };

  // A block of 32 a row: 32 weights of 256, or one of 1, 448 or 2^-9, the smallest. Inputs are one power of two, so a
  // result is one float exactly.
  const std::pair<uint8_t, size_t> kinds[] = {{0x78, 32}, {0x38, 1}, {0x7E, 1}, {0x01, 1}};
  const int inputs[] = {0, 100, 40, -60, -110};
  std::vector<uint8_t> codes, bytes;
  for (const auto& [code, count] : kinds)
    for (size_t n = 0; n < 256; ++n) {
      for (size_t k = 0; k < 32; ++k) codes.push_back(k < count ? code : 0);
      bytes.push_back(uint8_t(n));
    }
  Floats x;
  for (const int e : inputs) x.insert(x.end(), 32, std::ldexp(1.0f, e));
  const Doubles w = ref::mxfp8(codes, bytes);
  for (const bool each : {true, false}) {
    const Floats got = product(codes, bytes, 32, x, each);
    const std::string how = each ? ", a row a pass" : ", five rows a pass";
    for (size_t kind = 0; kind < 4; ++kind) {
      size_t wrong = 0, seen = 0;
      std::string first;
      for (size_t n = 0; n < 256; ++n) {
        bool any = false;
        for (size_t t = 0; t < std::size(inputs); ++t) {
          const size_t row = kind * 256 + n;
          const double one = w[row * 32] * double(x[t * 32]), sum = one * double(kinds[kind].second);
          if (one < 0x1p-126 || sum >= 0x1p128) continue;  // not a normal float
          any = true;
          const float y = got[t * 1024 + row];
          const bool right = n == 255 ? std::isnan(y) : ref::same_bits({y}, {float(sum)});
          if (!right && !wrong++) first = ", first at byte " + std::to_string(n) + " and inputs of 2^" + std::to_string(inputs[t]);
        }
        seen += any;
      }
      const auto& [code, count] = kinds[kind];
      check(wrong == 0 && seen == 256, "MXFP8 products, " + std::to_string(count) + " weight(s) of " + sci(ref::e4m3(code)) + ", " + std::to_string(seen) +
                                           " scale bytes" + how + ": " + std::to_string(wrong) + " wrong" + first);
    }
    check(ref::same_bits({got[0], got[1]}, {0x1p-114f, 0x1p-113f}), "MXFP8 products, scale bytes 0 and 1" + how + ": 2^-114 and 2^-113");
  }

  // Random codes, 34 blocks a row with scale bytes within 8 of the row's number, inputs of five sizes.
  constexpr uint32_t K = 34 * 32, N = 255;
  std::mt19937 rng(11);
  const auto code = [&] { return uint8_t(rng() % 127 | (rng() & 1) << 7); };
  codes.clear(), bytes.clear(), x.clear();
  for (uint32_t i = 0; i < N * K; ++i) codes.push_back(code());
  for (uint32_t i = 0; i < N * K / 32; ++i) bytes.push_back(uint8_t(std::clamp(int(i / 34) + int(rng() % 17) - 8, 0, 254)));
  const int sizes[] = {110, 60, 0, -60, -100};
  for (const int e : sizes)
    for (uint32_t k = 0; k < K; ++k) x.push_back(float(std::ldexp(ref::e4m3(code()), e)));
  const ref::Matrix m{N, K, ref::mxfp8(codes, bytes), true};
  Doubles size;
  const Doubles want = ref::product(m, up(x), &size);
  for (const bool each : {true, false}) {
    const Floats got = product(codes, bytes, K, x, each);
    double worst = 0;
    size_t seen = 0;
    for (int n = 0; n < int(N); ++n) {
      bool any = false;
      for (size_t t = 0; t < std::size(sizes); ++t) {
        // The smallest product is 2^-18 times both scales; below 2^-100 what the GPU drops could pass the bound.
        const size_t i = t * N + size_t(n);
        if (n - 8 - 127 + sizes[t] - 18 < -100 || size[i] >= 0x1p127) continue;
        any = true;
        const double e = std::fabs(double(got[i]) - want[i]) / size[i];
        worst = std::max(worst, std::isnan(e) ? INFINITY : e);
      }
      seen += any;
    }
    check(worst <= ref::kProduct && seen == N, "MXFP8 products, mixed scale bytes, " + std::to_string(seen) + " rows" + (each ? ", a row a pass: " : ", five rows a pass: ") +
                                                   sci(worst) + ", bound " + sci(ref::kProduct));
  }
}

// A checkpoint of `tensors`, for what a stage does with it.
struct Written {
  fixture::Dir dir;
  ref::Tensors tensors;
  static std::string make(const fixture::Dir& d, const std::vector<fixture::T>& t) { return fixture::write(d.path, t), d.path.string(); }
  explicit Written(const std::vector<fixture::T>& t) : tensors(make(dir, t)) {}
  std::string path() const { return dir.path.string(); }
};
// `call` refuses with a message that has each of `parts`.
template <class F>
void refused_naming(const std::string& what, const std::vector<std::string>& parts, const F& call) {
  std::string why;
  try {
    call();
  } catch (const std::runtime_error& e) {
    why = e.what();
  }
  bool all = !why.empty();
  for (const auto& p : parts) all &= why.find(p) != std::string::npos;
  check(all, "refused at load: " + what + (why.empty() ? ": it was accepted" : ": " + why));
}

// MXFP8 matrices as a stage loads them: at both ends of the scales it takes, with the activations stage_ranges.hpp names,
// a product is right even where a lane's part of it is the smallest normal float; a step further is refused. A weight that
// is not a number gives a product that is not one.
void loaded_mxfp8(Queue& q) {
  constexpr size_t K = 2560, N = 8, kExact = 7;
  const auto values = ref::e4m3_codes();
  const auto stage = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& bytes, const auto& use) {
    const size_t n = codes.size() / K;
    const Written w({{"m.weight", "F8_E4M3", {n, K}, {codes.begin(), codes.end()}}, {"m.weight_scale", "U8", {n, K / 32}, {bytes.begin(), bytes.end()}}});
    use(Stage(q, w.tensors, w.path(), "m."));
  };
  const auto product = [&](const Stage& s, const Floats& x, bool each) {
    const fn::Matrix m = s.matrix("m.weight");
    const uint32_t T = uint32_t(x.size() / K);
    const View in = put(q, x), rounded = q.alloc(x.size() * 4), y = q.alloc(size_t(T) * m.N * 4);
    fn::encode_round(q, in, rounded, T, m.K);
    for (uint32_t t = 0; t < (each ? T : 1); ++t) fn::encode_mxfp8(q, m, rounded.at(size_t(t) * K * 4), y.at(size_t(t) * m.N * 4), each ? 1 : T);
    q.sync();
    return get(y, size_t(T) * m.N);
  };

  std::mt19937 rng(13);
  const auto code = [&] { return uint8_t(rng() % 127 | (rng() & 1) << 7); };
  // Value 0 of a block is its largest activation, 1 and 2 its smallest (below). All but the last row have one float as
  // their exact product.
  std::vector<uint8_t> codes(N * K);
  for (size_t b = 0; b < K; b += 32) {
    if (b < 32) codes[b + 1] = 0x01;                                                  // 2^-9 in one block
    if (b < 64) codes[K + b + 1] = 0x01;                                              // in two: two lanes
    if (b < 64) codes[2 * K + b + 1] = 0x03, codes[2 * K + b + 2] = 0x82;             // 3 - 2 steps, in two
    if (b < 64) codes[3 * K + b + 1] = 0x44, codes[3 * K + b + 2] = 0xC0;             // the weights 3 and -2, in two
    codes[4 * K + b + 1] = 0x01;                                                      // in every block
    for (size_t k = 0; k < 32; ++k) codes[5 * K + b + k] = 0x7E, codes[6 * K + b + k] = k % 2 ? 0xFE : 0x7E;  // 448, and +-448
    for (size_t k = 0; k < 32; ++k) codes[7 * K + b + k] = code();
  }
  Floats x;
  for (size_t k = 0; k < K; ++k) x.push_back(k % 32 ? 0x1p-37f : 0x1p-20f);  // 2^-37: the step of a block of 2^-20
  for (size_t k = 0; k < K; ++k) x.push_back(0x1p64f);
  for (size_t k = 0; k < K; ++k) x.push_back(1);
  for (const int e : {-28, 55})  // blocks up to 448 * 2^e
    for (size_t k = 0; k < K; ++k) x.push_back(k % 32 ? float(std::ldexp(values[code()], e)) : std::ldexp(448.0f, e));
  const size_t T = x.size() / K;
  Floats rounded(x.size());
  for (size_t t = 0; t < T; ++t) ref::round_mxfp8(&x[t * K], K, &rounded[t * K]);

  for (const int byte : {47, 59, 120, 167})  // the ends of what a stage takes and of what the checkpoint has
    stage(codes, std::vector<uint8_t>(N * K / 32, uint8_t(byte)), [&](const Stage& s) {
      for (const bool each : {true, false}) {
        const Floats got = product(s, x, each);
        double worst = 0;
        size_t inexact = 0;
        for (size_t t = 0; t < T; ++t)
          for (size_t n = 0; n < N; ++n) {
            double want = 0, size = 0;
            for (size_t k = 0; k < K; ++k) {
              const double p = std::ldexp(values[codes[n * K + k]], byte - 127) * double(rounded[t * K + k]);
              want += p, size += std::fabs(p);
            }
            const float y = got[t * N + n];
            const double e = std::fabs(double(y) - want);
            worst = std::max(worst, std::isnan(e) ? INFINITY : e == 0 ? 0 : e / size);
            if (t < 3 && n < kExact) inexact += double(y) != want;
          }
        const std::string how = "a loaded MXFP8 matrix, scale byte " + std::to_string(byte) + (each ? ", a row a pass" : ", five rows a pass");
        check(inexact == 0, how + ": " + std::to_string(inexact) + " of 21 exact products wrong");
        check(worst <= ref::kProduct, how + ": " + sci(worst) + ", bound " + sci(ref::kProduct));
      }
    });
  for (const int byte : {0, 46, 168, 254}) {
    std::vector<uint8_t> bytes(N * K / 32, 119);
    bytes.back() = uint8_t(byte);
    refused_naming("the MXFP8 scale byte " + std::to_string(byte), {"m.weight_scale", "byte " + std::to_string(byte) + ";"},
                   [&] { stage(codes, bytes, [](const Stage&) {}); });
  }

  // Each of the two codes at each place of a block, all other weights 0; the row after it has 448 or -448 there.
  std::vector<uint8_t> nan(128 * K);
  for (size_t n = 0; n < 128; ++n) nan[n * K + n * 7 % 80 * 32 + n / 4] = uint8_t((n % 2 ? 0x7E : 0x7F) | (n % 4 / 2) << 7);
  stage(nan, std::vector<uint8_t>(128 * K / 32, 119), [&](const Stage& s) {
    Floats in(5 * K, 1);
    std::fill_n(in.begin() + K, K, 0.0f);  // 0 times such a weight is not a number either
    for (const bool each : {true, false}) {
      const Floats got = product(s, in, each);
      size_t wrong = 0;
      for (size_t i = 0; i < got.size(); ++i)
        wrong += i % 2 ? double(got[i]) != (i / 128 == 1 ? 0 : i % 4 / 2 ? -1.75 : 1.75) : !std::isnan(got[i]);
      check(wrong == 0, std::string("MXFP8 weights 0x7F and 0xFF") + (each ? ", a row a pass" : ", five rows a pass") +
                            ": products that are not a number, and 448 beside them: " + std::to_string(wrong) + " of 640 wrong");
    }
  });
}

// The longest MXFP8 rows, the checkpoint's and a stage's limit: one lane's blocks hold 2^-7 and then only 2^-31, half a
// step of it, which each addition rounds away. The second row has the large value last.
void long_mxfp8_rows(Queue& q) {
  for (const size_t K : {6144, 8192}) {
    const size_t terms = K / 1024, blocks = K / 32;
    std::vector<uint8_t> codes(2 * K), bytes(2 * blocks, 96);
    for (size_t j = 0; j < terms; ++j) codes[j * 1024] = codes[K + j * 1024] = 0x38;  // 1, in every 32nd block
    bytes[0] = bytes[blocks + (terms - 1) * 32] = 120;
    const Written w({{"m.weight", "F8_E4M3", {2, K}, {codes.begin(), codes.end()}}, {"m.weight_scale", "U8", {2, blocks}, {bytes.begin(), bytes.end()}}});
    const Stage s(q, w.tensors, w.path(), "m.");
    const fn::Matrix m = s.matrix("m.weight");
    const double want = 0x1p-7 + double(terms - 1) * 0x1p-31;
    for (const bool each : {true, false}) {
      constexpr uint32_t T = 5;
      const View in = put(q, Floats(T * K, 1)), rounded = q.alloc(T * K * 4), y = q.alloc(T * 2 * 4);
      fn::encode_round(q, in, rounded, T, m.K);
      for (uint32_t t = 0; t < (each ? T : 1); ++t) fn::encode_mxfp8(q, m, rounded.at(t * K * 4), y.at(t * 2 * 4), each ? 1 : T);
      q.sync();
      const Floats got = get(y, T * 2);
      for (const size_t n : {0, 1}) {
        double worst = 0;
        for (size_t t = 0; t < T; ++t) {
          const double e = std::fabs(double(got[t * 2 + n]) - want) / want;
          worst = std::max(worst, std::isnan(e) ? INFINITY : e);
        }
        check(worst <= ref::kProduct, "an MXFP8 row of " + std::to_string(K) + (n ? ", large term last" : ", large term first") +
                                          (each ? ", a row a pass: " : ", five rows a pass: ") + sci(worst) + ", bound " + sci(ref::kProduct));
      }
    }
  }
}

// What a stage refuses is refused to a caller with a matrix or a table of its own too, by name and value, before anything
// is encoded: rows of 8192 values are multiplied, of 8224 not.
void direct_limits(Queue& q) {
  const auto encodes_nothing = [&](const std::string& what, const std::vector<std::string>& parts, const auto& call) {
    refused_naming(what, parts, call);
    check(!q.enc && !q.cb, "refused: " + what + ": nothing encoded");
    q.sync();  // where it was not refused, the next case starts clean
  };
  for (const uint32_t K : {8192u, 8224u, 48u}) {
    const View w = q.alloc(K), sc = q.alloc((K + 31) / 32), in = put(q, Floats(K, 1)), y = put(q, {-1});
    std::memset(w.host<uint8_t>(), 0x38, K);  // 1
    std::memset(sc.host<uint8_t>(), 127, (K + 31) / 32);
    const fn::Matrix m{w, sc, 1, K, "own.weight"};
    const auto call = [&] { fn::encode_mxfp8(q, m, in, y, 1); };
    if (K == 8192) {
      call(), q.sync();
      check(*y.host<float>() == 8192, "an MXFP8 row of the caller's own, 8192 ones: their sum");
      continue;
    }
    encodes_nothing("an MXFP8 row of the caller's own, " + std::to_string(K) + " values", {"own.weight", "rows of " + std::to_string(K) + " values"}, call);
    check(*y.host<float>() == -1, "refused: " + std::to_string(K) + " values: the result's buffer keeps its bytes");
  }
  const View rows = q.alloc(16), scales = q.alloc(2), out = q.alloc(32 * 4);
  for (const float f : {0x1p-127f, std::nextafter(0x1p-100f, 0.0f), std::nextafter(0x1p100f, INFINITY), NAN})
    encodes_nothing("table rows of the caller's own, global scale " + sci(f), {"the n-gram table holds the scale "},
                    [&] { fn::encode_table_rows(q, rows, scales, f, 1, 32, out); });

  // A stage's matrix by the loader's check of the shapes, which comes before the buffers.
  constexpr size_t K = 8224;
  const Written wide({{"m.weight", "F8_E4M3", {1, K}, std::string(K, 0x38)}, {"m.weight_scale", "U8", {1, K / 32}, std::string(K / 32, 0x70)}});
  refused_naming("a stage's MXFP8 row of 8224 values", {"m.weight", "rows of 8224 values"}, [&] { Stage(q, wide.tensors, wide.path(), "m."); });

  // A block of such rows by its constructor: encode would be halfway through when the product refuses. Streams of 8224
  // values, then 257 heads of 32.
  const std::pair<size_t, size_t> widths[] = {{K, 1}, {32, 257}};
  for (const auto& [D, Hv] : widths) {
    const size_t V = Hv * 32, C = 256 + V;
    const auto t = [](const std::string& name, const std::string& type, const std::vector<uint64_t>& shape, size_t bytes) {
      return fixture::T{"l." + name, type, shape, std::string(bytes, '\0')};
    };
    const std::string r = "attn_hyper_connection.", d = "linear_attn.";
    const Written w({t(r + "block_inject_weight.weight", "BF16", {1, D}, D * 2), t(r + "input_mix_weight_down.weight", "BF16", {8, D}, D * 16),
                     t(d + "A_log", "BF16", {Hv}, Hv * 2), t(d + "norm.weight", "BF16", {32}, 64),
                     t(d + "in_proj_qkv.weight", "F8_E4M3", {C, D}, C * D), t(d + "out_proj.weight", "F8_E4M3", {D, V}, D * V)});
    const Stage s(q, w.tensors, w.path(), "l.", false);
    refused_naming("a block with rows of 8224 values, " + std::to_string(D) + " a stream", {"l.: not a shape the DeltaNet kernels read"},
                   [&] { fn::DeltaNetBlock(q, *s.weights, *s.buffers, "l."); });
  }
}

// The n-gram table's rows as a stage loads them: every code under every row scale at both ends of the global scales it
// takes; one float further is refused, and so is the subnormal 2^-127.
void loaded_table(Queue& q) {
  const auto values = ref::e4m3_codes();
  const auto table = [&](float global, const auto& use) {
    auto tensors = fixture::model();
    std::erase_if(tensors, [](const fixture::T& t) { return !t.name.starts_with(fixture::kTable); });
    size_t block = 0;
    for (auto& t : tensors) {
      if (t.name.ends_with("_2")) t.data = fixture::f32(global);
      else if (t.name.ends_with("_scale"))
        for (char& c : t.data) c = char(block++ % 127);
      else
        for (size_t i = 0; i < t.data.size(); ++i) t.data[i] = char(i % 8 * 2 | (i % 8 * 2 + 1) << 4);
    }
    const Written w(tensors);
    std::vector<StageTensor> all;
    for (const auto& [name, i] : w.tensors.all()) all.push_back({name, i.file.substr(w.path().size() + 1), i.dtype, i.shape, i.offset, i.bytes});
    TableWindows t(w.path(), all);
    use(t);
  };
  constexpr uint32_t K = 160, kAll = 26;  // rows: 260 blocks, every row scale twice
  std::vector<uint64_t> ids;
  for (uint32_t i = 0; i < kAll; ++i) ids.push_back(i);
  for (const float global : {0x1p-100f, std::nextafter(0x1p-100f, 1.0f), 3.32423624e-5f, std::nextafter(0x1p100f, 1.0f), 0x1p100f})
    table(global, [&](TableWindows& t) {
      const View w = q.alloc(kAll * K / 2), sc = q.alloc(kAll * K / 16);
      t.gather(ids, {w.host<uint8_t>(), kAll * K / 2}, {sc.host<uint8_t>(), kAll * K / 16});
      for (const bool each : {true, false}) {
        const View out = q.alloc(kAll * K * 4);
        for (uint32_t r = 0; r < (each ? kAll : 1); ++r)
          fn::encode_table_rows(q, w.at(r * K / 2), sc.at(r * K / 16), t.scale(), each ? 1 : kAll, K, out.at(size_t(r) * K * 4));
        q.sync();
        size_t wrong = 0;
        for (uint32_t i = 0; i < kAll * K; ++i) {
          const uint8_t two = w.host<uint8_t>()[i / 2];
          const float want = float(ref::e2m1(i % 2 ? two >> 4 : two & 15) * values[sc.host<uint8_t>()[i / 16]] * double(global));
          wrong += !ref::same_bits({out.host<float>()[i]}, {want});
        }
        check(wrong == 0, "loaded table rows, global scale " + sci(global) + (each ? ", a row a pass: " : ", all in one: ") + std::to_string(wrong) + " of 4160 wrong");
      }
    });
  for (const float global : {0x1p-127f, std::nextafter(0x1p-100f, 0.0f), std::nextafter(0x1p100f, INFINITY)})
    refused_naming("the table's global scale " + sci(global), {fixture::kTable + "weight_scale_2 holds the scale "}, [&] { table(global, [](TableWindows&) {}); });
}

void lookups(Queue& q) {
  std::mt19937 rng(3);
  // Embeddings at 8 mod 16, as the checkpoint has them.
  constexpr uint32_t D = 96, S = 4, N = 50;
  const View e = q.alloc(N * D * 2 + 8).at(8), ids = q.alloc(5 * S * 4), h = q.alloc(5 * S * D * 4);
  for (uint32_t i = 0; i < N * D; ++i) e.host<uint16_t>()[i] = uint16_t(rng() % 0x7F80 | (rng() & 1) << 15);
  const uint32_t tokens[] = {49, 0, 7, 7, 31};
  const fn::Matrix table{e, {}, N, D};
  fn::encode_embedding(q, {D, S}, table, tokens, 5, ids, h);
  q.sync();
  size_t wrong = 0, next = 0;
  for (uint32_t i = 0; i < 5 * S * D; ++i) {
    const uint32_t id = tokens[i / (S * D)], got = h.host<uint32_t>()[i];
    wrong += got != uint32_t(e.host<uint16_t>()[id * D + i % D]) << 16;
    next += got != uint32_t(e.host<uint16_t>()[(id + 1) % N * D + i % D]) << 16;
  }
  check(wrong == 0, "embeddings in four streams: the table's bits");
  check(next > 0, "embeddings, caught: the next token's row");
  const uint32_t past[] = {0, N};
  const View last = e.at(size_t(N - 1) * D * 2);
  refused_untouched<std::length_error>(q, "an embedding matrix shorter than its shape", {ids, h},
                                       [&] { fn::encode_embedding(q, {D, S}, {e.at(2), {}, N, D}, tokens, 1, ids, h); });
  refused_untouched<std::length_error>(q, "an embedding matrix of one row, as all of them", {ids, h},
                                       [&] { fn::encode_embedding(q, {D, S}, {last, {}, N, D}, tokens + 1, 1, ids, h); });
  refused<std::out_of_range>("a token past the embedding matrix", [&] { fn::encode_embedding(q, {D, S}, table, past, 2, ids, h); });
  refused<std::length_error>("streams that do not fit", [&] { fn::encode_embedding(q, {D, S}, table, tokens, 5, ids, h.at(4)); });

  // Table rows: every code under every finite scale.
  constexpr uint32_t K = 160, rows = 320;
  const float scale = 3.7e-4f;
  const View w = q.alloc(rows * K / 2), sc = q.alloc(rows * K / 16), out = q.alloc(rows * K * 4);
  for (uint32_t i = 0; i < rows * K / 2; ++i) w.host<uint8_t>()[i] = uint8_t(i % 8 * 2 | (i % 8 * 2 + 1) << 4);
  for (uint32_t i = 0; i < rows * K / 16; ++i) sc.host<uint8_t>()[i] = uint8_t(i % 127);
  fn::encode_table_rows(q, w, sc, scale, rows, K, out);
  q.sync();
  wrong = 0, next = 0;
  for (uint32_t i = 0; i < rows * K; ++i) {
    const auto value = [&](uint32_t j) {
      const uint8_t byte = w.host<uint8_t>()[j / 2];
      return float(ref::e2m1(j % 2 ? byte >> 4 : byte & 15) * ref::e4m3(sc.host<uint8_t>()[j / 16])) * scale;
    };
    wrong += !ref::same_bits({out.host<float>()[i]}, {value(i)});
    next += !ref::same_bits({out.host<float>()[i]}, {value(i ^ 1)});
  }
  check(wrong == 0, "n-gram table rows unpacked: the reference's bits");
  check(next > 0, "n-gram table rows, caught: the two codes of a byte swapped");
  refused<std::length_error>("more table rows than fit", [&] { fn::encode_table_rows(q, w, sc, scale, rows + 1000, K, out); });
}

void real(Queue& q, const std::string& fixtures, const std::string& dir) {
  const std::string layer = "model.language_model.layers.0.", embed = "model.language_model.embed_tokens.weight";
  const ref::Tensors t(dir);
  const ref::Layer0 l(fixtures, t);
  const ref::Block b(t, layer);
  {
    const Stage stage(q, t, dir, layer);
    for (const size_t T : {1, 19}) {
      // Streams as layer 0 gets them, then four that differ: other tokens' rows.
      operators(q, stage, b, layer, {l.in.begin(), l.in.begin() + long(T * l.W)}, "layer 0");
      Floats mixed(T * l.W);
      for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = l.in[(i / l.W * 4 + i % l.W / l.D) * l.W + i % l.D];
      operators(q, stage, b, layer, mixed, "layer 0, four different streams");
    }
    const fn::DeltaNetBlock block(q, *stage.weights, *stage.buffers, layer);
    fn::State state = block.state(q);
    const auto part = [&](const Floats& h, size_t from, size_t to) {
      return l.worst(Floats(h.begin() + long(from * l.W), h.begin() + long(to * l.W)), from, to);
    };
    const Floats h = run(q, block, l.in, l.chunks, state);
    const std::pair<size_t, const char*> parts[] = {{512, "a chunk of 512"}, {597, "the next 85"}, {600, "three decode steps"}};
    size_t from = 0;
    for (const auto& [to, what] : parts) {
      const double e = part(h, from, to);
      check(e < ref::kStreams, std::string("layer 0's four streams against the published code, ") + what + ": " + sci(e));
      from = to;
    }
    const double fresh = part(run(q, block, l.in, l.chunks, state, false), 512, 600);
    check(fresh > ref::kStreams, "layer 0, caught: the state not carried (" + sci(fresh) + ")");
  }
  // The embedding matrix in place.
  const Stage stage(q, t, dir, embed);
  std::vector<uint32_t> tokens(l.tokens.begin(), l.tokens.end());
  const uint32_t T = uint32_t(tokens.size());
  const View ids = q.alloc(size_t(T) * 16), h = q.alloc(size_t(T) * l.W * 4);
  fn::encode_embedding(q, shape(b.shape), stage.matrix(embed), tokens.data(), T, ids, h);
  q.sync();
  check(ref::same_bits(get(h, l.in.size()), l.in), "the checkpoint's embeddings of 600 tokens in four streams: its bits");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: %s FIXTURES [CHECKPOINT]\n", argv[0]), 2;
  @autoreleasepool {
    try {
      Queue q;
      q.open();
      lookups(q);
      rounding(q);
      scales(q);
      loaded_mxfp8(q);
      long_mxfp8_rows(q);
      direct_limits(q);
      loaded_table(q);
      small(q, argv[1]);
      if (argc > 2) real(q, argv[1], argv[2]);
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
