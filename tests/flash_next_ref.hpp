// The CPU reference of Qwen3.8-Flash-Next's DeltaNet block and lookups, one plain function beside each Metal kernel,
// and the reader of the fixtures' and the checkpoint's tensors. flash_next_tests.cpp holds it to the published model
// code's values; metal_flash_next_tests.mm holds the kernels to it. R is double for the reference; float previews
// the rounding a float32 kernel has.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace flash_next {

// The error bounds, set before the first kernel ran.
// A lookup or a rounding to a coarser format: the same bits.
// A matrix product: 1e-6 of the sum of |w x| behind the value (float32's step is 6e-8; the node's kernels are held to
// the same).
constexpr double kProduct = 1e-6;
// The other operators, against the reference on the kernel's own inputs: 1e-5 of the largest value of the row.
constexpr double kOperator = 1e-5;
// The four streams after the block, against the published code: half a step of BF16, the format they cross to the next
// Mac in, at the size of the stream's row. (The published code's own BF16 run is up to 4.3e-2 rms away from its
// float32 run.)
constexpr double kStreams = 1.0 / 512;

struct Tensor {
  std::string dtype, file;
  std::vector<uint64_t> shape;
  uint64_t offset = 0, bytes = 0;  // in the file
};

// The tensors of a safetensors file, or of a checkpoint directory by its index. Read one at a time.
class Tensors {
 public:
  explicit Tensors(const std::string& path) {
    if (path.ends_with(".safetensors")) {
      add(path);
      return;
    }
    std::ifstream f(path + "/model.safetensors.index.json");
    if (!f) throw std::runtime_error("no index in " + path);
    std::map<std::string, bool> files;
    const auto index = nlohmann::json::parse(f);
    for (const auto& [name, file] : index.at("weight_map").items()) files[file.get<std::string>()] = true;
    for (const auto& [file, _] : files) add(path + "/" + file);
  }
  const std::map<std::string, Tensor>& all() const { return tensors_; }
  const Tensor& at(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("no tensor " + name);
    return it->second;
  }
  // A tensor's bytes, or `bytes` of them after the first `from`.
  std::vector<uint8_t> raw(const std::string& name, uint64_t from = 0, uint64_t bytes = 0) const {
    const Tensor& t = at(name);
    if (from > t.bytes || bytes > t.bytes - from || (!bytes && from)) throw std::runtime_error("not within " + name);
    std::vector<uint8_t> v(size_t(bytes ? bytes : t.bytes));
    std::ifstream f(t.file, std::ios::binary);
    f.seekg(std::streamoff(t.offset + from));
    if (!f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size()))) throw std::runtime_error("short read of " + name);
    return v;
  }
  std::vector<float> floats(const std::string& name) const {
    const bool half = at(name).dtype == "BF16";
    if (!half && at(name).dtype != "F32") throw std::runtime_error(name + " is not BF16 or F32");
    const auto b = raw(name);
    std::vector<float> v(b.size() / (half ? 2 : 4));
    for (size_t i = 0; i < v.size(); ++i) {
      uint32_t u = 0;
      std::memcpy(&u, b.data() + i * (half ? 2 : 4), half ? 2 : 4);
      if (half) u <<= 16;
      std::memcpy(&v[i], &u, 4);
    }
    return v;
  }
  std::vector<int64_t> ints(const std::string& name) const {
    if (at(name).dtype != "I64") throw std::runtime_error(name + " is not I64");
    const auto b = raw(name);
    std::vector<int64_t> v(b.size() / 8);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  }

 private:
  // Adds a file's tensors. Each must have the bytes its type and shape need, all of them in the file, so the readers
  // above can size their copies by either.
  void add(const std::string& file) {
    static const std::map<std::string, uint64_t> widths{{"I64", 8}, {"F32", 4}, {"BF16", 2}, {"F8_E4M3", 1}, {"U8", 1}};
    std::ifstream f(file, std::ios::binary);
    f.seekg(0, std::ios::end);
    const uint64_t size = f ? uint64_t(f.tellg()) : 0;
    f.seekg(0);
    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char*>(&n), 8)) throw std::runtime_error("cannot read " + file);
    if (n > size - 8) throw std::runtime_error(file + ": a header longer than the file");
    std::string text(size_t(n), '\0');
    f.read(text.data(), std::streamsize(n));
    const auto header = nlohmann::json::parse(text);
    for (const auto& [name, i] : header.items()) {
      if (name == "__metadata__") continue;
      const auto range = i.at("data_offsets").get<std::vector<uint64_t>>();
      const auto shape = i.at("shape").get<std::vector<uint64_t>>();
      const std::string dtype = i.at("dtype");
      if (range.size() != 2 || range[0] > range[1] || range[1] > size - 8 - n) throw std::runtime_error(name + " is not within " + file);
      const auto width = widths.find(dtype);
      if (width == widths.end()) throw std::runtime_error(name + ": unknown type " + dtype);
      uint64_t bytes = width->second;
      for (const uint64_t d : shape) {
        if (d && bytes > size / d) throw std::runtime_error(name + ": a shape larger than " + file);
        bytes *= d;
      }
      if (bytes != range[1] - range[0]) throw std::runtime_error(name + ": bytes that are not its type and shape's");
      tensors_[name] = {dtype, file, shape, 8 + n + range[0], bytes};
    }
  }
  std::map<std::string, Tensor> tensors_;
};

inline double e4m3(uint8_t b) {
  if ((b & 127) == 127) return NAN;
  const int e = b >> 3 & 15, m = b & 7;
  return (b & 128 ? -1 : 1) * (e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6));
}
// The value of every E4M3 code by counting, without the decoder above: from 0 each code is one step more, of 2^-9 up to
// the code 16 and twice as large after every eighth from there; 127, after 448, is not a number. The top bit is the sign.
inline std::array<double, 256> e4m3_codes() {
  std::array<double, 256> t{};
  double v = 0, step = 1.0 / 512;
  for (size_t c = 0; c < 127; ++c, v += step) {
    if (c >= 16 && c % 8 == 0) step *= 2;
    t[c] = v, t[c + 128] = -v;
  }
  t[127] = t[255] = NAN;
  return t;
}
inline double e2m1(uint8_t v) {
  static const double m[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (v & 8 ? -1 : 1) * m[v & 7];
}

template <class F>
void parallel(size_t n, const F& f) {
  const size_t workers = std::min<size_t>(n, std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
  std::vector<std::thread> pool;
  for (size_t w = 0; w < workers; ++w)
    pool.emplace_back([&, w] {
      for (size_t i = w; i < n; i += workers) f(i);
    });
  for (auto& t : pool) t.join();
}

struct Matrix {
  size_t N = 0, K = 0;
  std::vector<double> w;  // exact: BF16, or E4M3 times a power of two, which reaches 2^136, past a float
  bool rounds = false;   // MXFP8: the input is rounded to the same format first
};

// E4M3 codes, 32 of them times 2^(their scale byte - 127); the byte 255 is not a number, nor are the codes 0x7F and 0xFF.
inline std::vector<double> mxfp8(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales) {
  std::vector<double> w(codes.size());
  for (size_t j = 0; j < w.size(); ++j) w[j] = scales[j / 32] == 255 ? NAN : std::ldexp(e4m3(codes[j]), scales[j / 32] - 127);
  return w;
}

inline Matrix matrix(const Tensors& t, const std::string& name) {
  const Tensor& i = t.at(name);
  if (i.shape.size() != 2) throw std::runtime_error(name + " is not a matrix");
  Matrix m{size_t(i.shape[0]), size_t(i.shape[1]), {}, i.dtype == "F8_E4M3"};
  if (!m.rounds) {
    const auto w = t.floats(name);
    m.w.assign(w.begin(), w.end());
    return m;
  }
  const Tensor& scale = t.at(name + "_scale");
  if (scale.dtype != "U8" || i.shape[1] % 32 || scale.shape != std::vector<uint64_t>{i.shape[0], i.shape[1] / 32})
    throw std::runtime_error(name + " does not have a scale byte for each 32 values");
  m.w = mxfp8(t.raw(name), t.raw(name + "_scale"));
  return m;
}

// The same bits, so 0 and -0 differ.
inline bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// A row's values at MXFP8 precision: 32 values share the smallest power of two that keeps them within E4M3's 448.
template <class R>
void round_mxfp8(const R* x, size_t n, R* y) {
  for (size_t b = 0; b < n; b += 32) {
    double top = 0;
    for (size_t i = b; i < b + 32; ++i) top = std::max(top, std::fabs(double(x[i])));
    int k = 0;
    if (top > 0) k = std::ilogb(top) - 8 + (std::ldexp(top, -std::ilogb(top)) > 1.75);
    for (size_t i = b; i < b + 32; ++i) {
      const double v = double(x[i]);
      const int step = (v != 0 ? std::max(std::ilogb(v), k - 6) : k - 6) - 3;
      y[i] = R(std::ldexp(std::nearbyint(std::ldexp(v, -step)), step));
    }
  }
}

// The sum of n terms in 64 lanes, as wide as the kernels sum: in float32 one long sum would be off by far more than theirs.
template <class R, class F>
R sum(size_t n, const F& term) {
  R lane[64] = {};
  for (size_t i = 0; i < n; ++i) lane[i % 64] += term(i);
  for (size_t w = 32; w; w /= 2)
    for (size_t i = 0; i < w; ++i) lane[i] += lane[i + w];
  return lane[0];
}

// y [T][N] = W x, x [T][K]; in `size` (when given) the sum of |w x| behind each value.
template <class R>
std::vector<R> product(const Matrix& m, const std::vector<R>& x, std::vector<double>* size = nullptr) {
  const size_t T = x.size() / m.K;
  std::vector<R> y(T * m.N), in = x;
  if (size) size->assign(T * m.N, 0);
  if (m.rounds)
    for (size_t t = 0; t < T; ++t) round_mxfp8(&x[t * m.K], m.K, &in[t * m.K]);
  parallel(m.N, [&](size_t n) {
    const double* w = &m.w[n * m.K];
    for (size_t t = 0; t < T; ++t) {
      const R* v = &in[t * m.K];
      y[t * m.N + n] = sum<R>(m.K, [&](size_t k) { return R(w[k]) * v[k]; });
      if (size)
        for (size_t k = 0; k < m.K; ++k) (*size)[t * m.N + n] += std::fabs(w[k] * double(v[k]));
    }
  });
  return y;
}

// Faults the tests put into the reference to see that the bounds catch them.
enum class Fault { kNone, kSiluGate, kSharedNormWeight, kWholeRowNorm, kNoQuarter, kSumStreams, kStreamOrder, kHeadOrder, kNoRounding, kConvOrder, kInjectOnce };

template <class R>
R sigmoid(R v) { return R(1) / (R(1) + std::exp(-v)); }

struct Shape {
  size_t D = 0, S = 0, L = 0, Hk = 0, Hv = 0, Dk = 128, Dv = 0;
  size_t conv() const { return 2 * Hk * Dk + Hv * Dv; }
  size_t values() const { return Hv * Dv; }
};

// Each stream's row of D values to unit rms, times 1 + its own weights.
template <class R>
std::vector<R> stream_norm(const Shape& s, const std::vector<float>& w, const std::vector<R>& h, Fault f = Fault::kNone) {
  std::vector<R> n(h.size());
  const size_t D = f == Fault::kWholeRowNorm ? s.D * s.S : s.D, W = s.D * s.S;
  for (size_t r = 0; r < h.size(); r += D) {
    const R scale = R(1) / std::sqrt(sum<R>(D, [&](size_t d) { return h[r + d] * h[r + d]; }) / R(D) + R(1e-6));
    for (size_t d = 0; d < D; ++d) n[r + d] = h[r + d] * scale * (R(1) + R(w[f == Fault::kSharedNormWeight ? d % s.D : (r + d) % W]));
  }
  return n;
}
template <class R>
void low_rank_silu(const Shape& s, std::vector<R>& v, Fault f = Fault::kNone) {
  for (R& x : v) {
    const R q = f == Fault::kNoQuarter ? x : x / R(s.S);
    x = q * sigmoid(q);
  }
}
// The block's input: the mean over the streams of sigmoid(up) times the normed stream.
template <class R>
std::vector<R> mix(const Shape& s, const std::vector<R>& up, const std::vector<R>& normed, Fault f = Fault::kNone) {
  std::vector<R> out(up.size() / s.S);
  for (size_t i = 0; i < out.size(); ++i) {
    const size_t t = i / s.D, d = i % s.D;
    R all = 0;
    for (size_t k = 0; k < s.S; ++k) {
      const size_t at = (t * s.S + k) * s.D + d;
      all += sigmoid(up[at]) * normed[at];
    }
    out[i] = f == Fault::kSumStreams ? all : all / R(s.S);
  }
  return out;
}
// Stream k gets the block's output times 2 sigmoid(raw[k] / 4).
template <class R>
void inject(const Shape& s, const std::vector<R>& raw, const std::vector<R>& y, std::vector<R>& h, Fault f = Fault::kNone) {
  for (size_t i = 0; i < h.size(); ++i) {
    const size_t t = i / (s.D * s.S), k = i / s.D % s.S;
    const R g = sigmoid(raw[t * s.S + (f == Fault::kStreamOrder ? s.S - 1 - k : k)] / R(s.S));
    h[i] += y[t * s.D + i % s.D] * (f == Fault::kInjectOnce ? g : R(2) * g);
  }
}
// Four taps a channel over the last three inputs and the row, then silu. state [3][C], oldest first.
template <class R>
void conv(const std::vector<float>& w, std::vector<R>& x, std::vector<R>& state, Fault f = Fault::kNone) {
  const size_t C = w.size() / 4, T = x.size() / C;
  for (size_t c = 0; c < C; ++c)
    for (size_t t = 0; t < T; ++t) {
      const R v = x[t * C + c], in[4] = {state[c], state[C + c], state[2 * C + c], v};
      R o = 0;
      for (int k = 0; k < 4; ++k) o += R(w[c * 4 + size_t(f == Fault::kConvOrder ? 3 - k : k)]) * in[k];
      x[t * C + c] = o * sigmoid(o);
      state[c] = in[1], state[C + c] = in[2], state[2 * C + c] = v;
    }
}
// a becomes the decay exp(-exp(A_log) softplus(a + dt_bias)), b the write strength sigmoid(b).
template <class R>
void gates(const std::vector<float>& A_log, const std::vector<float>& dt_bias, std::vector<R>& a, std::vector<R>& b) {
  const size_t H = A_log.size();
  for (size_t i = 0; i < a.size(); ++i) {
    const R x = a[i] + R(dt_bias[i % H]);
    const R soft = x > R(20) ? x : std::log(R(1) + std::exp(x));
    a[i] = std::exp(-std::exp(R(A_log[i % H])) * soft);
    b[i] = sigmoid(b[i]);
  }
}
// state [Hv Dv][Dk]: a decays it, b (v - S k) k is written, the output is S q; three value heads read one key head.
template <class R>
std::vector<R> recurrence(const Shape& s, const std::vector<R>& qkv, const std::vector<R>& a, const std::vector<R>& b, std::vector<R>& state, Fault f = Fault::kNone,
                          std::vector<R>* size = nullptr) {
  const size_t C = s.conv(), T = qkv.size() / C, V = s.values();
  std::vector<R> y(T * V);
  if (size) size->assign(T * V, 0);
  parallel(s.Hv, [&](size_t h) {
    std::vector<R> q(s.Dk), k(s.Dk);
    const size_t key = f == Fault::kHeadOrder ? h % s.Hk : h / (s.Hv / s.Hk);
    for (size_t t = 0; t < T; ++t) {
      const R *row = &qkv[t * C], *q0 = row + key * s.Dk, *k0 = q0 + s.Hk * s.Dk, *v = row + 2 * s.Hk * s.Dk + h * s.Dv;
      const R qq = sum<R>(s.Dk, [&](size_t d) { return q0[d] * q0[d]; }), kk = sum<R>(s.Dk, [&](size_t d) { return k0[d] * k0[d]; });
      const R qs = R(1) / (std::sqrt(qq + R(1e-6)) * std::sqrt(R(s.Dk))), ks = R(1) / std::sqrt(kk + R(1e-6));
      for (size_t d = 0; d < s.Dk; ++d) q[d] = q0[d] * qs, k[d] = k0[d] * ks;
      for (size_t r = 0; r < s.Dv; ++r) {
        R* S = &state[(h * s.Dv + r) * s.Dk];
        for (size_t d = 0; d < s.Dk; ++d) S[d] *= a[t * s.Hv + h];
        const R write = (v[r] - sum<R>(s.Dk, [&](size_t d) { return S[d] * k[d]; })) * b[t * s.Hv + h];
        for (size_t d = 0; d < s.Dk; ++d) S[d] += k[d] * write;
        y[t * V + h * s.Dv + r] = sum<R>(s.Dk, [&](size_t d) { return S[d] * q[d]; });
        if (size) (*size)[t * V + h * s.Dv + r] = sum<R>(s.Dk, [&](size_t d) { return std::fabs(S[d] * q[d]); });
      }
    }
  });
  return y;
}
// Each head's row to unit rms, times its weights, times sigmoid(z).
template <class R>
std::vector<R> gated_norm(const std::vector<float>& w, const std::vector<R>& y, const std::vector<R>& z, Fault f = Fault::kNone) {
  std::vector<R> o(y.size());
  for (size_t r = 0; r < y.size(); r += w.size()) {
    const R scale = R(1) / std::sqrt(sum<R>(w.size(), [&](size_t d) { return y[r + d] * y[r + d]; }) / R(w.size()) + R(1e-6));
    for (size_t d = 0; d < w.size(); ++d) o[r + d] = y[r + d] * scale * R(w[d]) * sigmoid(z[r + d]) * (f == Fault::kSiluGate ? z[r + d] : R(1));
  }
  return o;
}

template <class R>
struct State {
  std::vector<R> conv, S;
  explicit State(const Shape& s) : conv(3 * s.conv()), S(s.values() * s.Dk) {}
};

// A layer's block, from its norm to the residual update of the four streams.
struct Block {
  Shape shape;
  std::vector<float> norm, conv_w, A_log, dt_bias, out_norm;
  Matrix down, up, inj, qkv, z, a, b, out;

  Block(const Tensors& t, const std::string& layer) {
    const std::string r = layer + "attn_hyper_connection.", d = layer + "linear_attn.";
    norm = t.floats(r + "hc_norm.weight");
    down = matrix(t, r + "input_mix_weight_down.weight"), up = matrix(t, r + "input_mix_weight_up.weight");
    inj = matrix(t, r + "block_inject_weight.weight");
    qkv = matrix(t, d + "in_proj_qkv.weight"), z = matrix(t, d + "in_proj_z.weight"), out = matrix(t, d + "out_proj.weight");
    a = matrix(t, d + "in_proj_a.weight"), b = matrix(t, d + "in_proj_b.weight");
    conv_w = t.floats(d + "conv1d.weight"), A_log = t.floats(d + "A_log"), dt_bias = t.floats(d + "dt_bias");
    out_norm = t.floats(d + "norm.weight");
    shape = {out.N, inj.N, down.N, 0, A_log.size(), 128, out_norm.size()};
    shape.Hk = (qkv.N - shape.values()) / (2 * shape.Dk);
  }

  template <class R>
  struct Result {
    std::vector<R> mixed, inject, delta;
  };
  // h [T][S D] becomes the streams after the block.
  template <class R>
  Result<R> operator()(std::vector<R>& h, State<R>& state, Fault f = Fault::kNone) const {
    const auto by = [&](const Matrix& m, const std::vector<R>& x) {
      if (f != Fault::kNoRounding || !m.rounds) return product(m, x);
      Matrix plain = m;
      plain.rounds = false;
      return product(plain, x);
    };
    const auto n = stream_norm(shape, norm, h, f);
    auto low = by(down, n);
    low_rank_silu(shape, low, f);
    Result<R> r;
    r.mixed = mix(shape, by(up, low), n, f);
    const auto raw = by(inj, n);
    auto x = by(qkv, r.mixed), av = by(a, r.mixed), bv = by(b, r.mixed);
    conv(conv_w, x, state.conv, f);
    gates(A_log, dt_bias, av, bv);
    const auto y = recurrence(shape, x, av, bv, state.S, f);
    r.delta = by(out, gated_norm(out_norm, y, by(z, r.mixed), f));
    inject(shape, raw, r.delta, h, f);
    for (const R v : raw) r.inject.push_back(R(2) * sigmoid(v / R(shape.S)));
    return r;
  }
};

// The largest difference of a row of `width` values over the row's rms (or its largest value).
template <class A, class B>
double worst(const std::vector<A>& got, const std::vector<B>& want, size_t width, bool by_max = false) {
  if (got.size() != want.size() || got.empty()) return INFINITY;
  double w = 0;
  for (size_t r = 0; r < want.size(); r += width) {
    double e = 0, squares = 0, top = 0;
    for (size_t i = r; i < r + width; ++i) {
      const double d = std::fabs(double(got[i]) - double(want[i]));
      e = std::isnan(d) ? INFINITY : std::max(e, d);
      squares += double(want[i]) * double(want[i]), top = std::max(top, std::fabs(double(want[i])));
    }
    w = std::max(w, e == 0 ? 0 : e / (by_max ? top : std::sqrt(squares / double(width))));
  }
  return w;
}

// layer0.safetensors: 600 tokens through layer 0, in chunks, and the published output and injection weights of 12 rows.
struct Layer0 {
  std::vector<int64_t> tokens, chunks, rows;
  std::vector<float> inject, delta;
  std::vector<float> in;  // [tokens][S D], each token's embedding in all four streams
  size_t D = 2560, W = 4 * D;

  Layer0(const std::string& fixtures, const Tensors& checkpoint) {
    const Tensors f(fixtures + "/layer0.safetensors");
    tokens = f.ints("tokens"), chunks = f.ints("chunks"), rows = f.ints("rows");
    inject = f.floats("inject"), delta = f.floats("delta");
    for (const int64_t id : tokens) {
      const auto e = checkpoint.raw("model.language_model.embed_tokens.weight", uint64_t(id) * D * 2, D * 2);
      for (size_t i = 0; i < W; ++i) {
        const uint32_t u = uint32_t(e[2 * (i % D)] | e[2 * (i % D) + 1] << 8) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        in.push_back(v);
      }
    }
  }
  // The streams h of rows from .. to - 1 against the published ones: the embedding plus the output times its weight.
  template <class R>
  double worst(const std::vector<R>& h, size_t from, size_t to) const {
    double e = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const size_t t = size_t(rows[i]);
      if (t < from || t >= to) continue;
      std::vector<double> want(W);
      for (size_t j = 0; j < W; ++j) want[j] = double(in[t * W + j]) + double(delta[i * D + j % D]) * double(inject[i * 4 + j / D]);
      const std::vector<R> got(h.begin() + long((t - from) * W), h.begin() + long((t - from + 1) * W));
      e = std::max(e, flash_next::worst(got, want, D));
    }
    return e;
  }
};

}  // namespace flash_next
