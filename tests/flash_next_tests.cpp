// ragon-flash-next-tests FIXTURES [DIR]: the CPU reference of the advisor's DeltaNet block (flash_next_ref.hpp) against
// the published model code's values, on a small block with four different streams (tiny.safetensors) and, with the
// checkpoint's directory, on layer 0's own weights (layer0.safetensors); the activation rounding and the n-gram table's
// row numbers exactly. Each fault of flash_next::Fault must leave the bound. Host only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "backend/metal/ngram_rows.hpp"
#include "flash_next_ref.hpp"

using namespace flash_next;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
std::string sci(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2e", v);
  return b;
}

template <class R>
std::vector<R> as(const std::vector<float>& v) { return {v.begin(), v.end()}; }
template <class R>
std::vector<R> slice(const std::vector<R>& v, size_t from, size_t to) { return {v.begin() + long(from), v.begin() + long(to)}; }

const std::string kLayer = "model.language_model.layers.0.";
const std::pair<Fault, const char*> kFaults[] = {
    {Fault::kSiluGate, "a silu output gate"},          {Fault::kSharedNormWeight, "one stream's norm weights for all"},
    {Fault::kWholeRowNorm, "one norm over all streams"}, {Fault::kNoQuarter, "no division by the stream count"},
    {Fault::kSumStreams, "the streams' sum, not mean"}, {Fault::kStreamOrder, "injection weights in reverse"},
    {Fault::kHeadOrder, "key heads in turn"},           {Fault::kNoRounding, "activations not rounded"},
    {Fault::kConvOrder, "the taps in reverse"},         {Fault::kInjectOnce, "an injection without its 2"}};

// The streams after the block, run in the chunks given, the state carried; without `carry` each chunk starts afresh.
template <class R>
std::vector<R> run(const Block& b, std::vector<R> h, const std::vector<int64_t>& chunks, Fault f = Fault::kNone, State<R>* end = nullptr,
                   typename Block::Result<R>* all = nullptr, bool carry = true) {
  State<R> state(b.shape);
  const size_t W = b.shape.D * b.shape.S;
  size_t at = 0;
  std::vector<R> out;
  for (const int64_t n : chunks) {
    if (!carry) state = State<R>(b.shape);
    auto part = slice(h, at * W, (at + size_t(n)) * W);
    const auto r = b(part, state, f);
    out.insert(out.end(), part.begin(), part.end());
    if (all) {
      all->mixed.insert(all->mixed.end(), r.mixed.begin(), r.mixed.end());
      all->inject.insert(all->inject.end(), r.inject.begin(), r.inject.end());
      all->delta.insert(all->delta.end(), r.delta.begin(), r.delta.end());
    }
    at += size_t(n);
  }
  if (end) *end = state;
  return out;
}

void small(const std::string& dir) {
  const Tensors t(dir + "/tiny.safetensors");
  const Block b(t, kLayer);
  const Shape& s = b.shape;
  const auto in = t.floats("in.streams"), want = t.floats("out.streams");
  const std::vector<int64_t> chunks{7, 1, 3, 1};
  State<double> state(s);
  Block::Result<double> r;
  const auto h = run(b, as<double>(in), chunks, Fault::kNone, &state, &r);
  const auto near = [&](const char* what, const std::vector<double>& got, const char* name, size_t width) {
    const double e = worst(got, t.floats(name), width);
    check(e < 1e-5, std::string("small block, ") + what + ": " + sci(e) + " of a row's rms");
  };
  near("the mixed input", r.mixed, "out.mixed", s.D);
  near("the injection weights", r.inject, "out.inject", s.S);
  near("the DeltaNet's output", r.delta, "out.delta", s.D);
  near("the four streams", h, "out.streams", s.D);
  near("the recurrent state", state.S, "out.state", s.Dv * s.Dk);
  const auto kept = t.floats("out.conv_state");  // the published cache keeps one input more than the taps need
  check(worst(state.conv, slice(kept, s.conv(), kept.size()), s.conv()) < 1e-5, "small block, the taps' state");
  const double f32 = worst(run(b, in, chunks), want, s.D);
  check(f32 < kStreams, "small block in float32: " + sci(f32));
  for (const auto& [fault, name] : kFaults) {
    const double e = worst(run(b, as<double>(in), chunks, fault), want, s.D);
    check(e > kStreams, std::string("caught: ") + name + " (" + sci(e) + ")");
  }
  const double fresh = worst(run(b, as<double>(in), chunks, Fault::kNone, static_cast<State<double>*>(nullptr), static_cast<Block::Result<double>*>(nullptr), false), want, s.D);
  check(fresh > kStreams, "caught: the state not carried (" + sci(fresh) + ")");

  const auto x = t.floats("round.x"), y = t.floats("round.y");
  std::vector<float> got(x.size());
  for (size_t i = 0; i < x.size(); i += 64) round_mxfp8(&x[i], 64, &got[i]);
  check(same_bits(got, y), "activations rounded to MXFP8: the published bits");
  const auto zero = std::find_if(got.begin(), got.end(), [](float v) { return v == 0 && std::signbit(v); });
  check(zero != got.end(), "activations rounded to MXFP8: a zero that keeps its sign");
  if (zero != got.end()) *zero = 0;
  check(!same_bits(got, y), "activations rounded to MXFP8, caught: one zero without its sign");
}

// Files whose header does not say what they hold: refused, not read past their end. And the weights of every scale byte.
void reader() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("ragon-flash-next-" + std::to_string(std::random_device{}()));
  if (!fs::create_directory(dir)) return check(false, "no directory for the reader's files");
  const std::string file = (dir / "t.safetensors").string();
  const auto write = [&](const std::string& tensors, size_t bytes, uint64_t longer = 0) {
    const std::string header = "{" + tensors + "}";
    const uint64_t n = header.size() + longer;
    std::ofstream f(file, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << header;
    for (size_t i = 0; i < bytes; ++i) f.put(char(i));
  };
  const auto tensor = [](const std::string& name, const char* dtype, const char* shape, const char* range) {
    return "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":" + range + "}";
  };
  const auto refused = [&](const std::string& what, const auto& read) {
    bool right = false;
    try {
      read(Tensors(file));
    } catch (const std::runtime_error&) {
      right = true;
    }
    check(right, "the reader refuses " + what);
  };
  const auto ints = [](const Tensors& t) { t.ints("t"); };
  write(tensor("t", "I64", "[2]", "[0,16]"), 16);
  check(Tensors(file).ints("t") == std::vector<int64_t>{0x0706050403020100, 0x0F0E0D0C0B0A0908}, "the reader takes two integers");
  refused("bytes past a tensor's end", [](const Tensors& t) { t.raw("t", 8, 16); });
  refused("integers as floats", [](const Tensors& t) { t.floats("t"); });
  refused("a list as a matrix", [](const Tensors& t) { matrix(t, "t"); });
  for (const char* dtype : {"F32", "BF16", "U8"}) {
    write(tensor("t", dtype, dtype[0] == 'F' ? "[4]" : dtype[0] == 'B' ? "[8]" : "[16]", "[0,16]"), 16);
    refused(std::string(dtype) + " as integers", ints);
  }
  write(tensor("t", "F64", "[2]", "[0,16]"), 16);
  refused("a type it does not know", ints);
  write(tensor("t", "I64", "[2]", "[0,12]"), 16);
  refused("half an integer", ints);
  write(tensor("t", "I64", "[1]", "[0,16]"), 16);
  refused("more bytes than the shape's", ints);
  write(tensor("t", "I64", "[3]", "[0,16]"), 16);
  refused("fewer bytes than the shape's", ints);
  write(tensor("t", "I64", "[4294967296,4294967296,2]", "[0,0]"), 16);
  refused("a shape whose size overflows", ints);
  write(tensor("t", "I64", "[2]", "[16,0]"), 16);
  refused("a range that ends before it starts", ints);
  write(tensor("t", "I64", "[2]", "[8,24]"), 16);
  refused("a range past the file's end", ints);
  write(tensor("t", "I64", "[2]", "[0,16]"), 16, 1000);
  refused("a header longer than the file", ints);
  const auto scales = [&](const char* dtype, const char* shape) {
    write(tensor("t", "F8_E4M3", "[2,64]", "[0,128]") + "," + tensor("t_scale", dtype, shape, "[128,132]"), 132);
  };
  scales("U8", "[2,2]");
  check(matrix(Tensors(file), "t").w.size() == 128, "the reader takes an MXFP8 matrix");
  scales("U8", "[4]");
  refused("scales of another shape", [](const Tensors& t) { matrix(t, "t"); });
  scales("BF16", "[2,1]");
  refused("scales of another type", [](const Tensors& t) { matrix(t, "t"); });

  // Row n has the scale byte n in all its blocks: every code there, and 32 weights of 256 against inputs of 1.
  const auto rows = [&](size_t K, const auto& code) {
    const std::string k = std::to_string(K), end = std::to_string(256 * K), all = std::to_string(256 * K + 8 * K);
    write(tensor("t", "F8_E4M3", ("[256," + k + "]").c_str(), ("[0," + end + "]").c_str()) + "," +
              tensor("t_scale", "U8", ("[256," + std::to_string(K / 32) + "]").c_str(), ("[" + end + "," + all + "]").c_str()), 0);
    std::ofstream f(file, std::ios::binary | std::ios::app);
    for (size_t i = 0; i < 256 * K; ++i) f.put(char(code(i % K)));
    for (size_t i = 0; i < 8 * K; ++i) f.put(char(i / (K / 32)));
    f.close();
    return matrix(Tensors(file), "t");
  };
  const Matrix codes = rows(256, [](size_t k) { return k; }), ones = rows(32, [](size_t) { return 0x78; });
  const auto sums = product(ones, std::vector<double>(32, 1));
  const auto values = e4m3_codes();
  check(values[0x01] == 1.0 / 512 && values[0x38] == 1 && values[0x7E] == 448 && values[0xFE] == -448, "E4M3 by counting: 2^-9, 1 and 448");
  size_t wrong = 0, off = 0;
  double scale = 1;
  for (int i = 0; i < 127; ++i) scale /= 2;
  for (size_t n = 0; n < 256; ++n, scale *= 2) {
    for (size_t k = 0; k < 256; ++k) {
      const double w = codes.w[n * 256 + k];
      wrong += n == 255 || k % 128 == 127 ? !std::isnan(w) : w != scale * values[k];
    }
    off += n == 255 ? !std::isnan(sums[n]) : sums[n] != scale * 8192;
  }
  check(wrong == 0, "MXFP8 weights, every code under every scale byte: " + std::to_string(wrong) + " of 65536 wrong");
  check(off == 0, "MXFP8 products of 32 weights of 256, every scale byte: " + std::to_string(off) + " of 256 wrong");
  check(sums[0] == 0x1p-114 && sums[1] == 0x1p-113, "MXFP8 products, scale bytes 0 and 1: 2^-114 and 2^-113");
  fs::remove(file);
  fs::remove(dir);
}

void table_rows(const std::string& dir) {
  const Tensors t(dir + "/tiny.safetensors");
  const auto tokens = t.ints("ngram.tokens"), want = t.ints("ngram.rows"), mult = t.ints("ngram.multipliers");
  for (const std::vector<size_t>& chunks : {std::vector<size_t>{40}, {1, 1, 7, 1, 30}}) {
    ragon::metal::NgramRows rows(mult.data(), 248044);
    std::vector<uint64_t> got(tokens.size() * 16);
    size_t at = 0;
    for (const size_t n : chunks) rows.next(&tokens[at], n, &got[at * 16]), at += n;
    check(std::equal(got.begin(), got.end(), want.begin(), want.end(), [](uint64_t a, int64_t b) { return a == uint64_t(b); }),
          "n-gram rows in " + std::to_string(chunks.size()) + " call(s): the published numbers");
  }
}

void real(const std::string& dir, const std::string& checkpoint) {
  const Tensors t(checkpoint);
  const Block b(t, kLayer);
  const Shape& s = b.shape;
  check(s.D == 2560 && s.S == 4 && s.L == 320 && s.Hk == 16 && s.Hv == 48 && s.Dv == 128, "layer 0's shape");
  const Layer0 l(dir, t);
  const auto &in = l.in;
  const auto &chunks = l.chunks;
  const size_t W = l.W;
  const auto h = run(b, as<double>(in), chunks);
  const std::pair<size_t, const char*> parts[] = {{512, "a chunk of 512"}, {597, "the next 85"}, {600, "three decode steps"}};
  size_t from = 0;
  for (const auto& [to, what] : parts) {
    const double e = l.worst(slice(h, from * W, to * W), from, to);
    check(e < kStreams, std::string("layer 0, ") + what + ": " + sci(e));
    from = to;
  }
  const auto single = run(b, in, chunks);
  check(l.worst(single, 0, 600) < kStreams, "layer 0 in float32: " + sci(l.worst(single, 0, 600)));
  // An activation next to the middle between two MXFP8 values goes either way with float32's last bits, by a whole step,
  // and the state keeps the difference for some tokens. How often, on the rows that are not pinned:
  size_t apart = 0;
  for (size_t t = 0; t < 600; ++t) apart += worst(slice(single, t * W, (t + 1) * W), slice(h, t * W, (t + 1) * W), s.D) >= kStreams;
  std::printf("note layer 0 in float32: %zu of 600 rows further than the bound from the double run\n", apart);
  for (const auto& [fault, name] : kFaults) {
    if (fault == Fault::kWholeRowNorm) continue;  // layer 0's four streams are the same embedding: no difference
    const double e = l.worst(run(b, as<double>(slice(in, 0, 4 * W)), {4}, fault), 0, 4);
    check(e > kStreams, std::string("layer 0, caught: ") + name + " (" + sci(e) + ")");
  }
  const double fresh = l.worst(run(b, as<double>(slice(in, 512 * W, 600 * W)), {88}), 512, 600);
  check(fresh > kStreams, "layer 0, caught: the state not carried (" + sci(fresh) + ")");
  const auto mult = t.ints("model.language_model.layers.1.ple.ple_embedding.layer_multipliers");
  check(mult == Tensors(dir + "/tiny.safetensors").ints("ngram.multipliers"), "the checkpoint's n-gram multipliers are the fixture's");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: %s FIXTURES [CHECKPOINT]\n", argv[0]), 2;
  try {
    reader();
    small(argv[1]);
    table_rows(argv[1]);
    if (argc > 2) real(argv[1], argv[2]);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
