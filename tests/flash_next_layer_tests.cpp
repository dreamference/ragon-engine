// ragon-flash-next-layer-tests FIXTURES [CHECKPOINT RANGE [LAST]]: the CPU reference of whole Flash-Next layers (flash_next_layer_ref.hpp) against
// the published model code's values on two small layers (tiny_layers.safetensors): a DeltaNet layer with the n-gram
// table's injection, and a sparse-attention layer whose budget of 8 groups is passed at token 36 of 60. Streams within
// the bound, experts and key groups the same numbers; each fault of flash_next::LayerFault must leave the bound.
// With a checkpoint's directory and a file of double_layers.py: its layers up to LAST - 1, each from given streams on
// 2,600 tokens, in float64 against the published code in float64; and in float32, to show what the coarse rounding of
// activations makes of the last bits. Host only.
#include <cstdio>
#include <string>
#include <vector>

#include "flash_next_layer_ref.hpp"

using namespace flash_next;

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
const std::string kLayers = "model.language_model.layers.";

template <class R>
struct Out {
  std::vector<R> h;
  std::vector<uint32_t> experts;
  std::vector<std::vector<uint32_t>> groups;
};
template <class R>
Out<R> run(const Layer& l, const std::vector<R>& h, const std::vector<R>& rows, const std::vector<int64_t>& chunks, LayerFault f = LayerFault::kNone, bool carry = true) {
  auto s = l.state<R>();
  Out<R> out;
  const size_t W = l.before_experts.shape.S * l.before_experts.shape.D, K = rows.size() / (h.size() / W);
  size_t at = 0;
  for (const int64_t n : chunks) {
    if (!carry) s = l.state<R>();
    std::vector<R> part(h.begin() + long(at * W), h.begin() + long((at + size_t(n)) * W));
    l(part, {rows.begin() + long(at * K), rows.begin() + long((at + size_t(n)) * K)}, s, f, &out.experts, &out.groups);
    out.h.insert(out.h.end(), part.begin(), part.end());
    at += size_t(n);
  }
  return out;
}

const std::pair<LayerFault, const char*> kFaults[2][13] = {
    {{LayerFault::kExpertsUnrounded, "the experts' inputs not rounded"}, {LayerFault::kLargestInputScale, "one input scale for all down products"},
     {LayerFault::kNotRenormalised, "the ten weights not scaled to 1"}, {LayerFault::kNineExperts, "nine experts"},
     {LayerFault::kSharedUngated, "the shared expert without its gate"}, {LayerFault::kGateUpSwapped, "silu on the other product"},
     {LayerFault::kNoTable, "no table injection"}, {LayerFault::kNoShortConv, "no short convolution"}, {LayerFault::kConvUndilated, "its taps one token apart"},
     {LayerFault::kConvUnnormed, "its rows not normed"}, {LayerFault::kNoRoot, "the gate without its root"}, {LayerFault::kFirstStreamGate, "one stream's gate for all"}, {}},
    {{LayerFault::kDense, "every key read"}, {LayerFault::kNoTail, "the unfinished group not read"}, {LayerFault::kNoRelu, "scores without relu"},
     {LayerFault::kGroupLastPosition, "a group at its last position"}, {LayerFault::kNormBeforeMean, "the norm before the mean"},
     {LayerFault::kAttentionUngated, "no output gate"}, {LayerFault::kRopeOff, "no rotation"}, {}}};

void small(const std::string& dir) {
  const Tensors t(dir + "/tiny_layers.safetensors");
  const auto chunks = t.ints("chunks");
  const auto rows = t.floats("in.table");
  const std::vector<double> rows2(rows.begin(), rows.end());
  auto in = t.floats("in.streams");
  for (int i = 0; i < 2; ++i) {
    const Layer l(t, kLayers + std::to_string(i) + ".", size_t(t.ints("budget")[0]));
    const std::string at = "small layer " + std::to_string(i), n = std::to_string(i);
    const auto want = t.floats("out.streams." + n);
    const size_t D = l.moe.D;
    const std::vector<double> in2(in.begin(), in.end());
    const auto r = run<double>(l, in2, rows2, chunks);
    const double e = worst(r.h, want, D), e32 = worst(run<float>(l, in, rows, chunks).h, want, D);
    check(e < kStreams, at + ", four streams: " + sci(e) + ", bound " + sci(kStreams));
    check(e32 < kStreams, at + ", four streams in float32: " + sci(e32));
    std::vector<int64_t> experts;
    for (size_t p = 0; p < r.experts.size(); p += kExpertsPerToken) {
      std::vector<int64_t> ten(r.experts.begin() + long(p), r.experts.begin() + long(p + kExpertsPerToken));
      std::sort(ten.begin(), ten.end());
      experts.insert(experts.end(), ten.begin(), ten.end());
    }
    check(experts == t.ints("out.experts." + n), at + ", the experts of every token");
    if (l.sparse) {
      const auto g = t.ints("out.groups." + n);
      const size_t budget = l.sparse->budget;
      size_t wrong = 0, chosen = 0;
      for (size_t k = 0; k < r.groups.size(); ++k) {
        std::vector<int64_t> row(r.groups[k].begin(), r.groups[k].end());
        chosen += (k + 1) / kGroup > budget;
        row.resize(budget, -1);
        wrong += !std::equal(row.begin(), row.end(), g.begin() + long(k * budget));
      }
      check(wrong == 0 && chosen > 20, at + ", the key groups of every token, " + std::to_string(chosen) + " of them past the budget");
    }
    for (const auto& [f, name] : kFaults[i]) {
      if (!name) break;
      const double bad = worst(run<double>(l, in2, rows2, chunks, f).h, want, D);
      check(bad > kStreams, at + ", caught: " + name + " (" + sci(bad) + ")");
    }
    const double fresh = worst(run<double>(l, in2, rows2, chunks, LayerFault::kNone, false).h, want, D);
    check(fresh > kStreams, at + ", caught: the state not carried (" + sci(fresh) + ")");
    in = want;
  }
  const auto x = t.floats("round4.x"), y = t.floats("round4.y");
  std::vector<float> got(x.size());
  round_nvfp4(x.data(), x.size(), t.floats("round4.scale")[0], got.data());
  check(got == y, "activations rounded to NVFP4: the values of the packed format's definition");
}

// Layers of the checkpoint, each from given streams, every token: the reference in float64 against the published code in
// float64 (double_layers.py), and in float32, which shows what the coarse rounding of activations makes of the last bits.
void real(const std::string& dir, const std::string& file, int stop) {
  const Tensors t(dir), f(file);
  const auto chunks = f.ints("chunks");
  constexpr size_t D = 2560, W = 4 * D;
  const Tensors rows(dir + "/table_rows.safetensors");
  const auto codes = rows.raw("codes"), scales = rows.raw("scales");
  const float scale = rows.floats("scale")[0];
  std::vector<double> table2;  // exact, as the packed weights
  for (size_t i = 0; i < codes.size() * 2; ++i) table2.push_back(e2m1(i % 2 ? codes[i / 2] >> 4 : codes[i / 2] & 15) * e4m3(scales[i / 16]) * scale);
  const std::vector<float> table(table2.begin(), table2.end());
  for (int i = 0; i < stop && f.all().contains("in.streams." + std::to_string(i)); ++i) {
    const std::string n = std::to_string(i);
    const Layer l(t, kLayers + n + ".");
    const auto in = f.floats("in.streams." + n), y = f.floats("all.streams." + n);
    const std::vector<double> want(y.begin(), y.end());
    const auto ten = f.ints("all.experts." + n), over = f.ints("over." + n);
    const auto picked = l.sparse ? f.ints("all.groups." + n) : std::vector<int64_t>();
    const size_t T = in.size() / W;
    const auto compare = [&](const auto& got) {
      size_t outside = 0, others = 0, groups = 0;
      std::vector<double> off(T);
      for (size_t k = 0; k < T; ++k) {
        const auto row = [&](const auto& v) { return std::vector<double>(v.begin() + long(k * W), v.begin() + long((k + 1) * W)); };
        off[k] = worst(row(got.h), row(want), D), outside += !(off[k] <= kStreams);
        std::vector<int64_t> mine(got.experts.begin() + long(k * 10), got.experts.begin() + long(k * 10 + 10));
        std::sort(mine.begin(), mine.end());
        others += !std::equal(mine.begin(), mine.end(), ten.begin() + long(k * 10));
        if (l.sparse)
          for (size_t j = 0; j < 512 && picked[k * 512 + j] >= 0; ++j) groups += !std::binary_search(got.groups[k].begin(), got.groups[k].end(), uint32_t(picked[k * 512 + j]));
      }
      std::sort(off.begin(), off.end());
      return std::tuple(outside, others, groups, off[T / 2], off[T - 1]);
    };
    const auto [outside, others, groups, half, all] = compare(run<double>(l, std::vector<double>(in.begin(), in.end()), table2, chunks));
    check(outside + others + groups == 0, "layer " + n + " in float64, " + std::to_string(T) + " tokens: half within " + sci(half) + ", all within " + sci(all) + "; " + std::to_string(outside) + " outside the bound, " + std::to_string(others) + " with another expert, " + std::to_string(groups) + " other key groups");
    const auto [out32, others32, groups32, half32, all32] = compare(run<float>(l, in, table, chunks));
    std::printf("     layer %d in float32: half within %.1e, all within %.1e; outside the bound %zu (published code %lld), another expert %zu (%lld), other key groups %zu (%lld)\n", i, half32, all32, out32,
                static_cast<long long>(over[0]), others32, static_cast<long long>(over[1]), groups32, static_cast<long long>(over[2]));
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc == 3) return std::fprintf(stderr, "usage: %s FIXTURES [CHECKPOINT RANGE [LAST]]\n", argv[0]), 2;
  try {
    if (argc == 2) small(argv[1]);
    else real(argv[2], argv[3], argc > 4 ? std::stoi(argv[4]) : 48);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
