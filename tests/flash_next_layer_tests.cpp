// ragon-flash-next-layer-tests FIXTURES [CHECKPOINT RANGE [LAST]]: the CPU reference of whole Flash-Next layers (flash_next_layer_ref.hpp) against
// the published model code's values on two small layers (tiny_layers.safetensors): a DeltaNet layer with the n-gram
// table's injection, and a sparse-attention layer whose budget of 8 groups is passed at token 36 of 60. Streams within
// the bound, experts and key groups the same numbers; each fault of flash_next::LayerFault must leave the bound.
// With a checkpoint's directory and a file of make_layer_fixtures.py: its layers up to LAST - 1, on 2,600 tokens, in
// float64 and in float32, against the published streams, experts and key groups of six rows; prints how far the two
// precisions part, which is what bounds a run of the kernels over many layers. Host only.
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

// The six rows of a range's fixture. in [T][W]; the runs hold every row.
void real(const std::string& dir, const std::string& file, int stop) {
  const Tensors t(dir), f(file);
  int first = 48, last = 0;
  for (const auto& [name, _] : f.all())
    if (name.starts_with("out.experts.")) first = std::min(first, std::stoi(name.substr(12))), last = std::max(last, std::stoi(name.substr(12)) + 1);
  last = std::min(last, stop);
  const auto tokens = f.ints("tokens"), chunks = f.ints("chunks"), rows = f.ints("rows");
  constexpr size_t D = 2560, W = 4 * D;
  std::vector<float> in, table;
  if (first == 0) {
    for (const int64_t id : tokens) {
      const auto e = t.raw("model.language_model.embed_tokens.weight", uint64_t(id) * D * 2, D * 2);
      for (size_t i = 0; i < W; ++i) {
        const uint32_t u = uint32_t(e[2 * (i % D)] | e[2 * (i % D) + 1] << 8) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        in.push_back(v);
      }
    }
    const Tensors r(dir + "/table_rows.safetensors");
    const auto codes = r.raw("codes"), scales = r.raw("scales");
    const float scale = r.floats("scale")[0];
    for (size_t i = 0; i < codes.size() * 2; ++i) table.push_back(float(e2m1(i % 2 ? codes[i / 2] >> 4 : codes[i / 2] & 15) * e4m3(scales[i / 16])) * scale);
  } else {
    in = Tensors(dir + "/streams.safetensors").floats("streams"), table.resize(tokens.size());
  }
  std::vector<double> h(in.begin(), in.end()), table2(table.begin(), table.end());
  for (int i = first; i < last; ++i) {
    const Layer l(t, kLayers + std::to_string(i) + ".");
    const auto r = run<double>(l, h, table2, chunks);
    const auto single = run<float>(l, in, table, chunks);
    const auto pin = [&](const auto& v, size_t width) {
      std::vector<double> p;
      for (const int64_t k : rows) p.insert(p.end(), v.begin() + long(size_t(k) * width), v.begin() + long(size_t(k + 1) * width));
      return p;
    };
    const std::string n = std::to_string(i), at = "layer " + n + ", ";
    const auto want = f.ints("out.experts." + n);
    const auto others = [&](const auto& got) {
      size_t bad = 0, off = 0;
      for (size_t k = 0; k < rows.size(); ++k) {
        const size_t p = size_t(rows[k]);
        std::vector<int64_t> ten(got.experts.begin() + long(p * 10), got.experts.begin() + long(p * 10 + 10));
        std::sort(ten.begin(), ten.end());
        bad += !std::equal(ten.begin(), ten.end(), want.begin() + long(k * 10));
        if (!l.sparse) continue;
        const auto g = f.ints("out.groups." + n);
        for (size_t j = 0; j < 512 && g[k * 512 + j] >= 0; ++j) off += !std::binary_search(got.groups[p].begin(), got.groups[p].end(), uint32_t(g[k * 512 + j]));
      }
      return std::pair(bad, off);
    };
    const auto [bad, off] = others(r);
    const auto [bad32, off32] = others(single);
    const double apart = worst(single.h, r.h, D), pinned = worst(pin(single.h, W), pin(r.h, W), D);
    std::printf("     %sfloat32 from float64: %.2e over all rows, %.2e over the six; other experts %zu / %zu, key groups %zu / %zu\n", at.c_str(), apart, pinned, bad, bad32, off, off32);
    if (i < 2) check(bad + off + bad32 + off32 == 0, at + "the experts and key groups of six rows");
    if (f.all().contains("out.streams." + n)) {
      const auto w = f.floats("out.streams." + n);
      const double e = worst(pin(r.h, W), w, D), e32 = worst(pin(single.h, W), w, D);
      if (i < 2) check(e < kStreams && e32 < kStreams, at + "four streams against the published code: " + sci(e) + ", in float32 " + sci(e32) + ", bound " + sci(kStreams));
      else std::printf("     %sfour streams against the published code: %.2e, in float32 %.2e\n", at.c_str(), e, e32);
    }
    std::fflush(stdout);
    h = r.h, in = single.h;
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
