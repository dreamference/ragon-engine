// ragon-flash-next-layer-tests FIXTURES [CHECKPOINT RANGE [LAST]]: the CPU reference of whole Flash-Next layers (flash_next_layer_ref.hpp) against
// the published model code's values on two small layers (tiny_layers.safetensors): a DeltaNet layer with the n-gram
// table's injection, and a sparse-attention layer whose budget of 8 groups is passed at token 36 of 60. Streams within
// the bound, experts and key groups the same numbers; each fault of flash_next::LayerFault must leave the bound.
// With a checkpoint's directory and a file of double_layers.py: layers 0 .. LAST - 1, or every layer the file has, each from
// given streams on 2,600 tokens, in float64 against the published code in float64; and in float32, to show what the coarse
// rounding of activations makes of the last bits. A layer that was asked for and is not in the file fails the run. Also the
// rules of the kernels' own comparison (flash_next_range_rule.hpp) on made-up results. Host only.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "flash_next_layer_ref.hpp"
#include "flash_next_range_rule.hpp"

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
// Returns the number of layers compared. Throws before it reads a weight when the file lacks one that was asked for: with
// `last` layers 0 .. last - 1, without it those the file has, and at least one.
size_t real(const std::string& dir, const std::string& file, std::optional<int> last) {
  const Tensors f(file);
  constexpr size_t D = 2560, W = 4 * D;
  size_t asked = last ? size_t(std::max(*last, 0)) : 0;
  if (!last)
    for (const auto& [name, _] : f.all()) asked += name.starts_with("in.streams.");
  if (!asked) throw std::runtime_error(file + ": no layer to compare");
  const auto chunks = f.ints("chunks");
  const uint64_t tokens = uint64_t(std::accumulate(chunks.begin(), chunks.end(), int64_t(0)));
  for (size_t i = 0; i < asked; ++i)
    for (const char* part : {"in.streams.", "all.streams.", "all.experts.", "over."}) {
      const auto& p = f.at(part + std::to_string(i));
      if (!tokens || (std::string(part).ends_with("streams.") && p.bytes != tokens * W * 4)) throw std::runtime_error(part + std::to_string(i) + " is not of the file's " + std::to_string(tokens) + " tokens");
    }
  const Tensors t(dir);
  const Tensors rows(dir + "/table_rows.safetensors");
  const auto codes = rows.raw("codes"), scales = rows.raw("scales");
  const float scale = rows.floats("scale")[0];
  std::vector<double> table2;  // exact, as the packed weights
  for (size_t i = 0; i < codes.size() * 2; ++i) table2.push_back(e2m1(i % 2 ? codes[i / 2] >> 4 : codes[i / 2] & 15) * e4m3(scales[i / 16]) * scale);
  const std::vector<float> table(table2.begin(), table2.end());
  size_t compared = 0;
  for (size_t i = 0; i < asked; ++i) {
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
    std::printf("     layer %zu in float32: half within %.1e, all within %.1e; outside the bound %zu (published code %lld), another expert %zu (%lld), other key groups %zu (%lld)\n", i, half32, all32, out32,
                static_cast<long long>(over[0]), others32, static_cast<long long>(over[1]), groups32, static_cast<long long>(over[2]));
    std::fflush(stdout);
    ++compared;
  }
  check(compared == asked, std::to_string(compared) + " layers compared, asked for " + std::to_string(asked));
  return compared;
}

// A file that lacks a layer which was asked for is refused, not passed over.
void lacking() {
  const std::string file = (std::filesystem::temp_directory_path() / ("flash-next-lacking-" + std::to_string(std::random_device()()) + ".safetensors")).string();
  const auto message = [&](size_t layers, std::optional<int> last) -> std::string {
    std::string header = R"({"chunks":{"dtype":"I64","shape":[1],"data_offsets":[0,8]})";
    const size_t row = 4 * 2560 * 4;
    size_t at = 8;
    for (size_t i = 0; i < layers; ++i)
      for (const auto& [part, bytes] : {std::pair{"in.streams.", row}, {"all.streams.", row}, {"all.experts.", size_t(80)}, {"over.", size_t(24)}}) {
        header += ",\"" + (part + std::to_string(i)) + R"(":{"dtype":")" + (bytes == row ? "F32" : "I64") + R"(","shape":[)" + std::to_string(bytes / (bytes == row ? 4 : 8)) +
                  R"(],"data_offsets":[)" + std::to_string(at) + "," + std::to_string(at + bytes) + "]}";
        at += bytes;
      }
    header += "}";
    std::string data(at, '\0');
    data[0] = 1;  // one chunk of one token
    const uint64_t n = header.size();
    std::ofstream(file, std::ios::binary) << std::string(reinterpret_cast<const char*>(&n), 8) << header << data;
    try {
      return "compared " + std::to_string(real("no checkpoint", file, last));
    } catch (const std::exception& e) {
      return e.what();
    }
  };
  const auto refuses = [&](size_t layers, std::optional<int> last, const std::string& why) {
    const std::string got = message(layers, last);
    check(got.find(why) != std::string::npos, "a file of " + std::to_string(layers) + " layers, asked for " + (last ? std::to_string(*last) : "all") + ": " + got);
  };
  refuses(0, 4, "no tensor in.streams.0"), refuses(0, {}, "no layer to compare"), refuses(1, 0, "no layer to compare");
  refuses(1, 4, "no tensor in.streams.1"), refuses(3, 4, "no tensor in.streams.3");
  // With all of them the checkpoint is next.
  refuses(4, 4, "no index in no checkpoint"), refuses(4, {}, "no index in no checkpoint");
  std::filesystem::remove(file);
}

// The rules for layers of the checkpoint without the rounding of activations, on made-up results.
void rules() {
  // The reference chose 2 and 4. Its values less the lower one's, in shares of the largest: 1 is a tie with it, 0 is not,
  // and both are within 2^-9.
  const std::vector<float> share{-1.25e-3f, -2.5e-5f, 0, -0.5f, 0.4f};
  const auto tie = other(7, "expert", {1, 4}, {2, 4}, share), wide = other(7, "expert", {0, 4}, {2, 4}, share);
  check(!other(7, "expert", {2, 4}, {2, 4}, share) && tie && tie->took == std::vector<int64_t>{1} && tie->left == std::vector<int64_t>{2} &&
            std::fabs(tie->gap - 2.5e-5) < 1e-9 && wide && std::fabs(wide->gap - 1.25e-3) < 1e-9 && wide->gap < kStreams,
        "another choice: what it took and left, and the gap of their values");
  check(tie && tie->text() == "token 7, expert 1 for 2, gap 2.5e-05", "it is named: " + (tie ? tie->text() : ""));
  check(other(7, "expert", {1}, {2, 4}, share)->gap == INFINITY && other(7, "expert", {9, 4}, {2, 4}, share)->gap == INFINITY &&
            other(7, "expert", {0}, {1}, {NAN, 0})->gap == INFINITY && other(7, "expert", {2}, {1}, share)->gap == INFINITY,
        "no tie: a choice of another size, an id without a value, a value that is not a number, values of another choice");
  const auto group = other(7, "group", {1}, {2}, {});
  check(group && group->gap == INFINITY, "no tie: the reference has no values: " + (group ? group->text() : ""));
  // The reference's tenth and eleventh are 0.4 apart. A kernel that puts them 1e-5 apart takes the wrong one, and says so.
  const auto wrong = other(7, "expert", {1}, {0}, {0, -0.4f});
  check(wrong && std::fabs(wrong->gap - 0.4) < 1e-6, "a kernel's own values do not make a tie: " + (wrong ? wrong->text() : ""));

  const auto at = [&](size_t token, std::optional<Other> o) { return o->token = token, *o; };
  const LayerResult fine{std::vector<double>(100, 1e-5), {}, 0};
  LayerResult tied = fine;
  tied.off[40] = 0.3, tied.others = {at(40, tie)};
  const auto alone = [&](const std::string& what, LayerResult r, bool right) { check(wrong_alone(r).empty() == right, "a layer alone, " + std::string(right ? "right: " : "caught: ") + what); };
  alone("every token within the bound", fine, true), alone("a tied token off by 0.3", tied, true);
  auto r = tied;
  r.off[41] = 0.3, alone("the token beside it, which chose as the reference", r, false);
  r = tied, r.others[0] = at(40, wide), alone("a choice that is no tie", r, false);
  r = tied, r.others[0] = at(40, group), alone("a choice the reference has no values for", r, false);
  r = tied, r.strange = 1, alone("a value that is not finite in the tied token", r, false);
  r = tied, r.off[40] = NAN, alone("the tied token's distance is not a number", r, false);
  r = fine, r.off[3] = NAN, alone("another token's is not", r, false);
  r = tied, r.others = {at(10, tie), at(20, tie), at(40, tie)}, alone("three tied tokens", r, false);
  r.others.pop_back(), r.off[40] = 0, alone("two", r, true);
  alone("no token", {}, false);

  // Token 40 ties in the second layer of three; those after it are off from then on.
  std::vector<LayerResult> chain{fine, tied, fine};
  for (size_t t = 40; t < 100; ++t) chain[2].off[t] = 0.02;
  const auto one = [&](const std::string& what, const std::vector<LayerResult>& c, bool right) { check(judge_chain(c).why.empty() == right, "a chain, " + std::string(right ? "right: " : "caught: ") + what); };
  one("tokens after a tie are off by 0.02", chain, true);
  check(judge_chain(chain).before == 40 && judge_chain(chain).worst == 1e-5, "it holds the 40 tokens before the tie to the bound");
  const auto ends = judge_chain(chain, 16).ends;
  check(ends.size() == 1 && ends[0].first == 17 && ends[0].second.text() == "token 40, expert 1 for 2, gap 2.5e-05", "it names the layer and the tie that end them");
  auto c = chain;
  for (double& v : c[2].off) v = std::max(v, 0.01);
  one("1 % too much in every returned row", c, false);
  c = chain, c[1].off[39] = 0.01, one("one token before the tie, one layer", c, false);
  c = chain, c[1].others = {at(40, wide)}, one("tokens after a choice that is no tie", c, false);
  c = chain, c[2].others = {at(60, wide)}, one("a wide choice after the first tie", c, true);
  c = chain, c[2].others = {at(20, wide)}, one("one before it", c, false);
  c = chain, c[0].others = {at(0, tie)}, one("a tie of the first token leaves nothing to hold", c, false);
  c = chain, c[2].strange = 1, one("a value that is not finite", c, false);
  c = chain, c[2].off.pop_back(), one("a layer with fewer tokens", c, false);
  one("no layer", {}, false);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc == 3) return std::fprintf(stderr, "usage: %s FIXTURES [CHECKPOINT RANGE [LAST]]\n", argv[0]), 2;
  try {
    if (argc == 2) small(argv[1]), lacking(), rules();
    else real(argv[2], argv[3], argc > 4 ? std::optional(std::stoi(argv[4])) : std::nullopt);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
