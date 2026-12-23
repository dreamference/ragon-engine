#pragma once
#include <cmath>
#include <fstream>
#include <iostream>

#include "advisor/packed_layers.hpp"
#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"

namespace ragon::advisor::packed {
using Json = nlohmann::json;
namespace fs = std::filesystem;
inline void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

// One check's worst token. A short failing decode cannot disappear in a long prompt, because every token is judged.
struct Parity {
  double cosine = 1, relative = 0;
  int token = -1, failed = 0;
  void add(int at, const Parity& row) {
    if (token < 0 || row.relative > relative) relative = row.relative, token = at;
    cosine = std::min(cosine, row.cosine);
    failed += !row.passes();
  }
  bool passes() const { return cosine >= .9999 && relative <= .015; }
};
inline float real(float f) { return f; }
template <class T>
Parity parity(const T* got, const T* want, size_t n) {
  double aa = 0, bb = 0, ab = 0, dd = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = real(got[i]), b = real(want[i]);
    check(std::isfinite(a) && std::isfinite(b), "nonfinite value in a parity check");
    aa += a * a;
    bb += b * b;
    ab += a * b;
    dd += (a - b) * (a - b);
  }
  return {aa && bb ? ab / std::sqrt(aa * bb) : double(aa == bb), bb ? std::sqrt(dd / bb) : (dd ? INFINITY : 0)};
}

// The same pack's independent CPU reference (tests/glm53/packed_reference.py). Each file is hashed before it is read.
class Reference {
 public:
  Reference(const fs::path& dir, const std::string& pin, const std::string& pack) : dir_(dir) {
    auto file = dir_ / "reference.json";
    check(fs::file_size(file) <= (1 << 20) && file_sha256(file) == pin, "unrecognized reference digest");
    std::ifstream input(file);
    metadata_ = Json::parse(input);
    check(metadata_.at("pack") == pack, "reference belongs to a different pack");
    tokens = metadata_.at("tokens").get<std::vector<int>>();
    check(!tokens.empty() && tokens.size() <= 4096, "reference must hold 1-4096 tokens");
  }
  bool has(const std::string& name) const { return metadata_.at("arrays").contains(name); }
  template <class T>
  std::vector<T> array(const std::string& name, size_t count) const {
    const auto path = dir_ / name;
    check(has(name) && fs::file_size(path) == count * sizeof(T) &&
              file_sha256(path) == metadata_.at("arrays").at(name).get<std::string>(),
          "incorrect reference bytes for " + name);
    std::vector<T> values(count);
    std::ifstream in(path, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(values.data()), count * sizeof(T))), "short reference " + name);
    return values;
  }
  std::vector<int> tokens;  // the token ids; a back half reads its rows from input.bf16 and only counts them

 private:
  fs::path dir_;
  Json metadata_;
};

// Choices that differ from the reference. A choice may differ only where the reference's own margin is below what the
// scores can have moved, and for at most 1 % of the tokens.
struct Choices {
  int differ = 0, clear = 0;
  void add(bool same, float margin, float allowed = 1e-4f) {
    differ += !same;
    clear += !same && !(margin < allowed);
  }
  bool passes(size_t tokens) const { return !clear && size_t(differ) * 100 <= tokens; }
};

template <class Launch, class Read, class Write, class Clear>
struct Device {
  Launch launch;
  Read read;
  Write write;
  Clear clear;
};

// Runs a half layer by layer. A layer's state depends only on that layer's rows, so this order gives the bits of a
// chunk-by-chunk run and lets a run stop and resume between layers.
template <class Dev>
class HalfProbe {
 public:
  // The longest prompt chunk. Windows resets a GPU whose kernel runs for 2 seconds. On a DGX Spark all kernels of one
  // real-width layer take about 0.6 seconds together for 32 rows.
  static constexpr int kChunk = 32;

  HalfProbe(const PackedHalf& half, const PackedDestination& dst, const Geometry& geometry, Workspace memory, Dev dev,
            const Reference& ref, size_t context, int chunk)
      : weights_{half, dst}, geometry_(geometry), dev_(dev), ref_(ref), chunk_(chunk), tokens_(int(ref.tokens.size())) {
    check(chunk >= 1 && chunk <= kChunk && size_t(tokens_) <= context, "invalid chunk or context");
    constexpr std::string_view prefix = "model.language_model.layers.", norm = ".input_layernorm.weight";
    for (const auto& [name, t] : half.tensors)
      if (name.starts_with(prefix) && name.ends_with(norm)) {
        layers_.push_back(std::stoi(name.substr(prefix.size())));
        width_ = int(t.shape.at(0));
      }
    std::sort(layers_.begin(), layers_.end());
    check(!layers_.empty(), "the half holds no layer");
    // Every layer's full-context state is resident at once, as in serving, so the peak is the plan's.
    for (int l : layers_) states_.push_back(layer(l).state(memory, context));
    row_ = size_t(4) * width_;
    streams_ = memory.take<Bf>(chunk * row_);
    size_t moving = 0;
    for (const auto& s : states_) moving = std::max(moving, s.moving_bytes);
    saved_ = memory.take<uint8_t>(moving);
    scratch_ = memory;
  }
  const std::vector<int>& layers() const { return layers_; }
  bool back() const { return weights_.half.stage == 1; }

  // The first layer's input: the embedding on the front half, the captured rows on the back half.
  std::vector<Bf> input() const {
    if (weights_.half.stage) return ref_.template array<Bf>("input.bf16", tokens_ * row_);
    const std::string embed = "model.language_model.embed_tokens.weight";
    const auto table = weights_.matrix(embed);
    std::vector<Bf> rows(tokens_ * row_);
    for (int t = 0; t < tokens_; ++t) {
      check(ref_.tokens[t] >= 0 && ref_.tokens[t] < weights_.rows(embed), "token outside vocabulary");
      dev_.launch(width_, Lookup{table, ref_.tokens[t], streams_, 4});
      dev_.read(rows.data() + t * row_, streams_, row_ * sizeof(Bf));
    }
    return rows;
  }
  std::vector<Bf> expected(int l) const {
    return ref_.template array<Bf>("layer_" + std::to_string(l) + ".bf16", tokens_ * row_);
  }

  // Runs layer `l` on every row in place, checks its choices when `forced`, and repeats the last tokens one at a
  // time from the saved state: a decode step must leave the same bits as the prompt chunk.
  bool run(int l, std::vector<Bf>& rows, bool forced) {
    const auto at = std::find(layers_.begin(), layers_.end(), l) - layers_.begin();
    const auto& state = states_.at(at);
    const int steps = std::min(8, tokens_ - 1), prompt = tokens_ - steps;
    Choices picks, groups;
    Checks checks(*this, l, forced);
    dev_.clear(state.moving, state.moving_bytes);
    pass(l, state, rows, 0, prompt, chunk_, rows, checks, picks, groups);
    dev_.launch(int(state.moving_bytes), CopyBytes{state.moving, saved_});
    std::vector<Bf> stepped(rows);
    pass(l, state, rows, prompt, tokens_, chunk_, rows, checks, picks, groups);
    dev_.launch(int(state.moving_bytes), CopyBytes{saved_, state.moving});
    Choices again;
    pass(l, state, stepped, prompt, tokens_, 1, stepped, checks, again, again);
    const bool same = stepped == rows;
    const bool chosen = picks.passes(tokens_) && groups.passes(tokens_) && !again.clear;
    const bool ok = chosen && !checks.projection.failed && !checks.router.failed && same;
    std::cout << "layer=" << l << (forced ? " forced" : " free") << " picks_differ=" << picks.differ
              << " groups_differ=" << groups.differ << " with_clear_margin=" << picks.clear + groups.clear
              << " router_l2=" << checks.router.relative << " projection_l2=" << checks.projection.relative
              << " decode_equals_prefill=" << same << (ok ? "" : " FAIL") << "\n";
    return ok;
  }

  Parity compare(const std::string& name, const std::vector<Bf>& got, const std::vector<Bf>& want) const {
    Parity worst;
    for (int t = 0; t < tokens_; ++t) worst.add(t, parity(got.data() + t * row_, want.data() + t * row_, row_));
    std::cout << name << " cosine=" << worst.cosine << " relative_l2=" << worst.relative << " token=" << worst.token
              << " over=" << worst.failed << "\n";
    return worst;
  }

  // A free run may leave the bounds only where the model itself does: the reference moves that far when its input
  // moves by one BF16 step. Its placebo, present only after a repeat for this question, bounds every token.
  bool conditioned(const std::vector<Bf>& got, const std::vector<Bf>& want) const {
    if (!ref_.has("placebo.f32")) return false;
    const auto placebo = ref_.template array<float>("placebo.f32", tokens_);
    int over = 0;
    for (int t = 0; t < tokens_; ++t)
      over += !(parity(got.data() + t * row_, want.data() + t * row_, row_).relative <= 2. * placebo[t]);
    std::cout << "boundary against twice the placebo: over=" << over << "\n";
    return !over;
  }

  // Mean, norm, head, logits and pick of the last tokens, on the back half's final rows.
  bool head(const std::vector<Bf>& rows) {
    const int vocabulary = weights_.rows("lm_head.weight"), count = std::min(8, tokens_), first = tokens_ - count;
    const auto want_norm = ref_.template array<Bf>("normed.bf16", size_t(count) * width_);
    const auto want = ref_.template array<float>("logits.f32", size_t(count) * vocabulary);
    auto memory = scratch_;
    auto normed = memory.template take<Bf>(width_);
    auto logits = memory.template take<float>(vocabulary);
    std::vector<Bf> got_norm(width_);
    std::vector<float> got(vocabulary);
    Parity norm, all;
    bool same = true;
    for (int i = 0; i < count; ++i) {
      dev_.write(streams_, rows.data() + (first + i) * row_, row_ * sizeof(Bf));
      read_head(weights_, dev_.launch, streams_, normed, logits);
      dev_.read(got_norm.data(), normed, width_ * sizeof(Bf));
      dev_.read(got.data(), logits, vocabulary * sizeof(float));
      const float* row = want.data() + size_t(i) * vocabulary;
      norm.add(first + i, parity(got_norm.data(), want_norm.data() + size_t(i) * width_, width_));
      all.add(first + i, parity(got.data(), row, vocabulary));
      float moved = 0;
      for (int v = 0; v < vocabulary; ++v) moved = std::max(moved, std::fabs(got[v] - row[v]));
      const auto pick = pick_of(got.data(), vocabulary), wanted = pick_of(row, vocabulary);
      const bool equal = pick.token == wanted.token;
      same = same && (equal || wanted.gap < 2 * moved);
      std::cout << "pick token=" << first + i << " got=" << pick.token << " want=" << wanted.token
                << " margin=" << wanted.gap << " moved=" << moved << (equal ? "" : " DIFFERS") << "\n";
    }
    const bool ok = same && !norm.failed && !all.failed;
    std::cout << "head norm_l2=" << norm.relative << " logits_l2=" << all.relative << " cosine=" << all.cosine
              << (ok ? "" : " FAIL") << "\n";
    return ok;
  }

 private:
  // The reference arrays one layer's checks read.
  struct Checks {
    std::vector<Bf> query;
    std::vector<uint16_t> picks, groups;
    std::vector<float> pick_margin, group_margin, scores;
    Parity projection, router;
    Checks(const HalfProbe& p, int l, bool forced) {
      if (!forced) return;
      const auto layer = p.layer(l);
      const auto n = std::to_string(l);
      const size_t rows = p.tokens_;
      if (layer.sparse()) {
        groups = p.ref_.template array<uint16_t>("groups_" + n + ".u16", rows * p.geometry_.budget);
        group_margin = p.ref_.template array<float>("groups_margin_" + n + ".f32", rows);
      }
      if (p.weights_.has(layer.p + "mlp.gate.weight")) {
        picks = p.ref_.template array<uint16_t>("picks_" + n + ".u16", rows * p.geometry_.chosen);
        pick_margin = p.ref_.template array<float>("picks_margin_" + n + ".f32", rows);
        const size_t experts = p.weights_.rows(layer.p + "mlp.gate.weight");
        scores = p.ref_.template array<float>("router_" + n + ".f32", rows * experts);
      } else {
        query = p.ref_.template array<Bf>("q_" + n + ".bf16", rows * layer.channels());
      }
    }
  };

  auto layer(int l) const {
    using Launch = decltype(dev_.launch);
    return Layer<Launch>{weights_, geometry_, dev_.launch, "model.language_model.layers." + std::to_string(l) + ".",
                         width_};
  }

  void pass(int l, const LayerState& state, const std::vector<Bf>& in, int from, int to, int chunk,
            std::vector<Bf>& out, Checks& checks, Choices& picks, Choices& groups) {
    const auto body = layer(l);
    std::vector<int> ints;
    std::vector<Bf> query;
    for (int t = from; t < to; t += chunk) {
      const int M = std::min(chunk, to - t);
      dev_.write(streams_, in.data() + t * row_, M * row_ * sizeof(Bf));
      const auto taps = body.run(streams_, M, t, state, scratch_);
      dev_.read(out.data() + t * row_, streams_, M * row_ * sizeof(Bf));
      if (!checks.picks.empty()) {
        const int k = geometry_.chosen;
        ints.resize(size_t(M) * k);
        dev_.read(ints.data(), taps.picks, ints.size() * sizeof(int));
        const size_t experts = checks.scores.size() / tokens_;
        std::vector<float> scores(M * experts);
        dev_.read(scores.data(), taps.scores, scores.size() * sizeof(float));
        for (int m = 0; m < M; ++m) {
          // Two scores that move toward each other close a margin of twice the largest move.
          const float *got = scores.data() + m * experts, *want = checks.scores.data() + (t + m) * experts;
          float moved = 0;
          for (size_t e = 0; e < experts; ++e) moved = std::max(moved, std::abs(sigmoid(got[e]) - sigmoid(want[e])));
          checks.router.add(t + m, parity(got, want, experts));
          picks.add(std::equal(ints.begin() + m * k, ints.begin() + (m + 1) * k, checks.picks.begin() + (t + m) * k),
                    checks.pick_margin[t + m], 2 * moved);
        }
      }
      if (!checks.groups.empty()) {
        const int limit = geometry_.limit();
        std::vector<int> counts(M);
        ints.resize(size_t(M) * limit);
        dev_.read(ints.data(), taps.tokens, ints.size() * sizeof(int));
        dev_.read(counts.data(), taps.counts, counts.size() * sizeof(int));
        for (int m = 0; m < M; ++m) {
          std::vector<int> want;
          const int seen = t + m + 1;
          for (int g = 0; g < std::min(geometry_.budget, seen / kPool); ++g)
            for (int s = 0; s < kPool; ++s)
              want.push_back(checks.groups[size_t(t + m) * geometry_.budget + g] * kPool + s);
          for (int s = seen / kPool * kPool; s < seen; ++s) want.push_back(s);
          groups.add(counts[m] == int(want.size()) && std::equal(want.begin(), want.end(), ints.begin() + m * limit),
                     checks.group_margin[t + m]);
        }
      }
      if (!checks.query.empty()) {
        const size_t channels = body.channels();
        query.resize(M * channels);
        dev_.read(query.data(), taps.projection, query.size() * sizeof(Bf));
        for (int m = 0; m < M; ++m)
          checks.projection.add(t + m, parity(query.data() + m * channels, checks.query.data() + (t + m) * channels,
                                              channels));
      }
    }
  }

  Weights weights_;
  Geometry geometry_;
  Dev dev_;
  const Reference& ref_;
  int chunk_, tokens_, width_ = 0;
  size_t row_ = 0;
  std::vector<int> layers_;
  std::vector<LayerState> states_;
  Bf* streams_ = nullptr;
  uint8_t* saved_ = nullptr;
  Workspace scratch_{};
};

// Finished layers of an interrupted check: one file with the free run's rows and one line per layer. A record belongs
// to one pack and one reference.
class Journal {
 public:
  Journal(const fs::path& dir, const std::string& owner) : dir_(dir) {
    if (dir.empty()) return;
    fs::create_directories(dir);
    std::ifstream in(dir / "progress.txt");
    std::string line;
    if (std::getline(in, line)) {
      check(line == owner, "the work directory belongs to another pack or reference");
      int layer, ok;
      std::string digest;
      while (in >> layer >> ok >> digest) done_ = {layer, ok != 0, digest};
    } else {
      std::ofstream(dir / "progress.txt") << owner << "\n";
    }
  }
  int last() const { return done_.layer; }
  bool ok() const { return done_.ok; }
  std::vector<Bf> rows(size_t count) const {
    const auto path = file(done_.layer);
    check(fs::file_size(path) == count * sizeof(Bf) && file_sha256(path) == done_.digest, "damaged work rows");
    std::vector<Bf> v(count);
    std::ifstream in(path, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char*>(v.data()), count * sizeof(Bf))), "short work rows");
    return v;
  }
  void finish(int layer, bool ok, const std::vector<Bf>& rows) {
    const int before = done_.layer;
    done_ = {layer, ok, {}};
    if (dir_.empty()) return;
    // The old rows go last: a stop at any point leaves a line whose rows are complete.
    std::ofstream out(file(layer), std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(Bf)));
    out.close();
    check(bool(out), "cannot write the work rows");
    done_.digest = file_sha256(file(layer));
    std::ofstream log(dir_ / "progress.txt", std::ios::app);
    log << layer << " " << ok << " " << done_.digest << "\n";
    check(bool(log.flush()), "cannot record progress");
    fs::remove(file(before));
  }

 private:
  fs::path file(int layer) const { return dir_ / ("rows-" + std::to_string(layer) + ".bf16"); }
  struct Done {
    int layer = -1;
    bool ok = true;
    std::string digest;
  } done_;
  fs::path dir_;
};

// Every check of one half. Returns 0 when all pass, 1 on a miss and 75 when `stop` ended the block between layers. A
// miss does not end the run: the report needs every layer's numbers.
template <class Dev, class Stop>
int check_half(HalfProbe<Dev>& probe, Journal& journal, Stop stop) {
  auto rows = probe.input();
  const auto count = rows.size();
  bool ok = journal.ok();
  auto judge = [&](bool passes, const std::string& what) {
    if (!passes) std::cout << "FAIL " << what << "\n";
    ok = passes && ok;
  };
  auto forced = rows;
  if (journal.last() >= 0) {
    rows = journal.rows(count);
    forced = probe.expected(journal.last());
  }
  for (int l : probe.layers()) {
    if (l <= journal.last()) continue;
    if (stop()) return 75;
    const auto want = probe.expected(l);
    const auto label = " layer=" + std::to_string(l);
    ok = probe.run(l, forced, true) && ok;
    judge(!probe.compare("forced" + label, forced, want).failed, "forced" + label);
    ok = probe.run(l, rows, false) && ok;
    // The free run is judged at the boundary only; before it, it also measures the model's own conditioning.
    const bool last = l == probe.layers().back();
    const auto drift = probe.compare((last ? "boundary" : "free") + label, rows, want);
    if (last) judge(!drift.failed || probe.conditioned(rows, want), "boundary" + label);
    forced = want;
    journal.finish(l, ok, rows);
  }
  if (probe.back()) {
    if (stop()) return 75;
    std::cout << "head from the reference's rows\n";
    ok = probe.head(forced) && ok;
    // Rows that pass on the placebo alone say how far the model amplifies, not how exact the head is.
    const bool judged = !probe.compare("head input", rows, forced).failed;
    std::cout << "head from the free run's rows" << (judged ? "" : ", not judged") << "\n";
    const bool own = probe.head(rows);
    ok = (own || !judged) && ok;
  }
  return ok ? 0 : 1;
}
template <class Launch, class Read, class Write>
void projection_check(const PackedHalf& half, const PackedDestination& dst, Workspace memory, Launch launch, Read read,
                      Write write) {
  const Weights w{half, dst};
  const std::string name = half.stage ? "lm_head.weight" : "model.language_model.layers.0.self_attn.q_proj.weight";
  auto m = w.matrix(name);
  int n = w.rows(name);
  // Two impulses select opposite nibbles in different blocks. They exercise decode and a two-row prefill.
  const int cols[]{0, m.columns - 1};
  std::vector<Bf> x(size_t(2) * m.columns);
  x[cols[0]] = bf(-2.f);
  x[m.columns + cols[1]] = bf(3.f);
  auto input = memory.take<Bf>(x.size());
  auto logits = memory.take<float>(size_t(2) * n);
  write(input, x.data(), x.size() * sizeof(Bf));
  launch(2 * n, Linear{m, input, nullptr, logits, n});
  std::vector<float> out(size_t(2) * n);
  read(out.data(), logits, out.size() * sizeof(float));
  auto scalar = [&](const std::string& key, size_t off, void* ptr, size_t len) {
    const auto& t = half.tensors.at(key);
    check(len <= t.bytes && off <= t.bytes - len, "invalid projection fixture extent");
    std::ifstream in(t.shard, std::ios::binary);
    check(bool(in.seekg(t.file_offset + off).read(static_cast<char*>(ptr), len)), "short projection fixture read");
  };
  constexpr float mag[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int row : {0, n / 2, n - 1})
    for (int i = 0; i < 2; ++i) {
      size_t pos = size_t(row) * m.columns + cols[i];
      float scale, weight;
      if (half.stage) {
        int8_t v;
        scalar(name, pos, &v, 1);
        scalar(name + ".ragon_row_scale", row * sizeof(float), &scale, 4);
        weight = float(v);
      } else {
        uint8_t pair, b;
        scalar(name, pos / 2, &pair, 1);
        scalar(name + "_scale", pos / 16, &b, 1);
        scalar(name + "_scale_2", 0, &scale, 4);
        unsigned code = (pair >> (4 * (pos & 1))) & 15;
        double block = (b >> 3) ? std::ldexp(double(8 + (b & 7)), int(b >> 3) - 10) : double(b) / 512.;
        weight = float(block * mag[code & 7] * (code & 8 ? -1 : 1));
      }
      check(out[i * n + row] == (i ? 3.f : -2.f) * weight * scale, "packed projection impulse mismatch");
    }
  std::cout << "projection pass rows=" << n << " inputs=2\n";
}

}  // namespace ragon::advisor::packed
