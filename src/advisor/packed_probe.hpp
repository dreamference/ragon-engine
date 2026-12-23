#pragma once
#include <cmath>
#include <fstream>
#include <iostream>

#include "advisor/packed_journal.hpp"
#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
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

// Sparse groups that differ from the reference's. One may differ only where the reference's own margin is below 1e-4, and
// for at most 1 % of the tokens. A differing expert has no such allowance: RouterCheck judges the step itself.
struct Choices {
  int differ = 0, clear = 0;
  void add(bool same, float margin) {
    differ += !same;
    clear += !same && !(margin < 1e-4f);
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
  HalfProbe(const PackedHalf& half, const PackedDestination& dst, const HalfPlan& plan, Workspace memory, Dev dev,
            const Reference& ref)
      : weights_{half, dst},
        plan_(plan),
        geometry_(plan.geometry),
        dev_(dev),
        ref_(ref),
        chunk_(plan.chunk),
        tokens_(int(ref.tokens.size())),
        shape_(half),
        width_(shape_.width),
        row_(size_t(4) * width_),
        session_(weights_, geometry_, shape_, memory, plan.context, plan.chunk),
        streams_(session_.streams),
        saved_(session_.saved),
        scratch_(session_.scratch) {}
  const std::vector<int>& layers() const { return shape_.layers; }
  bool back() const { return weights_.half.stage == 1; }

  // The first layer's input: the embedding on the front half, the captured rows on the back half.
  std::vector<Bf> input() const {
    if (weights_.half.stage) return ref_.template array<Bf>("input.bf16", tokens_ * row_);
    const std::string embed = "model.language_model.embed_tokens.weight";
    const auto table = weights_.matrix(embed);
    std::vector<Bf> rows(tokens_ * row_);
    for (int t = 0; t < tokens_; ++t) {
      dev_.launch(width_, Lookup{table, ref_.tokens[t], streams_, 4});
      dev_.read(rows.data() + t * row_, streams_, row_ * sizeof(Bf));
    }
    return rows;
  }
  std::vector<Bf> expected(int l) const {
    return ref_.template array<Bf>("layer_" + std::to_string(l) + ".bf16", tokens_ * row_);
  }

  // Runs layer `l` on every row in place, checks its choices, and repeats the last tokens one at a time from the
  // saved state: a decode step must make the prompt chunk's choices and leave its bits.
  bool run(int l, std::vector<Bf>& rows, bool forced) {
    const auto at = std::find(layers().begin(), layers().end(), l) - layers().begin();
    const auto& state = session_.states.at(at);
    const int steps = std::min(kReplay, tokens_ - 1), prompt = tokens_ - steps;
    Checks checks(*this, l, forced);
    Chosen chunked, single;
    dev_.clear(state.moving, state.moving_bytes);
    pass(l, state, rows, 0, prompt, chunk_, rows, checks, nullptr);
    dev_.launch(int(state.moving_bytes), CopyBytes{state.moving, saved_});
    std::vector<Bf> stepped(rows);
    pass(l, state, rows, prompt, tokens_, chunk_, rows, checks, &chunked);
    dev_.launch(int(state.moving_bytes), CopyBytes{saved_, state.moving});
    pass(l, state, stepped, prompt, tokens_, 1, stepped, checks, &single);
    const bool same = stepped == rows, alike = single == chunked;
    // A fixture leaves no choice near a cutoff, so there every one is the reference's.
    const bool exact = !checks.picks_differ && !checks.choices.differ && !checks.router.tied;
    const bool chosen = checks.router.passes() && checks.choices.passes(tokens_) &&
                        (exact || plan_.scope == Scope::box);
    const bool ok = chosen && !checks.projection.failed && same && alike;
    std::cout << "layer=" << l << (forced ? " forced" : " free") << " router_scores_wrong=" << checks.router.wrong_scores
              << " router_picks_wrong=" << checks.router.wrong_picks << " router_ties=" << checks.router.tied
              << " router_error_of_bound=" << checks.router.worst << " picks_differ=" << checks.picks_differ
              << " groups_differ=" << checks.choices.differ << " groups_with_clear_margin=" << checks.choices.clear
              << " projection_l2=" << checks.projection.relative << " decode_steps=" << steps
              << " decode_equals_prefill=" << same << " decode_chooses_alike=" << alike << (ok ? "" : " FAIL") << "\n";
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
    const int vocabulary = weights_.rows("lm_head.weight"), count = std::min(kReplay, tokens_), first = tokens_ - count;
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
  // Per token: the chosen experts, then the attended tokens of a sparse mixer.
  using Chosen = std::vector<std::vector<int>>;

  // What one layer's checks read, and what they found.
  struct Checks {
    std::vector<Bf> query;
    std::vector<uint16_t> picks, groups;
    std::vector<float> group_margin;
    RouterCheck router;
    Parity projection;
    Choices choices;
    int picks_differ = 0;  // against the reference; a difference comes from upstream when the router's step is right
    Checks(const HalfProbe& p, int l, bool forced) {
      const auto layer = p.layer(l);
      const auto n = std::to_string(l);
      const size_t rows = p.tokens_;
      const bool routed = p.weights_.has(layer.p + "mlp.gate.weight");
      if (routed) router = RouterCheck(p.weights_.half, layer.p + "mlp.", p.geometry_.chosen);
      if (!forced) return;
      if (layer.sparse()) {
        groups = p.ref_.template array<uint16_t>("groups_" + n + ".u16", rows * p.geometry_.budget);
        group_margin = p.ref_.template array<float>("groups_margin_" + n + ".f32", rows);
      }
      if (routed)
        picks = p.ref_.template array<uint16_t>("picks_" + n + ".u16", rows * p.geometry_.chosen);
      else
        query = p.ref_.template array<Bf>("q_" + n + ".bf16", rows * layer.channels());
    }
  };

  auto layer(int l) const {
    using Launch = decltype(dev_.launch);
    return Layer<Launch>{weights_, geometry_, dev_.launch, layer_prefix(l), width_};
  }
  template <class T>
  std::vector<T> fetch(const T* from, size_t count) const {
    std::vector<T> values(count);
    dev_.read(values.data(), from, count * sizeof(T));
    return values;
  }

  void pass(int l, const LayerState& state, const std::vector<Bf>& in, int from, int to, int chunk,
            std::vector<Bf>& out, Checks& checks, Chosen* chosen) {
    const auto body = layer(l);
    for (int t = from; t < to; t += chunk) {
      const int M = std::min(chunk, to - t);
      dev_.write(streams_, in.data() + t * row_, M * row_ * sizeof(Bf));
      const auto taps = body.run(streams_, M, t, state, scratch_);
      dev_.read(out.data() + t * row_, streams_, M * row_ * sizeof(Bf));
      if (chosen) chosen->resize(t - from + M);
      if (const int experts = checks.router.experts()) {
        const int k = geometry_.chosen;
        const auto rows = fetch(taps.routed, size_t(M) * width_);
        const auto scores = fetch(taps.scores, size_t(M) * experts);
        const auto picks = fetch(taps.picks, size_t(M) * k);
        for (int m = 0; m < M; ++m) {
          const int* own = picks.data() + m * k;
          checks.router.token(rows.data() + size_t(m) * width_, scores.data() + size_t(m) * experts, own);
          if (!checks.picks.empty())
            checks.picks_differ += !std::equal(own, own + k, checks.picks.begin() + size_t(t + m) * k);
          if (chosen) chosen->at(t - from + m).assign(own, own + k);
        }
      }
      if (body.sparse()) {
        const int limit = geometry_.limit();
        const auto tokens = fetch(taps.tokens, size_t(M) * limit);
        const auto counts = fetch(taps.counts, size_t(M));
        for (int m = 0; m < M; ++m) {
          check(counts[m] >= 0 && counts[m] <= limit, "a query attends more tokens than its budget");
          const std::vector<int> own(tokens.begin() + size_t(m) * limit, tokens.begin() + size_t(m) * limit + counts[m]);
          if (!checks.groups.empty()) {
            std::vector<int> want;
            const int seen = t + m + 1;
            for (int g = 0; g < std::min(geometry_.budget, seen / kPool); ++g)
              for (int s = 0; s < kPool; ++s)
                want.push_back(checks.groups[size_t(t + m) * geometry_.budget + g] * kPool + s);
            for (int s = seen / kPool * kPool; s < seen; ++s) want.push_back(s);
            checks.choices.add(own == want, checks.group_margin[t + m]);
          }
          if (!chosen) continue;
          auto& all = chosen->at(t - from + m);
          all.insert(all.end(), own.begin(), own.end());
        }
      }
      if (!checks.query.empty()) {
        const size_t channels = body.channels();
        const auto query = fetch(taps.projection, M * channels);
        for (int m = 0; m < M; ++m)
          checks.projection.add(t + m, parity(query.data() + m * channels, checks.query.data() + (t + m) * channels,
                                              channels));
      }
    }
  }

  Weights weights_;
  const HalfPlan& plan_;
  Geometry geometry_;
  Dev dev_;
  const Reference& ref_;
  int chunk_, tokens_;
  HalfShape shape_;
  int width_;
  size_t row_;
  Session session_;
  Bf* streams_;
  uint8_t* saved_;
  Workspace scratch_;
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
    // No allowance here: a placebo that excuses the boundary says nothing about the head.
    std::cout << "head from the free run's rows\n";
    ok = probe.head(rows) && ok;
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

// Everything a half check needs, in this order: the reference, the geometry, the coverage and the workspace, the work
// record, and `admit` with the host memory the check will hold. Only then `run` allocates, loads and checks. `memory`
// gives the block's final verdict on its memory.
struct HalfRequest {
  fs::path pack, reference;
  std::string pin, digest, build;
  fs::path work;  // empty: no record
  size_t context = 65536;
  int chunk = HalfPlan::kChunk;
  Scope scope = Scope::box;
};
template <class Admit, class Run, class Memory>
int prepared_half(const PackedHalf& half, const HalfRequest& r, Admit admit, Run run, Memory memory) {
  const Reference reference(r.reference, r.digest, r.pin);
  std::ifstream config(r.pack / "config.json");
  const HalfPlan plan(half, Json::parse(config), reference, r.context, r.chunk, r.scope);
  Journal journal(r.work, "stage=" + std::to_string(half.stage) + " pack=" + r.pin + " reference=" + r.digest +
                              " build=" + r.build);
  admit(plan.host_bytes);
  return journal_block(journal, [&] { return run(plan, reference, journal); }, memory);
}

}  // namespace ragon::advisor::packed
