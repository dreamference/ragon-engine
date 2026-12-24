#pragma once
#include <cmath>
#include <fstream>
#include <iostream>

#include "advisor/packed_journal.hpp"
#include "advisor/packed_plan.hpp"

namespace ragon::advisor::packed {
// One check's worst token. A short failing decode cannot disappear in a long prompt, because every token is judged.
struct Parity {
  static constexpr double kRelative = .015;
  double cosine = 1, relative = 0;
  int token = -1, failed = 0;
  void add(int at, const Parity& row) {
    if (token < 0 || row.relative > relative) relative = row.relative, token = at;
    cosine = std::min(cosine, row.cosine);
    failed += !row.passes();
  }
  bool passes() const { return cosine >= .9999 && relative <= kRelative; }
  // Every token was within the bounds, and there was one: a comparison that saw nothing shows nothing.
  bool every() const { return token >= 0 && !failed; }
};
// One row per token: the worst one, how far each token is off at most, and which tokens left the bounds. A token of the
// replay is compared twice and counts once.
struct Rows {
  Parity worst;
  std::vector<double> off;
  std::vector<bool> past;
  explicit Rows(size_t tokens) : off(tokens), past(tokens) {}
  void add(int at, const Parity& row) {
    worst.add(at, row);
    off[at] = std::max(off[at], row.relative);
    if (!row.passes()) past[at] = true;
  }
  // The tokens past the bounds: `excused` within twice their own placebo, `over` beyond it. A token inside the bounds
  // needs no allowance, so its placebo is not asked, whatever another token does.
  struct Allowed {
    int over = 0, excused = 0;
  };
  Allowed against(const std::vector<float>& placebo) const {
    Allowed n;
    for (size_t t = 0; t < off.size(); ++t)
      if (past[t]) ++(off[t] <= 2. * placebo[t] ? n.excused : n.over);
    return n;
  }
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

// The tokens a query attends: every token of the chosen groups, then the unfinished group's.
inline std::vector<int> attended(const std::vector<int>& groups, int seen) {
  std::vector<int> tokens;
  for (int g : groups)
    for (int s = 0; s < kPool; ++s) tokens.push_back(g * kPool + s);
  for (int s = seen / kPool * kPool; s < seen; ++s) tokens.push_back(s);
  return tokens;
}

// The sparse mixer's choices, judged twice. A query must attend exactly the best groups of the indexer's own scores and
// the unfinished group: `wrong` counts every other list, and one of another length also when no ranking can judge it.
// `invalid` counts the queries with a score that is not finite. On the reference's own rows its groups may differ from
// the reference's only where the reference scored the exchanged ones within 1e-4 of each other, relative to its cutoff,
// and for at most 1 % of the tokens: `differ` and `clear`. The picks of experts have no such allowance (RouterCheck).
struct Choices {
  int wrong = 0, invalid = 0, differ = 0, clear = 0;
  // `own` holds the attended tokens of one query that saw `seen` tokens. `scores` are the indexer's, one per group.
  void selected(const std::vector<int>& own, const float* scores, int seen, int budget) {
    const int groups = seen / kPool, count = std::min(budget, groups);
    const auto best = best_of(scores, groups, count);
    invalid += !best;
    wrong += own.size() != size_t(count) * kPool + seen % kPool || (best && own != attended(*best, seen));
  }
  // `want` and `scores` are the reference's.
  void add(const std::vector<int>& own, const std::vector<int>& want, int seen, const float* scores) {
    const auto complete = [&](const std::vector<int>& groups) {
      return std::is_sorted(groups.begin(), groups.end(), std::less_equal<>()) &&
             (groups.empty() || (groups.front() >= 0 && groups.back() < seen / kPool));
    };
    check(complete(want), "the reference attends groups that are not complete or not in order");
    check(std::all_of(scores, scores + seen / kPool, [](float s) { return std::isfinite(s); }),
          "the reference holds a group score that is not finite");
    const auto tokens = attended(want, seen);
    if (own == tokens) return;
    ++differ;
    // The same number of whole groups comes first. Only then can a score excuse which ones they are.
    std::vector<int> groups;
    if (own.size() == tokens.size())
      for (size_t i = 0; i < want.size(); ++i) groups.push_back(own[i * kPool] / kPool);
    if (groups.empty() || !complete(groups) || own != attended(groups, seen)) return void(++clear);
    float dropped = -INFINITY, taken = INFINITY, cutoff = INFINITY;
    for (int g : want) {
      cutoff = std::min(cutoff, scores[g]);
      if (!std::binary_search(groups.begin(), groups.end(), g)) dropped = std::max(dropped, scores[g]);
    }
    for (int g : groups)
      if (!std::binary_search(want.begin(), want.end(), g)) taken = std::min(taken, scores[g]);
    clear += !(dropped - taken < 1e-4f * std::fabs(cutoff));
  }
  bool selects() const { return !wrong && !invalid; }
  bool passes(size_t tokens) const { return selects() && !clear && size_t(differ) * 100 <= tokens; }
};

// Whether rounding explains that `pick` came out as the most likely token: the reference has it closer to its best logit
// than twice the mean error the logits are allowed. The measured error cannot say so, because it contains the fault.
inline bool near_tie(const float* want, size_t n, int pick) {
  double square = 0;
  for (size_t i = 0; i < n; ++i) square += double(want[i]) * want[i];
  return *std::max_element(want, want + n) - want[pick] < 2 * Parity::kRelative * std::sqrt(square / double(n));
}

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
            const Reference& ref, Journal& journal)
      : weights_{half, dst},
        geometry_(plan.geometry),
        dev_(dev),
        ref_(ref),
        journal_(journal),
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
  // saved state: a decode step must make the prompt chunk's choices and leave its bits. What a step reads it must have
  // written itself, so the state holds nothing of an earlier pass over the same tokens.
  bool run(int l, std::vector<Bf>& rows, bool forced) {
    const auto at = std::find(layers().begin(), layers().end(), l) - layers().begin();
    const auto& state = session_.states.at(at);
    const int steps = std::min(kReplay, tokens_ - 1), prompt = tokens_ - steps;
    Checks checks(*this, l);
    Chosen chunked, single;
    const auto body = layer(l);
    dev_.clear(state.moving, state.moving_bytes);
    body.forget(state, 0, tokens_, dev_.clear);
    pass(l, state, rows, 0, prompt, chunk_, rows, checks, nullptr);
    dev_.launch(int(state.moving_bytes), CopyBytes{state.moving, saved_});
    std::vector<Bf> stepped(rows);
    pass(l, state, rows, prompt, tokens_, chunk_, rows, checks, &chunked);
    dev_.launch(int(state.moving_bytes), CopyBytes{saved_, state.moving});
    body.forget(state, prompt, tokens_, dev_.clear);
    pass(l, state, stepped, prompt, tokens_, 1, stepped, checks, &single);
    const bool same = stepped == rows, alike = single == chunked;
    // The reference's group scores belong to its own rows, so they judge the forced run only. The free run's groups are
    // counted against them, and judged by the indexer's own scores.
    const bool selected = forced ? checks.choices.passes(tokens_) : checks.choices.selects();
    const bool ok = checks.router.passes() && !checks.picks_against_reference && selected && same && alike;
    const bool within = checks.routed ? row_passes("routed", l, checks.routed_input, forced)
                                      : row_passes("q", l, checks.projection, forced);
    journal_.note("layer=", l, forced ? " forced" : " free", " router_scores_wrong=", checks.router.wrong_scores,
                  " router_picks_wrong=", checks.router.wrong_picks, " picks_differ=", checks.picks_differ,
                  " groups_differ=", checks.choices.differ, " groups_with_clear_margin=", checks.choices.clear,
                  " groups_wrong=", checks.choices.wrong,
                  " picks_against_reference=", checks.picks_against_reference,
                  " group_scores_invalid=", checks.choices.invalid,
                  " router_input_l2=", checks.routed_input.worst.relative,
                  " router_least_margin=", checks.router.least_margin,
                  " projection_l2=", checks.projection.worst.relative, " decode_steps=", steps,
                  " decode_equals_prefill=", same, " decode_chooses_alike=", alike, ok && within ? "" : " FAIL");
    return ok && within;
  }

  Rows compare(const std::string& name, const std::vector<Bf>& got, const std::vector<Bf>& want) const {
    Rows rows(tokens_);
    for (int t = 0; t < tokens_; ++t) rows.add(t, parity(got.data() + t * row_, want.data() + t * row_, row_));
    const auto& worst = rows.worst;
    journal_.note(name, " cosine=", worst.cosine, " relative_l2=", worst.relative, " token=", worst.token,
                  " over=", worst.failed);
    return rows;
  }

  // A free run may leave the bounds only where the model itself does: the reference moves that far when its input
  // moves by one BF16 step. Its placebo for the same row, present only after a repeat for this question, bounds each
  // token that left them.
  bool conditioned(const std::string& name, const std::string& file, const Rows& rows) const {
    if (!ref_.has(file)) {
      journal_.note(name, " has no placebo");
      return false;
    }
    const auto [over, excused] = rows.against(ref_.placebo(file));
    journal_.note(name, " against twice the placebo: over=", over, " excused=", excused);
    return excused && !over;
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
    int excused = 0, wrong = 0;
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
      const bool tie = !equal && near_tie(row, vocabulary, pick.token);
      excused += tie, wrong += !equal && !tie;
      journal_.note("pick token=", first + i, " got=", pick.token, " want=", wanted.token, " margin=", wanted.gap,
                    " moved=", moved, equal ? "" : tie ? " near tie" : " DIFFERS FAIL");
    }
    // Of the last eight tokens one may stand at a near tie.
    const bool ok = !wrong && excused <= 1 && norm.every() && all.every();
    journal_.note("head norm_l2=", norm.relative, " logits_l2=", all.relative, " cosine=", all.cosine,
                  " near_ties=", excused, ok ? "" : " FAIL");
    return ok;
  }

 private:
  // Per token: the chosen experts, then the attended tokens of a sparse mixer.
  using Chosen = std::vector<std::vector<int>>;

  // A row inside a layer that the reference holds too: the router's input or the query projection.
  bool row_passes(const std::string& row, int l, const Rows& rows, bool forced) const {
    return rows.worst.every() ||
           (!forced && conditioned(row + " row layer=" + std::to_string(l), placebo_name(row, l), rows));
  }

  // What one layer's checks read, and what they found.
  struct Checks {
    std::vector<Bf> query, given;  // `given`: the rows the reference's router received
    std::vector<uint16_t> picks, groups;
    std::vector<float> group_scores;
    bool routed;
    RouterCheck router;
    Rows projection, routed_input;
    Choices choices;
    int picks_differ = 0;  // against the reference, also where the router received another row than the reference's
    // Tokens where the reference contradicts the picks on its own row: the router's when it received the same row, and
    // otherwise those RouterCheck derives from the reference's.
    int picks_against_reference = 0;
    Checks(const HalfProbe& p, int l)
        : routed(p.weights_.has(layer_prefix(l) + "mlp.gate.weight")), projection(p.tokens_), routed_input(p.tokens_) {
      const auto layer = p.layer(l);
      const auto n = std::to_string(l);
      const size_t rows = p.tokens_;
      if (routed) router = RouterCheck(p.weights_.half, layer.p + "mlp.", p.geometry_.chosen);
      if (layer.sparse()) {
        groups = p.ref_.template array<uint16_t>("groups_" + n + ".u16", rows * p.geometry_.budget);
        group_scores = p.ref_.template array<float>("groups_scores_" + n + ".f32", rows * (rows / kPool));
      }
      if (routed) {
        picks = p.ref_.template array<uint16_t>("picks_" + n + ".u16", rows * p.geometry_.chosen);
        given = p.ref_.template array<Bf>("routed_" + n + ".bf16", rows * p.width_);
      } else {
        query = p.ref_.template array<Bf>("q_" + n + ".bf16", rows * layer.channels());
      }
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
      if (checks.routed) {
        const int k = geometry_.chosen, experts = checks.router.experts();
        const auto rows = fetch(taps.routed, size_t(M) * width_);
        const auto logits = fetch(taps.logits, size_t(M) * experts), scores = fetch(taps.scores, size_t(M) * experts);
        const auto picks = fetch(taps.picks, size_t(M) * k);
        for (int m = 0; m < M; ++m) {
          const int* own = picks.data() + m * k;
          const size_t at = size_t(m) * experts;
          const Bf* row = rows.data() + size_t(m) * width_;
          checks.router.token(row, logits.data() + at, scores.data() + at, own);
          const uint16_t* want = checks.picks.data() + size_t(t + m) * k;
          const Bf* given = checks.given.data() + size_t(t + m) * width_;
          const bool equal = std::equal(own, own + k, want);
          checks.picks_differ += !equal;
          checks.picks_against_reference +=
              std::equal(row, row + width_, given) ? !equal : !checks.router.gives(given, want);
          checks.routed_input.add(t + m, parity(row, given, width_));
          if (chosen) chosen->at(t - from + m).assign(own, own + k);
        }
      }
      if (body.sparse()) {
        const int limit = geometry_.limit();
        const auto tokens = fetch(taps.tokens, size_t(M) * limit);
        const auto counts = fetch(taps.counts, size_t(M));
        const size_t stride = (t + M) / kPool + 1;
        const auto group_scores = fetch(taps.group_scores, M * stride);
        for (int m = 0; m < M; ++m) {
          check(counts[m] >= 0 && counts[m] <= limit, "a query attends more tokens than its budget");
          const std::vector<int> own(tokens.begin() + size_t(m) * limit, tokens.begin() + size_t(m) * limit + counts[m]);
          const int seen = t + m + 1;
          checks.choices.selected(own, group_scores.data() + m * stride, seen, geometry_.budget);
          const auto first = checks.groups.begin() + size_t(t + m) * geometry_.budget;
          checks.choices.add(own, {first, first + std::min(geometry_.budget, seen / kPool)}, seen,
                             checks.group_scores.data() + size_t(t + m) * (tokens_ / kPool));
          if (!chosen) continue;
          auto& all = chosen->at(t - from + m);
          all.insert(all.end(), own.begin(), own.end());
        }
      }
      if (!checks.routed) {
        const size_t channels = body.channels();
        const auto query = fetch(taps.projection, M * channels);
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
  Journal& journal_;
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
    if (!passes) journal.note("FAIL ", what);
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
    judge(probe.compare("forced" + label, forced, want).worst.every(), "forced" + label);
    ok = probe.run(l, rows, false) && ok;
    // The rows a free layer leaves are judged at the boundary only; before it, they measure the model's own
    // conditioning. A fault that stays inside the layers shows in the rows and choices that run() judged.
    const bool last = l == probe.layers().back();
    const auto drift = probe.compare((last ? "boundary" : "free") + label, rows, want);
    if (last) judge(drift.worst.every() || probe.conditioned("boundary", "placebo.f32", drift), "boundary" + label);
    forced = want;
    journal.finish(l, ok, rows);
  }
  if (probe.back()) {
    if (stop()) return 75;
    journal.note("head from the reference's rows");
    ok = probe.head(forced) && ok;
    // No allowance here: a placebo that excuses the boundary says nothing about the head.
    journal.note("head from the free run's rows");
    ok = probe.head(rows) && ok;
  }
  return ok ? 0 : 1;
}
template <class Launch, class Read, class Write>
void projection_check(const PackedHalf& half, const PackedDestination& dst, Workspace memory, Launch launch, Read read,
                      Write write, Journal& journal) {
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
  journal.note("projection pass rows=", n, " inputs=2");
}

// Everything a half check needs, in this order: the reference, the geometry, the coverage and the workspace, the work
// record, and `admit` with the host memory the check will hold. Only then `run` allocates, loads and checks. `memory`
// records the block's memory reading (Journal::measured) and gives the final verdict on it.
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
  return journal_block(journal, [&] { return run(plan, reference, journal); }, [&] { memory(journal); });
}

}  // namespace ragon::advisor::packed
