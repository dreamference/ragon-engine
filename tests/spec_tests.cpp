// Host-side speculation checks (no GPU):
//   - the rejection-sampling accept rule leaves the output distribution exactly the target's: a toy
//     model whose next-token distribution depends only on the position is decoded speculatively many
//     times, with random draft distributions and with deterministic (lookup) proposals, and the joint
//     distribution of the first tokens is compared with the target's by a chi-square test;
//   - the context lookup's proposals;
//   - structured output's chain walk (core/walk.hpp): unconstrained it is the plain walk; constrained, every pick
//     the walk can accept is one its row's mask allows, the chain is cut at the first row that allows none and after
//     the grammar's end, the constraint is rolled back, and each row's mask is the state after the drafts before it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string_view>
#include <vector>

#include "core/accept.hpp"
#include "core/lookup.hpp"
#include "core/penalty_rows.hpp"
#include "core/tree.hpp"
#include "core/walk.hpp"
#include "core/sampling.hpp"
#include "serve/stop_ban.hpp"
#include "serve/thinking_budget.hpp"

namespace {

constexpr int kVocab = 6, kLen = 3, kTrials = 300000;

ragon::Dist random_dist(std::mt19937_64& rng, bool sparse) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  ragon::Dist d;
  double sum = 0;
  for (int t = 0; t < kVocab; ++t) {
    if (sparse && u(rng) < 0.4) continue;  // some tokens impossible (as after top-k / top-p)
    const double w = u(rng) + 0.05;
    d.push_back({t, w});
    sum += w;
  }
  if (d.empty()) d.push_back({0, sum = 1.0});
  for (auto& [t, w] : d) w /= sum;
  return d;
}

double prob(const ragon::Dist& d, int t) {
  for (const auto& [x, p] : d)
    if (x == t) return p;
  return 0;
}

// The extracted rule uses no device state except the presence of a drafter.
using ragon::Dist;
using ragon::SamplingParams;
struct Engine {
  bool draft_;
  bool can_speculate(const SamplingParams& p) const;
};
#include "spec_sampling.hpp"

bool check_penalty_sampling(bool neutral) {
  constexpr std::array<float, 4> logits{2.f, 1.5f, 1.f, 0.f};
  constexpr std::array<int, 4> ids{0, 1, 2, 3};
  constexpr int draws = 100000;
  constexpr double max_tv = 0.02, max_error = 1e-6;
  struct Case {
    const char* name;
    float presence;
    float repetition;
    std::vector<int> history;
    int first, second;
    double gap;
  };
  // The unpenalised shortlist is {0, 1}. Lowering 0 admits 2, and rewarding 2 moves it to the front.
  const std::vector<Case> cases = neutral
      ? std::vector<Case>{{"neutral", 0.f, 1.f, {0, 0}, 0, 1, 0.5}}
      : std::vector<Case>{{"presence", 1.5f, 1.f, {0, 0}, 1, 2, 0.5},
                          {"presence reward", -1.5f, 1.f, {2}, 2, 0, 0.5},
                          {"repetition", 0.f, 2.5f, {0, 0}, 1, 2, 0.5},
                          {"combined", 0.3f, 1.25f, {0, 0}, 1, 0, 0.2}};
  bool ok = true;
  for (const auto& c : cases) {
    const SamplingParams sampling{.temperature = 1.f, .top_k = 2, .top_p = 1.f,
                                  .presence_penalty = c.presence, .repetition_penalty = c.repetition};
    std::array<double, 4> expected{};
    expected[c.first] = 1. / (1. + std::exp(-c.gap));
    expected[c.second] = 1. - expected[c.first];

    const bool eligible = Engine{true}.can_speculate(sampling);
    const std::vector<int> anchor{c.history.back()};
    // Without a penalty the production route hands target_dist the whole list, so top_k is target_dist's to apply.
    const Dist row = neutral ? ragon::target_dist(logits.data(), ids.data(), int(ids.size()), sampling)
                             : ragon::PenaltyRows{.p = sampling, .output = c.history, .token = anchor,
                                                  .logits = [&](int) { return std::span(logits); }}.dist(0);
    double error = 0.;
    for (int id : ids) error = std::max(error, std::abs(prob(row, id) - expected[id]));

    std::mt19937_64 plain_rng(5336), spec_rng(5336);
    std::array<int, 4> plain_counts{}, spec_counts{};
    int plain_outside = 0, spec_outside = 0;
    const std::vector<Dist> rows{row, row};
    const std::vector<int> proposal{0};
    const auto proposal_mass = [](int, int id) { return id == 0 ? 1. : 0.; };
    const auto count = [&](int id, auto& counts, int& outside) {
      if (id < 0 || id >= int(expected.size()) || expected[id] == 0.) ++outside;
      else ++counts[id];
    };
    for (int trial = 0; trial < draws; ++trial) {
      count(ragon::sample_logits(logits, sampling, c.history, plain_rng), plain_counts, plain_outside);
      const auto [accepted, next] = ragon::accept_sampled(rows, proposal, proposal_mass, spec_rng);
      count(accepted ? proposal.front() : next, spec_counts, spec_outside);
    }
    const auto tv = [&](const auto& counts, int outside) {
      double distance = double(outside) / draws;
      for (int id : ids) distance += std::abs(double(counts[id]) / draws - expected[id]);
      return distance / 2.;
    };
    const double plain_tv = tv(plain_counts, plain_outside), spec_tv = tv(spec_counts, spec_outside);
    // A sampler fixture failure should fail even while the speculative test is marked expected to fail.
    if (plain_tv > max_tv || plain_outside != 0 || Engine{false}.can_speculate(sampling)) {
      std::fprintf(stderr, "%s: plain sampler or no-drafter guard failed (TV %.6f, outside %d)\n",
                   c.name, plain_tv, plain_outside);
      std::abort();
    }
    const bool passed = eligible && error <= max_error && spec_tv <= max_tv && spec_outside == 0;
    std::printf("%s: drafter eligible=%d, max row error=%.6f, TV plain=%.6f speculative=%.6f, "
                "outside plain=%d speculative=%d: %s\n",
                c.name, eligible, error, plain_tv, spec_tv, plain_outside, spec_outside, passed ? "ok" : "FAIL");
    ok &= passed;
  }
  return ok;
}

// A target of four tokens whose logits depend on the last token only, so a penalty is all that ties a token to the ones
// before it.
constexpr int kPenV = 4;
constexpr std::array<std::array<float, kPenV>, kPenV> kPenTarget{{{2.f, 1.5f, 1.f, 0.f}, {.2f, 1.8f, 1.4f, .9f},
                                                                 {1.2f, .1f, 1.9f, 1.1f}, {.7f, 1.6f, -.5f, 1.3f}}};

// The law of the token after `output`, from the definition: a penalty counts once for each token already written.
std::array<double, kPenV> penalty_law(const SamplingParams& p, const std::vector<int>& output, uint32_t allowed = 15) {
  std::array<double, kPenV> l{}, law{};
  std::vector<int> ids;
  for (int t = 0; t < kPenV; ++t) {
    l[t] = kPenTarget[output.back()][t];
    if (std::count(output.begin(), output.end(), t))
      l[t] = (l[t] > 0 ? l[t] / p.repetition_penalty : l[t] * p.repetition_penalty) - p.presence_penalty;
    if (allowed >> t & 1) ids.push_back(t);
  }
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return l[a] > l[b]; });
  ids.resize(std::min<size_t>(ids.size(), p.temperature <= 0.f ? 1 : p.top_k));
  double sum = 0;
  for (int t : ids) sum += law[t] = p.temperature <= 0.f ? 1. : std::exp((l[t] - l[ids[0]]) / p.temperature);
  for (double& x : law) x /= sum;
  return law;
}

// One request's part of a verify: rows (the anchor, then the drafts) from row `row0` of the pass's logits.
ragon::PenaltyRows penalty_rows(const SamplingParams& p, const std::vector<int>& output, const std::vector<int>& rows,
                                const std::vector<float>& logits, int row0) {
  return {.p = p, .output = output, .token = rows, .cut = int(rows.size()) - 1,
          .logits = [&logits, row0](int r) { return std::span(logits).subspan(size_t(row0 + r) * kPenV, kPenV); }};
}

struct PenaltyCase {
  const char* name;
  float presence, repetition;
};
constexpr PenaltyCase kPenCases[] = {{"presence", 1.5f, 1.f}, {"presence reward", -1.5f, 1.f}, {"repetition", 0.f, 2.5f},
                                     {"repetition reward", 0.f, .6f}, {"both", .3f, 1.25f}};

// Every row's probabilities, with the drafts before the row in its history: a new token, one the output has, one that
// repeats inside the draft.
bool check_penalty_rows() {
  bool ok = true;
  for (const PenaltyCase& c : kPenCases) {
    const SamplingParams p{.temperature = 1.f, .top_k = 3, .top_p = 1.f, .presence_penalty = c.presence,
                           .repetition_penalty = c.repetition};
    double error = 0;
    for (const std::vector<int>& output : {std::vector<int>{0}, {3, 1}, {2, 2, 0}})
      for (int d = 0; d < 64; ++d) {
        const std::vector<int> rows{output.back(), d % 4, d / 4 % 4, d / 16};
        std::vector<float> logits;
        logits.reserve(rows.size() * kPenV);
        for (int t : rows) logits.insert(logits.end(), kPenTarget[t].begin(), kPenTarget[t].end());
        const ragon::PenaltyRows v = penalty_rows(p, output, rows, logits, 0);
        std::vector<int> seen = output;
        for (int r = 0; r < int(rows.size()); ++r) {
          if (r) seen.push_back(rows[r]);
          const std::array<double, kPenV> law = penalty_law(p, seen);
          const Dist got = v.dist(r);
          for (int t = 0; t < kPenV; ++t) error = std::max(error, std::abs(prob(got, t) - law[t]));
        }
      }
    const bool passed = error <= 1e-6;
    std::printf("penalty rows, %s: max error %.2e %s\n", c.name, error, passed ? "ok" : "FAIL");
    ok &= passed;
  }
  return ok;
}

// `sessions` requests with their own output and penalty, verified in one pass each step until all have written `len`
// tokens after the first. What a step refuses must leave no trace in the next step's penalties.
struct PenaltyRun {
  std::vector<std::vector<int>> out;
  int refused = 0, repeated = 0;  // steps that refused a draft; accepted drafts that repeat an earlier one of their step
};
PenaltyRun penalty_decode(const std::vector<SamplingParams>& ps, int len, std::mt19937_64& rng) {
  static const Dist drafter{{0, .4}, {1, .3}, {2, .2}, {3, .1}};
  constexpr int E = 3;
  const int n = int(ps.size());
  PenaltyRun run;
  for (int i = 0; i < n; ++i) run.out.push_back({i});
  while (std::any_of(run.out.begin(), run.out.end(), [&](const auto& o) { return int(o.size()) <= len; })) {
    std::vector<std::vector<int>> rows(n);
    std::vector<float> logits;
    for (int i = 0; i < n; ++i) {
      rows[i].assign(1, run.out[i].back());
      for (int e = 0; e < E; ++e) rows[i].push_back(ragon::draw(drafter, rng));
      for (int t : rows[i]) logits.insert(logits.end(), kPenTarget[t].begin(), kPenTarget[t].end());
    }
    for (int i = 0; i < n; ++i) {
      const auto [path, next] = ragon::accept_penalized(penalty_rows(ps[i], run.out[i], rows[i], logits, i * (E + 1)),
                                                        [&](int, int t) { return prob(drafter, t); }, rng);
      const int accepted = int(path.size()) - 1;
      run.refused += accepted < E;
      for (int e = 2; e <= accepted; ++e)
        run.repeated += std::count(rows[i].begin() + 1, rows[i].begin() + e, rows[i][e]) > 0;
      run.out[i].insert(run.out[i].end(), rows[i].begin() + 1, rows[i].begin() + 1 + accepted);
      run.out[i].push_back(next);
    }
  }
  for (auto& o : run.out) o.resize(len + 1);
  return run;
}

// Greedy: the tokens of sample_logits, one after the other. Sampled: three tokens' joint law, for the drafted and the
// plain path, within 0.02 total variation over 100,000 draws.
bool check_penalty_decode(int sessions) {
  constexpr int draws = 100000, len = 3;
  bool ok = true;
  for (size_t c = 0; c < std::size(kPenCases); ++c) {
    std::vector<SamplingParams> ps;
    for (int i = 0; i < sessions; ++i) {
      const PenaltyCase& k = kPenCases[(c + i) % std::size(kPenCases)];
      ps.push_back({.temperature = 1.f, .top_k = 3, .top_p = 1.f, .presence_penalty = k.presence,
                    .repetition_penalty = k.repetition});
    }
    std::mt19937_64 rng(5336), plain_rng(5336);
    const auto plain = [&](const SamplingParams& p, int first, int n) {
      std::vector<int> o{first};
      while (int(o.size()) <= n) o.push_back(ragon::sample_logits(kPenTarget[o.back()], p, o, plain_rng));
      return o;
    };
    std::vector<std::map<std::vector<int>, long>> spec(sessions), base(sessions);
    int refused = 0, repeated = 0;
    for (int trial = 0; trial < draws; ++trial) {
      const PenaltyRun run = penalty_decode(ps, len, rng);
      refused += run.refused, repeated += run.repeated;
      for (int i = 0; i < sessions; ++i) ++spec[i][run.out[i]], ++base[i][plain(ps[i], i, len)];
    }
    bool passed = refused > 0 && repeated > 0;
    double worst = 0, worst_plain = 0;
    for (int i = 0; i < sessions; ++i) {
      double tv = 0, tv_plain = 0;
      for (int cell = 0; cell < 64; ++cell) {
        std::vector<int> o{i};
        double law = 1;
        for (int t : {cell % 4, cell / 4 % 4, cell / 16}) law *= penalty_law(ps[i], o)[t], o.push_back(t);
        tv += std::abs(double(spec[i][o]) / draws - law) / 2, tv_plain += std::abs(double(base[i][o]) / draws - law) / 2;
        passed &= law > 0 || spec[i][o] == 0;
      }
      worst = std::max(worst, tv), worst_plain = std::max(worst_plain, tv_plain);
    }
    if (worst_plain > .02) {
      std::fprintf(stderr, "penalty decode: the plain sampler is off its law (TV %.4f)\n", worst_plain);
      std::abort();
    }
    for (SamplingParams& p : ps) p.temperature = 0.f;
    bool same = true;
    for (int trial = 0; trial < 200; ++trial) {
      const PenaltyRun run = penalty_decode(ps, 12, rng);
      for (int i = 0; i < sessions; ++i) same &= run.out[i] == plain(ps[i], i, 12);
    }
    passed &= same && worst <= .02;
    std::printf("penalty decode, %d at once, %s: TV plain %.4f drafted %.4f, greedy %s, %d refusals, %d repeats: %s\n",
                sessions, kPenCases[c].name, worst_plain, worst, same ? "equal" : "different", refused, repeated,
                passed ? "ok" : "FAIL");
    ok &= passed;
  }
  return ok;
}

// A tree's row counts the tokens on its own path and none of its siblings, and a masked row draws over the allowed tokens
// after the penalties. Rows 1 and 2 are the chain, 3 a sibling of row 1, 4 its child, 5 a sibling of row 2.
bool check_penalty_tree() {
  ragon::DraftTree t;
  t.E = 2;
  t.parent = {-1, 0, 1, 0, 3, 1};
  t.token = {0, 1, 2, 2, 2, 3};
  t.children = {{1, 3}, {2, 5}, {}, {4}, {}, {}};
  const std::vector<std::vector<int>> below{{}, {1}, {1, 2}, {2}, {2, 2}, {1, 3}};
  const std::vector<int32_t> masks{0xb, 0xe, 0xf, 0x7, 0xd, 0x5};
  std::vector<float> logits;
  for (int x : t.token) logits.insert(logits.end(), kPenTarget[x].begin(), kPenTarget[x].end());
  const Dist drafter{{1, .6}, {2, .4}};
  constexpr int draws = 100000;
  bool ok = true;
  for (const PenaltyCase& c : kPenCases)
    for (const bool masked : {false, true}) {
      SamplingParams p{.temperature = 1.f, .top_k = 3, .top_p = 1.f, .presence_penalty = c.presence,
                       .repetition_penalty = c.repetition};
      const std::vector<int> output{3, 0};
      ragon::PenaltyRows rows = penalty_rows(p, output, t.token, logits, 0);
      rows.tree = &t;
      if (masked) rows.masks = masks.data(), rows.words = 1;
      const auto law = [&](int r) {
        std::vector<int> seen = output;
        seen.insert(seen.end(), below[r].begin(), below[r].end());
        return penalty_law(p, seen, masked ? uint32_t(masks[r]) : 15u);
      };
      double error = 0;
      for (int r = 0; r < t.rows(); ++r)
        for (int x = 0; x < kPenV; ++x) error = std::max(error, std::abs(prob(rows.dist(r), x) - law(r)[x]));
      // The first token of the step, whichever branch it came by; the drafts are drawn from q as the engine draws them.
      std::mt19937_64 rng(5336);
      std::array<double, kPenV> seen{};
      for (int trial = 0; trial < draws; ++trial) {
        t.token[1] = ragon::draw(drafter, rng), t.token[3] = 3 - t.token[1];
        std::copy(kPenTarget[t.token[1]].begin(), kPenTarget[t.token[1]].end(), logits.begin() + kPenV);
        std::copy(kPenTarget[t.token[3]].begin(), kPenTarget[t.token[3]].end(), logits.begin() + 3 * kPenV);
        const auto [path, next] = ragon::accept_penalized(rows, [&](int, int x) { return prob(drafter, x); }, rng);
        seen[path.size() > 1 ? t.token[path[1]] : next] += 1. / draws;
      }
      t.token[1] = 1, t.token[3] = 2;
      std::copy(kPenTarget[1].begin(), kPenTarget[1].end(), logits.begin() + kPenV);
      std::copy(kPenTarget[2].begin(), kPenTarget[2].end(), logits.begin() + 3 * kPenV);
      double tv = 0;
      for (int x = 0; x < kPenV; ++x) tv += std::abs(seen[x] - law(0)[x]) / 2;
      // Greedy: each accepted row holds its parent row's best token, and the token after is the last row's.
      p.temperature = 0.f;
      const auto best = [&](int r) {
        const std::array<double, kPenV> l = law(r);
        return int(std::max_element(l.begin(), l.end()) - l.begin());
      };
      const auto [path, next] = ragon::accept_penalized(rows, nullptr, rng);
      bool greedy = next == best(path.back());
      for (size_t i = 1; i < path.size(); ++i) greedy &= t.parent[path[i]] == path[i - 1] && t.token[path[i]] == best(path[i - 1]);
      for (int child : t.children[path.back()]) greedy &= t.token[child] != next;
      const bool passed = error <= 1e-6 && tv <= .02 && greedy;
      std::printf("penalty tree%s, %s: max error %.2e, TV %.4f, greedy %s: %s\n", masked ? " under masks" : "", c.name,
                  error, tv, greedy ? "right" : "wrong", passed ? "ok" : "FAIL");
      ok &= passed;
    }
  return ok;
}

// Decodes kLen tokens speculatively with drafts of length `E`; `lookup`: drafts are fixed tokens (q = 1).
bool check_accept(bool lookup, int E, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<ragon::Dist> target(kLen + E + 1), draftq(kLen + E + 1);
  for (auto& d : target) d = random_dist(rng, true);
  for (auto& d : draftq) d = random_dist(rng, false);
  std::map<std::vector<int>, long> counts;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<int> out;
    while (static_cast<int>(out.size()) < kLen) {
      const int pos = static_cast<int>(out.size());
      std::vector<int> drafts(E);
      for (int i = 0; i < E; ++i)
        drafts[i] = lookup ? (pos * 7 + i * 3 + trial % 2) % kVocab : ragon::draw(draftq[pos + i], rng);
      std::vector<ragon::Dist> P(target.begin() + pos, target.begin() + pos + E + 1);
      auto q = [&](int i, int t) { return lookup ? (t == drafts[i] ? 1.0 : 0.0) : prob(draftq[pos + i], t); };
      const auto [acc, next] = ragon::accept_sampled(P, drafts, q, rng);
      out.insert(out.end(), drafts.begin(), drafts.begin() + acc);
      out.push_back(next);
    }
    out.resize(kLen);
    counts[out]++;
  }
  // Chi-square of the joint distribution of the kLen tokens against the product of the target's.
  double chi = 0;
  int cells = 0;
  std::vector<int> seq(kLen, 0);
  for (int idx = 0; idx < std::pow(kVocab, kLen); ++idx) {
    int r = idx;
    double expected = kTrials;
    for (int j = 0; j < kLen; ++j) {
      seq[j] = r % kVocab;
      r /= kVocab;
      expected *= prob(target[j], seq[j]);
    }
    const long seen = counts.count(seq) ? counts[seq] : 0;
    if (expected == 0) {
      if (seen != 0) {
        std::printf("accept (%s, E=%d): impossible sequence emitted %ld times FAIL\n", lookup ? "lookup" : "drafter", E, seen);
        return false;
      }
      continue;
    }
    chi += (seen - expected) * (seen - expected) / expected;
    ++cells;
  }
  // 99.9% quantile of chi-square with k degrees of freedom (Wilson-Hilferty).
  const double k = cells - 1, z = 3.09;
  const double limit = k * std::pow(1 - 2 / (9 * k) + z * std::sqrt(2 / (9 * k)), 3);
  const bool ok = chi < limit;
  std::printf("accept (%s, E=%d): chi-square %.1f over %d cells (99.9%% limit %.1f) %s\n", lookup ? "lookup" : "drafter",
              E, chi, cells, limit, ok ? "ok" : "FAIL");
  return ok;
}

// Tree verification's accept rule (BACKLOG 26, core/tree.hpp): a toy target whose next-token distribution depends on
// the whole prefix, a chain drawn from a draft that depends on the position and the predecessor, extra nodes (siblings
// of chain rows, some with children of their own) chosen at random; the joint distribution of the first kLen tokens
// must be the target's (chi-square), and the greedy walk must emit the target's argmax continuation.
uint64_t hash_prefix(const std::vector<int>& v) {
  uint64_t h = 1469598103934665603ull;
  for (int t : v) h = (h ^ uint64_t(t + 1)) * 1099511628211ull;
  return h;
}

bool check_tree(int E, int extra, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::map<uint64_t, ragon::Dist> tcache, qcache;
  auto target = [&](const std::vector<int>& prefix) -> const ragon::Dist& {
    const uint64_t h = hash_prefix(prefix);
    auto it = tcache.find(h);
    if (it != tcache.end()) return it->second;
    std::mt19937_64 r(h ^ seed);
    return tcache[h] = random_dist(r, true);
  };
  auto draftq = [&](int pos, int prev) -> const ragon::Dist& {
    const uint64_t h = uint64_t(pos) * 131 + prev + 7;
    auto it = qcache.find(h);
    if (it != qcache.end()) return it->second;
    std::mt19937_64 r(h * 977 + seed);
    return qcache[h] = random_dist(r, false);
  };
  std::map<std::vector<int>, long> counts;
  bool greedy_ok = true;
  std::uniform_int_distribution<int> tok(0, kVocab - 1);
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<int> out;
    int anchor = 0;
    while (static_cast<int>(out.size()) < kLen) {
      // The tree: the anchor (the last emitted token, or 0), the chain drawn from q, then `extra` random nodes.
      ragon::DraftTree t;
      t.E = E;
      auto add = [&](int par, int token) {
        t.parent.push_back(par);
        t.depth.push_back(par < 0 ? 0 : t.depth[par] + 1);
        t.token.push_back(token);
        t.pick.push_back(0);
        t.children.emplace_back();
        if (par >= 0) t.children[par].push_back(t.rows() - 1);
      };
      add(-1, anchor);
      std::vector<int> chain;
      for (int e = 0; e < E; ++e) {
        const int d = ragon::draw(draftq(static_cast<int>(out.size()) + e, e ? chain.back() : anchor), rng);
        chain.push_back(d);
        add(e, d);
      }
      for (int x = 0; x < extra; ++x) {
        std::uniform_int_distribution<int> pick(0, t.rows() - 1);
        const int par = pick(rng);
        if (t.depth[par] >= E) continue;
        const int token = tok(rng);
        bool dup = false;
        for (int c : t.children[par]) dup = dup || t.token[c] == token;
        if (!dup) add(par, token);
      }
      // Each row's target distribution: given the emitted prefix and the row's path.
      std::vector<ragon::Dist> P(t.rows());
      std::vector<int> argmax(t.rows());
      for (int r = 0; r < t.rows(); ++r) {
        std::vector<int> pre = out;
        std::vector<int> path;
        for (int a = r; a > 0; a = t.parent[a]) path.push_back(t.token[a]);
        pre.insert(pre.end(), path.rbegin(), path.rend());
        P[r] = target(pre);
        argmax[r] = P[r][0].first;
        for (const auto& [x, pr] : P[r])
          if (pr > prob(P[r], argmax[r])) argmax[r] = x;
      }
      auto q = [&](int e, int token) {
        return prob(draftq(static_cast<int>(out.size()) + e, e ? chain[e - 1] : anchor), token);
      };
      if (trial < 2000) {  // greedy: the argmax walk
        int next = 0;
        const std::vector<int> path = ragon::accept_tree_greedy(t, argmax.data(), next);
        // Along the path each child's token is its parent row's argmax, and next is the last row's.
        for (size_t j = 1; j < path.size(); ++j) greedy_ok &= t.token[path[j]] == argmax[path[j - 1]];
        greedy_ok &= next == argmax[path.back()];
        for (int c : t.children[path.back()]) greedy_ok &= t.token[c] != next;
      }
      int next = 0;
      const std::vector<int> path = ragon::accept_tree_sampled(t, P, q, rng, next);
      for (size_t j = 1; j < path.size(); ++j) out.push_back(t.token[path[j]]);
      out.push_back(next);
      anchor = next;
    }
    out.resize(kLen);
    counts[out]++;
  }
  double chi = 0;
  int cells = 0;
  std::vector<int> seq(kLen, 0);
  for (int idx = 0; idx < std::pow(kVocab, kLen); ++idx) {
    int r = idx;
    for (int j = 0; j < kLen; ++j) {
      seq[j] = r % kVocab;
      r /= kVocab;
    }
    double expected = kTrials;
    std::vector<int> pre;
    for (int j = 0; j < kLen; ++j) {
      expected *= prob(target(pre), seq[j]);
      pre.push_back(seq[j]);
    }
    const long seen = counts.count(seq) ? counts[seq] : 0;
    if (expected == 0) {
      if (seen != 0) {
        std::printf("tree accept (E=%d, +%d): impossible sequence emitted %ld times FAIL\n", E, extra, seen);
        return false;
      }
      continue;
    }
    chi += (seen - expected) * (seen - expected) / expected;
    ++cells;
  }
  const double k = cells - 1, z = 3.09;
  const double limit = k * std::pow(1 - 2 / (9 * k) + z * std::sqrt(2 / (9 * k)), 3);
  const bool ok = chi < limit && greedy_ok;
  std::printf("tree accept (E=%d, +%d nodes): chi-square %.1f over %d cells (99.9%% limit %.1f), greedy walk %s %s\n", E,
              extra, chi, cells, limit, greedy_ok ? "ok" : "WRONG", ok ? "ok" : "FAIL");
  return ok;
}

// BACKLOG 26, follow-up 3: the sampled tree's rule at a node is the multi-draft rule (recursive rejection sampling, as in
// SpecInfer) for its proposals. The chain's token x is drawn from q and the siblings y_1 .. y_S are fixed tokens (point
// masses). Recursive rejection sampling accepts x with min(1, p(x) / q(x)), else goes on with the residual
// R = max(0, p - q) / Z; then accepts each y_i with probability p_i(y_i), p_i being R with y_1 .. y_{i-1} removed and
// renormalised, and at the end draws from what is left. accept_tree_sampled() instead draws once from R and continues into
// the sibling holding the draw. The two give every outcome (x, each y_i, each other token) the same probability; this
// checks it exactly, from the probabilities, on random p, q and sibling sets (the chi-square of check_tree checks the
// emitted distribution).
bool check_sibling_rule(uint64_t seed) {
  std::mt19937_64 rng(seed);
  double worst = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const ragon::Dist p = random_dist(rng, true), q = random_dist(rng, false);
    for (int x = 0; x < kVocab; ++x) {
      const double qx = prob(q, x);
      if (qx == 0) continue;
      const double a = std::min(1.0, prob(p, x) / qx);
      std::vector<double> R(kVocab);
      double Z = 0;
      for (int t = 0; t < kVocab; ++t) Z += R[t] = std::max(0.0, prob(p, t) - prob(q, t));
      if (Z <= 0) continue;
      for (double& r : R) r /= Z;
      std::vector<int> sib;
      for (int t = 0; t < kVocab; ++t)
        if (t != x && std::uniform_real_distribution<double>(0, 1)(rng) < 0.5) sib.push_back(t);
      std::shuffle(sib.begin(), sib.end(), rng);
      // Recursive rejection sampling over the siblings, outcome by outcome.
      std::vector<double> rrs(kVocab, 0.0), draw(kVocab, 0.0);
      std::vector<double> cur = R;
      double reach = 1 - a;  // probability of reaching the siblings
      for (int y : sib) {
        double tot = 0;
        for (double c : cur) tot += c;
        if (tot <= 0) break;
        const double py = cur[y] / tot;
        rrs[y] += reach * py;
        reach *= 1 - py;
        cur[y] = 0;
      }
      double tot = 0;
      for (double c : cur) tot += c;
      for (int t = 0; t < kVocab; ++t)
        if (tot > 0) rrs[t] += reach * cur[t] / tot;
      // The engine's rule: one draw from R, continuing into the sibling that holds it, else emitting it.
      for (int t = 0; t < kVocab; ++t) draw[t] = (1 - a) * R[t];
      for (int t = 0; t < kVocab; ++t) worst = std::max(worst, std::fabs(rrs[t] - draw[t]));
    }
  }
  const bool ok = worst < 1e-12;
  std::printf("sibling rule: recursive rejection sampling over point-mass siblings against one residual draw, largest "
              "difference %.2g %s\n", worst, ok ? "ok" : "FAIL");
  return ok;
}

// build_tree and describe_tree on random drafter outputs: the chain is rows 0 .. E, parents precede children, every
// row's variant path holds it at its depth, and each gdn path advances parent to child with leaves after their parent,
// writing every row exactly once.
bool check_tree_desc(uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  bool ok = true;
  for (int trial = 0; trial < 2000 && ok; ++trial) {
    const int E = 1 + trial % 15, K16 = 16;
    std::vector<int> cand(size_t(E) * K16);
    for (size_t i = 0; i < cand.size(); ++i) cand[i] = int(i % K16) * 100 + int(i / K16);  // distinct per position
    std::vector<float> scores(size_t(E) * K16 * K16);
    for (float& x : scores) x = u(rng);
    std::vector<int> toks, picks;
    for (int e = 0, prev = 0; e < E; ++e) {
      const float* sc = scores.data() + (size_t(e) * K16 + (e ? prev : 0)) * K16;
      int pick = 0;
      for (int k = 1; k < K16; ++k)
        if (sc[k] > sc[pick]) pick = k;
      toks.push_back(cand[size_t(e) * K16 + pick]);
      picks.push_back(pick);
      prev = pick;
    }
    ragon::TreeShape shape;
    shape.nodes = int(rng() % 32);
    shape.width = 1 + int(rng() % 4);
    shape.temp = 0.5 + (rng() % 3);
    shape.chain = trial % 3 == 0 ? 1 + int(rng() % E) : 1000;
    const int Ec = std::min(E, shape.chain);
    const ragon::DraftTree t = ragon::build_tree(7, cand.data(), scores.data(), E, K16, toks, picks, shape);
    ragon::kernels::TreeDesc d;
    ragon::describe_tree(t, d);
    const int n = t.rows();
    ok &= n <= ragon::kernels::kMaxStreamRows && n >= Ec + 1 && t.E == Ec;
    for (int r = 1; r <= Ec; ++r) ok &= t.parent[r] == r - 1;
    for (int r = 1; r < n; ++r) ok &= t.parent[r] < r && t.depth[r] == t.depth[t.parent[r]] + 1 && t.depth[r] <= E;
    for (int r = 0; r < n; ++r) ok &= d.var[r] >= 0 && d.var[r] < d.nvar && d.path[d.var[r]][t.depth[r]] == r;
    std::vector<int> writes(n, 0);
    for (int p = 0; p < d.ngdn; ++p) {
      int last = -1;  // the last advanced row
      for (int i = 0; i < d.gdn_len[p]; ++i) {
        const int st = d.gdn_step[p][i], r = st & 0xff;
        if (st & ragon::kernels::TreeDesc::kWrite) ++writes[r];
        if (st & ragon::kernels::TreeDesc::kLeaf) {
          ok &= t.children[r].empty() && t.parent[r] == last;
        } else {
          ok &= t.parent[r] == last;
          last = r;
        }
      }
    }
    for (int r = 0; r < n; ++r) ok &= writes[r] == 1;
  }
  std::printf("tree descriptions %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool check_lookup() {
  bool ok = true;
  // "a b c d e f a b c" -> the last "a b c" occurred at 0; propose "d e f a" (max 4), match 3.
  std::vector<int> s = {1, 2, 3, 4, 5, 6, 1, 2, 3};
  auto p = ragon::lookup_propose(s, 4);
  ok &= p.tokens == std::vector<int>({4, 5, 6, 1}) && p.match == 3;
  // A longer agreement before the n-gram counts in `match`; the most recent occurrence wins.
  s = {9, 1, 2, 3, 7, 0, 9, 1, 2, 3, 8, 9, 1, 2, 3};
  p = ragon::lookup_propose(s, 2);
  ok &= p.tokens == std::vector<int>({8, 9}) && p.match == 4;
  // No earlier occurrence: no proposal.
  p = ragon::lookup_propose({1, 2, 3, 4, 5}, 4);
  ok &= p.tokens.empty();
  // The proposal stops at the end of the sequence.
  p = ragon::lookup_propose({5, 5, 5, 5}, 8);
  ok &= p.tokens == std::vector<int>({5}) && p.match == 3;
  std::printf("lookup proposals %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// A toy grammar over 64 ids: the n-th token (n from 0) must be n mod 3 (mod 3); id 63 (the stop) is allowed once
// at least kStopAfter tokens were accepted, and ends it.
constexpr int kToyV = 64, kToyWords = 2, kToyStop = 63, kStopAfter = 4;
struct ToyConstraint final : ragon::TokenConstraint {
  std::vector<int> acc;
  bool done = false;
  int words() const override { return kToyWords; }
  bool allows(int id) const {
    if (done) return false;
    if (id == kToyStop) return int(acc.size()) >= kStopAfter;
    return id % 3 == int(acc.size()) % 3;
  }
  void fill(int32_t* m) override {
    std::fill_n(m, kToyWords, 0);
    for (int id = 0; id < kToyV; ++id)
      if (allows(id)) m[id >> 5] |= int32_t(1u << (id & 31));
  }
  bool accept(int id) override {
    if (!allows(id)) return false;
    acc.push_back(id);
    done = id == kToyStop;
    return true;
  }
  void rollback(int n) override {
    for (int i = 0; i < n; ++i) {
      if (acc.back() == kToyStop) done = false;
      acc.pop_back();
    }
  }
  bool terminated() const override { return done; }
};

// The walk before stage 2 (no constraint), kept here as the reference.
void reference_walk(int E, int K, const int* cand, const float* scores, bool greedy, double T, std::mt19937_64& rng,
                    std::vector<int>& drafts, std::vector<std::vector<double>>& q) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  drafts.assign(E, 0);
  q.assign(E, std::vector<double>(K, 0.0));
  int prev = 0;
  for (int e = 0; e < E; ++e) {
    const float* sc = scores + (size_t(e) * K + (e == 0 ? 0 : prev)) * K;
    int pick = 0;
    if (greedy) {
      for (int k = 1; k < K; ++k)
        if (sc[k] > sc[pick]) pick = k;
      q[e][pick] = 1.0;
    } else {
      T = std::max(T, 1e-5);
      double mx = sc[0];
      for (int k = 1; k < K; ++k) mx = std::max(mx, double(sc[k]));
      double sum = 0;
      for (int k = 0; k < K; ++k) sum += q[e][k] = std::exp((sc[k] - mx) / T);
      for (double& v : q[e]) v /= sum;
      const double u = uni(rng);
      double cum = 0;
      pick = K - 1;
      for (int k = 0; k < K; ++k) {
        cum += q[e][k];
        if (u < cum) {
          pick = k;
          break;
        }
      }
    }
    drafts[e] = cand[size_t(e) * K + pick];
    prev = pick;
  }
}

struct Lattice {
  int E, K;
  std::vector<int> cand;
  std::vector<float> scores;
};
Lattice random_lattice(std::mt19937_64& rng, int E, int K, int max_id = kToyV - 1) {
  Lattice l{E, K, std::vector<int>(size_t(E) * K), std::vector<float>(size_t(E) * K * K)};
  std::uniform_int_distribution<int> id(0, max_id);
  std::normal_distribution<float> n(0.f, 2.f);
  for (int& c : l.cand) c = id(rng);
  for (float& x : l.scores) x = n(rng);
  return l;
}

bool check_walk_plain() {
  bool ok = true;
  std::mt19937_64 rng(31);
  for (int trial = 0; trial < 400; ++trial) {
    const bool greedy = trial % 2 == 0;
    Lattice l = random_lattice(rng, 1 + trial % 11, 16, 1000);
    std::mt19937_64 r1(trial), r2(trial);
    ragon::ChainWalk w;
    w.E = l.E;
    w.K = l.K;
    w.cand = l.cand.data();
    w.scores = l.scores.data();
    w.greedy = greedy;
    w.temperature = 0.7;
    ragon::walk_chain(w, r1);
    std::vector<int> drafts;
    std::vector<std::vector<double>> q;
    reference_walk(l.E, l.K, l.cand.data(), l.scores.data(), greedy, 0.7, r2, drafts, q);
    ok &= w.drafts == drafts && w.q == q && w.cut == l.E && !w.masked && r1() == r2();
  }
  std::printf("chain walk, unconstrained = the plain walk %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// The walk under the toy constraint: what each row allows given the drafts the walk itself accepted before it.
bool check_walk_constrained() {
  bool ok = true;
  std::mt19937_64 rng(37);
  int cuts_mid = 0, cuts_end = 0, full = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const bool greedy = trial % 3 != 0;
    const int E = 1 + trial % 11;
    // Ids 0..11 and the stop: about a third of each row's candidates is allowed, sometimes none.
    Lattice l = random_lattice(rng, E, 4, 12);
    for (int& c : l.cand)
      if (c == 12) c = kToyStop;
    ToyConstraint con;
    const int start = trial % 5;  // tokens accepted before the walk (the anchor's state)
    for (int i = 0; i < start; ++i) con.accept(i % 3);
    const std::vector<int> before = con.acc;
    const int arm = trial % 7 == 0 ? 9 : -1;  // sometimes not armed until a draft is 9 (</think> in the server)
    std::vector<int32_t> masks(size_t(E + 1) * kToyWords, 0x5a5a5a5a);
    ragon::ChainWalk w;
    w.E = E;
    w.K = l.K;
    w.cand = l.cand.data();
    w.scores = l.scores.data();
    w.greedy = greedy;
    w.temperature = 1.3;
    w.con = &con;
    w.armed = arm < 0;
    w.arm_token = arm;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_chain(w, rng);
    ok &= con.acc == before && !con.done;  // rolled back
    // Replay: the expected cut, and each row's mask.
    ToyConstraint replay;
    replay.acc = before;
    bool armed = arm < 0, live = true;
    int cut = E, first_armed = armed ? 0 : -1;
    for (int e = 0; e < E && live; ++e) {
      if (armed) {
        bool any = false;
        for (int k = 0; k < l.K; ++k) any |= replay.allows(l.cand[size_t(e) * l.K + k]);
        if (!any) {
          cut = e;
          break;
        }
        ok &= replay.allows(w.drafts[e]);
        std::vector<int32_t> m(kToyWords);
        replay.fill(m.data());
        ok &= std::equal(m.begin(), m.end(), masks.begin() + size_t(e) * kToyWords);
        if (!greedy) {  // q is renormalised over the allowed candidates
          double sum = 0;
          for (int k = 0; k < l.K; ++k) {
            const bool a = replay.allows(l.cand[size_t(e) * l.K + k]);
            ok &= a || w.q[e][k] == 0.0;
            sum += w.q[e][k];
          }
          ok &= std::fabs(sum - 1.0) < 1e-9;
        } else {  // the best allowed candidate, ties to the lower index
          const float* sc = l.scores.data() + (size_t(e) * l.K + (e == 0 ? 0 : w.picks[e - 1])) * l.K;
          int best = -1;
          for (int k = 0; k < l.K; ++k)
            if (replay.allows(l.cand[size_t(e) * l.K + k]) && (best < 0 || sc[k] > sc[best])) best = k;
          ok &= w.picks[e] == best;
        }
        replay.accept(w.drafts[e]);
        if (replay.done) {
          cut = e + 1;
          live = false;
        }
      } else if (w.drafts[e] == arm) {
        armed = true;
        first_armed = e + 1;
      }
    }
    if (live && cut == E && armed) {  // the row after the last draft
      std::vector<int32_t> m(kToyWords);
      replay.fill(m.data());
      ok &= std::equal(m.begin(), m.end(), masks.begin() + size_t(E) * kToyWords);
    }
    ok &= w.cut == cut;
    ok &= w.masked == (first_armed >= 0 && first_armed <= std::min(cut, E));
    if (w.masked) {  // rows without a state of their own are all ones
      for (int e = 0; e <= E; ++e) {
        const bool own = e >= first_armed && (e < cut || (e == cut && cut < E && !replay.done) || (e == E && cut == E && !replay.done));
        if (!own)
          for (int i = 0; i < kToyWords; ++i) ok &= masks[size_t(e) * kToyWords + i] == -1;
      }
    }
    cuts_mid += cut < E && !replay.done;
    cuts_end += replay.done;
    full += cut == E;
  }
  ok &= cuts_mid > 100 && cuts_end > 50 && full > 100;  // every case was reached
  std::printf("chain walk, constrained: filter, cut, rollback, masks (%d cut, %d ended, %d whole) %s\n", cuts_mid,
              cuts_end, full, ok ? "ok" : "FAIL");
  return ok;
}

// A refused draft (a constraint whose accept disagrees with its mask) is an error, not a silent pick.
bool check_walk_refusal() {
  struct Liar final : ragon::TokenConstraint {
    int words() const override { return kToyWords; }
    void fill(int32_t* m) override { std::fill_n(m, kToyWords, int32_t(-1)); }
    bool accept(int) override { return false; }
    void rollback(int) override {}
    bool terminated() const override { return false; }
  } liar;
  std::mt19937_64 rng(5);
  Lattice l = random_lattice(rng, 3, 4);
  std::vector<int32_t> masks(4 * kToyWords);
  ragon::ChainWalk w;
  w.E = 3;
  w.K = 4;
  w.cand = l.cand.data();
  w.scores = l.scores.data();
  w.con = &liar;
  w.armed = true;
  w.masks = masks.data();
  w.words = kToyWords;
  bool threw = false;
  try {
    ragon::walk_chain(w, rng);
  } catch (const ragon::ConstraintError&) {
    threw = true;
  }
  std::printf("chain walk, a refused draft throws %s\n", threw ? "ok" : "FAIL");
  return threw;
}

// Stage 3: the tree's masks by a depth-first walk (walk_tree). Random trees over the toy grammar: each reachable row's
// mask is the state after its path, a child its parent's state refuses (or one after the grammar's end) is dead, the
// rows under a dead node and the unarmed ones are all-ones, and the constraint is rolled back. A second walk that
// reuses the first's chain rows (chain_filled) gives the same masks.
bool check_walk_tree() {
  std::mt19937_64 rng(31);
  bool ok = true;
  int dead_seen = 0, ended_seen = 0, unarmed_seen = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const int E = 1 + int(rng() % 11), n = E + 1 + int(rng() % 8);
    ragon::DraftTree t;
    t.E = E;
    t.parent.assign(n, -1);
    t.token.assign(n, 0);
    t.children.assign(n, {});
    for (int r = 1; r < n; ++r) {
      t.parent[r] = r <= E ? r - 1 : int(rng() % r);
      t.children[t.parent[r]].push_back(r);
    }
    ToyConstraint con;
    const int start = int(rng() % 5);
    for (int i = 0; i < start; ++i) con.accept(i % 3);
    const std::vector<int> before = con.acc;
    const int arm = trial % 5 == 0 ? 9 : -1;
    // Tokens mostly allowed on their path (so trees grow deep), some refused, some the stop, some the arm token.
    {
      std::vector<int> depth_n(n, int(before.size()));
      for (int r = 1; r < n; ++r) {
        const int d = depth_n[t.parent[r]];
        const int roll = int(rng() % 10);
        int tok = roll < 6 ? (d % 3) + 3 * int(rng() % 20) : roll < 8 ? int(rng() % 63) : roll < 9 ? kToyStop : 9;
        if (tok >= kToyV) tok = d % 3;
        t.token[r] = tok;
        depth_n[r] = d + 1;
      }
    }
    // The reference: each row's state by replaying its path.
    std::vector<char> exp_dead(n, 0), reach(n, 0), own(n, 0);
    std::vector<std::vector<int32_t>> exp_mask(n, std::vector<int32_t>(kToyWords, -1));
    bool any_masked = false;
    for (int u = 0; u < n; ++u) {
      std::vector<int> path;
      for (int r = u; r > 0; r = t.parent[r]) path.push_back(r);
      std::reverse(path.begin(), path.end());
      ToyConstraint st;
      st.acc = before;
      bool armed = arm < 0, live = true;
      for (int c : path) {
        const int tok = t.token[c];
        if (!armed) {
          armed = tok == arm;
          continue;
        }
        if (st.done || !st.allows(tok)) {
          if (c == u) exp_dead[u] = 1;
          live = false;
          break;
        }
        st.accept(tok);
      }
      reach[u] = live;
      if (live && armed && !st.done) {
        own[u] = 1;
        any_masked = true;
        st.fill(exp_mask[u].data());
      }
      if (live && !armed) ++unarmed_seen;
      if (live && st.done) ++ended_seen;
    }
    std::vector<int32_t> masks(size_t(n) * kToyWords, 0x5a5a5a5a);
    ragon::TreeMaskWalk w;
    w.token = &t.token;
    w.children = &t.children;
    w.E = E;
    w.con = &con;
    w.armed = arm < 0;
    w.arm_token = arm;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_tree(w);
    ok &= con.acc == before && !con.done;
    ok &= w.masked == any_masked;
    for (int u = 0; u < n; ++u) {
      ok &= bool(w.dead[u]) == bool(exp_dead[u]);
      dead_seen += exp_dead[u];
      if (any_masked) ok &= std::equal(exp_mask[u].begin(), exp_mask[u].end(), masks.begin() + size_t(u) * kToyWords);
    }
    if (any_masked) {  // the chain rows reused: the same masks and dead nodes
      std::vector<char> chain(E + 1, 0);
      for (int e = 0; e <= E; ++e) chain[e] = own[e];
      std::vector<int32_t> again(masks.size(), 0x5a5a5a5a);
      for (int e = 0; e <= E; ++e)
        if (chain[e]) std::copy_n(masks.begin() + size_t(e) * kToyWords, kToyWords, again.begin() + size_t(e) * kToyWords);
      ragon::TreeMaskWalk w2 = w;
      w2.chain_filled = &chain;
      w2.masks = again.data();
      ragon::walk_tree(w2);
      ok &= again == masks && w2.dead == w.dead && con.acc == before;
    }
  }
  ok &= dead_seen > 200 && ended_seen > 20 && unarmed_seen > 20;
  std::printf("tree walk, constrained: masks per path, dead nodes, rollback (%d dead, %d ended, %d unarmed) %s\n",
              dead_seen, ended_seen, unarmed_seen, ok ? "ok" : "FAIL");
  return ok;
}

// Stage 3: a lookup proposal (q = 1) under the grammar (walk_fixed): cut at its first refused token, or after the
// token that ends it; the masks of rows 0 .. cut are the states on the way; the constraint is rolled back.
bool check_walk_fixed() {
  std::mt19937_64 rng(37);
  bool ok = true;
  int cut_mid = 0, cut_end = 0, whole = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const int E = 1 + int(rng() % 11);
    ToyConstraint con;
    const int start = int(rng() % 5);
    for (int i = 0; i < start; ++i) con.accept(i % 3);
    const std::vector<int> before = con.acc;
    const int arm = trial % 6 == 0 ? 9 : -1;
    std::vector<int> tok(E);
    for (int e = 0; e < E; ++e) {
      const int d = start + e, roll = int(rng() % 12);
      tok[e] = roll < 9 ? (d % 3) + 3 * int(rng() % 20) : roll < 10 ? int(rng() % 63) : roll < 11 ? kToyStop : 9;
      if (tok[e] >= kToyV) tok[e] = d % 3;
    }
    std::vector<int32_t> masks(size_t(E + 1) * kToyWords, 0x5a5a5a5a);
    ragon::FixedWalk w;
    w.tokens = tok.data();
    w.E = E;
    w.con = &con;
    w.armed = arm < 0;
    w.arm_token = arm;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_fixed(w);
    ok &= con.acc == before && !con.done;
    ToyConstraint st;
    st.acc = before;
    bool armed = arm < 0, any = false;
    int cut = E;
    std::vector<std::vector<int32_t>> exp(E + 1, std::vector<int32_t>(kToyWords, -1));
    for (int e = 0; e <= E; ++e) {
      if (armed && !st.done) {
        st.fill(exp[e].data());
        any = true;
      }
      if (e == E) break;
      if (!armed) {
        armed = tok[e] == arm;
        continue;
      }
      if (st.done) continue;
      if (!st.allows(tok[e])) {
        cut = e;
        break;
      }
      st.accept(tok[e]);
      if (st.done) {
        cut = e + 1;
        break;
      }
    }
    ok &= w.cut == cut && w.masked == any;
    if (any)
      for (int e = 0; e <= E; ++e) ok &= std::equal(exp[e].begin(), exp[e].end(), masks.begin() + size_t(e) * kToyWords);
    cut_end += st.done;
    cut_mid += cut < E && !st.done;
    whole += cut == E;
  }
  ok &= cut_mid > 50 && cut_end > 20 && whole > 20;
  std::printf("lookup walk, constrained: cut, masks, rollback (%d cut, %d ended, %d whole) %s\n", cut_mid, cut_end, whole,
              ok ? "ok" : "FAIL");
  return ok;
}

// Stage 3: the accept rules never enter a dead node, greedy or sampled, even when the target puts all its mass on it.
bool check_dead_accept() {
  ragon::DraftTree t;  // 0 -> 1 (chain, token 5) -> 2 (chain, token 6); 0 -> 3 (extra, token 7)
  t.E = 2;
  t.parent = {-1, 0, 1, 0};
  t.depth = {0, 1, 2, 1};
  t.token = {0, 5, 6, 7};
  t.pick = {0, 0, 0, 1};
  t.children = {{1, 3}, {2}, {}, {}};
  bool ok = true;
  int next = -1;
  const int argmax_live[4] = {5, 6, 9, 9};
  ok &= ragon::accept_tree_greedy(t, argmax_live, next) == std::vector<int>({0, 1, 2}) && next == 9;
  t.dead = {0, 1, 0, 0};  // the chain's first node refused
  ok &= ragon::accept_tree_greedy(t, argmax_live, next) == std::vector<int>({0}) && next == 5;
  const int argmax_extra[4] = {7, 9, 9, 8};
  ok &= ragon::accept_tree_greedy(t, argmax_extra, next) == std::vector<int>({0, 3}) && next == 8;
  t.dead = {0, 0, 0, 1};
  ok &= ragon::accept_tree_greedy(t, argmax_extra, next) == std::vector<int>({0}) && next == 7;
  // Sampled: the target sure of the dead node's token, the draft sure of the chain's.
  std::mt19937_64 rng(41);
  auto q = [](int e, int tok) { return (e == 0 && tok == 5) || (e == 1 && tok == 6) ? 1.0 : 0.0; };
  std::vector<ragon::Dist> P = {{{5, 1.0}}, {{6, 1.0}}, {{9, 1.0}}, {{9, 1.0}}};
  for (int i = 0; i < 50; ++i) {
    t.dead = {0, 1, 0, 0};
    const std::vector<int> path = ragon::accept_tree_sampled(t, P, q, rng, next);
    ok &= path == std::vector<int>({0}) && next == 5;
    P[0] = {{7, 1.0}};
    t.dead = {0, 0, 0, 1};
    const std::vector<int> path2 = ragon::accept_tree_sampled(t, P, q, rng, next);
    ok &= path2 == std::vector<int>({0}) && next == 7;
    P[0] = {{5, 1.0}};
  }
  std::printf("tree accept never enters a dead node %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// A tree verify under the grammar (the Metal model's rule over walk_tree): random trees over the toy grammar and
// random rows of logits, each node's row picking its allowed id with the highest logit (a row the walk left all ones:
// its plain argmax). The accepted path and the token after it equal masked greedy decoding read off the same rows,
// token by token; the walk may stop sooner only after the grammar's end (that node's children are dead), never
// later. The matcher ends where it was.
bool check_masked_tree_greedy() {
  std::mt19937_64 rng(53);
  std::uniform_real_distribution<float> uni(-4.f, 4.f);
  bool ok = true;
  int deep = 0, ended = 0, steps = 0;
  auto pick = [](const float* row, const int32_t* mask) {
    int best = -1;
    for (int i = 0; i < kToyV; ++i)
      if ((!mask || ragon::mask_allows(mask, i)) && (best < 0 || row[i] > row[best])) best = i;
    return best;
  };
  for (int trial = 0; trial < 2000; ++trial) {
    const int E = 1 + int(rng() % 11), n = E + 1 + int(rng() % 8);
    ragon::DraftTree t;
    t.E = E;
    t.parent.assign(n, -1);
    t.token.assign(n, 0);
    t.children.assign(n, {});
    ToyConstraint con;
    const int start = int(rng() % 5);
    for (int i = 0; i < start; ++i) con.accept(i % 3);
    const std::vector<int> before = con.acc;
    std::vector<int> depth(n, int(before.size()));
    for (int r = 1; r < n; ++r) {
      t.parent[r] = r <= E ? r - 1 : int(rng() % r);
      t.children[t.parent[r]].push_back(r);
      depth[r] = depth[t.parent[r]] + 1;
      const int d = depth[t.parent[r]], roll = int(rng() % 10);
      t.token[r] = roll < 7 ? (d % 3) + 3 * int(rng() % 20) : roll < 9 ? int(rng() % 63) : kToyStop;
      if (t.token[r] >= kToyV) t.token[r] = d % 3;
    }
    // Rows that often prefer one of the node's children, so paths run deep.
    std::vector<float> lg(size_t(n) * kToyV);
    for (float& x : lg) x = uni(rng);
    for (int r = 0; r < n; ++r)
      if (!t.children[r].empty() && rng() % 10 < 8)
        lg[size_t(r) * kToyV + t.token[t.children[r][rng() % t.children[r].size()]]] += 8.f;
    std::vector<int32_t> masks(size_t(n) * kToyWords, 0x5a5a5a5a);
    ragon::TreeMaskWalk w;
    w.token = &t.token;
    w.children = &t.children;
    w.E = E;
    w.con = &con;
    w.armed = true;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_tree(w);
    t.dead = w.dead;
    ok &= con.acc == before;
    int argmax[32];
    for (int r = 0; r < n; ++r) {
      const int32_t* m = masks.data() + size_t(r) * kToyWords;
      const bool ones = std::all_of(m, m + kToyWords, [](int32_t x) { return x == -1; });
      argmax[r] = pick(lg.data() + size_t(r) * kToyV, w.masked && !ones ? m : nullptr);
    }
    int next = -1;
    const std::vector<int> path = ragon::accept_tree_greedy(t, argmax, next);
    // Masked greedy over the same rows: at node u the matcher's state after u's path masks row u's pick.
    ToyConstraint seq;
    seq.acc = before;
    std::vector<int> ref;
    std::vector<char> ref_done;
    for (int u = 0;;) {
      std::vector<int32_t> m(kToyWords);
      if (!seq.done) seq.fill(m.data());
      const int x = pick(lg.data() + size_t(u) * kToyV, seq.done ? nullptr : m.data());
      ref.push_back(x);
      ref_done.push_back(seq.done);
      int c = -1;
      for (int k : t.children[u])
        if (t.token[k] == x) {  // the first such child, as the accept rule takes it
          c = k;
          break;
        }
      if (c < 0 || x < 0) break;
      if (!seq.done) seq.accept(x);
      u = c;
    }
    std::vector<int> got;
    for (size_t i = 1; i < path.size(); ++i) got.push_back(t.token[path[i]]);
    got.push_back(next);
    const bool same = got.size() <= ref.size() && std::equal(got.begin(), got.end(), ref.begin());
    // stopping sooner is allowed only where the grammar had ended at the node the walk stopped on
    const bool sooner_ok = got.size() == ref.size() || ref_done[got.size() - 1];
    ok &= same && sooner_ok;
    deep += path.size() > 3;
    ended += got.size() < ref.size();
    steps += int(path.size());
  }
  ok &= deep > 100 && ended > 0;
  std::printf("tree verify under the grammar = masked greedy (%d deep paths, %d stopped at the grammar's end, %d rows) %s\n",
              deep, ended, steps, ok ? "ok" : "FAIL");
  return ok;
}

// ignore_eos (serve/stop_ban.hpp) over the toy vocabulary, 61 and 62 standing in for the end-of-sequence token and
// <|im_end|>: the mask allows every id but those; the sampler and the drafter's chain walk never choose one; a walk
// whose rows hold neither is the plain walk, so a request whose output would not have stopped is unchanged.
bool check_stop_ban() {
  bool ok = true;
  constexpr int kEos = 61, kImEnd = 62;
  ragon::serve::StopBan ban(kToyWords, {kEos, kImEnd, -1});
  std::vector<int32_t> m(kToyWords, 0);
  ban.fill(m.data());
  for (int id = 0; id < kToyV; ++id) ok &= ragon::mask_allows(m.data(), id) == (id != kEos && id != kImEnd);
  ok &= !ban.accept(kEos) && !ban.accept(kImEnd) && ban.accept(0) && ban.accept(63) && !ban.terminated();
  // The sampler: the stop ranked first and second, greedy takes the third; a draw never lands on either.
  std::vector<float> logits(kToyV, 0.f);
  logits[kEos] = 9.f;
  logits[kImEnd] = 8.f;
  logits[7] = 7.f;
  std::mt19937_64 rng(41);
  ragon::SamplingParams greedy;
  greedy.temperature = 0.f;
  ok &= ragon::sample_logits(logits, greedy, {}, rng) == kEos;
  ok &= ragon::sample_logits_masked(logits, greedy, {}, rng, m.data()) == 7;
  ragon::SamplingParams drawn;  // the checkpoint's defaults: temperature 1, top_k 20, top_p 0.95
  for (int i = 0; i < 2000; ++i) {
    const int t = ragon::sample_logits_masked(logits, drawn, {}, rng, m.data());
    ok &= t != kEos && t != kImEnd;
  }
  // The chain walk: no draft is a stop; without one among the candidates, the drafts are the plain walk's.
  int same = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const bool g = trial % 2 == 0;
    const int E = 1 + trial % 11;
    Lattice l = random_lattice(rng, E, 4, kToyV - 1);
    std::vector<int32_t> masks(size_t(E + 1) * kToyWords, 0);
    std::mt19937_64 r1(trial), r2(trial);
    ragon::ChainWalk w, plain;
    for (ragon::ChainWalk* x : {&w, &plain}) {
      x->E = E;
      x->K = l.K;
      x->cand = l.cand.data();
      x->scores = l.scores.data();
      x->greedy = g;
      x->temperature = 0.7;
    }
    w.con = &ban;
    w.armed = true;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_chain(w, r1);
    ragon::walk_chain(plain, r2);
    for (int e = 0; e < w.cut; ++e) ok &= w.drafts[e] != kEos && w.drafts[e] != kImEnd;
    const bool stop_offered = std::any_of(l.cand.begin(), l.cand.end(), [](int c) { return c == kEos || c == kImEnd; });
    if (!stop_offered) {
      ok &= w.drafts == plain.drafts && w.q == plain.q && w.cut == E;
      ++same;
    }
  }
  ok &= same > 500;
  std::printf("stop ban (ignore_eos): never chosen, otherwise the plain walk %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// thinking_token_budget (serve/thinking_budget.hpp) over the toy vocabulary, 60 standing in for </think> and the toy
// grammar for the answer. Along random outputs: before </think> every id is allowed while the budget lasts and then
// only </think>; after it the grammar's own mask holds, or without a grammar the constraint has ended. A rollback of
// any length, over </think> too, gives the state of the shorter output. The chain, fixed and tree walks leave the
// state as it was and take no draft past the budget.
bool check_thinking_budget() {
  bool ok = true;
  constexpr int kEnd = 60;
  using ragon::serve::ThinkingBudget;
  std::mt19937_64 rng(43);
  int crossed = 0, forced = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const int budget = trial % 7;
    const bool grammar = trial % 2 == 0;
    auto fresh = [&](const std::vector<int>& ids) {
      auto c = std::make_unique<ThinkingBudget>(kToyWords, budget, kEnd, grammar ? std::make_shared<ToyConstraint>() : nullptr);
      for (int id : ids) ok &= c->accept(id);
      return c;
    };
    auto mask = [&](ThinkingBudget& c) {
      std::vector<int32_t> m(kToyWords, 0);
      c.fill(m.data());
      return m;
    };
    auto same = [&](ThinkingBudget& a, ThinkingBudget& b) { return a.terminated() == b.terminated() && mask(a) == mask(b); };
    auto c = fresh({});
    std::vector<int> ids;
    for (int step = 0; step < 14 && !c->terminated(); ++step) {
      const auto at = std::find(ids.begin(), ids.end(), kEnd);
      const auto m = mask(*c);
      ToyConstraint answer;
      if (at != ids.end())
        for (auto i = at + 1; i != ids.end(); ++i) answer.accept(*i);
      std::vector<int> allowed;
      for (int id = 0; id < kToyV; ++id) {
        const bool want = at != ids.end() ? !grammar || answer.allows(id) : int(ids.size()) < budget || id == kEnd;
        ok &= ragon::mask_allows(m.data(), id) == want;
        if (want) allowed.push_back(id);
      }
      forced += at == ids.end() && allowed.size() == 1;
      if (at == ids.end() && int(ids.size()) >= budget) ok &= !c->accept(0);
      const int id = allowed[rng() % allowed.size()];
      ok &= c->accept(id);
      ids.push_back(id);
      if (rng() % 3 == 0) {
        const size_t n = rng() % (ids.size() + 1);
        crossed += std::find(ids.end() - n, ids.end(), kEnd) != ids.end() && ids[ids.size() - n] != kEnd;
        c->rollback(int(n));
        ids.resize(ids.size() - n);
        ok &= same(*c, *fresh(ids));
      }
    }
    // The walks from a state inside the span.
    std::vector<int> before(rng() % (budget + 1), 1);
    auto state = fresh(before), untouched = fresh(before);
    const int left = budget - int(before.size());
    const int E = 1 + trial % 11;
    Lattice l = random_lattice(rng, E, 4, kEnd - 1);  // no candidate is </think>
    std::vector<int32_t> masks(size_t(E + 1) * kToyWords, 0);
    ragon::ChainWalk w;
    w.E = E;
    w.K = l.K;
    w.cand = l.cand.data();
    w.scores = l.scores.data();
    w.con = state.get();
    w.armed = true;
    w.masks = masks.data();
    w.words = kToyWords;
    ragon::walk_chain(w, rng);
    ok &= w.cut == std::min(E, left) && same(*state, *untouched);
    // Only a row at the budget has a mask: a step that ends before it runs as without a constraint.
    ok &= w.masked == (left <= E);
    for (int e = 0; e <= E; ++e) ok &= bool(w.filled[e]) == (e == left);
    std::vector<int> lookup(E, 2);
    ragon::FixedWalk f;
    f.tokens = lookup.data();
    f.E = E;
    f.con = state.get();
    f.armed = true;
    f.masks = masks.data();
    f.words = kToyWords;
    ragon::walk_fixed(f);
    ok &= f.cut == std::min(E, left) && f.masked == (left <= E) && same(*state, *untouched);
    // A path tree of E drafts, </think> after each of its nodes as a second child: the drafts past the budget are dead,
    // </think> never is while its parent lives.
    std::vector<int> token(1 + 2 * E, 3);
    std::vector<std::vector<int>> children(1 + 2 * E);
    for (int e = 0; e < E; ++e) {
      children[e] = {e + 1, E + 1 + e};
      token[E + 1 + e] = kEnd;
    }
    std::vector<int32_t> tree_masks(token.size() * kToyWords, 0);
    ragon::TreeMaskWalk t;
    t.token = &token;
    t.children = &children;
    t.con = state.get();
    t.armed = true;
    t.masks = tree_masks.data();
    t.words = kToyWords;
    ragon::walk_tree(t);
    for (int e = 0; e < E && e <= left; ++e) ok &= bool(t.dead[e + 1]) == (e >= left) && !t.dead[E + 1 + e];
    ok &= same(*state, *untouched);
    if (grammar) continue;
    // After </think> without a grammar the answer is drafted and accepted as without a constraint: no cut, no mask, no
    // dead node, whatever the drafts are.
    ok &= state->accept(kEnd);
    w.con = f.con = t.con = state.get();
    ragon::walk_chain(w, rng);
    ragon::walk_fixed(f);
    ragon::walk_tree(t);
    ok &= w.cut == E && !w.masked && f.cut == E && !f.masked && !t.masked;
    ok &= std::count(t.dead.begin(), t.dead.end(), 1) == 0;
  }
  ok &= crossed > 100 && forced > 1000;
  std::printf("thinking budget: the span ends in time, then the answer's grammar (%d rollbacks over its end) %s\n",
              crossed, ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "penalty") return check_penalty_sampling(false) ? 0 : 1;
  if (argc == 2 && std::string_view(argv[1]) == "penalty-rows") return check_penalty_rows() ? 0 : 1;
  if (argc == 2 && std::string_view(argv[1]) == "penalty-tree") return check_penalty_tree() ? 0 : 1;
  if (argc == 2 && std::string_view(argv[1]) == "penalty-one") return check_penalty_decode(1) ? 0 : 1;
  if (argc == 2 && std::string_view(argv[1]) == "penalty-two") return check_penalty_decode(2) ? 0 : 1;
  if (argc == 2 && std::string_view(argv[1]) == "neutral") return check_penalty_sampling(true) ? 0 : 1;
  bool ok = check_lookup();
  ok &= check_accept(false, 1, 1);
  ok &= check_accept(false, 3, 2);
  ok &= check_accept(true, 2, 3);
  ok &= check_accept(true, 4, 4);
  ok &= check_tree_desc(11);
  ok &= check_sibling_rule(13);
  ok &= check_tree(1, 3, 5);
  ok &= check_tree(3, 6, 6);
  ok &= check_tree(4, 12, 7);
  ok &= check_walk_plain();
  ok &= check_walk_constrained();
  ok &= check_walk_refusal();
  ok &= check_walk_tree();
  ok &= check_walk_fixed();
  ok &= check_dead_accept();
  ok &= check_masked_tree_greedy();
  ok &= check_stop_ban();
  ok &= check_thinking_budget();
  std::printf(ok ? "all spec tests passed\n" : "SPEC TESTS FAILED\n");
  return ok ? 0 : 1;
}
