// What a drafting step decides for one request, on the engine's own text (its walks, plan_accept and a rider's draw, cut out of
// src/core/speculate.cpp by tests/route_text.py) and logits given here; no GPU.
//   plan_accept_tests          a penalised request ends as the plain sampler ends it, token by token: the same tokens, or
//                              the same error after the same tokens. A bad row it never reaches changes nothing, and
//                              a row that allows no token takes nothing from the session's random state.
//   plan_accept_tests empty    so does a request without a penalty whose grammar allows no token at a row.
//   plan_accept_tests bad      a value that is not finite is never taken for such a row.
//   plan_accept_tests rider    a request that takes one row of a batch counts its output only when it has a penalty.
//   plan_accept_tests costs    a request without a penalty takes no memory beyond what its rows need.
#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "core/accept.hpp"
#include "core/lookup.hpp"
#include "core/penalty_rows.hpp"
#include "core/sampling.hpp"
#include "core/tree.hpp"
#include "core/walk.hpp"

static size_t calls = 0, bytes = 0;
// Out of line: inlined, GCC 13 takes the pair for malloc with delete and warns at every use.
[[gnu::noinline]] void* operator new(size_t n) {
  if (void* p = std::malloc(n ? n : 1)) {
    ++calls, bytes += n;
    return p;
  }
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace stand {
using namespace ragon;

// The device: its memory is the host's.
namespace gpu {
constexpr int kD2H = 0;
int memcpy_sync(void* to, const void* from, size_t n, int) {
  std::memcpy(to, from, n);
  return 0;
}
}  // namespace gpu
void check(int, const char*) {}

struct Session {
  std::vector<int> history;
  size_t prompt_len = 0;
  std::mt19937_64 rng{5336};
  std::shared_ptr<TokenConstraint> constraint;
  bool armed = true;
  int arm_token = -1;
};

struct Engine {
  struct StepPlan;
  struct Sizes {
    int vocab, selector_top_k;
  };
  struct Part {
    Sizes sizes;
    const Sizes& config() const { return sizes; }
  };
  struct Pinned {
    const float* topk_vals;
    const int* topk_ids;
  };
  const Part* model_;
  const Part* draft_;
  const float* logits_dev_ = nullptr;
  int32_t* mask_pin_ = nullptr;
  int mask_words_ = 1;
  const Pinned* pin_ = nullptr;

  void plan_walk(StepPlan& sp, int B, const int* cand, const float* scores);
  void plan_fixed(StepPlan& sp);
  void plan_accept(StepPlan& sp, const float* vals, const int* ids);
  void plan_accept_penalized(StepPlan& sp);
  std::vector<int> output_with(const Session& s, int anchor) const;
  void ride(StepPlan& sp, const std::vector<std::vector<float>>& own);
};
#include "spec_plan.hpp"

void Engine::ride(StepPlan& sp, const std::vector<std::vector<float>>& own) {
  const size_t at = 0, vocab = model_->config().vocab;
  for (size_t i = 0; i < 1; ++i) {
#include "spec_ride.hpp"
  }
}

constexpr int V = 4;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
const Engine::Part model{{V, 1}}, drafter{{V, 1}};
using Row = std::array<float, V>;

// One request's verify: a chain (parent empty) or a tree, the raw logits of every row, and the tokens each row allows.
struct Case {
  const char* name;
  std::vector<int> tokens;  // the anchor, then the drafts
  std::vector<Row> logits;
  std::vector<int32_t> masks;  // empty: no grammar
  std::vector<int> parent;
  const char* error;  // what the plain sampler ends with, "" for a token
  size_t kept;        // the drafts it writes before that
  int draws = 0;      // what the accept rules draw for those drafts when a row that allows nothing follows them
};

// The case's grammar along the drafted chain: after r drafts it allows what row r allows.
struct Grammar : TokenConstraint {
  std::vector<int32_t> masks;
  size_t row = 0;
  explicit Grammar(std::vector<int32_t> m) : masks(std::move(m)) {}
  int words() const override { return 1; }
  void fill(int32_t* mask) override { *mask = masks.at(row); }
  bool accept(int) override { return ++row, true; }
  void rollback(int n) override { row -= n; }
  bool terminated() const override { return false; }
};

// Presence penalty 5, the output is 0: a row's best token is the best one after 0 and the tokens written since lose 5.
const std::vector<Case> kCases{
    {"healthy", {0, 1, 2}, {{9, 8, 0, 0}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {}, {}, "", 2},
    {"healthy, under a grammar", {0, 1, 2}, {{9, 8, 0, 0}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {15, 15, 7}, {}, "", 2},
    {"nothing is allowed", {0, 1, 2}, {{9, 8, 0, 0}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {0, 15, 15}, {}, "grammar", 0},
    {"nothing is allowed after a draft", {0, 1, 2}, {{9, 8, 0, 0}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {15, 0, 15}, {}, "grammar", 1, 1},
    {"nothing is allowed in a row never reached", {0, 1, 2}, {{9, 0, 0, 8}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {15, 0, 15}, {}, "", 0},
    {"infinite in a row never reached", {0, 1, 2}, {{9, 0, 0, 8}, {0, kInf, 8, 0}, {0, 0, 0, 9}}, {}, {}, "", 0},
    {"infinite in a row never reached, under a grammar", {0, 1, 2}, {{9, 0, 0, 8}, {0, kInf, 8, 0}, {0, 0, 0, 9}}, {15, 15, 15}, {}, "", 0},
    {"infinite after a draft", {0, 1, 2}, {{9, 8, 0, 0}, {0, kInf, 8, 0}, {0, 0, 0, 9}}, {}, {}, "logits", 1},
    {"a bad value the best tokens do not show", {0, 1, 2}, {{9, 8, 0, kNan}, {0, 9, 8, 0}, {0, 0, 0, 9}}, {}, {}, "logits", 0},
    // Row 3 is a second draft after the anchor, and row 4 follows it.
    {"a branch", {0, 1, 2, 3, 1}, {{9, 0, 0, 8}, {}, {}, {0, 9, 0, 8}, {0, 0, 9, 0}}, {}, {-1, 0, 1, 0, 3}, "", 2},
    {"a tree, nothing is allowed", {0, 1, 2, 3, 1}, {{9, 0, 0, 8}, {}, {}, {0, 9, 0, 8}, {0, 0, 9, 0}},
     {0, 15, 15, 15, 15}, {-1, 0, 1, 0, 3}, "grammar", 0},
    {"nothing is allowed on a branch", {0, 1, 2, 3, 1}, {{9, 0, 0, 8}, {}, {}, {0, 9, 0, 8}, {0, 0, 9, 0}},
     {15, 15, 15, 15, 0}, {-1, 0, 1, 0, 3}, "grammar", 2, 3},
    {"nothing is allowed on another branch", {0, 1, 2, 3, 1}, {{9, 0, 0, 8}, {}, {}, {0, 9, 0, 8}, {0, 0, 9, 0}},
     {15, 0, 0, 15, 15}, {-1, 0, 1, 0, 3}, "", 2},
};

// Without a penalty a row's best token is its highest one. A mask's bit 4 is past the vocabulary: no token.
const std::vector<Row> kChain{{0, 9, 8, 0}, {0, 0, 9, 8}, {0, 0, 0, 9}}, kOff{{0, 8, 0, 9}, {0, 0, 9, 8}, {0, 0, 0, 9}};
const std::vector<Row> kTree{{0, 8, 0, 9}, {}, {}, {0, 9, 0, 8}, {0, 0, 9, 0}}, kStem{{0, 9, 0, 8}, {0, 0, 9, 0}, {}, {}, {}};
const std::vector<Case> kEmpty{
    {"no penalty, healthy", {0, 1, 2}, kChain, {15, 15, 7}, {}, "", 2},
    {"no penalty, nothing is allowed", {0, 1, 2}, kChain, {0, 15, 15}, {}, "grammar", 0},
    {"no penalty, only ids past the vocabulary are allowed", {0, 1, 2}, kChain, {16, 15, 15}, {}, "grammar", 0},
    {"no penalty, nothing is allowed after a draft", {0, 1, 2}, kChain, {15, 0, 15}, {}, "grammar", 1, 1},
    {"no penalty, nothing is allowed after the last draft", {0, 1, 2}, kChain, {15, 15, 0}, {}, "grammar", 2, 2},
    {"no penalty, nothing is allowed in a row never reached", {0, 1, 2}, kOff, {15, 0, 15}, {}, "", 0},
    {"no penalty, a tree, nothing is allowed", {0, 1, 2, 3, 1}, kTree, {0, 15, 15, 15, 15}, {-1, 0, 1, 0, 3}, "grammar", 0},
    {"no penalty, nothing is allowed on the tree's chain", {0, 1, 2, 3, 1}, kStem, {15, 0, 15, 15, 15}, {-1, 0, 1, 0, 3}, "grammar", 1, 1},
    // Three draws: the chain's draft is refused, another is drawn in its place, and row 3 draws the one after it.
    {"no penalty, nothing is allowed on a branch", {0, 1, 2, 3, 1}, kTree, {15, 15, 15, 15, 0}, {-1, 0, 1, 0, 3}, "grammar", 2, 3},
    {"no penalty, nothing is allowed on another branch", {0, 1, 2, 3, 1}, kTree, {15, 0, 0, 15, 15}, {-1, 0, 1, 0, 3}, "", 2},
};
// The device skips a NaN, so a row whose allowed tokens are all NaN lists what a row that allows nothing lists.
const std::vector<Case> kBad{
    {"no penalty, every allowed value is NaN", {0, 1, 2}, {{0, 9, kNan, 0}, {0, 0, 9, 8}, {0, 0, 0, 9}}, {4, 15, 15}, {}, "logits", 0},
    {"no penalty, every allowed value is NaN after a draft", {0, 1, 2}, {{0, 9, 8, 0}, {0, 0, kNan, 8}, {0, 0, 0, 9}}, {15, 4, 15}, {}, "logits", 1},
    {"no penalty, an allowed value is infinite", {0, 1, 2}, {{0, 9, kInf, 0}, {0, 0, 9, 8}, {0, 0, 0, 9}}, {15, 15, 15}, {}, "logits", 0},
    {"no penalty, NaN where nothing is allowed", {0, 1, 2}, {{0, 9, kNan, 0}, {0, 0, 9, 8}, {0, 0, 0, 9}}, {0, 15, 15}, {}, "logits", 0},
    {"no penalty, every allowed value on a branch is NaN", {0, 1, 2, 3, 1}, {{0, 8, 0, 9}, {}, {}, {0, 9, 0, 8}, {0, 0, kNan, 0}},
     {15, 15, 15, 15, 4}, {-1, 0, 1, 0, 3}, "logits", 2},
};

struct Ended {
  std::vector<int> kept;  // the drafts written
  int next = -1;          // the token after them
  std::string error;
  bool operator==(const Ended&) const = default;
};
std::string show(const Ended& e) {
  std::string s = "[";
  for (int t : e.kept) s += std::to_string(t) + " ";
  return s + "] " + (e.error.empty() ? std::to_string(e.next) : e.error);
}

template <class Run>
std::string error_of(const Run& run) {
  try {
    run();
  } catch (const NonFiniteLogits&) {
    return "logits";
  } catch (const ConstraintError&) {
    return "grammar";
  }
  return "";
}

// One token after the other, as without a drafter; a drafted row's logits are the ones that token's step would give.
Ended plain(const Case& c, const SamplingParams& p) {
  Ended e;
  std::mt19937_64 rng(5336);
  std::vector<int> output{0};
  for (int row = 0;;) {
    int token = -1;
    e.error = error_of([&] {
      token = sample_logits_masked(c.logits[row], p, output, rng, c.masks.empty() ? nullptr : &c.masks[row]);
    });
    if (!e.error.empty()) return e;
    int child = -1;
    for (int r = int(c.tokens.size()) - 1; r > 0; --r)
      if ((c.parent.empty() ? r - 1 : c.parent[r]) == row && c.tokens[r] == token) child = r;
    if (child < 0) {
      e.next = token;
      return e;
    }
    e.kept.push_back(token), output.push_back(token);
    row = child;
  }
}

// The same through the engine's plan, given each row's best tokens as the device lists them: a NaN is skipped, and the
// filler stands where a row allows no more. `beside`: another request's row comes first in the pass. A step may end at a
// draft it could have gone past; the next one then starts at that draft's row. A step that ends the request may keep no
// draft: nobody would be sent it. The drafts are the drafter's only candidates, walked by the engine, which draws for
// each when sampled; a looked-up text is walked without a draw.
Ended drafted(const Case& c, const SamplingParams& p, bool lookup, bool beside) {
  Ended e;
  Session s{.history = {3, 3, 3}, .prompt_len = 3};
  std::vector<int> tokens = c.tokens, parent = c.parent;
  std::vector<Row> logits = c.logits;
  std::vector<int32_t> masks = c.masks;
  for (int at = 0;;) {  // the row of the case that this step starts at
    const int rows = int(tokens.size());
    const int K = p.temperature <= 0.f ? 1 : V;
    std::vector<float> vals(rows * K, -FLT_MAX);
    std::vector<int> ids(rows * K, INT_MAX);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < K; ++k)
        for (int t = 0; t < V; ++t) {
          const auto row = ids.begin() + r * K;
          if ((masks.empty() || mask_allows(&masks[r], t)) && logits[r][t] > vals[r * K + k] &&
              std::find(row, row + k, t) == row + k)
            vals[r * K + k] = logits[r][t], row[k] = t;
        }
    std::vector<Row> pass(beside, Row{0, 0, 0, 0});
    pass.insert(pass.end(), logits.begin(), logits.end());
    std::vector<int32_t> pins(beside, 15);
    pins.insert(pins.end(), masks.begin(), masks.end());
    Engine engine{.model_ = &model, .draft_ = &drafter, .logits_dev_ = pass[0].data(), .mask_pin_ = pins.data()};
    Engine::StepPlan sp;
    sp.s = &s, sp.p = &p, sp.anchor = tokens[0], sp.greedy = p.temperature <= 0.f, sp.use_lookup = lookup;
    sp.rows = tokens, sp.V = rows, sp.K = K;
    sp.tree = !parent.empty();
    sp.E = sp.cut = sp.tree ? 2 : rows - 1;
    if (!masks.empty()) s.constraint = std::make_shared<Grammar>(masks);
    const auto start = s.rng;
    std::vector<int32_t> walked(rows);
    const std::vector<float> scores(rows, 0.f);
    sp.mask = walked.data();
    if (lookup) engine.plan_fixed(sp);
    else engine.plan_walk(sp, sp.E + 1, tokens.data() + 1, scores.data());
    auto drawn = s.rng;
    sp.rows = tokens;  // the tree's other rows too
    sp.mask = nullptr;
    if (beside) sp.row0 = 1, sp.mask = pins.data() + 1;
    if (sp.tree) {
      sp.tr.E = sp.E, sp.tr.parent = parent, sp.tr.token = tokens;
      sp.tr.children.resize(rows);
      for (int r = 1; r < rows; ++r) sp.tr.children[parent[r]].push_back(r);
    }
    e.error = error_of([&] { engine.plan_accept(sp, vals.data(), ids.data()); });
    // The row that allows nothing takes no draw.
    const bool judged = std::string_view(c.error) == "grammar";
    if (judged && e.error == "grammar" && s.rng != start) e.error += " with the random state moved";
    if (!e.error.empty()) {
      if (sp.accepted) e.error += " with a draft nobody was sent";
      if (e.error == "grammar" && sp.tree && sp.path != std::vector{0}) e.error += " without its anchor's row";
      return e;
    }
    s.history.push_back(tokens[0]);
    if (sp.tree && int(sp.path.size()) != sp.accepted + 1) e.error = "a path past the accepted drafts";
    drawn.discard(p.temperature > 0.f ? c.draws : 0);
    if (judged && s.rng != drawn) e.error = "a draw for the row that allows nothing";
    if (!e.error.empty()) return e;
    int last = at;
    for (int j = 1; j <= sp.accepted; ++j) {
      last = sp.tree ? sp.path.at(j) : j;
      e.kept.push_back(tokens[last]), s.history.push_back(tokens[last]);
    }
    int child = -1;
    if (at == 0)
      for (int r = rows - 1; r > 0; --r)
        if ((parent.empty() ? r - 1 : parent[r]) == last && tokens[r] == sp.next) child = r;
    if (child < 0) {
      e.next = sp.next;
      return e;
    }
    e.kept.push_back(sp.next);
    at = child;
    tokens.assign(1, sp.next), logits.assign(1, c.logits[child]), parent.clear();
    if (!masks.empty()) masks.assign(1, c.masks[child]);
  }
}

bool ends_as_plain(const std::vector<Case>& cases, float presence) {
  bool ok = true;
  for (const Case& c : cases)
    for (const bool greedy : {true, false}) {
      // One candidate is left to draw from, so a sampled answer is the greedy one, by the sampled rules.
      const SamplingParams p{.temperature = greedy ? 0.f : 1.f, .top_k = 1, .top_p = 1.f, .presence_penalty = presence};
      const Ended want = plain(c, p);
      if (want.error != c.error || want.kept.size() != c.kept) {
        std::printf("%s: the plain sampler gives %s\n", c.name, show(want).c_str());
        std::abort();
      }
      Ended expected = want;
      // These nonfinite fixtures fail in the first speculative step, before any prefix can be emitted.
      if (expected.error == "logits") expected.kept.clear();
      for (const bool lookup : {false, true})
        for (const bool beside : {false, true}) {
          if (lookup && !c.parent.empty()) continue;  // a looked-up text is a chain
          const Ended got = drafted(c, p, lookup, beside);
          std::printf("%s, %s%s%s: %s, expected %s, plain %s: %s\n", c.name, greedy ? "greedy" : "sampled",
                      lookup ? ", looked up" : "", beside ? ", beside another" : "", show(got).c_str(),
                      show(expected).c_str(), show(want).c_str(), got == expected ? "ok" : "FAIL");
          ok &= got == expected;
        }
    }
  return ok;
}

struct Cost {
  size_t calls, bytes;
};
template <class Run>
Cost cost(const Run& run) {
  const size_t c = calls, b = bytes;
  run();
  return {calls - c, bytes - b};
}

bool at_most(const char* name, Cost got, Cost most) {
  const bool ok = got.calls <= most.calls && got.bytes <= most.bytes;
  std::printf("%s: %zu allocations, %zu bytes; at most %zu, %zu: %s\n", name, got.calls, got.bytes, most.calls, most.bytes,
              ok ? "ok" : "FAIL");
  return ok;
}

// A rider holds its own row already. Its output counts for a penalty alone, and an answer can be 100,000 tokens long.
bool rider() {
  const std::vector<std::vector<float>> own{{9, 8, 7, 0}};
  const Engine::Pinned pin{};
  Engine engine{.model_ = &model, .draft_ = &drafter, .pin_ = &pin};
  bool ok = true;
  for (const float presence : {0.f, 5.f}) {
    const SamplingParams p{.temperature = 0.f, .presence_penalty = presence};
    Session s{.history = std::vector<int>(100000, 1), .prompt_len = 10};
    Engine::StepPlan sp;
    sp.s = &s, sp.p = &p, sp.anchor = 0, sp.greedy = true, sp.ride = true, sp.K = 1;
    const Cost took = cost([&] { engine.ride(sp, own); });
    const int want = presence ? 2 : 0;  // the penalty takes 0, the anchor, and 1, the output, off the top
    std::printf("rider, presence %.0f: token %d, expected %d: %s\n", presence, sp.next, want, sp.next == want ? "ok" : "FAIL");
    ok &= sp.next == want;
    if (!presence) ok &= at_most("rider without a penalty", took, {1, V * sizeof(float)});
  }
  return ok;
}

// The most each may take: what the plain rule needs for its result, or one copy of the row where it draws from it.
bool costs() {
  std::mt19937_64 rng(5336);
  bool ok = true;
  const std::vector<Dist> rows(4, Dist{{0, 1.0}});
  const std::vector<int> drafts{0, 0};
  const std::function<double(int, int)> q = [](int, int) { return 1.; };
  std::pair<int, int> chain;
  ok &= at_most("chain", cost([&] { chain = accept_sampled(rows, drafts, q, rng); }), {0, 0});
  ok &= chain == std::pair(2, 0);

  DraftTree t;
  t.E = 2;
  t.parent = {-1, 0, 1, 0}, t.token = {0, 0, 0, 1}, t.children = {{1, 3}, {2}, {}, {}};
  const std::vector<int> argmax(4, 0);
  std::vector<int> grown, sampled, greedy;
  const Cost path = cost([&] {
    std::vector<int> v{0};
    v.push_back(1), v.push_back(2);
    grown = std::move(v);  // kept: Clang leaves out the allocations of a vector that nobody reads
  });
  int next = -1;
  ok &= at_most("tree, sampled", cost([&] { sampled = accept_tree_sampled(t, rows, q, rng, next); }), path);
  ok &= at_most("tree, greedy", cost([&] { greedy = accept_tree_greedy(t, argmax.data(), next); }), path);
  ok &= grown == std::vector{0, 1, 2} && sampled == grown && greedy == grown && next == 0;

  constexpr int N = 65536;
  std::vector<float> logits(N, 1.f);
  logits[7] = logits[9] = 2.f;
  std::vector<int32_t> mask(N / 32, 0);
  mask[0] = 1 << 9 | 1 << 3;
  const Cost row{1, N * sizeof(float)};
  SamplingParams p{.temperature = 0.f};
  int token = -1;
  ok &= at_most("greedy", cost([&] { token = sample_logits(logits, p, {}, rng); }), row);
  ok &= token == 7;
  const Cost allowed = cost([] {
    std::vector<int> v;
    v.push_back(3), v.push_back(9);
  });
  ok &= at_most("greedy, under a mask", cost([&] { token = sample_logits_masked(logits, p, {}, rng, mask.data()); }),
                {row.calls + allowed.calls, row.bytes + allowed.bytes});
  ok &= token == 9;
  p = {.temperature = 1.f, .top_k = 20, .top_p = .95f};
  const std::vector<float> top(20, 1.f);
  const std::vector<int> ids(20, 0);
  const Cost drawn = cost([&] { sample_topk(top, ids, p, rng); });
  ok &= at_most("sampled", cost([&] { sample_logits(logits, p, {}, rng); }),  // the row, its ids and the best 20
                {drawn.calls + 3, drawn.bytes + 2 * row.bytes + 20 * sizeof(float)});
  if (!ok) std::printf("a cost above, or a wrong token\n");
  return ok;
}

}  // namespace stand

int main(int argc, char** argv) {
  const std::string_view part = argc > 1 ? argv[1] : "";
  return (part == "rider"   ? stand::rider()
          : part == "costs" ? stand::costs()
          : part == "empty" ? stand::ends_as_plain(stand::kEmpty, 0.f)
          : part == "bad"   ? stand::ends_as_plain(stand::kBad, 0.f)
                            : stand::ends_as_plain(stand::kCases, 5.f))
             ? 0
             : 1;
}
