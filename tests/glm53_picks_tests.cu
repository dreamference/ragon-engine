// The picks of the stage with the head (advisor/glm53_picks.hpp, Glm53Model::top2) against pick_of on the host, no
// checkpoint: token, gap bits and digest of every row, and the same refusal, on the rows that decide a rule: ties, both
// zeros, the best first, last and beside each border of the GPU's segments, the least floats, and logits that are no
// numbers. The device's rows are overwritten before the digests are taken, as the drafts do. Each device call of a
// verified row's pick and of a draft's also fails once as out of memory: std::bad_alloc, and the next one is sound.
// Usage: ragon-glm53-picks-tests CONFIG_DIR (tests/glm53)
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "advisor/glm53_picks.hpp"
#include "advisor/pair.hpp"
#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"
#include "core/model.hpp"
#include "device_faults.hpp"

using namespace ragon;
using namespace ragon::advisor;

namespace {

constexpr int kRows = 4, kSegments = 32;  // a round's rows with three drafts; topk.cu's segments a row
int failures = 0;

void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL: %s\n", what.c_str());
}

// What a call gave: its picks, or the refusal's words.
struct Outcome {
  std::vector<Pick> picks;
  std::string refusal;
};
template <typename Fn>
Outcome outcome(Fn&& f) {
  try {
    return {f(), ""};
  } catch (const std::domain_error& e) { return {{}, e.what()}; }
}

bool same(const Outcome& a, const Outcome& b) {
  if (a.refusal != b.refusal || a.picks.size() != b.picks.size()) return false;
  for (size_t i = 0; i < a.picks.size(); ++i) {
    const Pick &x = a.picks[i], &y = b.picks[i];
    if (x.token != y.token || std::memcmp(&x.gap, &y.gap, 4) || x.digest != y.digest) return false;
  }
  return true;
}

struct Bench {
  Glm53Model& model;
  Glm53Picks picks;
  size_t V;
  float* device = nullptr;
  Bench(Glm53Model& m, int vocab) : model(m), picks(m, kRows, uint32_t(vocab)), V(size_t(vocab)) {
    if (gpu::device_alloc(&device, kRows * V * 4) != gpu::kSuccess) throw std::runtime_error("no device memory");
  }
  ~Bench() { gpu::device_free(device); }

  void rows(const std::vector<float>& x, const std::string& what) {
    const uint32_t n = uint32_t(x.size() / V);
    if (gpu::memcpy_sync(device, x.data(), x.size() * 4, gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("copy");
    const Outcome want = outcome([&] {
      std::vector<Pick> p;
      for (uint32_t r = 0; r < n; ++r) p.push_back(pick_of(x.data() + r * V, V));
      return p;
    });
    const Outcome got = outcome([&] {
      std::vector<Pick> p = picks.start(device, n);
      if (gpu::memset_sync(device, 0, x.size() * 4) != gpu::kSuccess) throw std::runtime_error("memset");
      picks.finish(&p);
      return p;
    });
    expect(same(got, want), what + ": " + (got.refusal.empty() ? "picks" : got.refusal) + " v " +
                                (want.refusal.empty() ? "picks" : want.refusal));
  }
  // One row alone, then as the third of four whose others are plain.
  void row(const std::vector<float>& x, const std::string& what) {
    rows(x, what);
    std::vector<float> four(kRows * V, -1.f);
    for (int r = 0; r < kRows; ++r) four[r * V + size_t(r) * 1000] = 2.f + r;
    std::copy(x.begin(), x.end(), four.begin() + 2 * V);
    rows(four, what + ", third of four");
  }
  // A row whose best is no number is refused by start(): its token may lie past the vocabulary, and a draft would read it.
  void early(const std::vector<float>& x, const std::string& what) {
    if (gpu::memcpy_sync(device, x.data(), V * 4, gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("copy");
    bool threw = false;
    try {
      (void)picks.start(device, 1);
    } catch (const std::domain_error&) { threw = true; }
    expect(threw, "refused before the drafts, " + what);
  }
  // A draft by the whole head is pick_of's token, and refused as pick_of refuses, whichever logit is no number.
  void draft(const std::vector<float>& x, const std::string& what) {
    if (gpu::memcpy_sync(device, x.data(), V * 4, gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("copy");
    const Outcome want = outcome([&] { return std::vector<Pick>{{pick_of(x.data(), V).token, 0.f, 0}}; });
    const Outcome got = outcome([&] { return std::vector<Pick>{{model.draft_token(device), 0.f, 0}}; });
    expect(same(got, want), "draft, " + what + ": " + (got.refusal.empty() ? "a token" : got.refusal) + " v " +
                                (want.refusal.empty() ? "a token" : want.refusal));
  }
  // Memory runs out at each device call of the pick of row x, until none is left to fail; after each the pick of a
  // sound row is its token. Returns the calls.
  template <typename Fn>
  int without_memory(const std::vector<float>& x, const std::string& what, Fn&& token) {
    std::vector<float> sound(V, -1.f);
    sound[77] = 2.f;
    const auto put = [&](const std::vector<float>& row) {
      if (gpu::memcpy_sync(device, row.data(), V * 4, gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("copy");
    };
    for (int n = 0;; ++n) {
      put(x);
      const int before = g_failed;
      std::string end = "a token";
      try {
        int calls = n;
        const Failing f(calls);
        (void)token();
      } catch (const std::bad_alloc&) {
        end = "";
      } catch (const std::exception& e) { end = e.what(); }
      if (g_failed == before) return n;
      const std::string call = what + " without memory at device call " + std::to_string(n);
      expect(end.empty(), call + ": " + end);
      put(sound);
      try {
        expect(token() == 77, "another token after the " + call);
      } catch (const std::exception& e) { expect(false, "the pick after the " + call + ": " + e.what()); }
    }
  }
};

void run(Bench& b) {
  const size_t V = b.V, seg = (V + kSegments - 1) / kSegments;
  std::mt19937 rng(536);
  std::normal_distribution<float> nd(0.f, 3.f);
  auto plain = [&] {
    std::vector<float> x(V);
    for (float& v : x) v = nd(rng);
    return x;
  };
  std::vector<float> all;
  for (int r = 0; r < kRows; ++r) {
    const auto x = plain();
    all.insert(all.end(), x.begin(), x.end());
  }
  b.rows(all, "random rows");
  for (float& v : all) v = float(int(v));  // about 25 values: each maximum many times over
  b.rows(all, "rows of few values");
  b.draft({all.begin(), all.begin() + V}, "few values");

  for (const size_t at : {size_t(0), size_t(1), seg - 1, seg, 7 * seg + 31, 31 * seg - 1, 31 * seg, V - 2, V - 1}) {
    const std::string where = " at " + std::to_string(at);
    auto x = plain();
    x[at] = 50.f;
    b.row(x, "best" + where);
    b.draft(x, "best" + where);
    for (const size_t other : {size_t(0), seg, V - 1}) {
      if (other == at) continue;
      auto y = x;
      y[other] = 50.f;
      b.row(y, "tie" + where + " and " + std::to_string(other));
      b.draft(y, "tie" + where + " and " + std::to_string(other));
      y[other] = 49.5f;
      b.row(y, "second at " + std::to_string(other) + ", best" + where);
    }
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
      auto y = plain();
      y[at] = bad;
      b.row(y, std::to_string(bad) + where);
      b.draft(y, std::to_string(bad) + where);
      if (bad > 0) b.early(y, "infinity" + where);
      y[V / 2] = bad;
      b.draft(y, "two of " + std::to_string(bad) + where);
    }
  }
  for (const auto& [first, second] : {std::pair{-0.f, 0.f}, {0.f, -0.f}, {-0.f, -0.f}}) {
    std::vector<float> x(V, -1.f);
    x[5] = first, x[3 * seg] = second;
    b.row(x, "zeros " + std::to_string(first) + " and " + std::to_string(second));
  }
  b.row(std::vector<float>(V, 0.f), "all equal");
  b.row(std::vector<float>(V, -FLT_MAX), "all the least float");
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()}) {
    std::vector<float> x(V, bad);
    b.row(x, "all " + std::to_string(bad));
    b.draft(x, "all " + std::to_string(bad));
    b.early(x, "all " + std::to_string(bad));
    x[77] = 1.f;
    b.row(x, "one number among " + std::to_string(bad));
    std::vector<float> two(V, -4.f);  // the two best are numbers and the odd one is far below them
    two[0] = 3.f, two[1] = 7.f, two[17] = bad;
    b.row(two, "the two best beside " + std::to_string(bad));
    b.draft(two, "the two best beside " + std::to_string(bad));
  }
  // An answer that failed after its picks leaves its hash behind: the next picks are their own.
  const auto x = plain();
  if (gpu::memcpy_sync(b.device, x.data(), V * 4, gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("copy");
  (void)b.picks.start(b.device, 1);
  b.rows(all, "after picks whose digests nobody took");
  bool threw = false;
  std::vector<Pick> none;
  try {
    b.picks.finish(&none);
  } catch (const std::logic_error&) { threw = true; }
  expect(threw, "digests without picks are refused");
#ifdef RAGON_FAIL_DEVICE_CALLS
  {
    std::vector<float> x(V, -1.f);
    x[5] = 1.f;
    const auto draft = [&] { return b.model.draft_token(b.device); };
    const auto pick = [&] {
      std::vector<Pick> p = b.picks.start(b.device, 1);
      b.picks.finish(&p);
      return p[0].token;
    };
    // A verified row: the top k's two launches, their check, the copy of the picks, the copy of the logits. A draft:
    // the two launches, the search's reset and launch, the check, the copy; one more names a logit that is no number.
    int memsets = g_failed_memsets;
    const int row = b.without_memory(x, "pick of a row", pick);
    expect(row == 5 && g_failed_memsets == memsets, "a pick's device calls: " + std::to_string(row));
    memsets = g_failed_memsets;
    const int sound = b.without_memory(x, "draft of a sound row", draft);
    x[9] = std::numeric_limits<float>::quiet_NaN();
    const int bad = b.without_memory(x, "draft of a row with a NaN", draft);
    expect(sound == 6 && bad == 7 && g_failed_memsets == memsets + 2,
           "a draft's device calls: " + std::to_string(sound) + " and " + std::to_string(bad));
    std::printf("out of memory at each of %d, %d and %d device calls\n", row, sound, bad);
  }
#endif
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::printf("usage: %s CONFIG_DIR\n", argv[0]), 2;
  try {
    const Glm53Config c = Glm53Config::from_file(std::string(argv[1]) + "/config.json");
    const Glm53Weights w = Glm53Weights::shape_only(c, {1, c.layers - 1, c.layers, false, true, false});
    Glm53Model m(w, 8, 4096);
    Bench b(m, c.vocab);
    run(b);
  } catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
