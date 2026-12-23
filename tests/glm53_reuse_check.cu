// Context reuse on GLM-5.3's real kernels (advisor/reuse.hpp): a prompt resumed from a stored prefix against the
// same prompt computed from position 0, on one stage holding every layer. Usage:
//   ragon-glm53-reuse-check CKPT_DIR [bf16|w8]     (the matrices' form, default the pair tool's)
// on tests/glm53/synth_ckpt.py's checkpoint (KDA and DSA layers, 1,000 tokens of vocabulary). Pass: every pick's
// token and logit-row digest bit-identical to the uncached run's, at the resume point the rule gives, and the
// stage's memory plan grown by exactly the store's budget. The prompts pass 2,051 positions, where the DSA indexer
// starts choosing among pooled keys, and one diverges from the stored prompt inside a group of 4 (position 2,305):
// a restore that mixed two prompts' keys for that group would change the selection after it.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "advisor/reuse.hpp"
#include "core/glm53_config.hpp"

using namespace ragon::advisor;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

constexpr int kChunk = 256, kContext = 4096;
constexpr uint32_t kStride = 512, kVocab = 1000, kNew = 8;

std::vector<uint32_t> tokens(size_t n, uint32_t seed) {
  std::vector<uint32_t> t(n);
  uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
  for (auto& v : t) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    v = uint32_t((x >> 33) % kVocab);
  }
  return t;
}

// head[0, keep) then other tokens, the first of them different from head[keep].
std::vector<uint32_t> spliced(const std::vector<uint32_t>& head, size_t keep, size_t n, uint32_t seed) {
  std::vector<uint32_t> p(head.begin(), head.begin() + keep);
  for (uint32_t t : tokens(n - keep, seed)) p.push_back(t);
  if (keep < head.size() && p[keep] == head[keep]) p[keep] = (head[keep] + 1) % kVocab;
  return p;
}

// The next restore gets no recurrent state: the runtime refuses the null copy after the cache copies ran, a real
// failed call with a part of the prefix already in the session.
class FaultStage final : public Glm53StageModel {
 public:
  using Glm53StageModel::Glm53StageModel;
  bool fail_restore = false;
  void reuse_restore(uint32_t session, const std::vector<ragon::PrefixKvTree::Segment>& segments, int n,
                     const void* state) override {
    const bool fail = std::exchange(fail_restore, false);
    Glm53StageModel::reuse_restore(session, segments, n, fail ? nullptr : state);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "usage: ragon-glm53-reuse-check CKPT_DIR [bf16|w8]\n");
    return 64;
  }
  const std::string dir = argv[1];
  try {
    const ragon::Glm53WeightFormat format = argc > 2 ? ragon::glm53_weight_format(argv[2]) : ragon::kGlm53DefaultWeights;
    const int last = ragon::Glm53Config::from_file(dir + "/config.json").layers - 1;
    const size_t budget = size_t(512) << 20;
    const size_t plain = Glm53StageModel::plan_bytes(dir, 0, last, kChunk, kContext, 1, format);
    const size_t with = ragon::advisor::plan_with_reuse(plain, budget);
    expect(with - plain == budget, "the memory plan counts the reuse store's budget (" +
                                       std::to_string(budget >> 20) + " MiB)");
    FaultStage st(dir, 0, last, kChunk, kContext, format);
    expect(st.reuse_align() == 4 && kStride % st.reuse_align() == 0,
           "states sit on whole groups of the indexer (align " + std::to_string(st.reuse_align()) + ")");
    std::printf("state %.1f MB, %zu bytes a position\n", st.reuse_state_bytes() / 1e6, st.reuse_kv_bytes());
    PrefixReuse reuse(st, budget, kStride);
    Driver cached(st, nullptr, &reuse), plain_driver(st, nullptr);
    GenerateConfig g;
    g.max_new = kNew;
    auto run = [&](const std::vector<uint32_t>& p, uint32_t want, const std::string& what) {
      const Answer a = cached.generate(p, g);
      const Answer b = plain_driver.generate(p, g);
      bool same = a.end != Answer::End::kFailed && a.picks.size() == b.picks.size() && a.tokens == b.tokens;
      for (size_t i = 0; same && i < a.picks.size(); ++i) same = a.picks[i].digest == b.picks[i].digest;
      expect(same && a.reused == want,
             what + ": resumed at " + std::to_string(a.reused) + " (want " + std::to_string(want) + "), " +
                 std::to_string(a.picks.size()) + " picks " + (same ? "bit-identical" : "DIFFER") +
                 " to the uncached run" + (a.why.empty() ? "" : " (" + a.why + ")"));
    };
    const auto a = tokens(2600, 1);
    run(a, 0, "a, 2,600 tokens (stores 512 .. 2,560)");
    const auto b = spliced(a, 2305, 2700, 2);
    run(b, 2048, "b shares 2,305 with a (inside a group of 4)");
    const auto d = spliced(b, 2600, 2700, 3);
    run(d, 2560, "d shares 2,600 with b: its group at 2,304 comes from b");
    run(b, 2560, "b again");
    st.fail_restore = true;
    run(b, 0, "b, its restore fails: read from 0");
    expect(!st.fail_restore, "the restore was tried");
    run(b, 2560, "b after the failed restore");
    run(spliced(a, 300, 900, 4), 0, "shares 300, below the first state");
    run(tokens(1200, 5), 0, "nothing shared");
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 2;
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
