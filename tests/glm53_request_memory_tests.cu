// One device call without memory ends one request. A whole answer with three drafts a round, on one stage with the
// embedding, a layer, the head and the draft layer (tests/glm53/synth_ckpt.py --mtp --small), is made once for each of
// its device calls after the conversation opened: that call finds no memory, the answer ends with oom, and the same
// request at once again gives the answer of the run without a failure, tokens, gaps and digests. In both weight forms.
// Usage: CKPT_DIR
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "device_faults.hpp"

using namespace ragon::advisor;

namespace {

bool same(const Answer& a, const Answer& b) {
  bool ok = a.end == b.end && a.tokens == b.tokens && a.steps == b.steps && a.drafted == b.drafted &&
            a.accepted == b.accepted && a.picks.size() == b.picks.size();
  for (size_t i = 0; ok && i < a.picks.size(); ++i)
    ok = a.picks[i].token == b.picks[i].token && a.picks[i].digest == b.picks[i].digest &&
         std::memcmp(&a.picks[i].gap, &b.picks[i].gap, 4) == 0;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int failures = 0;
  const auto fail = [&](const std::string& what) { ++failures, std::printf("FAIL: %s\n", what.c_str()); };
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8}) {
    const std::string name = ragon::glm53_weight_format_name(form);
    Glm53StageModel st(argv[1], 0, 0, 4, 4096, form, -1, {}, 3);
    Driver driver(st, nullptr);
    GenerateConfig g;
    g.max_new = 6, g.draft = 3;
    const std::vector<uint32_t> prompt{5, 17, 200, 311, 42};  // two chunks
    const Answer want = driver.generate(prompt, g);
    if (want.end == Answer::End::kFailed) {
      fail(name + ": the run without a failure: " + want.why);
      continue;
    }
    const int launches = g_failed_launches, memsets = g_failed_memsets, checks = g_failed_checks;
    int n = 0;
    for (;; ++n) {
      const int before = g_failed;
      Answer a;
      {
        int calls = n;
        const Failing f(calls);
        a = driver.generate(prompt, g);
      }
      if (g_failed == before) {
        if (!same(a, want)) fail(name + ": another answer without a failure");
        break;
      }
      const std::string call = name + ", device call " + std::to_string(n);
      if (a.end != Answer::End::kFailed || a.code != ragon::link::Code::kOom)
        fail(call + ": " + ragon::link::code_name(a.code) + " (" + a.why + "), want oom");
      const Answer next = driver.generate(prompt, g);
      if (!same(next, want)) fail(call + ": the next request: " + (next.why.empty() ? "another answer" : next.why));
    }
    const int l = g_failed_launches - launches, m = g_failed_memsets - memsets, c = g_failed_checks - checks;
#ifdef RAGON_FAIL_DEVICE_CALLS
    if (n < 100 || l < 50 || !m || !c || n <= l + m + c) fail(name + ": too few device calls to fail");
#endif
    std::printf("%s: %zu tokens in %u rounds, out of memory at each of %d device calls (%d launches, %d resets, %d checks)\n",
                name.c_str(), want.tokens.size(), want.steps, n, l, m, c);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
