// One device call without memory ends one request. A whole answer with three drafts a round, on one stage with the
// embedding, a layer, the head and the draft layer (tests/glm53/synth_ckpt.py --mtp --small), is made once for each of
// its device calls after the conversation opened, up to the release of its memory: that call finds no memory, the
// answer ends with oom, and the same request at once again gives the answer of the run without a failure, tokens, gaps
// and digests. In both weight forms, with room in the context and with an answer that fills it: no draft is read there, so
// nothing but the request's end waits for its last kernels.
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
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8})
  for (const bool full : {false, true}) {
    const std::string name = std::string(ragon::glm53_weight_format_name(form)) + (full ? ", context filled" : "");
    Glm53StageModel st(argv[1], 0, 0, 4, full ? 8 : 4096, form, -1, {}, 3);
    Driver driver(st, nullptr);
    GenerateConfig g;
    g.max_new = full ? 1 : 6, g.draft = 3;
    // Two chunks; seven tokens leave no room for a draft in a context of eight.
    const std::vector<uint32_t> prompt = full ? std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7}
                                              : std::vector<uint32_t>{5, 17, 200, 311, 42};
    const Answer want = driver.generate(prompt, g);
    if (want.end == Answer::End::kFailed) {
      fail(name + ": the run without a failure: " + want.why);
      continue;
    }
    const int launches = g_failed_launches, memsets = g_failed_memsets, checks = g_failed_checks,
              waits = g_failed_waits, frees = g_failed_frees;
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
    const int l = g_failed_launches - launches, m = g_failed_memsets - memsets, c = g_failed_checks - checks,
              w = g_failed_waits - waits, r = g_failed_frees - frees;
#ifdef RAGON_FAIL_DEVICE_CALLS
    // One wait a request, not one a round; the head's second is before an answer without a draft. The others are the
    // open's: one for the fill of each block that the end releases.
    if (w - r != (full ? 2 : 1)) fail(name + ": " + std::to_string(w - r) + " waits for the request's work");
    if (n < (full ? 40 : 100) || l < (full ? 20 : 50) || !m || !c || r < 5 || n <= l + m + c + w + r)
      fail(name + ": too few device calls to fail");
#endif
    std::printf("%s: %zu tokens in %u rounds, out of memory at each of %d device calls (%d launches, %d resets, %d checks, "
                "%d waits, %d releases)\n", name.c_str(), want.tokens.size(), want.steps, n, l, m, c, w, r);
    // A close that nobody waits for keeps its failure to itself.
    st.open(1u << 30);
    {
      int calls = 0;
      const Failing f(calls);
      st.close(1u << 30);
    }
    const Answer next = driver.generate(prompt, g);
    if (!same(next, want))
      fail(name + ", a failed close: the next request: " + (next.why.empty() ? "another answer" : next.why));
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
