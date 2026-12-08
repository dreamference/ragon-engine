// A request's choices and logprobs without an engine (serve/choices.hpp): the choice seeds, both routes' logprobs
// shapes, the streamed takes, and one response's usage over its choices; host only.
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "serve/choices.hpp"

namespace {

using namespace ragon::serve;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

// Token i's bytes: "a", "b", ..., 9 and 8 the two halves of a two-byte character (U+00E9).
std::string bytes_of(int id) {
  if (id == 9) return "\xC3";
  if (id == 8) return "\xA9";
  return std::string(1, char('a' + id));
}

}  // namespace

int main() {
  // Seeds: choice 0 keeps the request's, the others are spread apart, a random seed (0) stays random.
  {
    expect(choice_seed(7, 0) == 7, "choice 0 keeps the seed");
    std::set<uint64_t> s;
    for (int i = 0; i < 128; ++i) s.insert(choice_seed(7, i));
    expect(s.size() == 128, "every choice its own seed");
    expect(choice_seed(7, 1) != 8, "not seed + i");
    expect(choice_seed(0, 3) == 0, "a random seed stays random");
  }
  // Chat: the chosen token heads the entry, top_logprobs takes the first k entries.
  {
    ChoiceLogprobs lp(true, 2, bytes_of);
    expect(!lp.pending(), "chat: nothing pending at the start");
    lp.add({{1, -0.5f}, {0, -1.0f}, {2, -2.0f}});
    lp.add({{9, -0.25f}});
    expect(lp.pending(), "chat: pending after a token");
    const json out = lp.take();
    const json& c = out["content"];
    expect(c.size() == 2, "chat: one entry a token");
    expect(c[0]["token"] == "b" && c[0]["logprob"] == -0.5f, "chat: the chosen token and its logprob");
    expect(c[0]["bytes"] == json::array({98}), "chat: bytes");
    expect(c[0]["top_logprobs"].size() == 2 && c[0]["top_logprobs"][1]["token"] == "a", "chat: top k");
    expect(c[1]["bytes"] == json::array({195}) && c[1]["top_logprobs"].size() == 1, "chat: a split character's byte");
    expect(!lp.pending() && lp.take()["content"].empty(), "chat: a take starts afresh");
  }
  // Chat with top_logprobs 0: the entry alone.
  {
    ChoiceLogprobs lp(true, 0, bytes_of);
    lp.add({{3, -0.1f}});
    expect(lp.take()["content"][0]["top_logprobs"].empty(), "chat k 0: no top_logprobs");
  }
  // Completions: the parallel lists, text_offset in characters across takes.
  {
    ChoiceLogprobs lp(false, 2, bytes_of);
    lp.add({{0, -0.1f}, {1, -3.0f}});
    lp.add({{9, -0.2f}});
    const json a = lp.take();
    lp.add({{8, -0.3f}});
    lp.add({{2, -0.4f}});
    const json b = lp.take();
    expect(a["tokens"] == json::array({"a", "\xC3"}), "completions: tokens");
    expect(a["token_logprobs"].size() == 2 && a["top_logprobs"][0].size() == 2, "completions: logprobs and maps");
    expect(a["text_offset"] == json::array({0, 1}), "completions: offsets");
    expect(b["text_offset"] == json::array({2, 2}), "completions: a continuation byte starts no character");
    expect(!lp.pending(), "completions: a take starts afresh");
  }
  // One response's usage: the prompt once, every choice's output, the first choice's cached tokens.
  {
    ChoiceFan f(3);
    expect(!f.finish(2, 5, 1, 0), "fan: not the last");
    expect(!f.finish(0, 7, 2, 40), "fan: not the last either");
    expect(f.finish(1, 3, 0, 99), "fan: the last");
    const json u = f.usage(50, true);
    expect(u["prompt_tokens"] == 50 && u["completion_tokens"] == 15 && u["total_tokens"] == 65, "fan: usage");
    expect(u["prompt_tokens_details"]["cached_tokens"] == 40, "fan: the first choice's cached tokens");
    expect(u["completion_tokens_details"]["reasoning_tokens"] == 3, "fan: reasoning summed");
    expect(!f.usage(50, false).contains("completion_tokens_details"), "fan: completions have no reasoning details");
    expect(f.choices.size() == 3 && f.choices[1].is_null(), "fan: a slot a choice");
  }
  if (failures) return 1;
  std::printf("choices: all passed\n");
  return 0;
}
