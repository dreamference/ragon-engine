// A request's choices (`n`) and logprobs, the parts that need no engine (API §3, BATCHING P4d): the seed of each
// choice, one choice's logprobs in the route's shape, and what the choices of one response share. The Metal serve
// (metal_serve.mm) uses them; the CUDA serve (main.cpp) keeps the same rules inline.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "serve/api.hpp"

namespace ragon::serve {

// Choice i's seed: not seed + i, since a token's seed may depend on the seed plus the history's length, which would
// give one choice the stream of another shifted by a token. A seed of 0 is a random one: every choice draws its own.
inline uint64_t choice_seed(uint64_t seed, int i) {
  return seed == 0 || i == 0 ? seed : seed + uint64_t(i) * 0x9E3779B97F4A7C15ull;
}

// One choice's logprobs in vLLM's shapes. Chat: `content` entries, each with `token` (the token's text), `logprob`,
// `bytes` (its exact bytes, so a client can rebuild a character split across tokens) and the first k entries as
// `top_logprobs`. Completions: `tokens`, `token_logprobs`, `top_logprobs` (one {token: logprob} map a position)
// and `text_offset`, which counts characters (a byte that is not a continuation byte starts one).
class ChoiceLogprobs {
 public:
  ChoiceLogprobs(bool chat, int k, std::function<std::string(int)> bytes)
      : chat_(chat), k_(k), bytes_(std::move(bytes)), got_(fresh()) {}
  // One produced token: entries as top_logprobs() returns them, the chosen token first.
  void add(const std::vector<TokenLogprob>& entries) {
    if (entries.empty()) return;
    if (chat_) {
      json e = entry(entries[0]);
      json top = json::array();
      for (size_t i = 0; i < entries.size() && i < size_t(k_); ++i) top.push_back(entry(entries[i]));
      e["top_logprobs"] = std::move(top);
      got_.push_back(std::move(e));
      return;
    }
    const std::string text = bytes_(entries[0].token);
    json top = json::object();
    for (const TokenLogprob& e : entries) top[bytes_(e.token)] = e.logprob;
    got_["tokens"].push_back(text);
    got_["token_logprobs"].push_back(entries[0].logprob);
    got_["top_logprobs"].push_back(std::move(top));
    got_["text_offset"].push_back(chars_);
    for (const unsigned char c : text) chars_ += (c & 0xC0) != 0x80;
  }
  bool pending() const { return chat_ ? !got_.empty() : !got_["tokens"].empty(); }
  // The choice's `logprobs` from what was added since the last take (a streamed chunk carries only those).
  json take() {
    json out = chat_ ? json{{"content", got_}} : got_;
    got_ = fresh();
    return out;
  }

 private:
  json fresh() const {
    return chat_ ? json::array()
                 : json{{"tokens", json::array()}, {"token_logprobs", json::array()}, {"top_logprobs", json::array()},
                        {"text_offset", json::array()}};
  }
  json entry(const TokenLogprob& e) const {
    const std::string text = bytes_(e.token);
    json bytes = json::array();
    for (const unsigned char c : text) bytes.push_back(int(c));
    return json{{"token", text}, {"logprob", e.logprob}, {"bytes", std::move(bytes)}};
  }
  bool chat_;
  int k_;
  std::function<std::string(int)> bytes_;
  json got_;
  int chars_ = 0;
};

// What the choices of one response share. The usage counts the prompt once and every choice's output; the cached
// tokens are the first choice's (the others start from its prompt). The response is complete when every choice has
// finished; an error answers for every choice (closed), and the rest are cancelled.
struct ChoiceFan {
  explicit ChoiceFan(int n) : left(n), choices(json::array()) {
    for (int i = 0; i < n; ++i) choices.push_back(nullptr);
  }
  // Choice index finished with this usage; true when it was the last one.
  bool finish(int index, int completion_tokens, int reasoning_tokens, int cached) {
    completion += completion_tokens;
    reasoning += reasoning_tokens;
    if (index == 0) this->cached = cached;
    return --left == 0;
  }
  json usage(int prompt_tokens, bool chat) const {
    json u = {{"prompt_tokens", prompt_tokens},
              {"completion_tokens", completion},
              {"total_tokens", prompt_tokens + completion},
              {"prompt_tokens_details", {{"cached_tokens", cached}}}};
    if (chat) u["completion_tokens_details"] = {{"reasoning_tokens", reasoning}};
    return u;
  }
  int left;
  bool closed = false;
  json choices;
  int completion = 0, reasoning = 0, cached = 0;
};

}  // namespace ragon::serve
