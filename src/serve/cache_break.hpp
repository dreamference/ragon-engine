// The log line for a request that reads much of its own conversation's previous prompt again: which of the two causes
// it was, the prompt's text changed before the saved state, or the state was given to another conversation. Without
// it a client that edits its prompt near the start only looks like a slow server, for the answers stay correct: every
// one of 13 recorded turns with a moved developer message read more than 5 % of the prompt again unnoticed. Counts, a turn number and a fixed role word only, never text of the prompt.
//
// No Engine and no tokenizer here, so tests/cache_break_tests.cpp checks it without a GPU; the scheduler (main.cpp)
// owns one CacheBreaks and calls it on the engine thread.
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace ragon::serve {

// What a request says about its conversation (Codex's client_metadata); every field is empty when absent.
struct Conversation {
  std::string id;       // the thread
  std::string window;   // the context window: a new one after each compaction
  std::string kind;     // turn, compaction, prewarm or memory
  std::string surface;  // the Ragon surface the request comes from
  // A request beside the conversation (it summarizes it, or warms it up) is not one of its turns.
  bool turn() const { return kind.empty() || kind == "turn"; }
};

inline Conversation conversation_of(const nlohmann::ordered_json& body) {
  using json = nlohmann::ordered_json;
  Conversation c;
  if (!body.is_object() || !body.contains("client_metadata") || !body["client_metadata"].is_object()) return c;
  const json& flat = body["client_metadata"];
  json blob;
  if (flat.contains("x-codex-turn-metadata") && flat["x-codex-turn-metadata"].is_string())
    blob = json::parse(flat["x-codex-turn-metadata"].get<std::string>(), nullptr, false);
  auto field = [&](const char* key) -> std::string {
    for (const json* o : {static_cast<const json*>(&blob), &flat})
      if (o->is_object() && o->contains(key) && (*o)[key].is_string()) return (*o)[key].get<std::string>();
    return "";
  };
  c.id = field("thread_id");
  c.window = field("window_id");
  c.kind = field("request_kind");
  c.surface = field("ragon_surface");
  return c;
}

// A client's own string as the log may show it: an identifier as it is, anything else (text, a line break) as "?".
inline std::string log_word(std::string_view s) {
  const bool plain = !s.empty() && s.size() <= 80 && std::all_of(s.begin(), s.end(), [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ':' || c == '.';
  });
  return plain ? std::string(s) : "?";
}

// The role of a rendered turn from its first tokens' text: one of six fixed words, whatever the text is. Tool results
// and later developer messages are user turns in the template, told apart by the tag they open with.
inline const char* turn_role(std::string_view head) {
  auto eat = [&](std::string_view prefix) {
    if (head.substr(0, prefix.size()) != prefix) return false;
    head.remove_prefix(prefix.size());
    return true;
  };
  eat("\n");  // the line break after the turn before
  if (!eat("<|im_start|>")) return "other";
  if (eat("system\n")) return "system";
  if (eat("assistant\n")) return "assistant";
  if (!eat("user\n")) return "other";
  return eat("<system-reminder>") ? "developer" : eat("<tool_response>") ? "tool" : "user";
}

enum class CacheLoss {
  kNone,           // nothing worth a line
  kPromptChanged,  // the text differs before the saved state, so the state is of another prompt
  kEvicted,        // the text is the same and no session holds it any more
  kCompacted,      // the client compacted the conversation: a new prompt by design
  kNotResumed,     // the text is the same and a session holds it, but it could not serve (another drafter's window)
};

struct CacheBreak {
  CacheLoss loss = CacheLoss::kNone;
  int previous = 0;    // the previous prompt's tokens
  int read_again = 0;  // of those, the ones this request computes again
  int differs_at = 0;  // the first token that differs; `previous` when none does
  int turn = 0;        // the rendered turn it is in (0: the first), and where that turn starts in the new prompt
  int turn_start = 0;
  int unlogged = 0;    // this conversation's warnings held back since its last line
  bool log = false;    // false: held back
};

class CacheBreaks {
 public:
  // A line for more than 5 % or 2,000 tokens read again; at most one warning a minute for a conversation.
  static constexpr int kMinTokens = 2000;
  static constexpr double kMinShare = 0.05;
  static constexpr double kQuietSeconds = 60;
  // The prompts kept, in tokens of 4 bytes: 16 MB, 20 conversations of 200K. The one used longest ago goes first, and
  // its next request is then taken for its first.
  static constexpr size_t kMaxTokens = size_t{4} << 20;

  // `align`: a prompt's saved state sits at the last multiple of it, so the tokens past that are always read again.
  // `turn_end`: the token that ends a rendered turn.
  CacheBreaks(int align, int turn_end, size_t max_tokens = kMaxTokens)
      : align_(align), turn_end_(turn_end), max_tokens_(max_tokens) {}

  // The conversation's previous prompt, null for its first request.
  const std::vector<int>* previous(const std::string& key) const {
    const auto it = seen_.find(key);
    return it == seen_.end() ? nullptr : &it->second.prompt;
  }
  // The tokens of a prompt its saved state covers.
  int saved(const std::vector<int>& prompt) const { return static_cast<int>(prompt.size()) / align_ * align_; }

  // A prompt was read to its end: what the conversation's next one is compared with. (Not at admission: a request
  // cancelled in its prefill leaves no state at its end to lose.)
  void read(const std::string& key, const std::string& window, const std::vector<int>& prompt) {
    Seen& s = seen_[key];
    held_ += prompt.size();
    held_ -= s.prompt.size();
    s.prompt = prompt;
    s.window = window;
    s.used = ++clock_;
    while (held_ > max_tokens_ && seen_.size() > 1) {
      const auto old = std::min_element(seen_.begin(), seen_.end(),
                                        [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
      held_ -= old->second.prompt.size();
      seen_.erase(old);
    }
  }

  // A request of the conversation starts, `reused` of its tokens from a saved state. `resident`: before it was bound,
  // a session still held the previous prompt up to saved().
  CacheBreak check(const std::string& key, const std::string& window, const std::vector<int>& prompt, int reused,
                   bool resident, double now_s) {
    CacheBreak b;
    const auto it = seen_.find(key);
    if (it == seen_.end()) return b;
    Seen& s = it->second;
    const int end = saved(s.prompt);
    b.previous = static_cast<int>(s.prompt.size());
    b.read_again = std::max(0, end - reused);
    if (!large(b.read_again, b.previous)) return b;
    b.differs_at = static_cast<int>(std::mismatch(s.prompt.begin(), s.prompt.end(), prompt.begin(), prompt.end()).first -
                                    s.prompt.begin());
    for (int i = 0; i < b.differs_at; ++i)
      if (prompt[i] == turn_end_) {
        ++b.turn;
        b.turn_start = i + 1;
      }
    // With the state gone, a change counts only when it alone would have cost a line: a last turn rendered again
    // differs in a token or two at the end.
    if (window != s.window) b.loss = CacheLoss::kCompacted;
    else if (b.differs_at < end && (resident || large(end - b.differs_at, b.previous))) b.loss = CacheLoss::kPromptChanged;
    else b.loss = resident ? CacheLoss::kNotResumed : CacheLoss::kEvicted;
    b.log = b.loss == CacheLoss::kCompacted || !s.warned || now_s - s.warned_s >= kQuietSeconds;
    if (b.loss == CacheLoss::kCompacted) return b;
    if (!b.log) {
      ++s.unlogged;
      return b;
    }
    b.unlogged = s.unlogged;
    s.unlogged = 0;
    s.warned = true;
    s.warned_s = now_s;
    return b;
  }

 private:
  struct Seen {
    std::vector<int> prompt;
    std::string window;
    long used = 0;
    bool warned = false;
    double warned_s = 0;
    int unlogged = 0;
  };
  static bool large(int tokens, int of) { return tokens > kMinTokens || tokens > kMinShare * of; }

  int align_, turn_end_;
  size_t max_tokens_, held_ = 0;
  long clock_ = 0;
  std::unordered_map<std::string, Seen> seen_;
};

// The line itself. `role`: turn_role() of the turn that differs.
inline std::string cache_break_line(const CacheBreak& b, const Conversation& c, const char* role) {
  const char* reason = b.loss == CacheLoss::kPromptChanged ? "prompt_changed"
                       : b.loss == CacheLoss::kEvicted     ? "evicted"
                       : b.loss == CacheLoss::kCompacted   ? "compacted"
                                                           : "not_resumed";
  char counts[160];
  std::snprintf(counts, sizeof counts, " previous=%d read_again=%d share=%.1f%%", b.previous, b.read_again,
                100.0 * b.read_again / std::max(1, b.previous));
  std::string line = std::string(b.loss == CacheLoss::kCompacted ? "INFO" : "WARN") + " prompt cache: reason=" + reason +
                     " conversation=" + log_word(c.id) + " surface=" + log_word(c.surface) + counts;
  if (b.differs_at < b.previous)
    line += " differs_at=" + std::to_string(b.differs_at) + " turn=" + std::to_string(b.turn) + " role=" + role;
  if (b.unlogged > 0) line += " unlogged=" + std::to_string(b.unlogged);
  return line;
}

}  // namespace ragon::serve
