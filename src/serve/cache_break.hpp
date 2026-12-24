// The log line for a request that reads much of its own conversation's previous prompt again: which of the two causes
// it was, the prompt's text changed before the saved state, or the state was given to another conversation. Without
// it a client that edits its prompt near the start only looks like a slow server, for the answers stay correct: every
// one of 13 recorded turns with a moved developer message read more than 5 % of the prompt again unnoticed. Counts, a
// turn number and a fixed role word only, never text of the prompt.
//
// No Engine and no tokenizer here, so tests/cache_break_tests.cpp checks it without a GPU. Each server owns one
// CacheWatch, by which a request is judged and worded the same on both: main.cpp's scheduler calls it on the engine
// thread, metal_serve.mm's workers while they hold the model.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/session_slots.hpp"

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
  int read_again = 0;  // of those, the ones this request computes again though a saved state could have covered them
  int reused = 0;      // where its prefill starts
  int differs_at = 0;  // the first token that differs; `previous` when none does
  int turn = 0;        // the rendered turn it is in (0: the first), and where that turn starts in the new prompt
  int turn_start = 0;
  int unlogged = 0;    // this conversation's warnings held back since its last line
  bool log = false;    // commit() alone sets it; false after it: nothing was read again, or held back
};

class CacheBreaks {
 public:
  // A line for more than 5 % or 2,000 tokens read again; at most one warning a minute for a conversation.
  static constexpr int kMinTokens = 2000;
  static constexpr double kMinShare = 0.05;
  static constexpr double kQuietSeconds = 60;
  // What is kept, in bytes of storage: 16 MiB, 20 conversations of 200K tokens. The one used longest ago goes first,
  // and its next request is then taken for its first. The client chooses its identifiers and how many it uses, so
  // their storage counts too, and an entry costs kEntryBytes beside its strings and tokens (the map's node, the
  // allocator's headers). So do the map's buckets, which erasing never gives back: 8,872 bytes after 1,024
  // conversations with libstdc++, one pointer each; kBucketBytes is two, as other standard libraries keep. The count
  // bounds the search for the oldest, which runs on the engine thread. The warning timers have a fixed table of their
  // own (24 KB) inside the 16 MiB: they must outlive the prompts, or a conversation dropped during its prefill would
  // warn again a second later.
  static constexpr size_t kMaxConversations = 1024;
  static constexpr size_t kMaxTimers = 1024;
  static constexpr size_t kEntryBytes = 256;
  static constexpr size_t kBucketBytes = 2 * sizeof(void*);
  // A conversation's last warning, by the hash of its key: a key is as long as its client likes, this is not.
  struct Timer {
    size_t key = 0;
    double warned_s = -std::numeric_limits<double>::infinity();  // a free one: over long ago
    int unlogged = 0;  // held back since
  };
  static constexpr size_t kMaxBytes = (size_t{16} << 20) - kMaxTimers * sizeof(Timer);  // the prompts' part

  // `align`: a prompt's saved state sits at the last multiple of it, so the tokens past that are always read again.
  // `turn_end`: the token that ends a rendered turn. `state_at_end`: the server keeps that state at the prompt's very
  // last token instead, so an edit past the last multiple voids it too; the counts stay in multiples.
  CacheBreaks(int align, int turn_end, size_t max_bytes = kMaxBytes, bool state_at_end = false)
      : align_(align), turn_end_(turn_end), state_at_end_(state_at_end), max_bytes_(max_bytes), timers_(kMaxTimers) {}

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
    const auto it = seen_.try_emplace(key).first;
    Seen& s = it->second;
    s.prompt = std::vector<int>(prompt);  // new storage: assigned into the old, a compacted prompt would keep the long one's
    s.window = window;
    s.used = ++clock_;
    held_ -= s.bytes;
    s.bytes = kEntryBytes + it->first.capacity() + s.window.capacity() + s.prompt.capacity() * sizeof(int);
    held_ += s.bytes;
    while (!seen_.empty() && (held_ + seen_.bucket_count() * kBucketBytes > max_bytes_ || seen_.size() > kMaxConversations)) {
      const auto old = std::min_element(seen_.begin(), seen_.end(),
                                        [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
      held_ -= old->second.bytes;
      seen_.erase(old);
    }
  }

  // A request of the conversation starts, `reused` of its tokens from a saved state. `resident`: before it was bound,
  // a session still held the previous prompt up to saved(). What it is about to lose: nothing is read yet, so there is
  // no line and no minute starts before commit().
  CacheBreak check(const std::string& key, const std::string& window, const std::vector<int>& prompt, int reused,
                   bool resident) const {
    CacheBreak b;
    const auto it = seen_.find(key);
    if (it == seen_.end()) return b;
    const Seen& s = it->second;
    // As far as this request could have resumed: at the previous prompt's saved state, and before its own last token,
    // which is always computed. A prompt shorter than the previous one reads no more than its own tokens again.
    const int end = std::min(saved(s.prompt), (static_cast<int>(prompt.size()) - 1) / align_ * align_);
    b.previous = static_cast<int>(s.prompt.size());
    b.reused = reused;
    b.read_again = std::max(0, end - reused);
    if (!large(b.read_again, b.previous)) return b;
    const int same = static_cast<int>(std::mismatch(s.prompt.begin(), s.prompt.end(), prompt.begin(), prompt.end()).first -
                                      s.prompt.begin());
    b.differs_at = same == static_cast<int>(prompt.size()) ? b.previous : same;  // a prompt cut short differs nowhere
    for (int i = 0; i < same; ++i)
      if (prompt[i] == turn_end_) {
        ++b.turn;
        b.turn_start = i + 1;
      }
    // With the state gone, a change counts only when it alone would have cost a line: a last turn rendered again
    // differs in a token or two at the end.
    const int state = state_at_end_ ? std::min(b.previous, static_cast<int>(prompt.size()) - 1) : end;
    if (window != s.window) b.loss = CacheLoss::kCompacted;
    else if (same < state && (resident || large(end - same, b.previous))) b.loss = CacheLoss::kPromptChanged;
    else b.loss = resident ? CacheLoss::kNotResumed : CacheLoss::kEvicted;
    return b;
  }

  // The prefill of the request check() looked at is over, its chunks finished up to token `read_to`: all of the prompt,
  // or less when one failed. Only what they read counts, so a request that failed in its first chunk leaves no line and
  // does not hold back the line of its retry.
  CacheBreak commit(const std::string& key, CacheBreak b, int read_to, double now_s) {
    if (b.loss == CacheLoss::kNone) return b;
    b.read_again = std::clamp(read_to - b.reused, 0, b.read_again);
    if (!large(b.read_again, b.previous)) return {};
    b.log = true;
    if (b.loss == CacheLoss::kCompacted) return b;
    // Its own timer, else the one that warned longest ago. When even that one's minute runs, all of them do: the line
    // is held back uncounted, for no conversation may warn twice in a minute and a log of 1,024 warnings has said it.
    const size_t id = std::hash<std::string>{}(key);
    auto t = std::find_if(timers_.begin(), timers_.end(), [&](const Timer& x) { return x.key == id; });
    const bool own = t != timers_.end();
    if (!own)
      t = std::min_element(timers_.begin(), timers_.end(),
                           [](const Timer& x, const Timer& y) { return x.warned_s < y.warned_s; });
    if (now_s - t->warned_s < kQuietSeconds) {
      t->unlogged += own;
      b.log = false;
      return b;
    }
    b.unlogged = own ? t->unlogged : 0;
    *t = {id, now_s, 0};
    return b;
  }

 private:
  struct Seen {
    std::vector<int> prompt;
    std::string window;
    size_t bytes = 0;  // of storage, as held_ counts it
    long used = 0;
  };
  static bool large(int tokens, int of) { return tokens > kMinTokens || tokens > kMinShare * of; }

  int align_, turn_end_;
  bool state_at_end_;
  size_t max_bytes_, held_ = 0;
  long clock_ = 0;
  std::unordered_map<std::string, Seen> seen_;
  std::vector<Timer> timers_;  // commit() alone reads and writes it; no eviction of seen_ touches it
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

// One request as the line sees it, from its start to the end of its prefill.
struct CacheLook {
  std::string key;        // its conversation within its share scope; empty: not looked at
  Conversation who;       // as the line names it
  bool known = false;     // the conversation has a previous prompt,
  bool resident = false;  // which a session still held when this request started
  CacheBreak lost;
};

// The calls a server makes for the line: start() and bound() as a request gets its session, then read() or failed()
// when its prefill is over. Both return the line to log, or "".
class CacheWatch {
 public:
  // The multiple a saved state is counted at. The CUDA engine keeps its states there. The Metal server keeps one at a
  // prompt's last token (`state_at_end`) and counts by the same multiple, so equal requests give equal numbers on both.
  static constexpr int kSavedStep = 32;

  // `decode`: the text of tokens. `turn_end`: the token that ends a rendered turn.
  CacheWatch(int turn_end, std::function<std::string(const std::vector<int>&)> decode, bool state_at_end = false)
      : breaks_(kSavedStep, turn_end, CacheBreaks::kMaxBytes, state_at_end), decode_(std::move(decode)) {}

  // Before the request's session is bound, for binding it may take the slot that holds the previous prompt.
  // `held(prompt)`: how many of the prompt's tokens a session could still resume. `fork`: a further choice of a
  // request, whose prompt choice 0 has read.
  template <class Held>
  CacheLook start(const Conversation& c, const std::string& session_key, uint64_t share_scope, bool fork, Held held) const {
    CacheLook look;
    // The conversation is the client's thread, else its session key. None for a request that names neither and for one
    // beside the conversation (a compaction).
    if (fork || !c.turn() || (c.id.empty() && session_key.empty())) return look;
    look.key = std::to_string(share_scope) + "/" + (c.id.empty() ? session_key : c.id);
    look.who = c;
    if (c.id.empty()) look.who.id = session_key_name(session_key);
    if (const std::vector<int>* before = breaks_.previous(look.key)) {
      look.known = true;
      look.resident = held(*before) >= breaks_.saved(*before);
    }
    return look;
  }

  // The request starts with `reused` tokens of its prompt from a saved state.
  void bound(CacheLook& look, const std::vector<int>& prompt, int reused) const {
    if (look.known) look.lost = breaks_.check(look.key, look.who.window, prompt, reused, look.resident);
  }

  // The prompt was read to its end: it is what the conversation's next one is compared with.
  std::string read(CacheLook& look, const std::vector<int>& prompt, double now_s = steady_seconds()) {
    const std::string key = look.key, window = look.who.window;
    const std::string line = failed(look, prompt, static_cast<int>(prompt.size()), now_s);
    if (!key.empty()) breaks_.read(key, window, prompt);  // last: it replaces the prompt and may drop the conversation
    return line;
  }

  // The prefill failed with its chunks finished up to token `read_to`. Nothing when the prefill was already over.
  std::string failed(CacheLook& look, const std::vector<int>& prompt, int read_to, double now_s = steady_seconds()) {
    const CacheLook l = std::exchange(look, {});
    const CacheBreak b = breaks_.commit(l.key, l.lost, read_to, now_s);
    if (!b.log) return "";
    // Twelve tokens hold a turn's header and the tag it opens with; turn_role() makes one of six words of them.
    const auto at = prompt.begin() + b.turn_start;
    const std::vector<int> head(at, at + std::min<std::ptrdiff_t>(12, prompt.end() - at));
    return cache_break_line(b, l.who, turn_role(decode_(head)));
  }

 private:
  static double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  CacheBreaks breaks_;
  std::function<std::string(const std::vector<int>&)> decode_;
};

}  // namespace ragon::serve
