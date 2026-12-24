// The log line for a lost prompt cache (serve/cache_break.hpp): which requests get one, with which reason and position,
// and that no text of a prompt reaches it; host only.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "serve/cache_break.hpp"

namespace {
size_t live_bytes = 0;  // allocated and not freed, in this process
constexpr size_t kHeader = alignof(std::max_align_t);  // holds the block's size in front of it
}  // namespace

void* operator new(size_t n) {
  void* p = std::malloc(n + kHeader);
  if (!p) throw std::bad_alloc();
  *static_cast<size_t*>(p) = n;
  live_bytes += n;
  return static_cast<char*>(p) + kHeader;
}
void operator delete(void* p) noexcept {
  if (!p) return;
  void* block = static_cast<char*>(p) - kHeader;
  live_bytes -= *static_cast<size_t*>(block);
  std::free(block);
}
void operator delete(void* p, size_t) noexcept { operator delete(p); }

namespace {

using ragon::serve::cache_break_line;
using ragon::serve::CacheBreak;
using ragon::serve::CacheBreaks;
using ragon::serve::CacheLoss;
using ragon::serve::CacheLook;
using ragon::serve::CacheWatch;
using ragon::serve::Conversation;
using ragon::serve::conversation_of;
using ragon::serve::log_word;
using ragon::serve::turn_role;
using json = nlohmann::ordered_json;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

// One token a byte, and one for the end of a turn.
constexpr int kEnd = 1000, kAlign = 32;
const std::string kTurnEnd = "<|im_end|>";
std::vector<int> tokens(const std::string& text) {
  std::vector<int> out;
  for (size_t i = 0; i < text.size();)
    if (text.compare(i, kTurnEnd.size(), kTurnEnd) == 0) {
      out.push_back(kEnd);
      i += kTurnEnd.size();
    } else {
      out.push_back(static_cast<unsigned char>(text[i++]));
    }
  return out;
}
std::string turn(const std::string& role, const std::string& text) { return "<|im_start|>" + role + "\n" + text + "<|im_end|>\n"; }
std::string reminder(const std::string& text) { return turn("user", "<system-reminder>\n" + text + "\n</system-reminder>"); }
const std::string kGeneration = "<|im_start|>assistant\n<think>\n";

// The words of the turn a break names, as the server decodes them.
std::string role_at(const CacheBreak& b, const std::vector<int>& prompt) {
  std::string head;
  for (size_t i = b.turn_start; i < prompt.size() && head.size() < 60; ++i) head += prompt[i] == kEnd ? kTurnEnd : std::string(1, char(prompt[i]));
  return turn_role(head);
}

const std::string kSystem = turn("system", "Rules. " + std::string(400, 'r'));
const std::string kUser = turn("user", "SECRET question " + std::string(3000, 'q'));
const std::string kAnswer = turn("assistant", "<think>\nhm\n</think>\n\nanswer");
const std::string kNext = turn("user", "next");

// A request's whole course: compared at its admission, its prefill read to the end.
CacheBreak whole(CacheBreaks& b, const std::string& key, const std::string& window, const std::vector<int>& prompt, int reused,
                 bool resident, double now) {
  return b.commit(key, b.check(key, window, prompt, reused, resident), int(prompt.size()), now);
}

struct Server {
  CacheBreaks breaks{kAlign, kEnd};
  std::vector<int> resident;  // the prompt the one session holds
  double now = 0;
  // Runs a request as the scheduler does: it resumes at the saved state when the prompt still holds it.
  CacheBreak run(const std::string& text, const std::string& window = "t:0", const std::string& key = "t") {
    const std::vector<int> p = tokens(text);
    const std::vector<int>* before = breaks.previous(key);
    CacheBreak b;
    if (before) {
      const bool holds = resident == *before;
      const int saved = breaks.saved(resident);
      const bool resumes = saved < int(p.size()) && int(resident.size()) >= saved && std::equal(resident.begin(), resident.begin() + saved, p.begin());
      b = whole(breaks, key, window, p, resumes ? saved : 0, holds, now);
    }
    breaks.read(key, window, p);
    resident = p;
    return b;
  }
};

void append_only_is_silent() {
  Server s;
  std::string t = kSystem + kUser;
  expect(s.run(t + kGeneration).loss == CacheLoss::kNone, "a conversation's first request");
  for (int i = 0; i < 40; ++i) {  // every distance of the prompt's end from its saved state
    t += turn("assistant", "<think>\n" + std::string(i, 'x')) + (i % 3 ? kNext : reminder("a notice in its place"));
    expect(s.run(t + kGeneration).loss == CacheLoss::kNone, "an appended turn or notice");
  }
  // 255 tokens resume at 224: 12 % read again, and nothing was lost.
  CacheBreaks b(kAlign, kEnd);
  std::vector<int> p(255, 7);
  b.read("k", "", p);
  p.resize(300, 8);
  expect(whole(b, "k", "", p, 224, true, 0).loss == CacheLoss::kNone, "a short prompt's unsaved tail is no loss");
}

void moved_notice_names_the_position() {
  Server s;
  s.run(kSystem + kUser + kGeneration);
  // The server fault this line exists for: a notice joined to the leading system message.
  const std::string moved = turn("system", "Rules. " + std::string(400, 'r') + "\n\nSECRET notice") + kUser + kAnswer + kNext + kGeneration;
  const CacheBreak b = s.run(moved);
  expect(b.loss == CacheLoss::kPromptChanged && b.log, "a changed prompt");
  expect(b.turn == 0 && b.differs_at == int(tokens("<|im_start|>system\nRules. ").size()) + 400, "where it changed");
  expect(b.previous == int(tokens(kSystem + kUser + kGeneration).size()) && b.read_again == b.previous / kAlign * kAlign, "what it cost");
  const std::string line = cache_break_line(b, {"thread-1", "", "", "web"}, role_at(b, tokens(moved)).c_str());
  char share[16];
  std::snprintf(share, sizeof share, "%.1f%%", 100.0 * b.read_again / b.previous);
  expect(line == "WARN prompt cache: reason=prompt_changed conversation=thread-1 surface=web previous=" + std::to_string(b.previous) +
                     " read_again=" + std::to_string(b.read_again) + " share=" + share + " differs_at=" + std::to_string(b.differs_at) +
                     " turn=0 role=system",
         "the line's fields");
  expect(line.find("SECRET") == std::string::npos && line.find("rrr") == std::string::npos, "no text of the prompt");
}

void changed_middle_turn() {
  Server s;
  s.run(kSystem + kUser + kAnswer + reminder("one") + kNext + kGeneration);
  const std::string edited = kSystem + kUser + kAnswer + reminder("two") + kNext + kGeneration;
  const CacheBreak b = s.run(edited);
  expect(b.loss == CacheLoss::kPromptChanged && b.turn == 3, "a small edit that voids the saved state is a changed prompt");
  expect(role_at(b, tokens(edited)) == "developer", "a later developer message by its role");
}

void eviction_has_its_own_reason() {
  Server s;
  s.run(kSystem + kUser + kGeneration);
  s.run(std::string(2000, 'o'), "o:0", "other");  // takes the only session
  const std::string next = kSystem + kUser + kAnswer + kNext + kGeneration;
  const CacheBreak b = s.run(next);
  expect(b.loss == CacheLoss::kEvicted && b.log, "an evicted conversation");
  const std::string line = cache_break_line(b, {"t", "", "", ""}, "user");
  expect(line.find("WARN prompt cache: reason=evicted conversation=t surface=? ") == 0, "its reason");
  expect(line.find("differs_at") == std::string::npos, "nothing differs, so no position");

  CacheBreaks c(kAlign, kEnd);
  c.read("k", "", std::vector<int>(10000, 7));
  std::vector<int> tail(10000, 7);
  tail[9990] = 8;
  expect(whole(c, "k", "", tail, 0, false, 0).loss == CacheLoss::kEvicted, "evicted, though the last turn is rendered anew");
  tail[100] = 8;
  expect(whole(c, "k", "", tail, 0, false, 100).loss == CacheLoss::kPromptChanged, "evicted and changed near the start: the change");
  expect(whole(c, "k", "", std::vector<int>(10001, 7), 7000, true, 200).loss == CacheLoss::kNotResumed, "held, but of no use");
}

void compaction_is_no_warning() {
  Server s;
  s.run(kSystem + kUser + kGeneration, "t:0");
  const CacheBreak b = s.run(kSystem + turn("user", "summary") + kGeneration, "t:1");
  expect(b.loss == CacheLoss::kCompacted && b.log, "a compacted conversation");
  expect(cache_break_line(b, {"t", "", "", ""}, "user").find("INFO prompt cache: reason=compacted ") == 0, "at info");
  expect(s.run(kSystem + turn("user", "summary") + kAnswer + kNext + kGeneration, "t:1").loss == CacheLoss::kNone, "and then goes on");
}

void thresholds() {
  CacheBreaks b(kAlign, kEnd);
  const std::vector<int> p(64000, 7);
  std::vector<int> q = p;
  q.push_back(8);
  b.read("k", "", p);
  expect(whole(b, "k", "", q, 62000, true, 0).loss == CacheLoss::kNone, "2,000 tokens and 3 %");
  expect(whole(b, "k", "", q, 61999, true, 0).loss != CacheLoss::kNone, "2,001 tokens");
  CacheBreaks c(kAlign, kEnd);
  c.read("k", "", std::vector<int>(3200, 7));
  expect(whole(c, "k", "", q, 3040, true, 0).loss == CacheLoss::kNone, "5 %");
  expect(whole(c, "k", "", q, 3039, true, 0).loss != CacheLoss::kNone, "more than 5 %");
}

void one_warning_a_minute() {
  CacheBreaks b(kAlign, kEnd);
  const std::vector<int> p(10000, 7), q(10000, 8);
  b.read("k", "", p);
  b.read("other", "", p);
  expect(whole(b, "k", "", q, 0, true, 100).log, "the first");
  expect(!whole(b, "k", "", q, 0, true, 130).log && !whole(b, "k", "", q, 0, true, 159).log, "held back");
  expect(whole(b, "other", "", q, 0, true, 130).log, "another conversation has its own");
  const CacheBreak later = whole(b, "k", "", q, 0, true, 160);
  expect(later.log && later.unlogged == 2, "the next one counts them");
  expect(cache_break_line(later, {}, "user").find(" unlogged=2") != std::string::npos, "in its line");
}

void a_short_prompt_reads_only_itself_again() {
  // 1,024 tokens before, 32 now: 32 are computed, whatever is lost of the 1,024.
  CacheBreaks b(kAlign, kEnd);
  b.read("k", "w:0", std::vector<int>(1024, 7));
  for (const bool resident : {true, false}) {
    const CacheBreak c = whole(b, "k", "w:0", std::vector<int>(32, 8), 0, resident, 0);
    expect(c.loss == CacheLoss::kNone && c.read_again == 0, "a replacement of 32 tokens");
  }
  expect(whole(b, "k", "w:0", std::vector<int>(64, 7), 0, true, 0).loss == CacheLoss::kNone, "a retry cut to 64 tokens");
  expect(whole(b, "k", "w:1", std::vector<int>(48, 8), 0, true, 0).loss == CacheLoss::kNone, "a small prompt after a compaction");

  // A larger one counts its own tokens up to the last state it could resume at: 500 of 10,000 is no line, 2,048 is.
  CacheBreaks c(kAlign, kEnd);
  c.read("k", "w:0", std::vector<int>(10000, 7));
  expect(whole(c, "k", "w:1", std::vector<int>(500, 8), 0, true, 0).loss == CacheLoss::kNone, "500 tokens after a compaction, 5 %");
  const CacheBreak compacted = whole(c, "k", "w:1", std::vector<int>(2060, 8), 0, true, 0);
  expect(compacted.loss == CacheLoss::kCompacted && compacted.read_again == 2048, "2,060 tokens after a compaction");
  const CacheBreak changed = whole(c, "k", "w:0", std::vector<int>(2060, 8), 1024, true, 0);
  expect(changed.loss == CacheLoss::kPromptChanged && changed.read_again == 1024, "what it resumed is not read again");
  // The same prompt again: its last token is computed, so it cannot resume at its own end.
  CacheBreaks d(kAlign, kEnd);
  d.read("k", "", std::vector<int>(64, 7));
  expect(whole(d, "k", "", std::vector<int>(64, 7), 32, true, 0).loss == CacheLoss::kNone, "an exact retry");

  // An edit past the last multiple of kAlign: the state there could have served; one kept at the prompt's end could not.
  for (const bool at_end : {false, true}) {
    CacheBreaks e(kAlign, kEnd, CacheBreaks::kMaxBytes, at_end);
    std::vector<int> p(1039, 7);
    e.read("k", "", p);
    p[1036] = 8;
    expect(whole(e, "k", "", p, 0, true, 0).loss == (at_end ? CacheLoss::kPromptChanged : CacheLoss::kNotResumed), "an edit in the last tokens");
    e.read("k", "", std::vector<int>(1039, 7));
    expect(whole(e, "k", "", std::vector<int>(1100, 7), 0, true, 100).loss == CacheLoss::kNotResumed, "the same text, held");
  }

  // Cut short with nothing different: no change of the prompt, and no position.
  const CacheBreak gone = whole(c, "k", "w:0", std::vector<int>(5000, 7), 0, false, 100);
  expect(gone.loss == CacheLoss::kEvicted && gone.read_again == 4992, "a prompt cut short, evicted");
  expect(cache_break_line(gone, {}, "user").find("differs_at") == std::string::npos, "it differs nowhere");
}

// A line is for tokens that were read: the scheduler commits at the end of the prefill, or where a chunk failed.
void a_failed_prefill_counts_what_it_read() {
  const std::vector<int> before(4097, 7), edited(4097, 8);
  CacheBreaks b(kAlign, kEnd);
  b.read("k", "", before);
  const CacheBreak planned = b.check("k", "", edited, 0, true);
  expect(planned.loss == CacheLoss::kPromptChanged && planned.read_again == 4096 && !planned.log, "no line at admission");
  expect(!b.commit("k", planned, 0, 0).log, "the first chunk failed: nothing was read");
  expect(!b.commit("k", planned, 192, 0).log, "192 tokens were read, under 5 %");
  const CacheBreak retry = whole(b, "k", "", edited, 0, true, 1);
  expect(retry.log && retry.read_again == 4096 && retry.unlogged == 0, "the retry a second later has its line");
  expect(!whole(b, "k", "", edited, 0, true, 2).log, "and starts the minute");

  CacheBreaks c(kAlign, kEnd);
  c.read("k", "", before);
  const CacheBreak part = c.commit("k", c.check("k", "", edited, 1024, true), 3072, 0);
  expect(part.log && part.read_again == 2048, "a later chunk failed: those before it, after what was resumed");
  expect(!whole(c, "k", "", edited, 0, true, 1).log, "they start the minute");

  // Two requests of one conversation at once, each compared before the other's line.
  CacheBreaks d(kAlign, kEnd);
  d.read("k", "", before);
  const CacheBreak one = d.check("k", "", edited, 0, true), two = d.check("k", "", edited, 0, true);
  expect(d.commit("k", one, 4097, 0).log && !d.commit("k", two, 4097, 1).log, "one line for both");
  // The conversation was dropped while the prefill ran.
  CacheBreaks e(kAlign, kEnd, 5000 * sizeof(int));
  e.read("k", "", before);
  const CacheBreak late = e.check("k", "", edited, 0, true);
  e.read("other", "", before);
  expect(!e.previous("k") && e.commit("k", late, 4097, 0).log, "its line does not need the conversation any more");
}

// The minute belongs to the conversation, not to its stored prompt: other conversations may push that out while the
// prefill runs, between check() and commit().
void the_minute_outlives_the_prompt() {
  const std::vector<int> before(4097, 7), edited(4097, 8), again(4097, 9), small(32, 5);
  for (const bool dropped : {false, true}) {
    CacheBreaks b(kAlign, kEnd);
    auto crowd = [&] {
      for (int i = 0; i < 1024; ++i) b.read(std::to_string(i), "", small);
    };
    b.read("k", "", before);
    const CacheBreak pending = b.check("k", "", edited, 0, true);
    if (dropped) crowd();
    expect(!b.previous("k") == dropped, "1,024 others drop it, none do not");
    expect(b.commit("k", pending, 4097, 10).log, "the first edit has its line either way");
    b.read("k", "", edited);
    expect(!whole(b, "k", "", again, 0, true, 11).log, "an edit a second later is held back");
    b.read("k", "", again);
    if (dropped) crowd(), b.read("k", "", again);  // out and in again, after the warning too
    expect(!whole(b, "k", "", edited, 0, true, 69).log, "and one at the minute's end");
    const CacheBreak later = whole(b, "k", "", edited, 0, true, 70);
    expect(later.log && later.unlogged == 2, "the next line counts both");
  }
}

// The table of timers is fixed. Full of running minutes it holds a further conversation back, and never forgets one.
void more_warnings_than_timers() {
  constexpr int kTimers = 1024;
  CacheBreaks b(kAlign, kEnd);
  const std::vector<int> p(64, 7), q(64, 8);
  auto edit = [&](int i, double now) {
    const std::string key = std::to_string(i);
    b.read(key, "", p);
    return whole(b, key, "", q, 0, true, now);
  };
  int lines = 0;
  for (int i = 0; i < kTimers; ++i) lines += edit(i, i < kTimers / 2 ? 0 : 30).log;
  expect(lines == kTimers, "a line for each of 1,024 conversations");
  expect(!edit(kTimers, 31).log, "none for one more in the same minute");
  expect(!edit(0, 32).log, "and the first is still held back");
  expect(edit(kTimers, 60).log, "a minute that is over makes room");
  expect(!edit(kTimers, 61).log && !edit(kTimers - 1, 61).log, "running ones stay");
}

void memory_is_bounded() {
  constexpr size_t kEntry = CacheBreaks::kEntryBytes, kToken = sizeof(int);
  CacheBreaks b(kAlign, kEnd, 1000 * kToken + 3 * kEntry);
  b.read("a", "", std::vector<int>(400, 1));
  b.read("b", "", std::vector<int>(400, 1));
  b.read("a", "", std::vector<int>(500, 1));
  b.read("c", "", std::vector<int>(400, 1));
  expect(b.previous("a") && !b.previous("b") && b.previous("c"), "the conversation used longest ago goes first");
}

// The storage itself, counted by the allocator (operator new above), against the 16 MB of the default.
void storage_is_bounded() {
  constexpr size_t kLimit = size_t{16} << 20;
  size_t most = 0;
  auto run = [&](const char* what, auto&& fill) {
    const size_t before = live_bytes;
    CacheBreaks b(kAlign, kEnd);
    most = 0;
    fill(b, [&] { most = std::max(most, live_bytes - before); });
    if (most > kLimit) std::printf("%s: %zu bytes held\n", what, most);
    expect(most <= kLimit, what);
  };
  const std::vector<int> grown(200000, 1), shrunk(100, 1);
  run("conversations that grew and were compacted", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 100; ++i) {
      const std::string key = "thread-" + std::to_string(i);
      b.read(key, "w:0", grown);
      b.read(key, "w:1", shrunk);
      look();
    }
    expect(b.previous("thread-0") && b.previous("thread-99"), "all hundred small prompts are kept");
  });
  run("a warning for each of very many", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 20000; ++i) {
      const std::string key = "thread-" + std::to_string(i);
      b.read(key, "", shrunk);
      whole(b, key, "", std::vector<int>(100, 2), 0, true, i);
      b.read(key, "", i < 19900 ? shrunk : grown);
      look();
    }
  });
  run("long thread names", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 100; ++i) {
      b.read(std::string(1 << 20, 'k') + std::to_string(i), "", shrunk);
      look();
    }
  });
  run("long window names", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 100; ++i) {
      b.read(std::to_string(i), std::string(1 << 20, 'w'), shrunk);
      b.read(std::to_string(i), "w", shrunk);
      look();
    }
  });
  run("one name past the whole limit", [&](CacheBreaks& b, auto&& look) {
    b.read(std::string(kLimit + 1, 'k'), "", shrunk);
    look();
  });
  run("very many conversations", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 200000; ++i) b.read(std::to_string(i), "", {1});
    look();
    expect(!b.previous("0") && b.previous("199999") && b.previous("199500"), "the newest are kept");
  });
  // The table keeps the buckets of 1,024 conversations when long prompts take their place, up to the last bytes of the prompts' part.
  std::vector<std::string> keys;
  for (int i = 0; i < 1045; ++i) keys.push_back(std::to_string(i));
  const size_t entry = CacheBreaks::kEntryBytes + 2 * std::string().capacity();
  const std::vector<int> last((CacheBreaks::kMaxBytes - 21 * entry - 20 * grown.size() * sizeof(int)) / sizeof(int), 1);
  run("long prompts after many short ones", [&](CacheBreaks& b, auto&& look) {
    for (int i = 0; i < 1024; ++i) b.read(keys[i], "", shrunk);
    for (int i = 1024; i < 1044; ++i) b.read(keys[i], "", grown);
    b.read(keys[1044], "", last);
    look();
    std::printf("long prompts after many short ones: %zu of %zu bytes held\n", most, kLimit);
    expect(b.previous(keys[1044]) && b.previous(keys[1026]), "and it still holds nearly all of them");
  });
}

void what_the_client_says() {
  const json body = json::parse(R"({"client_metadata":{"thread_id":"flat","ragon_surface":"web",
    "x-codex-turn-metadata":"{\"thread_id\":\"th\",\"window_id\":\"th:2\",\"request_kind\":\"compaction\"}"}})");
  const Conversation c = conversation_of(body);
  expect(c.id == "th" && c.window == "th:2" && c.kind == "compaction" && c.surface == "web" && !c.turn(), "Codex's metadata");
  expect(conversation_of(json::parse(R"({"client_metadata":{"thread_id":"t","x-codex-turn-metadata":"{no"}})")).id == "t", "a broken blob");
  expect(conversation_of(json::parse(R"({"client_metadata":{"thread_id":3}})")).id.empty(), "an id that is no string");
  expect(conversation_of(json::parse(R"({"client_metadata":"x"})")).turn() && conversation_of(json()).id.empty(), "none");
  expect(log_word("0199-ab_c:1.2") == "0199-ab_c:1.2" && log_word("two words") == "?" && log_word("a\nWARN") == "?" &&
             log_word("") == "?" && log_word(std::string(81, 'a')) == "?",
         "only an identifier is printed");
  for (const auto& [head, role] : std::vector<std::pair<std::string, std::string>>{
           {"<|im_start|>system\nx", "system"}, {"\n<|im_start|>user\nsecret", "user"}, {"\n<|im_start|>assistant\n<think>", "assistant"},
           {"\n<|im_start|>user\n<tool_response>\nx", "tool"}, {"\n<|im_start|>user\n<system-reminder>\nx", "developer"},
           {"<|im_start|>secret\n", "other"}, {"secret", "other"}, {"", "other"}})
    expect(turn_role(head) == role, role.c_str());
}

// The calls both servers make (CacheWatch), from a request's start to the end of its prefill.
void what_a_server_calls() {
  const std::vector<int> first = tokens(kSystem + kUser + kGeneration), other = tokens(turn("system", "Other. " + std::string(400, 'r')) + kUser + kGeneration);
  // One token a byte here, so the server's answer stands for the twelve tokens it is asked to decode.
  const auto text = [&](const std::vector<int>& head) {
    return head == std::vector<int>(other.begin(), other.begin() + 12) ? "<|im_start|>system\n" : "";
  };
  int asked = 0;
  const auto holds = [&](int n) { return [&asked, n](const std::vector<int>&) { return ++asked, n; }; };
  const auto run = [](CacheWatch& w, CacheLook look, const std::vector<int>& prompt, int reused, double now) {
    w.bound(look, prompt, reused);
    return w.read(look, prompt, now);
  };
  const Conversation c{"thread-1", "w:0", "turn", "web"};
  CacheWatch w(kEnd, text);
  expect(run(w, w.start(c, "key", 0, false, holds(0)), first, 0, 0).empty() && asked == 0, "a first request asks for nothing");

  // Not its turns: a compaction, a further choice, a request without a name. They leave its prompt as it was.
  const Conversation compaction{"thread-1", "w:0", "compaction", "web"};
  expect(run(w, w.start(compaction, "key", 0, false, holds(0)), other, 0, 1).empty(), "a compaction request");
  expect(run(w, w.start(c, "key", 0, true, holds(0)), other, 0, 1).empty(), "a further choice");
  expect(run(w, w.start({}, "", 0, false, holds(0)), other, 0, 1).empty(), "a request without a name");
  expect(run(w, w.start(c, "key", 7, false, holds(0)), other, 0, 1).empty() && asked == 0, "another share scope");

  // A prefill that failed at once: no line, and the retry's own is not held back.
  CacheLook look = w.start(c, "key", 0, false, holds(int(first.size())));
  w.bound(look, other, 0);
  expect(w.failed(look, other, 0, 2).empty(), "nothing was read");
  look = w.start(c, "key", 0, false, holds(int(first.size())));
  w.bound(look, other, 0);
  const std::string line = w.read(look, other, 3);
  expect(line.find("WARN prompt cache: reason=prompt_changed conversation=thread-1 surface=web previous=" + std::to_string(first.size()) + " ") == 0, "a changed prompt");
  expect(line.ends_with(" turn=0 role=system"), "the turn's role, from its text");
  expect(w.failed(look, other, int(other.size()), 100).empty(), "a request that fails after its prefill says nothing more");

  // Held up to its last saved state, or not: the reason. Without a thread the conversation is the session key.
  for (const bool held : {true, false}) {
    CacheWatch v(kEnd, text);
    run(v, v.start({}, "\x1fthread:t2", 0, false, holds(0)), first, 0, 0);
    const int saved = int(first.size()) / CacheWatch::kSavedStep * CacheWatch::kSavedStep;
    const std::string l = run(v, v.start({}, "\x1fthread:t2", 0, false, holds(held ? saved : saved - 1)), first, 0, 1);
    expect(l.find(std::string("WARN prompt cache: reason=") + (held ? "not_resumed" : "evicted") + " conversation=t2 surface=? ") == 0, "the reason, and the key's name");
  }
}

}  // namespace

int main() {
  append_only_is_silent();
  moved_notice_names_the_position();
  changed_middle_turn();
  eviction_has_its_own_reason();
  compaction_is_no_warning();
  thresholds();
  one_warning_a_minute();
  a_short_prompt_reads_only_itself_again();
  a_failed_prefill_counts_what_it_read();
  the_minute_outlives_the_prompt();
  more_warnings_than_timers();
  memory_is_bounded();
  storage_is_bounded();
  what_the_client_says();
  what_a_server_calls();
  if (failures) return 1;
  std::puts("cache break: ok");
  return 0;
}
