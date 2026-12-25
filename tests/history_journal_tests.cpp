// GET /histories (serve/history_journal.hpp) without a GPU: a stand-in for the engine's slots with the engine's own rules
// (core/history_key.hpp, core/prefill_stop.hpp, core/session_slots.hpp) and the scheduler's order of calls.
#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "core/history_key.hpp"
#include "core/prefill_stop.hpp"
#include "core/session_slots.hpp"
#include "serve/history_journal.hpp"

namespace {

using ragon::serve::HistoryJournal;
using json = nlohmann::json;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

// A key as the primary's door makes them: 64 hex digits.
std::string hex_key(int i) {
  char out[65];
  std::snprintf(out, sizeof out, "%064x", i + 1);
  return out;
}

using ragon::BindView;
using ragon::bound_session;

struct Session {
  std::vector<int> history;
  size_t prompt_len = 0;
  int turn_start = 0;
  bool owned = false, stopped = false;
  std::string key, history_key;
  long used = 0;
};

constexpr int kChunk = 100, kSystem = 50;

// Conversation `who`'s prompt of `n` tokens; every conversation starts with the same system message of kSystem tokens.
std::vector<int> talk(int who, int n) {
  std::vector<int> p(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) p[static_cast<size_t>(i)] = i < kSystem ? i : 1000 * (who + 1) + i;
  return p;
}

// Where a request's way ends.
enum class End {
  kAnswered,
  kBeforeBind,    // refused before Engine::activate_session: a context overflow, an adapter's upload
  kBeforePrompt,  // bound, then refused or put back in the queue: Engine::begin_prefill or fork_session throws
  kAtChunk,       // a later chunk fails, after `chunks` were read (0: the first)
  kInDecode,      // a failed decode step: Engine::reset_session
};

// The engine's slots and the scheduler's order of calls (src/serve/main.cpp: start, start_fork, free_slot), with the
// engine's own rules: which session a prompt continues, whose conversation a history is, what a stopped prefill leaves.
struct StandIn {
  std::vector<Session> slots;
  HistoryJournal& journal;
  long clock = 0;

  StandIn(int n, HistoryJournal& j) : slots(static_cast<size_t>(n)), journal(j) {}

  Session& at(int i) { return slots[static_cast<size_t>(i)]; }
  void follow(int i, const std::string& named = {}, bool linked = false) {  // Scheduler::follow
    journal.held(i, at(i).history_key, named, linked);
  }
  int match(const std::vector<int>& prompt, const std::string& key) const {  // Engine::match_session
    std::vector<BindView> views;
    std::vector<int> index;
    for (size_t i = 0; i < slots.size(); ++i) {
      const Session& s = slots[i];
      if (!ragon::holds_prompt(s)) continue;
      views.push_back({&s.history, s.turn_start, !key.empty() && s.key == key});
      index.push_back(static_cast<int>(i));
    }
    const int b = bound_session(prompt, views);
    return b < 0 ? -1 : index[static_cast<size_t>(b)];
  }
  int free_slot() const {  // a free one, else the least recently used
    int best = -1;
    for (size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].owned) return static_cast<int>(i);
      if (best < 0 || slots[i].used < slots[static_cast<size_t>(best)].used) best = static_cast<int>(i);
    }
    return best;
  }
  void leave(int i) {  // Scheduler::free_slot
    follow(i);
    at(i).used = ++clock;
  }
  void stop(int i, const std::vector<int>& prompt) {  // Engine::stop_prefill
    Session& s = at(i);
    ragon::stop_prefill_session(s, prompt, [&](size_t held) { ragon::cut_history(s, held); });
  }
  void bind(int i, const std::string& key, bool fresh) {  // Engine::activate_session
    Session& s = at(i);
    s.stopped = false;
    if (fresh) {
      s.owned = true;
      s.key = key;
    } else if (!key.empty()) {
      s.key = key;
    }
  }
  // One request on the slot the scheduler gives it, which is returned.
  int ask(const std::vector<int>& prompt, const std::string& key, bool linked = true, End end = End::kAnswered,
          int chunks = 0) {
    const int m = match(prompt, key);
    const int i = m >= 0 ? m : free_slot();
    Session& s = at(i);
    if (end != End::kBeforeBind) {
      bind(i, key, m < 0);
      if (end == End::kBeforePrompt) {
        stop(i, prompt);
      } else {
        size_t reuse = 0;
        while (reuse < s.history.size() && reuse < prompt.size() && s.history[reuse] == prompt[reuse]) ++reuse;
        ragon::take_history(s);  // Engine::begin_prefill
        ragon::cut_history(s, reuse);
        follow(i, key, linked);
        for (int c = 0; s.history.size() < prompt.size() && !(end == End::kAtChunk && c == chunks); ++c) {
          const size_t next = std::min(prompt.size(), s.history.size() + kChunk);
          s.history.assign(prompt.begin(), prompt.begin() + static_cast<long>(next));
        }
        if (end == End::kAtChunk) {
          stop(i, prompt);
        } else if (end == End::kInDecode) {
          ragon::forget_history(s);
          s.prompt_len = 0;
          s.turn_start = 0;
        } else {
          s.prompt_len = prompt.size();
          s.turn_start = static_cast<int>(prompt.size());
        }
      }
    }
    leave(i);
    return i;
  }
  // Conversation `who` under its own key.
  int ask(int who, bool linked = true) { return ask(talk(who, 500), hex_key(who), linked); }
  // A session of its own for `key`, forked from slot `from`: a sub-agent. Engine::fork_session succeeds.
  int fork(int from, const std::string& key, bool linked = true) {
    const int i = free_slot();
    bind(i, key, true);
    ragon::take_history(at(i));
    at(i).history = at(from).history;
    at(i).prompt_len = at(from).prompt_len;
    at(i).turn_start = at(from).turn_start;
    follow(i, key, linked);
    leave(i);
    return i;
  }
  void evict(int i) {  // Engine::kv_evict, for an idle session or the last of the requests that wait for a page
    Session& s = at(i);
    ragon::forget_history(s);
    s.prompt_len = 0;
    s.owned = false;
    s.key.clear();
    follow(i);
  }
};

std::vector<std::string> keys_of(const json& j) {
  std::vector<std::string> out;
  for (const auto& row : j["dropped"]) out.push_back(row[1].get<std::string>());
  return out;
}

// The number of row `i`, -1 when there is none.
long number_at(const json& j, size_t i) { return i < j["dropped"].size() ? j["dropped"][i][0].get<long>() : -1; }

int count(const std::vector<std::string>& v, const std::string& k) {
  int n = 0;
  for (const auto& x : v) n += x == k;
  return n;
}

json rows(const HistoryJournal& journal) { return journal.render()["dropped"]; }
long last(const HistoryJournal& journal) { return journal.render()["last"].get<long>(); }

// What the node's reader accepts (a node's report to its primary): its last seen number `after` in [first - 1, last].
bool reader_reads_on(const json& j, long after) {
  return j["first"].get<long>() - 1 <= after && after <= j["last"].get<long>();
}

// The issue's first case: all slots hold keyed sessions, one more starts: the evicted key is listed once.
void a_full_table_lists_the_evicted_key_once() {
  HistoryJournal journal;
  StandIn eng(3, journal);
  const json empty = journal.render();
  expect(empty["first"] == 1 && empty["last"] == 0 && empty["dropped"].empty(), "a new journal is empty: 1, 0");
  for (int i = 0; i < 3; ++i) eng.ask(i);
  expect(journal.render()["dropped"].empty(), "nothing is dropped while every session has a slot");
  eng.ask(3);  // takes the least recently used slot: hex_key(0)'s
  eng.ask(1);  // a continuation changes nothing
  const json j = journal.render();
  const auto keys = keys_of(j);
  expect(keys.size() == 1 && count(keys, hex_key(0)) == 1, "the evicted key is listed once");
  expect(number_at(j, 0) == 1 && j["first"] == 1 && j["last"] == 1, "the drop is number 1");
  expect(j["boot"].is_string() && !j["boot"].get<std::string>().empty(), "the answer names its boot");
}

// The issue's second case: the evicted key used again leaves the list, and `first` stays.
void a_key_bound_again_leaves_the_list() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  eng.ask(0);
  eng.ask(1);
  eng.ask(2);  // drops 0 (number 1)
  eng.ask(0);  // drops 1 (number 2) and binds 0 again
  const json j = journal.render();
  const auto keys = keys_of(j);
  expect(count(keys, hex_key(0)) == 0, "a key bound again is off the list");
  expect(keys.size() == 1 && count(keys, hex_key(1)) == 1 && number_at(j, 0) == 2, "the other drop stays");
  expect(j["first"] == 1 && j["last"] == 2, "first stays where the bound left it; numbers rise");
  expect(reader_reads_on(j, 0), "a reader that saw nothing yet still reads on: nothing it needs was lost");
}

// The issue's third case: a restart gives a new boot and starts the numbers again.
void a_restart_has_a_new_boot() {
  std::set<std::string> boots;
  for (int i = 0; i < 8; ++i) {
    HistoryJournal journal;
    StandIn eng(1, journal);
    eng.ask(0);
    eng.ask(1);
    boots.insert(journal.render()["boot"].get<std::string>());
  }
  expect(boots.size() == 8, "each start has its own boot");
  HistoryJournal fresh;
  const json j = fresh.render();
  expect(j["first"] == 1 && j["last"] == 0 && j["dropped"].empty(), "after a restart nothing is listed");
}

// The list is bounded (kBound); `first` is one past the highest number that left by the bound: a reader behind it
// starts over.
void the_list_is_bounded() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  const int drops = static_cast<int>(HistoryJournal::kBound) + 5;
  for (int i = 0; i <= drops; ++i) eng.ask(i);  // each one drops the one before
  const json j = journal.render();
  expect(HistoryJournal::kBound == 4096, "the bound is 4096 entries");
  expect(j["dropped"].size() == HistoryJournal::kBound, "at most kBound drops are listed");
  expect(j["last"] == drops && j["first"] == 6, "the oldest five left");
  expect(number_at(j, 0) == 6 && number_at(j, j["dropped"].size() - 1) == drops, "oldest first, rising numbers");
  expect(count(keys_of(j), hex_key(0)) == 0 && count(keys_of(j), hex_key(drops - 1)) == 1, "the newest stay");
  expect(!reader_reads_on(j, 4) && reader_reads_on(j, 5), "a reader behind first starts over");
}

// Sub-agents share their parent's key on several slots: it is dropped when the last of them goes, once.
void a_shared_key_goes_with_its_last_slot() {
  HistoryJournal journal;
  StandIn eng(4, journal);
  const int a = eng.ask(7);
  const int b = eng.fork(a, hex_key(7));
  eng.fork(a, hex_key(7));  // slot 2
  eng.evict(a);
  eng.evict(b);
  expect(journal.render()["dropped"].empty(), "a shared key is not dropped while a slot still holds it");
  eng.ask(1);  // slots 0, 1 and 3 are free
  eng.ask(2);
  eng.ask(3);
  eng.ask(4);  // the table is full: the least recently used is slot 2, the last with the parent's key
  expect(rows(journal) == json::array({{1, hex_key(7)}}), "dropped with its last slot, once");
}

// A local client of the node with a key of 64 hex digits is never named, counted or numbered.
void a_local_look_alike_key_is_not_reported() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  eng.ask(40, false);
  eng.ask(41);
  eng.ask(42);  // takes the local session's slot
  expect(rows(journal).empty() && last(journal) == 0, "a local session that another takes over has no number");
  eng.ask(43);  // takes the slot of 41
  expect(rows(journal) == json::array({{1, hex_key(41)}}), "the primary's drop is number 1");
  const int l = eng.ask(44, false);  // drops 42
  eng.evict(l);
  expect(rows(journal) == json::array({{1, hex_key(41)}, {2, hex_key(42)}}) && last(journal) == 2,
         "a local session that the page pool takes has no number");
  eng.ask(41, false);  // a local look-alike of the dropped key
  expect(rows(journal)[0] == json::array({1, hex_key(41)}), "a local request takes no drop of the primary off the list");
  // A local request that continues a slot under the primary's key changes nothing about it.
  const int s = eng.ask(45);
  expect(eng.ask(talk(45, 600), hex_key(45), false) == s, "it continues the slot");
  eng.evict(s);
  expect(count(keys_of(journal.render()), hex_key(45)) == 1, "a linked slot stays linked, whoever continues it");
}

// A slot that a local client holds under one of the primary's keys, then the primary's own request on it: the primary
// named the key itself, so the earlier drop leaves the list, and the next drop is reported.
void the_primary_takes_over_a_look_alike_slot() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(50);
  eng.ask(51);         // drops 50 (number 1)
  eng.ask(50, false);  // the local look-alike, which drops 51: 50 stays listed
  expect(rows(journal) == json::array({{1, hex_key(50)}, {2, hex_key(51)}}), "the look-alike leaves the drop listed");
  eng.ask(50);  // the primary's request continues that slot
  expect(rows(journal) == json::array({{2, hex_key(51)}}), "the primary's request takes its key off the list");
  eng.evict(0);
  expect(rows(journal) == json::array({{2, hex_key(51)}, {3, hex_key(50)}}), "and its next drop is reported");
}

// The primary's request without a key continues a local client's conversation (their prompts start alike): it named no
// key, so the client's key stays the client's.
void a_keyless_primary_never_names_a_local_client() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(40, false);
  expect(eng.ask(talk(40, 600), std::string(), true) == 0 && eng.at(0).key == hex_key(40), "it continues the client's slot");
  eng.evict(0);
  expect(rows(journal).empty() && last(journal) == 0, "the client's key is not named, counted or numbered");
  // The same on a slot of the primary: its own key stays journaled.
  eng.ask(41);
  eng.ask(talk(41, 600), std::string(), true);
  eng.evict(0);
  expect(rows(journal) == json::array({{1, hex_key(41)}}), "the primary's own key is still reported");
}

// A conversation of the primary without a key has nothing to name when it goes.
void a_keyless_conversation_is_not_numbered() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(talk(1, 500), std::string(), true);
  eng.ask(2);
  expect(rows(journal).empty() && last(journal) == 0, "another conversation took its slot");
  eng.ask(talk(3, 500), std::string(), true);  // drops 2
  eng.evict(0);
  expect(rows(journal) == json::array({{1, hex_key(2)}}) && last(journal) == 1, "the page pool took its pages");
}

// An eviction for pages, and a continuation under another key: the prefix decides, the session goes on under the new key.
void evictions_and_rekeyed_slots() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  const int a = eng.ask(0);
  const int b = eng.ask(1);
  eng.evict(a);
  expect(eng.ask(talk(1, 600), hex_key(2)) == b, "the longer prompt continues the slot under its own key");
  expect(rows(journal) == json::array({{1, hex_key(0)}, {2, hex_key(1)}}), "both old keys are dropped, the new one is held");
}

// A request refused before it was bound to its slot: what the slot holds is still held.
void a_request_refused_before_its_slot_drops_nothing() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(0);
  eng.ask(talk(1, 500), hex_key(1), true, End::kBeforeBind);
  eng.ask(talk(2, 500), std::string(), false, End::kBeforeBind);
  expect(eng.at(0).history.size() == 500, "the engine holds all of it");
  expect(rows(journal).empty() && last(journal) == 0, "nothing is dropped, by the primary's request or a client's");
}

// A request refused, or put back in the queue, after it was bound to a slot: the journal says what is left there.
void a_request_refused_on_its_slot_tells_what_is_left() {
  {  // a client's empty prompt: the engine gives up what the slot held
    HistoryJournal journal;
    StandIn eng(1, journal);
    eng.ask(0);
    eng.ask({}, std::string(), false, End::kBeforePrompt);
    expect(eng.at(0).history.empty(), "nothing is left in the slot");
    expect(rows(journal) == json::array({{1, hex_key(0)}}), "so the conversation that was there is a drop");
  }
  {  // a prompt that extends all of the conversation there, under another key: the engine keeps it whole
    HistoryJournal journal;
    StandIn eng(1, journal);
    eng.ask(0);
    expect(eng.ask(talk(0, 900), hex_key(1), true, End::kBeforePrompt) == 0, "it was bound to that slot");
    expect(eng.at(0).history.size() == 500, "all 500 tokens are still there");
    expect(rows(journal).empty() && last(journal) == 0, "a conversation that is still held is not dropped");
    eng.ask(talk(0, 700), std::string(), true);  // the primary goes on without a key
    expect(eng.at(0).history.size() == 700 && rows(journal).empty(), "nor when it goes on");
    eng.evict(0);
    expect(rows(journal) == json::array({{1, hex_key(0)}}), "it is when it goes, and the refused key was never held");
  }
}

// A key that is listed, and a request of it that fails on its slot: nothing of the conversation came back, so its drop
// stays, also when the primary then continues what the slot has left without naming a key.
void a_failed_request_keeps_its_drop_listed() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(1);
  eng.ask(0);  // drops 1
  eng.ask(talk(1, 500), hex_key(1), true, End::kBeforePrompt);
  expect(eng.at(0).key == hex_key(1) && eng.at(0).history.size() == kSystem, "the slot has its key on the system message");
  const json both = json::array({{1, hex_key(1)}, {2, hex_key(0)}});
  expect(rows(journal) == both, "both conversations are gone and both are listed");
  expect(eng.ask(talk(5, 500), std::string(), true) == 0 && eng.at(0).key == hex_key(1), "a prompt without a key goes on there");
  expect(rows(journal) == both, "which brings neither back");
  eng.ask(1);
  expect(rows(journal) == json::array({{2, hex_key(0)}}), "its own request does");
}

// A prompt of several chunks that fails on a later one, on a slot that never held a prompt.
void a_failed_chunk_tells_what_is_left() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(talk(0, 500), hex_key(0), true, End::kAtChunk, 1);
  expect(eng.at(0).history.size() == kChunk && rows(journal).empty(), "the chunk that was read is held");
  expect(eng.match(talk(0, 500), hex_key(0)) == 0, "and the same prompt sent again goes on from it");
  eng.ask(1);
  expect(rows(journal) == json::array({{1, hex_key(0)}}), "it is a drop when another conversation takes the slot");
  // Nothing was read: nothing is held, and the drop of what the slot held before is older.
  std::vector<int> other = talk(2, 500);
  for (int& t : other) t += 5000;  // not even the system message is shared
  eng.ask(other, hex_key(2), true, End::kAtChunk, 0);
  expect(rows(journal) == json::array({{1, hex_key(0)}, {2, hex_key(1)}, {3, hex_key(2)}}), "a key with nothing is a drop");
}

// A decode step that fails clears the history; the slot keeps the key, and the key's next request takes it back.
void a_failed_step_is_a_drop() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  eng.ask(talk(0, 500), hex_key(0), true, End::kInDecode);
  expect(eng.at(0).key == hex_key(0), "the engine's slot keeps the key");
  expect(rows(journal) == json::array({{1, hex_key(0)}}), "a history that a failed step cleared is a drop");
  eng.leave(0);
  expect(last(journal) == 1, "told twice, dropped once");
  eng.ask(0);
  expect(rows(journal).empty(), "the key's next request takes it off the list");
}

}  // namespace

int main() {
  a_full_table_lists_the_evicted_key_once();
  a_key_bound_again_leaves_the_list();
  a_restart_has_a_new_boot();
  the_list_is_bounded();
  a_shared_key_goes_with_its_last_slot();
  a_local_look_alike_key_is_not_reported();
  the_primary_takes_over_a_look_alike_slot();
  a_keyless_primary_never_names_a_local_client();
  a_keyless_conversation_is_not_numbered();
  evictions_and_rekeyed_slots();
  a_request_refused_before_its_slot_drops_nothing();
  a_request_refused_on_its_slot_tells_what_is_left();
  a_failed_request_keeps_its_drop_listed();
  a_failed_chunk_tells_what_is_left();
  a_failed_step_is_a_drop();
  if (failures) return 1;
  std::printf("history journal: all passed\n");
  return 0;
}
