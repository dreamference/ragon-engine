// GET /histories (serve/history_journal.hpp) without a GPU: a stand-in for the engine's slot table keeps keyed sessions
// as Engine::activate_session and Engine::kv_evict do (a fresh bind takes a free slot or the least recently used one),
// and the scheduler's calls follow main.cpp: held(slot, session_key(slot), linked) after each bind and each eviction.
#include <cstdio>
#include <set>
#include <string>
#include <vector>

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

// The engine's slots as far as keys go: Engine::activate_session (a fresh bind replaces the key, a continuation with a
// key sets it), Engine::kv_evict (the key goes), and a new session's slot: a free one, else the least recently used.
struct StandIn {
  struct Slot {
    std::string key;
    bool owned = false;
    long used = 0;
  };
  std::vector<Slot> slots;
  HistoryJournal& journal;
  long clock = 0;

  StandIn(int n, HistoryJournal& j) : slots(static_cast<size_t>(n)), journal(j) {}

  int find(const std::string& key) const {
    for (size_t i = 0; i < slots.size(); ++i)
      if (slots[i].owned && !key.empty() && slots[i].key == key) return static_cast<int>(i);
    return -1;
  }
  int free_slot() const {
    int best = -1;
    for (size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].owned) return static_cast<int>(i);
      if (best < 0 || slots[i].used < slots[best].used) best = static_cast<int>(i);
    }
    return best;
  }
  void activate(int i, const std::string& key, bool fresh, bool linked) {
    Slot& s = slots[static_cast<size_t>(i)];
    if (fresh) {
      s.owned = true;
      s.key = key;
    } else if (!key.empty()) {
      s.key = key;
    }
    s.used = ++clock;
    journal.held(i, s.key, linked);  // main.cpp, after eng.activate_session
  }
  // A request: it continues its key's session, else takes a new one.
  int ask(const std::string& key, bool linked = true) {
    const int m = find(key);
    const int i = m >= 0 ? m : free_slot();
    activate(i, key, m < 0, linked);
    return i;
  }
  // A sub-agent: a new slot bound with its parent's key (main.cpp's fork).
  int fork(const std::string& key, bool linked = true) {
    const int i = free_slot();
    activate(i, key, true, linked);
    return i;
  }
  void evict(int i) {
    Slot& s = slots[static_cast<size_t>(i)];
    s.owned = false;
    s.key.clear();
    journal.held(i, s.key, false);  // main.cpp, after eng.kv_evict
  }
  void no_history(int i) { journal.held(i, std::string(), false); }  // main.cpp's Scheduler::no_history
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
  for (int i = 0; i < 3; ++i) eng.ask(hex_key(i));
  expect(journal.render()["dropped"].empty(), "nothing is dropped while every session has a slot");
  eng.ask(hex_key(3));  // takes the least recently used slot: hex_key(0)'s
  eng.ask(hex_key(1));  // a continuation changes nothing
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
  eng.ask(hex_key(0));
  eng.ask(hex_key(1));
  eng.ask(hex_key(2));  // drops 0 (number 1)
  eng.ask(hex_key(0));  // drops 1 (number 2) and binds 0 again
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
    eng.ask(hex_key(0));
    eng.ask(hex_key(1));
    boots.insert(journal.render()["boot"].get<std::string>());
  }
  expect(boots.size() == 8, "each start has its own boot");
  HistoryJournal fresh;
  const json j = fresh.render();
  expect(j["first"] == 1 && j["last"] == 0 && j["dropped"].empty(), "after a restart nothing is listed");
}

// The list is bounded (kBound); `first` names the oldest number still complete, so a reader behind it starts over.
void the_list_is_bounded() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  const int drops = static_cast<int>(HistoryJournal::kBound) + 5;
  for (int i = 0; i <= drops; ++i) eng.ask(hex_key(i));  // each one drops the one before
  const json j = journal.render();
  expect(HistoryJournal::kBound == 4096, "the bound is 4096 entries");
  expect(j["dropped"].size() == HistoryJournal::kBound, "at most kBound drops are listed");
  expect(j["last"] == drops && j["first"] == 6, "the oldest five left; first is the oldest listed");
  expect(number_at(j, 0) == 6 && number_at(j, j["dropped"].size() - 1) == drops, "oldest first, rising numbers");
  expect(count(keys_of(j), hex_key(0)) == 0 && count(keys_of(j), hex_key(drops - 1)) == 1, "the newest stay");
  expect(!reader_reads_on(j, 4) && reader_reads_on(j, 5), "a reader behind first starts over");
}

// Sub-agents share their parent's key on several slots: it is dropped when the last of them goes, once.
void a_shared_key_goes_with_its_last_slot() {
  HistoryJournal journal;
  StandIn eng(4, journal);
  const std::string parent = hex_key(7);
  const int a = eng.ask(parent);
  const int b = eng.fork(parent);
  eng.fork(parent);  // slot 2
  eng.evict(a);
  eng.evict(b);
  expect(journal.render()["dropped"].empty(), "a shared key is not dropped while a slot still holds it");
  eng.ask(hex_key(1));  // slots 0, 1 and 3 are free
  eng.ask(hex_key(2));
  eng.ask(hex_key(3));
  eng.ask(hex_key(4));  // the table is full: the least recently used is slot 2, the last with the parent's key
  const json j = journal.render();
  expect(count(keys_of(j), parent) == 1 && j["dropped"].size() == 1, "dropped with its last slot, once");
}

// A local client of the node with a key of 64 hex digits is never named; it never takes a primary's drop off the list.
void a_local_look_alike_key_is_not_reported() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  const std::string local = hex_key(40);
  const std::string primary = hex_key(41);
  expect(local.size() == 64, "the look-alike is 64 hex digits");
  eng.ask(local, false);
  eng.ask(primary, true);
  eng.ask(hex_key(42), true);  // evicts the local session
  eng.ask(hex_key(43), true);  // evicts the primary's
  json j = journal.render();
  auto keys = keys_of(j);
  expect(count(keys, local) == 0, "a local client's key is not reported when its history goes");
  expect(count(keys, primary) == 1, "the primary's key is");
  eng.ask(primary, false);  // a local look-alike of the dropped key
  keys = keys_of(journal.render());
  expect(count(keys, primary) == 1, "a local bind of the same key does not take the primary's drop off the list");
  // A local request that continues a slot under the primary's key changes nothing about it.
  const int s = eng.ask(hex_key(44), true);
  eng.activate(s, hex_key(44), false, false);
  eng.evict(s);
  expect(count(keys_of(journal.render()), hex_key(44)) == 1, "a linked slot stays linked, whoever continues it");
}

// A slot that a local client bound under one of the primary's keys, then the primary's own request on it: the primary
// named the key itself, so the earlier drop leaves the list, and the next drop is reported.
void the_primary_takes_over_a_look_alike_slot() {
  HistoryJournal journal;
  StandIn eng(1, journal);
  const std::string k = hex_key(50);
  eng.ask(k, true);
  eng.ask(hex_key(51), true);  // drops k (number 1)
  eng.ask(k, false);           // the local look-alike: k stays listed
  expect(count(keys_of(journal.render()), k) == 1, "the look-alike leaves the primary's drop listed");
  eng.ask(k, true);  // the primary's request continues that slot
  expect(count(keys_of(journal.render()), k) == 0, "the primary's bind takes its key off the list");
  eng.evict(0);
  const json j = journal.render();
  expect(count(keys_of(j), k) == 1 && j["last"] == 3, "and its next drop is reported");
}

// An eviction under memory pressure (kv_evict) and a continuation under another key let the old key go too.
void evictions_and_rekeyed_slots() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  const int a = eng.ask(hex_key(0));
  const int b = eng.ask(hex_key(1));
  eng.evict(a);
  eng.activate(b, hex_key(2), false, true);  // the prefix decided: the session goes on under the new key
  const auto keys = keys_of(journal.render());
  expect(count(keys, hex_key(0)) == 1, "kv_evict drops the key");
  expect(count(keys, hex_key(1)) == 1, "a slot that changes key drops the old one");
  expect(count(keys, hex_key(2)) == 0, "the new key is held");
  eng.ask(std::string(), true);  // a request without a key names nothing
  expect(journal.render()["dropped"].size() == 2, "a keyless request adds nothing");
}

// A request that fails and leaves an empty history: the engine's slot keeps its key, but the primary must know that
// nothing is left. The key's next request on the same slot takes it back.
void a_failed_request_leaves_no_history() {
  HistoryJournal journal;
  StandIn eng(2, journal);
  const std::string k = hex_key(60);
  const int s = eng.ask(k);
  const int fork = eng.fork(k);
  eng.no_history(fork);  // a sub-agent that never got its session: the parent still has the history
  expect(journal.render()["dropped"].empty(), "a fork that failed does not drop its parent's key");
  eng.no_history(s);
  expect(eng.slots[static_cast<size_t>(s)].key == k, "the engine's slot keeps the key");
  expect(count(keys_of(journal.render()), k) == 1, "a history that a failed step cleared is a drop");
  eng.no_history(s);
  expect(journal.render()["last"] == 1, "told twice, dropped once");
  expect(eng.ask(k) == s && journal.render()["dropped"].empty(), "the key's next request takes it off the list");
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
  evictions_and_rekeyed_slots();
  a_failed_request_leaves_no_history();
  if (failures) return 1;
  std::printf("history journal: all passed\n");
  return 0;
}
