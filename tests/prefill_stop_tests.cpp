// What a session holds after a prefill that ended before its prompt's end (core/prefill_stop.hpp), on a stand-in
// session with the real page pool, binding rule and slot policy. The stand-in keeps the engine's order: a request is
// bound to a slot (Engine::activate_session), its prompt's pages and 8 more are mapped past what it resumes from
// (Engine::begin_prefill), each finished chunk adds its tokens (Engine::chunk_end), and only the last chunk says where
// the prompt ends. Host only.
#include <cstdio>
#include <string>
#include <vector>

#include "core/history_key.hpp"
#include "core/kv_pool.hpp"
#include "core/prefill_stop.hpp"
#include "core/session_slots.hpp"

namespace {

using ragon::BindView;
using ragon::bound_session;
using ragon::cut_history;
using ragon::holds_prompt;
using ragon::KvPool;
using ragon::new_session_slot;
using ragon::slot_state;
using ragon::SlotState;
using ragon::stop_prefill_session;
using ragon::take_history;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

constexpr int kChunk = 2048, kGrowthPages = 8, kBoundary = 7;
constexpr double kProtect = 30;  // --session-protect-seconds, its default

struct Session {
  std::vector<int> history;
  size_t prompt_len = 0;
  int turn_start = 0;
  bool owned = false, stopped = false;
  std::string key, history_key;
  std::vector<int> pages;  // its page table
};

struct Seats {
  KvPool pool;
  std::vector<Session> sessions;
  Seats(int pages, int seats) : pool(pages), sessions(seats) {}

  void bind(int i, const std::string& key, bool fresh) {
    Session& s = sessions[i];
    s.stopped = false;
    if (fresh) {
      s.owned = true;
      s.key = key;
    } else if (!key.empty()) {
      s.key = key;
    }
  }
  // The prompt's pages mapped, the history cut to what the prompt resumes from: their common prefix.
  void begin(int i, const std::vector<int>& prompt) {
    Session& s = sessions[i];
    size_t reuse = 0;
    while (reuse < s.history.size() && reuse < prompt.size() && s.history[reuse] == prompt[reuse]) ++reuse;
    const int target = static_cast<int>(prompt.size()) + kGrowthPages * KvPool::kPageTokens;
    pool.truncate(s.pages, target);
    take_history(s);
    cut_history(s, reuse);
    pool.unshare(s.pages, static_cast<int>(reuse));
    expect(pool.ensure(s.pages, static_cast<int>(reuse), target, nullptr), "the pool holds the prompt");
  }
  // One chunk read; true at the prompt's end.
  bool chunk(int i, const std::vector<int>& prompt) {
    Session& s = sessions[i];
    const size_t end = std::min(prompt.size(), s.history.size() + kChunk);
    s.history.insert(s.history.end(), prompt.begin() + s.history.size(), prompt.begin() + end);
    if (end < prompt.size()) return false;
    s.prompt_len = prompt.size();
    s.turn_start = static_cast<int>(prompt.size());
    for (int k = static_cast<int>(prompt.size()) - 1; k >= 0; --k)
      if (prompt[k] == kBoundary) {
        s.turn_start = k + 1;
        break;
      }
    return true;
  }
  void stop(int i, const std::vector<int>& prompt) {
    Session& s = sessions[i];
    stop_prefill_session(s, prompt, [&](size_t held) {
      cut_history(s, held);
      pool.truncate(s.pages, static_cast<int>(held));
    });
    pool.retire();
  }

  int mapped(int i) const {
    int n = 0;
    for (int p : sessions[i].pages) n += p != 0;
    return n;
  }
  // Engine::match_session.
  int match(const std::vector<int>& prompt, const std::string& key) const {
    std::vector<BindView> views;
    std::vector<int> index;
    for (size_t i = 0; i < sessions.size(); ++i) {
      const Session& s = sessions[i];
      if (!holds_prompt(s)) continue;
      views.push_back({&s.history, s.turn_start, !key.empty() && s.key == key});
      index.push_back(static_cast<int>(i));
    }
    const int b = bound_session(prompt, views);
    return b < 0 ? -1 : index[b];
  }
  // The slot a new session's request takes after waiting `waited_s`, every session idle for `idle_s`; nothing runs.
  int new_slot(double idle_s, double waited_s, bool* lifted = nullptr) const {
    std::vector<SlotState> slots;
    for (const Session& s : sessions) slots.push_back(slot_state(s, idle_s));
    const std::vector<bool> none(sessions.size(), false);
    return new_session_slot(slots, kProtect, waited_s, none, none, lifted);
  }
};

// `n` tokens: `system` shared ones, a boundary, then tokens of `who`.
std::vector<int> prompt_of(int n, int system, int who) {
  std::vector<int> p(n);
  for (int i = 0; i < n; ++i) p[i] = i < system ? 100 + i % 50 : i == system ? kBoundary : 1000 * who + i % 90;
  return p;
}

constexpr char kA[] = "conversation-a", kB[] = "conversation-b";

void test_a_client_that_leaves_after_one_chunk() {
  Seats seats(2048, 1);
  const std::vector<int> a = prompt_of(60000, 1500, 1), other = prompt_of(900, 1500, 2);
  seats.bind(0, kA, true);
  seats.begin(0, a);
  expect(seats.mapped(0) == 946, "the whole prompt's pages and 8 more are mapped at its start");
  expect(!seats.chunk(0, a), "one chunk of thirty");
  seats.stop(0, a);
  const Session& s = seats.sessions[0];
  expect(s.history.size() == 2048, "the chunk that was read stays");
  expect(s.prompt_len == 2048 && s.turn_start == 2048, "prompt_len and turn_start say what the session holds");
  expect(seats.mapped(0) == 32, "only the pages of the 2,048 tokens read stay mapped");
  expect(seats.pool.free_pages() == seats.pool.capacity() - 32, "the other 914 pages are free");
  expect(seats.match(a, kA) == 0, "the same prompt sent again continues the session");
  expect(seats.match(a, "") == 0, "also without its key");
  expect(seats.match(other, kB) == -1, "a prompt that shares only the system message does not");
  bool lifted = true;
  expect(seats.new_slot(0.1, 0.1, &lifted) == 0 && !lifted, "another conversation takes the seat at once");
  // It reads only the rest.
  seats.bind(0, kA, false);
  seats.begin(0, a);
  expect(seats.sessions[0].history.size() == 2048, "the part that was read is the prefix it resumes from");
  while (!seats.chunk(0, a)) {
  }
  expect(seats.sessions[0].prompt_len == 60000 && seats.sessions[0].turn_start == 1501, "then it is read to its end");
  expect(seats.new_slot(0.1, 0.1) == -1, "and its key protects the seat again");
}

void test_a_client_that_leaves_before_the_first_chunk_ends() {
  Seats seats(2048, 2);
  const std::vector<int> a = prompt_of(40000, 1500, 1), b = prompt_of(40000, 1500, 2);
  seats.bind(0, kA, true);
  seats.begin(0, a);
  seats.bind(1, kB, true);
  seats.begin(1, b);
  expect(seats.pool.free_pages() == seats.pool.capacity() - 2 * 633, "two prompts' pages are mapped");
  seats.stop(0, a);
  seats.stop(1, b);
  for (int i = 0; i < 2; ++i) {
    const Session& s = seats.sessions[i];
    expect(s.history.empty() && s.prompt_len == 0 && s.turn_start == 0, "nothing was read");
    expect(!s.owned && s.key.empty(), "the slot holds no session and no key");
    expect(seats.mapped(i) == 0, "and no page");
  }
  expect(seats.pool.free_pages() == seats.pool.capacity(), "every page is free");
  expect(seats.new_slot(0.05, 0.05) == 0, "the next request takes a seat at once");
  expect(seats.match(a, kA) == -1, "nothing to continue");
}

void test_a_slot_that_held_another_session() {
  Seats seats(2048, 1);
  // A finished request: 300 prompt tokens whose last turn starts at 200, and 40 tokens of answer.
  std::vector<int> old = prompt_of(300, 199, 3);
  for (int& t : old)
    if (t != kBoundary) t += 5000;  // it shares nothing with the prompts below
  seats.bind(0, "", true);
  seats.begin(0, old);
  expect(seats.chunk(0, old), "a short prompt is one chunk");
  seats.sessions[0].history.resize(340, 5);
  expect(seats.sessions[0].prompt_len == 300 && seats.sessions[0].turn_start == 200, "the earlier session's prompt");
  // A new conversation takes the slot and leaves after one chunk.
  const std::vector<int> a = prompt_of(9000, 1500, 1), other = prompt_of(1800, 1500, 2);
  seats.bind(0, kA, true);
  seats.begin(0, a);
  expect(!seats.chunk(0, a), "one chunk of five");
  seats.stop(0, a);
  const Session& s = seats.sessions[0];
  expect(s.prompt_len == 2048 && s.turn_start == 2048, "nothing of the earlier session's prompt_len or turn_start stays");
  expect(seats.match(other, kB) == -1, "a prompt that shares the system message is not bound to it");
  expect(seats.match(a, kA) == 0, "its own prompt is");
}

void test_a_prompt_refused_after_the_session_was_bound() {
  Seats seats(2048, 1);
  const std::vector<int> old = prompt_of(500, 100, 3);
  seats.bind(0, kB, true);
  seats.begin(0, old);
  expect(seats.chunk(0, old), "a finished request");
  // Another conversation is bound to the slot and its prompt is refused before anything is read or mapped.
  const std::vector<int> a = prompt_of(700, 150, 1);
  seats.bind(0, kA, true);
  seats.stop(0, a);
  const Session& s = seats.sessions[0];
  expect(s.history.size() == 100 && s.prompt_len == 100 && s.turn_start == 100, "it keeps what the two share");
  expect(s.key == kA && s.owned, "under the key that was bound");
  expect(seats.mapped(0) == 2, "with the 2 pages of those 100 tokens");
  expect(seats.new_slot(0.1, 0.1) == 0, "and protects nothing");
  // One that shares nothing leaves no session.
  const std::vector<int> c = prompt_of(700, 0, 4);
  seats.bind(0, "conversation-c", true);
  seats.stop(0, c);
  expect(!seats.sessions[0].owned && seats.sessions[0].key.empty() && seats.mapped(0) == 0, "nothing shared: no session");
  expect(seats.pool.free_pages() == seats.pool.capacity(), "every page is free again");
}

// The refused prompt extends all that the slot holds: the conversation there lost nothing and goes on under its own key.
void test_a_refused_prompt_that_extends_the_whole_session() {
  Seats seats(2048, 1);
  const std::vector<int> old = prompt_of(500, 100, 3);
  seats.bind(0, kB, true);
  seats.begin(0, old);
  expect(seats.chunk(0, old), "a finished request");
  std::vector<int> a = old;
  a.resize(900, 7000);
  seats.bind(0, kA, false);
  seats.stop(0, a);
  const Session& s = seats.sessions[0];
  expect(s.history == old && s.history_key == kB && s.key == kB && s.owned, "the conversation that was there stays");
  expect(seats.match(a, kA) == 0, "and the refused prompt, sent again, still finds it");
  // Under a prompt it only overlaps it is gone, and what is left is no conversation's.
  seats.bind(0, kA, true);
  seats.stop(0, prompt_of(700, 100, 4));
  expect(seats.sessions[0].history.size() == 101 && seats.sessions[0].history_key.empty(), "a cut ends it");
}

void test_a_shared_page_keeps_its_other_holder() {
  Seats seats(2048, 2);
  const std::vector<int> a = prompt_of(4096, 1500, 1);
  seats.bind(0, kA, true);
  seats.begin(0, a);
  while (!seats.chunk(0, a)) {
  }
  const std::vector<int> first = seats.sessions[0].pages;
  // A second request resumes on the first one's 4,096 tokens (64 shared pages) and leaves after one chunk of its own.
  std::vector<int> b = a;
  for (int i = 0; i < 6000; ++i) b.push_back(2000 + i % 90);
  seats.bind(1, kB, true);
  seats.pool.share(seats.sessions[1].pages, seats.sessions[0].pages, 4096);
  seats.sessions[1].history.assign(a.begin(), a.end());
  seats.begin(1, b);
  expect(!seats.chunk(1, b), "one chunk of three");
  seats.stop(1, b);
  expect(seats.sessions[1].history.size() == 6144 && seats.mapped(1) == 96, "the fork keeps 6,144 tokens, 96 pages");
  expect(seats.sessions[0].pages == first, "the first session's table is as it was");
  bool shared = true;
  for (int i = 0; i < 64; ++i) shared = shared && seats.pool.refs(first[i]) == 2 && seats.sessions[1].pages[i] == first[i];
  expect(shared, "the 64 shared pages keep both holders");
  // Stopped with nothing of its own read, a holder of shared pages only gives back its own reference.
  seats.bind(1, kB, false);
  seats.stop(1, prompt_of(500, 0, 9));
  bool kept = true;
  for (int i = 0; i < 64; ++i) kept = kept && seats.pool.refs(first[i]) == 1;
  expect(kept && seats.sessions[0].pages == first, "the first session still holds every one of its pages");
  expect(seats.pool.free_pages() == seats.pool.capacity() - 72, "its 64 pages and 8 for its answer are all that is taken");
}

void test_stopping_twice_changes_nothing_more() {
  Seats seats(2048, 1);
  const std::vector<int> a = prompt_of(9000, 1500, 1);
  seats.bind(0, kA, true);
  seats.begin(0, a);
  seats.chunk(0, a);
  seats.chunk(0, a);
  seats.stop(0, a);
  const Session once = seats.sessions[0];
  const int free = seats.pool.free_pages();
  seats.stop(0, a);
  const Session& s = seats.sessions[0];
  expect(s.history == once.history && s.prompt_len == 4096 && s.turn_start == 4096 && s.pages == once.pages &&
             s.owned && s.key == kA && seats.pool.free_pages() == free,
         "a second stop leaves the session as the first did");
}

void test_a_thread_key_and_a_finished_prompt_keep_their_rules() {
  Session s;
  s.owned = true;
  s.key = kA;
  expect(slot_state(s, 1).keyed, "a prompt_cache_key protects a session whose prompt was read");
  s.stopped = true;
  expect(!slot_state(s, 1).keyed && slot_state(s, 1).owned, "not one whose prompt was stopped");
  s.stopped = false;
  s.key = ragon::thread_session_key("t1");
  expect(!slot_state(s, 1).keyed, "a thread-id key protects nothing, as before");
  expect(!holds_prompt(s), "a session without a prompt is never continued");
}

}  // namespace

int main() {
  test_a_client_that_leaves_after_one_chunk();
  test_a_client_that_leaves_before_the_first_chunk_ends();
  test_a_slot_that_held_another_session();
  test_a_prompt_refused_after_the_session_was_bound();
  test_a_refused_prompt_that_extends_the_whole_session();
  test_a_shared_page_keeps_its_other_holder();
  test_stopping_twice_changes_nothing_more();
  test_a_thread_key_and_a_finished_prompt_keep_their_rules();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("prefill_stop: all passed\n");
  return 0;
}
