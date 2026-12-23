// Which slot a new session takes (core/session_slots.hpp): the protection window and its lifting for a request that has
// waited it out (eng-session-protect-starve, 2026-11-11); host only.
#include <cstdio>
#include <vector>

#include "core/session_slots.hpp"

namespace {

using ragon::fork_admit;
using ragon::ForkAdmit;
using ragon::ForkQuery;
using ragon::key_protects;
using ragon::kForkYieldSeconds;
using ragon::lendable_prefix;
using ragon::lru_slot;
using ragon::new_session_slot;
using ragon::plan_slots;
using ragon::protect_lift_due;
using ragon::session_key_name;
using ragon::SlotPick;
using ragon::SlotState;
using ragon::thread_session_key;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

SlotState keyed(double idle_s) { return {true, true, idle_s}; }
SlotState unkeyed(double idle_s) { return {true, false, idle_s}; }

void free_slots_first() {
  const std::vector<SlotState> s = {keyed(100), SlotState{}, SlotState{}};
  expect(lru_slot(s, 30, {}) == 1, "an empty slot is taken before any session is evicted");
  expect(lru_slot(s, 30, {false, true, false}) == 2, "a pinned empty slot is passed over");
}

void least_recently_used() {
  const std::vector<SlotState> s = {keyed(40), keyed(90), unkeyed(5), keyed(60)};
  expect(lru_slot(s, 30, {}) == 1, "the least recently used unprotected session is evicted");
  expect(lru_slot(s, 30, {false, true, false, false}) == 3, "a pinned session is never evicted");
  expect(lru_slot(s, 0, {}) == 1, "with protection off the order is the same");
  const std::vector<SlotState> tie = {keyed(50), keyed(50)};
  expect(lru_slot(tie, 30, {}) == 0, "a tie goes to the first slot, as before");
}

void protection() {
  const std::vector<SlotState> s = {keyed(10), keyed(20), unkeyed(1)};
  expect(lru_slot(s, 30, {}) == 2, "an unkeyed session is never protected, however recent");
  expect(lru_slot(s, 30, {false, false, true}) == -1, "every keyed session used within the window is protected");
  expect(lru_slot(s, 15, {false, false, true}) == 1, "a keyed session idle past the window is evicted");
  expect(lru_slot(s, 0, {false, false, true}) == 1, "protection off: the least recently used one");
}

void lifting() {
  expect(!protect_lift_due(30, 29.9), "not lifted before the window");
  expect(protect_lift_due(30, 30), "lifted at the window");
  expect(!protect_lift_due(0, 1e9), "nothing to lift with protection off");

  // One slot, held by an agent that keeps coming back within the window (the night recipe's --sessions 1).
  const std::vector<SlotState> one = {keyed(2)};
  bool lifted = true;
  expect(new_session_slot(one, 30, 5, {}, {}, &lifted) == -1 && !lifted, "a new session waits within the window");
  expect(new_session_slot(one, 30, 31, {}, {}, &lifted) == 0 && lifted, "after the window it takes the protected slot");
  expect(new_session_slot(one, 30, 31, {true}, {true}, &lifted) == -1 && !lifted,
         "a running request's session is never taken");
  // The agent's next turn is queued behind the waiting request: it pins the slot for the first look, not the second.
  expect(new_session_slot(one, 30, 31, {true}, {false}, &lifted) == 0 && lifted,
         "a turn queued behind the waiting request does not hold the slot");
  expect(new_session_slot(one, 0, 31, {true}, {false}, &lifted) == -1 && !lifted,
         "protection off: the pins hold as before");

  // Four slots of agents: the lift takes the least recently used one that is not running or continued ahead.
  const std::vector<SlotState> four = {keyed(3), keyed(12), keyed(25), keyed(8)};
  const std::vector<bool> running = {false, false, true, false};
  expect(new_session_slot(four, 30, 10, running, running, &lifted) == -1 && !lifted, "within the window it waits");
  expect(new_session_slot(four, 30, 30, running, running, &lifted) == 1 && lifted,
         "after it, the least recently used idle session");
  expect(new_session_slot(four, 30, 30, running, {false, true, true, false}, &lifted) == 3 && lifted,
         "a session a job ahead continues is passed over");
  // A free slot or an unprotected session is taken at once, lifted or not.
  const std::vector<SlotState> mixed = {keyed(3), keyed(45)};
  expect(new_session_slot(mixed, 30, 0, {}, {}, &lifted) == 1 && !lifted, "an expired protection needs no lift");
}

ForkQuery fq(int source, int continues, bool owner, bool other_key, double waited_s = 0) {
  ForkQuery q;
  q.source = source;
  q.continues = continues;
  q.owner = owner;
  q.other_key = other_key;
  q.waited_s = waited_s;
  return q;
}

void thread_keys() {
  // A thread-id key binds a session to its thread but protects nothing; a prompt_cache_key protects.
  expect(thread_session_key("").empty(), "no header: no key");
  expect(thread_session_key("t1") != "t1", "a thread key never equals a body key of the same text");
  expect(session_key_name(thread_session_key("t1")) == "t1" && session_key_name("k") == "k", "the client's own name of a key");
  expect(!key_protects(thread_session_key("t1")), "a thread key does not protect");
  expect(key_protects("t1"), "a prompt_cache_key protects");
  expect(!key_protects(""), "no key does not protect");
  // Two owned slots, the older one bound by a thread id and idle 5 s inside a 30 s window: a new session takes it,
  // as it would take a keyless one.
  std::vector<SlotState> slots(2);
  slots[0] = {true, key_protects(thread_session_key("a")), 5};
  slots[1] = {true, key_protects("b"), 1};
  expect(lru_slot(slots, 30, {}) == 0, "a thread-keyed slot is not protected");
}

void fork_admission() {
  using A = ForkAdmit;
  // One slot: nothing to fork into, everything continues as before.
  const std::vector<ForkQuery> two_keyless = {fq(0, 0, false, false), fq(0, 0, false, false)};
  expect(fork_admit(two_keyless, 1) == std::vector<A>{A::kPlain, A::kPlain}, "one session: no fork admission");
  // Keyless siblings of session 0: the earlier ones fork, the last continues and waits for them.
  expect(fork_admit(two_keyless, 4) == std::vector<A>{A::kFork, A::kYield}, "keyless siblings: the last continues");
  const std::vector<ForkQuery> four = {fq(0, 0, false, false), fq(0, 0, false, false), fq(0, 0, false, false),
                                       fq(0, 0, false, false)};
  expect(fork_admit(four, 4) == std::vector<A>{A::kFork, A::kFork, A::kFork, A::kYield}, "four siblings: three fork");
  // A lone keyless continuation stays plain: nothing queued forks its session.
  expect(fork_admit({fq(0, 0, false, false)}, 4) == std::vector<A>{A::kPlain}, "a lone continuation is plain");
  // Another thread's request that shares the prefix forks at once, even alone.
  expect(fork_admit({fq(2, -1, false, true)}, 4) == std::vector<A>{A::kFork}, "another key forks");
  // The owner is queued: every keyless sibling forks and the owner yields to them.
  const std::vector<ForkQuery> owned = {fq(0, 0, false, false), fq(0, 0, false, false), fq(-1, 0, true, false)};
  expect(fork_admit(owned, 4) == std::vector<A>{A::kFork, A::kFork, A::kYield}, "a queued owner: all siblings fork");
  // The yield ends once the forks have waited the window.
  const std::vector<ForkQuery> stale = {fq(0, 0, false, false, kForkYieldSeconds), fq(-1, 0, true, false)};
  expect(fork_admit(stale, 4) == std::vector<A>{A::kFork, A::kPlain}, "the yield expires after the window");
  // An owner with nothing forking its session, and a request for another session, stay plain.
  const std::vector<ForkQuery> other = {fq(-1, 0, true, false), fq(1, 1, false, false)};
  expect(fork_admit(other, 4) == std::vector<A>{A::kPlain, A::kPlain}, "unrelated requests stay plain");
  // A fork of session 0 does not make a continuation of session 1 yield.
  const std::vector<ForkQuery> mixed = {fq(0, -1, false, true), fq(-1, 1, true, false)};
  expect(fork_admit(mixed, 4) == std::vector<A>{A::kFork, A::kPlain}, "only the forked session's continuer yields");
}

void slot_plan() {
  // Two siblings of session 0, slot 2 empty, slot 1 running: the first forks into slot 2, the second waits for it.
  const std::vector<SlotState> three = {unkeyed(10), unkeyed(1), SlotState{}};
  const std::vector<bool> one_busy = {false, true, false};
  std::vector<SlotPick> p = plan_slots({fq(0, 0, false, false), fq(0, 0, false, false)}, three, one_busy, 0);
  expect(p[0].slot == 2 && p[0].from == 0 && p[0].fresh, "a fork takes the empty slot");
  expect(p[1].slot < 0, "the continuer yields while its sibling forks");
  // Every other slot runs a request: the forks wait for one rather than move their source on in place.
  const std::vector<bool> others_busy = {false, true, true};
  p = plan_slots({fq(0, 0, false, true), fq(0, 0, false, true)}, three, others_busy, 0);
  expect(p[0].slot < 0 && p[1].slot < 0, "forks wait for a slot while other requests run");
  // A continuation of a running request's session waits for it; one of an idle session takes it in place.
  p = plan_slots({fq(-1, 1, true, false), fq(-1, 0, true, false)}, three, one_busy, 0);
  expect(p[0].slot < 0, "a running session's continuation waits");
  expect(p[1].slot == 0 && p[1].from < 0 && !p[1].fresh, "an idle session's continuation runs in place");
}

// A resume reads a session's KV only where a prefill wrote it: a fork of a context whose reply the parent decoded
// shares the reply's tokens, but not the parent's KV for them (bench/fork's 50K exact probe).
void lendable() {
  const std::vector<int> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::vector<int> decoded = {1, 2, 3, 4, 5, 6, 7, 8, 20};  // prefilled [0, 5), then 6, 7, 8, 20 decoded
  expect(lendable_prefix(decoded, 5, prompt) == 5, "a decoded tail lends nothing, though its tokens match");
  expect(lendable_prefix(decoded, 9, prompt) == 8, "a prefilled history lends its whole common prefix");
  expect(lendable_prefix(decoded, 0, prompt) == 0, "a session no prefill wrote lends nothing");
  const std::vector<int> other = {1, 2, 9};
  expect(lendable_prefix(other, 3, prompt) == 2, "the common prefix still bounds it");
  expect(lendable_prefix(decoded, 9, {1, 2, 3}) == 3, "and so does the prompt's length");
}

void forks_never_idle() {
  // Two slots hold unrelated parents 0 and 1; another thread's request extends each. Each fork's only destination is
  // the other's source. With nothing running, both continue their parents in place rather than wait for each other.
  const std::vector<SlotState> two = {unkeyed(5), unkeyed(3)};
  const std::vector<ForkQuery> cross = {fq(0, 0, false, true), fq(1, 1, false, true)};
  std::vector<SlotPick> p = plan_slots(cross, two, {false, false}, 0);
  expect(p[0].slot == 0 && p[0].from < 0 && !p[0].fresh, "crossed forks, nothing running: the first runs in place");
  expect(p[1].slot == 1 && p[1].from < 0, "crossed forks, nothing running: so does the second");
  // The same under a 30 s protection window, the requests just queued: no wait for the window either.
  p = plan_slots(cross, {keyed(5), keyed(3)}, {false, false}, 30);
  expect(p[0].slot == 0 && p[0].from < 0, "crossed forks under protection: no wait for the window");
  // One slot running a third request: the forks still wait for it, its end gives them a destination.
  const std::vector<SlotState> three = {unkeyed(5), unkeyed(3), unkeyed(1)};
  p = plan_slots(cross, three, {false, false, true}, 0);
  expect(p[0].slot < 0 && p[1].slot < 0, "crossed forks while a request runs: they wait for its slot");
  // A fork with a destination is not changed by the rule.
  p = plan_slots(cross, {unkeyed(5), unkeyed(3), SlotState{}}, {false, false, false}, 0);
  expect(p[0].slot == 2 && p[0].from == 0, "a fork with a free slot still forks");
  // Nothing running and some request continues a session: something is placed, whatever forks and yields are queued.
  const std::vector<ForkQuery> yielded = {fq(0, 0, false, true), fq(-1, 0, true, false), fq(1, 1, false, true)};
  p = plan_slots(yielded, two, {false, false}, 0);
  expect(p[0].slot == 0 && p[1].slot == 0 && p[2].slot == 1, "nothing running: the plan without fork admission");
}

}  // namespace

// The binding rule (bound_session, Engine::match_session): a prompt is bound only to a session it extends; a compacted
// conversation of the same thread (the key names its old session, the prompt keeps only the system prompt and the first
// message) takes a new session. Before, the key's own session took it and resumed inside the dropped history.
void binding() {
  using ragon::bound_session;
  using ragon::BindView;
  // Session 0: a thread's long conversation (system 0-99, first user 100-199, turns up to 4000, last turn at 3800).
  std::vector<int> old_history(4000);
  for (int i = 0; i < 4000; ++i) old_history[i] = i;
  // Session 1: another conversation sharing the system prompt only (last turn at 900).
  std::vector<int> other(1000);
  for (int i = 0; i < 1000; ++i) other[i] = i < 100 ? i : 50000 + i;
  const std::vector<BindView> views = {{&old_history, 3800, true}, {&other, 900, false}};
  // The next turn extends the old history: bound to it.
  std::vector<int> next_turn = old_history;
  next_turn.insert(next_turn.end(), {9001, 9002});
  expect(bound_session(next_turn, views) == 0, "a next turn is bound to its session");
  // The compacted conversation: system prompt and first message, then a summary.
  std::vector<int> compacted(old_history.begin(), old_history.begin() + 200);
  for (int i = 0; i < 1500; ++i) compacted.push_back(70000 + i);
  expect(bound_session(compacted, views) == -1, "a compacted conversation takes a new session, not its thread's");
  // An edit of the last turn (the common prefix reaches the last turn's start) is still bound.
  std::vector<int> edited(old_history.begin(), old_history.begin() + 3800);
  edited.push_back(9100);
  expect(bound_session(edited, views) == 0, "a regenerated last turn is bound to its session");
  // A tie between two extended sessions goes to the key's.
  const std::vector<BindView> twins = {{&old_history, 3800, false}, {&old_history, 3800, true}};
  expect(bound_session(next_turn, twins) == 1, "a tie goes to the key's session");
  expect(bound_session(compacted, twins) == -1, "no session is extended: a new one, keyed or not");
  expect(bound_session(compacted, {}) == -1, "no resident session");
}

int main() {
  binding();
  free_slots_first();
  least_recently_used();
  protection();
  lifting();
  thread_keys();
  fork_admission();
  slot_plan();
  forks_never_idle();
  lendable();
  if (failures == 0) std::printf("session slot tests: all passed\n");
  return failures == 0 ? 0 : 1;
}
