// Which slot a new session takes (M4 §1, §7 question 6): the policy behind Engine::free_session and the scheduler's
// lifting of the protection window, and how much of a session's history a resume may read (lendable_prefix), with no
// Engine, so tests/session_slots_tests.cpp checks them without a GPU.
//
// A session bound with a prompt_cache_key (an agent's thread) whose last request ran less than the protection window
// ago is protected: a new session does not take its slot while its tool runs. Protection holds against a new
// session's request only while that request has waited less than the window. Once it has waited the window or
// longer, it takes the least recently used slot that no running request holds and no request queued ahead of it
// continues, protected or not. Without that, a full table of keyed sessions whose agents keep coming back within the
// window starves every other conversation: with one slot, a second agent's first request waited the whole hour of a
// task (eng-session-protect-starve, 2026-11-11). Only which slot a session takes changes, never what a request computes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ragon {

// TRUE_FORK: a session key taken from the thread-id header (Codex sends one per thread; the gate drops
// prompt_cache_key) carries this prefix. It binds the session to its thread for fork admission (fork_admit's owner and
// other_key) and for match_session's tie, but protects nothing: protection stays what a prompt_cache_key asks for, so
// traffic that sends no key keeps today's slot choice.
inline constexpr std::string_view kThreadKeyPrefix = "\x1fthread:";

// The session key of a thread-id header value; empty for an empty one.
inline std::string thread_session_key(std::string_view id) {
  return id.empty() ? std::string() : std::string(kThreadKeyPrefix) + std::string(id);
}

// The client's own name in a session key: the thread id of a thread-id key, else the key itself.
inline std::string session_key_name(const std::string& key) {
  return key.rfind(kThreadKeyPrefix, 0) == 0 ? key.substr(kThreadKeyPrefix.size()) : key;
}

// True for a session key that protects its slot: a prompt_cache_key, not a thread-id key.
inline bool key_protects(const std::string& key) { return !key.empty() && key.rfind(kThreadKeyPrefix, 0) != 0; }

// One slot as the policy sees it.
struct SlotState {
  bool owned = false;  // it holds a session
  bool keyed = false;  // that session is bound with a prompt_cache_key (key_protects; a thread-id key is not)
  double idle_s = 0;   // seconds since the session's last request
};

// A slot for a new session: the first one that holds none and is not pinned, else the least recently used one that
// is neither pinned nor protected (keyed and idle less than protect_s); -1 when there is none.
inline int lru_slot(const std::vector<SlotState>& slots, double protect_s, const std::vector<bool>& pinned) {
  auto is_pinned = [&](size_t i) { return i < pinned.size() && pinned[i]; };
  for (size_t i = 0; i < slots.size(); ++i)
    if (!slots[i].owned && !is_pinned(i)) return static_cast<int>(i);
  int best = -1;
  for (size_t i = 0; i < slots.size(); ++i) {
    if (is_pinned(i)) continue;
    if (slots[i].keyed && slots[i].idle_s < protect_s) continue;
    if (best < 0 || slots[i].idle_s > slots[best].idle_s) best = static_cast<int>(i);
  }
  return best;
}

// True when a new session's request has waited long enough to take a protected slot.
inline bool protect_lift_due(double protect_s, double waited_s) { return protect_s > 0 && waited_s >= protect_s; }

// The slot a new session's request takes in the scheduler: lru_slot under protection and `pinned` (the running
// requests' sessions and those any queued request continues); when there is none and the request has waited the
// window, lru_slot without protection under `pinned_ahead` (the running requests' sessions and those the requests
// queued ahead of it continue). `lifted` is set when the slot comes from the second look.
inline int new_session_slot(const std::vector<SlotState>& slots, double protect_s, double waited_s,
                            const std::vector<bool>& pinned, const std::vector<bool>& pinned_ahead, bool* lifted) {
  if (lifted) *lifted = false;
  int s = lru_slot(slots, protect_s, pinned);
  if (s >= 0 || !protect_lift_due(protect_s, waited_s)) return s;
  s = lru_slot(slots, 0, pinned_ahead);
  if (lifted) *lifted = s >= 0;
  return s;
}

// TRUE_FORK, fork admission: which queued requests fork an idle resident session into a slot of their own
// (Engine::fork_session, then a prefill of their own suffix only, which is what continuing the session in place
// computes) instead of moving that session on. Without it the first of k branches of one context continues the
// session that holds the context, the others wait for it and then find only checkpoints: they re-read the context
// (39 s per branch at 100K, eng-fork-vs-sglang-1). Only where a request runs changes, never what it computes.
//
// For each source session f: the request that continues f in place is the thread f is bound with (its owner) when it
// is queued, else the last queued request that continues f and is not another thread's; every other request whose
// source is f forks it. A request bound with another thread's key always forks (the owner's next turn, or its next
// branch, comes back to f). The continuer of f, and every other request that would continue f in place, yields while
// a fork of f waits (so f is not moved on before its branches start), for at most kForkYieldSeconds of that fork's
// wait. With a single slot nothing forks.
constexpr double kForkYieldSeconds = 30;

enum class ForkAdmit { kPlain, kFork, kYield };

// One queued request as the policy sees it.
struct ForkQuery {
  int source = -1;         // the idle session it could fork (Engine::fork_source), -1 none
  int continues = -1;      // the session it continues in place (Engine::match_session), -1 a new session
  bool owner = false;      // it is the thread `continues` is bound with (both keyed with the same key)
  bool other_key = false;  // it and `source` are bound with keys, different ones
  double waited_s = 0;     // seconds it has been queued
};

inline std::vector<ForkAdmit> fork_admit(const std::vector<ForkQuery>& q, int sessions) {
  const size_t n = q.size();
  std::vector<ForkAdmit> out(n, ForkAdmit::kPlain);
  if (sessions < 2) return out;
  auto wants = [&](size_t k, int f) { return q[k].source == f || q[k].continues == f; };
  for (size_t j = 0; j < n; ++j) {
    const int f = q[j].source;
    if (f < 0 || q[j].owner) continue;
    if (q[j].other_key) {
      out[j] = ForkAdmit::kFork;
      continue;
    }
    // Not another thread's: it forks unless it is f's continuer (no owner queued, and the last such request).
    bool continuer = true;
    for (size_t k = 0; k < n && continuer; ++k) {
      if (k == j) continue;
      if (q[k].owner && q[k].continues == f) continuer = false;
      if (k > j && wants(k, f) && !q[k].owner && !q[k].other_key) continuer = false;
    }
    if (!continuer) out[j] = ForkAdmit::kFork;
  }
  for (size_t j = 0; j < n; ++j) {
    if (out[j] == ForkAdmit::kFork) continue;
    const int f = q[j].continues >= 0 ? q[j].continues : q[j].source;
    if (f < 0) continue;
    for (size_t k = 0; k < n; ++k)
      if (out[k] == ForkAdmit::kFork && q[k].source == f && q[k].waited_s < kForkYieldSeconds) {
        out[j] = ForkAdmit::kYield;
        break;
      }
  }
  return out;
}

// Where one queued request goes at this look of the scheduler, before its KV-page and LoRA checks: its slot (-1: it
// waits), the session it forks (-1: none), whether the slot takes a new session, and whether protection was lifted.
struct SlotPick {
  int slot = -1;
  int from = -1;
  bool fresh = false;
  bool lifted = false;
};

// plan_slots under the admission `admit` (fork_admit's, or every request plain).
inline std::vector<SlotPick> plan_slots_with(const std::vector<ForkQuery>& q, const std::vector<SlotState>& slots,
                                             const std::vector<bool>& busy, double protect_s,
                                             const std::vector<ForkAdmit>& admit) {
  std::vector<bool> pinned = busy;
  for (size_t j = 0; j < q.size(); ++j) {
    if (q[j].continues >= 0) pinned[q[j].continues] = true;
    if (admit[j] == ForkAdmit::kFork) pinned[q[j].source] = true;
  }
  std::vector<SlotPick> out(q.size());
  for (size_t j = 0; j < q.size(); ++j) {
    if (admit[j] == ForkAdmit::kYield) continue;  // its session's forks start first
    SlotPick& p = out[j];
    p.from = admit[j] == ForkAdmit::kFork ? q[j].source : -1;
    if (p.from < 0 && q[j].continues >= 0) {
      if (!busy[q[j].continues]) p.slot = q[j].continues;
      continue;
    }
    p.fresh = true;
    std::vector<bool> ahead = busy;  // the running requests' sessions and those the requests ahead of this one continue
    for (size_t k = 0; k < j; ++k) {
      if (q[k].continues >= 0) ahead[q[k].continues] = true;
      if (admit[k] == ForkAdmit::kFork) ahead[q[k].source] = true;
    }
    if (p.from >= 0) ahead[p.from] = true;  // never the slot it forks
    p.slot = new_session_slot(slots, protect_s, q[j].waited_s, pinned, ahead, &p.lifted);
  }
  return out;
}

// The scheduler's slot plan for the queued requests `q`, in queue order (q[j].continues: the session it continues in
// place, Engine::match_session; q[j].source: the idle session it could fork, -1 without fork admission), over `slots`
// with `busy` the slots running requests hold. Sessions that a running request holds, a queued request continues or a
// fork forks are pinned, so a new session never takes them. A request that continues a running request's session
// waits for it (one request per session at a time); a new session's slot is new_session_slot's, never the slot the
// request forks.
//
// Fork admission never leaves the engine idle: when nothing runs and it places no request, the plan is the one without
// fork admission, where every request that shares a session's prefix continues that session in place. A fork needs a
// second slot, and only a running request's end frees one; with nothing running, two queued forks of two parents in a
// two-slot table each pinned the other's only destination and waited until a client gave up.
inline std::vector<SlotPick> plan_slots(const std::vector<ForkQuery>& q, const std::vector<SlotState>& slots,
                                        const std::vector<bool>& busy, double protect_s) {
  const std::vector<ForkAdmit> admit = fork_admit(q, static_cast<int>(slots.size()));
  std::vector<SlotPick> out = plan_slots_with(q, slots, busy, protect_s, admit);
  const bool idle = std::none_of(busy.begin(), busy.end(), [](bool b) { return b; });
  const bool placed = std::any_of(out.begin(), out.end(), [](const SlotPick& p) { return p.slot >= 0; });
  const bool forks = std::any_of(admit.begin(), admit.end(), [](ForkAdmit a) { return a != ForkAdmit::kPlain; });
  if (idle && !placed && forks) out = plan_slots_with(q, slots, busy, protect_s, std::vector<ForkAdmit>(q.size()));
  return out;
}

// One resident session as the binding rule sees it (Engine::match_session): its history, where its last prompt's last
// turn starts, and whether it carries the request's key. Sessions of another scope or with no prompt are left out.
struct BindView {
  const std::vector<int>* history = nullptr;
  int turn_start = 0;
  bool keyed = false;
};

// The session a prompt continues, or -1 (a new session): bound only when the prompt extends it, that is their common
// prefix covers every complete message of the session's last prompt (reaches turn_start), the longest such prefix
// winning and the key's session on a tie. A prompt that extends none, a compacted conversation among them, takes a new
// session even when its key names a resident one: it never resumes inside the session whose history it dropped, as
// before the thread-id header became the key. Falling back to the key's own session resumed about 20 compacted agent
// requests per SWE-bench night there and coincided with a few tasks lost; a new session reads the same prefix from
// the checkpoint store. The old session stays an ordinary LRU victim (a thread-id key protects nothing).
inline int bound_session(const std::vector<int>& prompt, const std::vector<BindView>& sessions) {
  int best = -1, best_lcp = 0;
  for (size_t i = 0; i < sessions.size(); ++i) {
    const std::vector<int>& h = *sessions[i].history;
    const size_t n = std::min(h.size(), prompt.size());
    size_t lcp = 0;
    while (lcp < n && h[lcp] == prompt[lcp]) ++lcp;
    if (static_cast<int>(lcp) < sessions[i].turn_start) continue;  // merely overlapping (a shared system prompt)
    if (static_cast<int>(lcp) > best_lcp || (static_cast<int>(lcp) == best_lcp && sessions[i].keyed)) {
      best = static_cast<int>(i);
      best_lcp = static_cast<int>(lcp);
    }
  }
  return best;
}

// How much of a session's history a prompt that resumes on that session's KV may read: their common prefix, but only
// as far as a prefill wrote that KV (`prefilled`). A decode writes its output's KV through the rows path, whose sums
// differ from a prefill's in the last bits, so a resume past that point answers differently from one whose source
// prefilled the same tokens: in the 50K fork probe, 14 decoded positions changed the text of every fork that read them.
// Only which session lends the prefix (or a shorter one) changes, never the tokens computed past it.
inline int lendable_prefix(const std::vector<int>& history, int prefilled, const std::vector<int>& prompt) {
  const size_t n = std::min({history.size(), prompt.size(), static_cast<size_t>(std::max(prefilled, 0))});
  size_t i = 0;
  while (i < n && history[i] == prompt[i]) ++i;
  return static_cast<int>(i);
}

}  // namespace ragon
