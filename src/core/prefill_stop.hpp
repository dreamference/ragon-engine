// What a session holds after a prefill that ended before its prompt's end: its client left while the prompt was read,
// a chunk failed, or the prompt was refused after the session was bound. One rule for every such end
// (Engine::stop_prefill), with no Engine, so tests/prefill_stop_tests.cpp checks it without a GPU.
//
// The session keeps exactly the part of the stopped prompt that is computed, and says so:
//   - its history is the common prefix of what it held and the prompt (a chunk that did not finish added nothing, and
//     what an evicted session left behind goes);
//   - prompt_len and turn_start are that length: a prompt that extends the whole computed part continues the session
//     in place (the same request sent again reads only the rest), one that merely overlaps it does not. The stopped
//     prompt's own last turn was never read to its end, so no earlier bound is known;
//   - its KV pages past that length go back to the pool (a page another holder shares keeps that holder). Before,
//     the pages mapped for the whole prompt stayed: 940 pages for a 60,000-token prompt of which 2,048 tokens, 32
//     pages, were read;
//   - it protects nothing (slot_state): the protection window keeps a slot while an agent's tool runs, and here no
//     answer was given, so no tool runs. Before, a prompt_cache_key held the seat for the 30 s of the window against
//     every other request, and against its own repeat, which no session matched;
//   - with nothing computed the slot holds no session and no key;
//   - a prompt refused before it took the session over (core/history_key.hpp) that extends all of the history there
//     leaves the conversation that was there, whole and under its own key.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "core/session_slots.hpp"

namespace ragon {

// Applies the rule to `s` (history, history_key, prompt_len, turn_start, owned, key, stopped). `cut(n)` forgets the
// session's tokens from position n on (cut_history) and gives back its KV pages past them.
template <class Session, class Cut>
void stop_prefill_session(Session& s, const std::vector<int>& prompt, Cut cut) {
  const size_t n = std::min(s.history.size(), prompt.size());
  size_t held = 0;
  while (held < n && s.history[held] == prompt[held]) ++held;
  cut(held);
  s.prompt_len = held;
  s.turn_start = static_cast<int>(held);
  s.stopped = true;
  if (held == 0) {
    s.owned = false;
    s.key.clear();
    s.history_key.clear();
  } else if (!s.history_key.empty()) {
    s.key = s.history_key;
  }
}

// True for a session a prompt can continue or fork: it holds a session's tokens and knows where its prompt ends.
template <class Session>
bool holds_prompt(const Session& s) {
  return s.owned && !s.history.empty() && s.prompt_len > 0;
}

// The slot of `s` as the slot policy sees it, `idle_s` seconds after its last request.
template <class Session>
SlotState slot_state(const Session& s, double idle_s) {
  SlotState out;
  out.owned = s.owned;
  out.keyed = key_protects(s.key) && !s.stopped;
  out.idle_s = idle_s;
  return out;
}

}  // namespace ragon
