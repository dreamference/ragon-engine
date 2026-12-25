// Whose conversation a session's history is: Session::history_key, the prompt_cache_key it was read under (empty: none,
// or a request without a key). Session::key is not that: binding a request sets it before the request's prompt has
// replaced anything, and a request that is then refused, or goes back to the queue for KV pages, leaves its key on what
// the two prompts share.
//
//   - take_history: the bound request's conversation takes the session over. Called where the earlier history is given
//     up, after everything that can refuse the prompt (Engine::begin_prefill, Engine::fork_session);
//   - cut_history: the history loses its end. The session's own conversation goes on from the cut; another's is gone
//     with the first token it loses, and what is left is no conversation's;
//   - forget_history: nothing is left.
//
// GET /histories names what a server no longer holds from this one value (serve/history_journal.hpp). No Engine here,
// so tests/history_journal_tests.cpp checks the rule without a GPU.
#pragma once

#include <cstddef>

namespace ragon {

template <class Session>
void take_history(Session& s) {
  s.history_key = s.key;
}

template <class Session>
void cut_history(Session& s, size_t n) {
  if (n >= s.history.size()) return;
  s.history.resize(n);
  if (s.history_key != s.key) s.history_key.clear();
}

template <class Session>
void forget_history(Session& s) {
  s.history.clear();
  s.history_key.clear();
}

}  // namespace ragon
