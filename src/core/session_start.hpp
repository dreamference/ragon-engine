// Where a request starts on the Metal serve's session slots (eng-metal-sessions-1, eng-mac-session-reopen): the rule
// behind Engine::run's lookup, with no model, so tests/session_start_tests.cpp checks it without a GPU.
//
// A request starts from the longest kept prefix of its prompt: the sequence a free slot holds when the prompt extends
// it (feeding at least one token), or a snapshot of a slot's state at a position inside the prompt's common prefix
// with that slot's sequence. A snapshot at the prompt's whole length P is usable only when it also kept the logits
// row of its last position (a "full" snapshot, taken right after a prompt was read): the request then reads nothing
// and picks its first token from those logits. A reopened 32K conversation re-read the whole prompt before that rule
// (35 s on an M5 Max) because the prefix was capped at P - 1 tokens and the only snapshot sat at P.
//
// Only a slot of the request's own share scope counts: how fast a prompt starts must not tell one client what another
// has sent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ragon {

// One slot as the rule sees it.
struct StartSlot {
  const std::vector<uint32_t>* fed = nullptr;  // the slot's sequence (prompt and the tokens fed after it)
  const std::vector<int>* snap_pos = nullptr;  // its snapshots' positions (-1: none)
  const std::vector<char>* snap_full = nullptr;  // a snapshot also holds its position's logits row
  uint64_t scope = 0;  // the share scope of the requests whose tokens these are
  bool busy = false;  // a running request owns the slot: it is never extended, but its snapshots may be forked
};

struct Start {
  int slot = -1;  // -1: a new sequence
  int snap = -1;  // -1: the slot's sequence itself (an extend)
  size_t reuse = 0;  // prompt tokens not read again
};

// reopen false: a snapshot at P is never used (the rule before eng-mac-session-reopen).
inline Start session_start(const std::vector<uint32_t>& ids, uint64_t scope, const std::vector<StartSlot>& slots,
                           bool reopen) {
  Start b;
  for (size_t s = 0; s < slots.size(); ++s) {
    if (slots[s].scope != scope) continue;
    const std::vector<uint32_t>& f = *slots[s].fed;
    const size_t lim = f.size() < ids.size() ? f.size() : ids.size();
    size_t L = 0;
    while (L < lim && f[L] == ids[L]) ++L;
    if (!slots[s].busy && !f.empty() && L == f.size() && L < ids.size() &&
        (L > b.reuse || (L == b.reuse && b.snap >= 0)))
      b = Start{int(s), -1, L};
    const std::vector<int>& sp = *slots[s].snap_pos;
    for (size_t k = 0; k < sp.size(); ++k) {
      const int p = sp[k];
      if (p <= 0 || size_t(p) > L || size_t(p) <= b.reuse) continue;
      const bool full = slots[s].snap_full && k < slots[s].snap_full->size() && (*slots[s].snap_full)[k];
      if (size_t(p) == ids.size() && !(reopen && full)) continue;
      b = Start{int(s), int(k), size_t(p)};
    }
  }
  return b;
}

}  // namespace ragon
