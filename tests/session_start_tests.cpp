// Where a request starts on the Metal serve's session slots (core/session_start.hpp): the extend, the snapshots and
// the reopen of a whole kept prompt (eng-mac-session-reopen); host only.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/session_start.hpp"

namespace {

using ragon::session_start;
using ragon::Start;
using ragon::StartSlot;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

struct S {
  std::vector<uint32_t> fed;
  std::vector<int> pos;
  std::vector<char> full;
  bool busy = false;
  uint64_t scope = 0;
};

Start start(const std::vector<uint32_t>& ids, const std::vector<S>& ss, bool reopen, uint64_t scope = 0) {
  std::vector<StartSlot> v;
  for (const S& s : ss) v.push_back(StartSlot{&s.fed, &s.pos, &s.full, s.scope, s.busy});
  return session_start(ids, scope, v, reopen);
}

std::vector<uint32_t> seq(int n, uint32_t base = 100) {
  std::vector<uint32_t> v;
  for (int i = 0; i < n; ++i) v.push_back(base + uint32_t(i));
  return v;
}

}  // namespace

int main() {
  const std::vector<uint32_t> p = seq(32);
  // The replay row: the same prompt again after a 1-token answer (fed == the prompt, a full snapshot at P).
  {
    std::vector<S> ss{{p, {32, -1}, {1, 0}}};
    const Start a = start(p, ss, true);
    expect(a.slot == 0 && a.snap == 0 && a.reuse == 32, "reopen: the full snapshot at P, nothing read");
    const Start b = start(p, ss, false);
    expect(b.slot == -1 && b.reuse == 0, "reopen off: a re-read, as before (fed == prompt cannot be extended)");
  }
  // After a longer answer: fed = prompt + answer; the snapshot at P still matches the prompt.
  {
    std::vector<uint32_t> f = p;
    for (uint32_t t : seq(10, 900)) f.push_back(t);
    std::vector<S> ss{{f, {32}, {1}}};
    const Start a = start(p, ss, true);
    expect(a.snap == 0 && a.reuse == 32, "reopen after an answer");
  }
  // A snapshot at P without its logits row (the extend point) is never a start for that same prompt.
  {
    std::vector<S> ss{{p, {32, 16}, {0, 1}}};
    const Start a = start(p, ss, true);
    expect(a.snap == 1 && a.reuse == 16, "a snapshot at P without logits: the best one below it");
  }
  // A prompt that extends the slot's sequence: the extend, also with reopen.
  {
    std::vector<uint32_t> longer = p;
    longer.push_back(7);
    std::vector<S> ss{{p, {32}, {1}}};
    const Start a = start(longer, ss, true);
    expect(a.slot == 0 && a.snap == -1 && a.reuse == 32, "extend: the slot's own sequence");
    const Start b = start(longer, ss, false);
    expect(b.slot == 0 && b.snap == -1 && b.reuse == 32, "extend with reopen off");
  }
  // A busy slot is never extended; its full snapshot at P may be forked (copied into another slot).
  {
    std::vector<S> ss{{p, {32}, {1}, true}, {{}, {-1}, {0}}};
    const Start a = start(p, ss, true);
    expect(a.slot == 0 && a.snap == 0 && a.reuse == 32, "fork from a busy slot's full snapshot");
  }
  // A shorter prompt than the kept one: snapshots inside it only; a full one at its own length is a reopen.
  {
    std::vector<uint32_t> head(p.begin(), p.begin() + 20);
    std::vector<S> ss{{p, {32, 20, 8}, {1, 1, 0}}};
    expect(start(head, ss, true).reuse == 20, "a full snapshot at the shorter prompt's end");
    expect(start(head, ss, false).reuse == 8, "reopen off: the snapshot below it");
  }
  // A different prompt: a new sequence.
  {
    std::vector<S> ss{{p, {32}, {1}}};
    const Start a = start(seq(32, 5000), ss, true);
    expect(a.slot == -1 && a.reuse == 0, "no common prefix: new");
  }
  // The longest start wins across slots; a snapshot beats an extend of the same length (no copy in place).
  {
    std::vector<uint32_t> longer = p;
    longer.push_back(7);
    std::vector<S> ss{{seq(10), {}, {}}, {p, {32}, {0}}};
    const Start a = start(longer, ss, true);
    expect(a.slot == 1 && a.snap == -1 && a.reuse == 32, "the longer start (an extend of slot 1)");
  }
  // Exactly the rule before reopen when off: an empty prompt tail never yields reuse == P.
  {
    std::vector<S> ss{{p, {32, 31}, {1, 1}}};
    expect(start(p, ss, false).reuse == 31, "off: at most P - 1 kept");
  }
  // Only the request's own share scope: no extend, no snapshot and no reopen of another's slot, however long it is.
  {
    std::vector<uint32_t> longer = p;
    longer.push_back(7);
    std::vector<S> ss{{p, {32, 16}, {1, 1}, false, 5}, {seq(20), {8}, {0}, false, 9}, {p, {32}, {1}, true, 5}};
    for (const std::vector<uint32_t>& ids : {p, longer}) {
      expect(start(ids, ss, true, 0).slot == -1 && start(ids, ss, true, 7).slot == -1, "no slot of another scope");
      expect(start(ids, ss, true, 5).reuse == 32, "its own scope, as before");
      const Start a = start(ids, ss, true, 9);
      expect(a.slot == 1 && a.snap == -1 && a.reuse == 20, "its own shorter slot, not another scope's longer one");
    }
  }
  if (failures) return 1;
  std::printf("session_start: all passed\n");
  return 0;
}
