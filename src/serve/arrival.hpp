// Arrivals read together: which waiting prefill runs ahead of the decode passes when several conversations arrive at
// once.
//
// Requests received within kArrivalWindow of each other are one arrival. While every decoding request is such a peer
// of the shortest waiting prefill, and that prefill has at most kArrivalShort tokens left, it runs ahead of their
// decode passes in whole chunks on the main stream (the scheduler's gang path, so the arrival's short prefills go in
// one joint pass). The decode floor guards a stream's established write speed; a peer has none yet, and reading its
// prompt beside the others' steps only delays every peer's first token (four 2.6K prompts sent at once: first tokens
// at 1.1, 3.5, 9.0 and 11.6 s on 46ab425, about 1, 2, 3 and 4 s read back to back).
//
// A request that has run a decode pass is no peer, so the floor still guards it: one admitted from the queue after
// the others started writing is read beside them as before. The pick is always the shortest prefill waiting, the
// order the scheduler's yield keeps; when that one is not an arrival's, none is forced (a forced longer one would
// only yield to it again). A prefill with a chunk in flight on the side stream is not waiting.
//
// Only the order of units changes: every chunk runs in its own session's state, as it would alone.
// Host only: no Engine, so tests/arrival_tests.cpp checks the policy without a GPU.
#pragma once

#include <chrono>
#include <vector>

namespace ragon::serve {

inline constexpr auto kArrivalWindow = std::chrono::milliseconds(500);
inline constexpr int kArrivalShort = 8192;  // about 3 s of reading at 2.6K tokens/s: a long prompt is never waited for

struct ArrivalSeat {
  bool prefilling = false;
  bool side_flight = false;  // one of its chunks is in flight on the side stream
  int left = 0;              // prompt tokens still to read
  int passes = 0;            // decode passes it has run
  std::chrono::steady_clock::time_point received;
};

// The index of the prefill to run ahead of the decode passes, or -1 for none.
inline int arrival_pick(const std::vector<ArrivalSeat>& seats) {
  int first = -1;
  for (int i = 0; i < static_cast<int>(seats.size()); ++i)
    if (seats[i].prefilling && !seats[i].side_flight && (first < 0 || seats[i].left < seats[first].left)) first = i;
  if (first < 0 || seats[first].left > kArrivalShort) return -1;
  const auto t = seats[first].received;
  for (const auto& o : seats)
    if (!o.prefilling && (o.passes > 0 || o.received - t >= kArrivalWindow || t - o.received >= kArrivalWindow))
      return -1;
  return first;
}

// Siblings read together: forks of one context sent at once prefill in one joint pass only if each is queued before
// that pass starts. A fork whose prefill takes two passes (cut at a message end) leaves a sibling the whole first pass
// to arrive in, about 130 ms; one whose prefill ends in its next pass leaves it only the 7.5 ms the scheduler takes to
// start the fork, and a sibling queued later prefills alone after it. A sibling's request can then still be in
// parsing and tokenizing on an HTTP thread: two 100K forks reached the queue 49 ms apart. So after admitting such a
// fork, while a generation request is still being read and nothing decodes, the scheduler waits for it, at most
// kSiblingHold. A fork with no request being read starts at once; a decoding stream is never held.
inline constexpr auto kSiblingHold = std::chrono::milliseconds(64);

// Whether the scheduler keeps waiting for a sibling: the last job admitted is a fork whose prefill ends in its next
// pass (`fork_one_pass`), nothing is queued, `reading` generation requests are being read, none of the running
// requests decodes, and it has waited `waited` so far.
inline bool sibling_hold(bool fork_one_pass, bool queue_empty, int reading, bool decoding,
                         std::chrono::steady_clock::duration waited) {
  return fork_one_pass && queue_empty && reading > 0 && !decoding && waited < kSiblingHold;
}

}  // namespace ragon::serve
