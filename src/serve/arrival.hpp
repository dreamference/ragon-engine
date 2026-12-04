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
// the others started writing is read beside them as before. The pick is always the shortest prefill waiting; when
// that one is not an arrival's, none is forced. A forced prefill does not yield to prefill_next's order (it would
// spin); it is short, and the order takes the shortest every other chunk. A prefill with a chunk in flight on the side
// stream is not waiting.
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
  bool held = false;  // the decode floor holds its next chunk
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

// The prefill that takes the next chunk when several wait (BATCHING §5.5): the oldest waiting one and the shortest
// waiting one take turns (waiting: prefilling, no chunk in flight). So a follow-up's append or a short prompt waits
// about one chunk, and the oldest prompt reads every other chunk however many shorter ones arrive. Before, the
// shortest always went first and a longer one took a chunk only after yielding 5 s: under the ten-conversation mix a
// 180K prompt read one chunk every 9.4 s (109 tokens/s, 1671 s to its first token). The chosen prefill's decode-floor
// hold is waited out, but by a short prefill (at most kArrivalShort tokens left: an append), which reads in it and
// leaves the turn as it was. Reading a long prompt in it passes the floor (tried: the side stream went from 59 % to
// 83 % in flight and the mix's output from 49 to 38 tokens/s). Strict arrival order was tried too: a 30K follow-up
// read again from the start waited out every older long prompt.
// `last_oldest`: the last chunk went to the oldest waiting prefill. Returns the index, or -1 when none waits.
inline int prefill_next(const std::vector<ArrivalSeat>& seats, bool last_oldest) {
  int oldest = -1, shortest = -1, free_short = -1;
  const auto shorter = [&](int i, int than) {
    return than < 0 || seats[i].left < seats[than].left ||
           (seats[i].left == seats[than].left && seats[i].received < seats[than].received);
  };
  for (int i = 0; i < static_cast<int>(seats.size()); ++i) {
    const ArrivalSeat& s = seats[i];
    if (!s.prefilling || s.side_flight) continue;
    if (oldest < 0 || s.received < seats[oldest].received) oldest = i;
    if (shorter(i, shortest)) shortest = i;
    if (!s.held && s.left <= kArrivalShort && shorter(i, free_short)) free_short = i;
  }
  const int pick = last_oldest ? shortest : oldest;
  return pick >= 0 && seats[pick].held && free_short >= 0 ? free_short : pick;
}

// Whether seat i is the oldest waiting prefill (for prefill_next's `last_oldest` as its chunk starts).
inline bool prefill_oldest(const std::vector<ArrivalSeat>& seats, int i) {
  for (int k = 0; k < static_cast<int>(seats.size()); ++k) {
    const ArrivalSeat& s = seats[k];
    if (k != i && s.prefilling && !s.side_flight && s.received < seats[i].received) return false;
  }
  return true;
}

}  // namespace ragon::serve
