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
// A waiting prefill that has read nothing for this long takes the next chunk (prefill_next). 30 s: each long prompt
// waiting adds at most one ~1 s chunk per 30 s to the side stream, which kept the ten-conversation mix's output
// (GB10: 51.8-53.1 against 47.6-49.6 tokens/s before); at 10 s the side stream read 70 % of the time and the output
// fell to 40.
inline constexpr auto kPrefillWaitBound = std::chrono::seconds(30);

struct ArrivalSeat {
  bool prefilling = false;
  bool side_flight = false;  // one of its chunks is in flight on the side stream
  int left = 0;              // prompt tokens still to read
  int passes = 0;            // decode passes it has run
  std::chrono::steady_clock::time_point received;
  bool held = false;  // the decode floor holds its next chunk
  std::chrono::steady_clock::time_point waiting;  // since its last chunk ended, or its prefill began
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

// The prefill that takes the next chunk when several wait (BATCHING §5.5; waiting: prefilling, no chunk in flight).
// One bound first: a prefill that has waited kPrefillWaitBound since its last chunk reads next, the one received first
// when several have. Otherwise the oldest waiting one and the shortest waiting one take turns: a follow-up's append or
// a short prompt waits about one chunk, and the oldest prompt reads every other chunk however many shorter ones
// arrive. The chosen prefill's decode-floor hold is waited out, but by a short prefill (at most kArrivalShort tokens
// left: an append), which reads in it and leaves the turn as it was.
// Why each part (ten conversations of 2K to 180K tokens, a 32 GB page pool): shortest-first with a 5 s yield read a
// 180K prompt at 109 tokens/s (1671 s to its first token); the two turns alone left a prompt that is neither oldest
// nor shortest unread (a 30K follow-up read again from the start waited over 800 s, the second 180K prompt ~2950 s);
// reading every long prompt in a hold took the mix's output from 49 to 38 tokens/s; strict arrival order put a 30K
// follow-up behind every older long prompt.
// `last_oldest`: the last chunk went to the oldest waiting prefill. Returns the index, or -1 when none waits.
inline int prefill_next(const std::vector<ArrivalSeat>& seats, bool last_oldest, std::chrono::steady_clock::time_point now) {
  int oldest = -1, shortest = -1, free_short = -1, overdue = -1;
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
    if (now - s.waiting >= kPrefillWaitBound && (overdue < 0 || s.received < seats[overdue].received)) overdue = i;
  }
  if (overdue >= 0) return overdue;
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
