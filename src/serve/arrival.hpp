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

}  // namespace ragon::serve
