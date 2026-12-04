// Arrivals read together (serve/arrival.hpp); host only.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "serve/arrival.hpp"

namespace {

using namespace ragon::serve;
using std::chrono::milliseconds;
using std::chrono::seconds;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

const auto t0 = std::chrono::steady_clock::time_point() + std::chrono::hours(1);

ArrivalSeat reading(int left, int at_ms = 0) {
  ArrivalSeat s;
  s.prefilling = true;
  s.left = left;
  s.received = t0 + milliseconds(at_ms);
  s.waiting = s.received;
  return s;
}

// prefill_next one second after t0: no seat built by reading() has waited kPrefillWaitBound yet.
int next(const std::vector<ArrivalSeat>& seats, bool last_oldest) {
  return prefill_next(seats, last_oldest, t0 + seconds(1));
}

ArrivalSeat writing(int passes, int at_ms = 0) {
  ArrivalSeat s;
  s.passes = passes;
  s.received = t0 + milliseconds(at_ms);
  return s;
}

}  // namespace

int main() {
  // Four prompts sent at once: the shortest is read first, then the next shortest, until all are read.
  expect(arrival_pick({reading(2600), reading(2500, 10), reading(2700, 20), reading(2550, 30)}) == 1,
         "four arrivals: the shortest prefill runs first");
  expect(arrival_pick({writing(0), reading(2600, 10), reading(2700, 20), reading(2550, 30)}) == 3,
         "a peer that finished reading but has not decoded keeps the others' prefills ahead");
  expect(arrival_pick({writing(0), writing(0, 10), writing(0, 20), writing(0, 30)}) == -1, "nothing waiting: none");

  // A stream that has decoded is guarded by the floor: no prefill runs ahead of it.
  expect(arrival_pick({writing(1), reading(2600, 10)}) == -1, "a request that has run a decode pass is no peer");
  // A request admitted from the queue long after the others: they are writing, so it is read beside them.
  expect(arrival_pick({writing(200), writing(180, 5), reading(2600, 40000)}) == -1,
         "a queued request admitted later does not stall the writing streams");
  // Received outside the window: not one arrival, even before any decode pass.
  expect(arrival_pick({writing(0), reading(2600, 600)}) == -1, "received 600 ms apart: two arrivals");
  expect(arrival_pick({writing(0), reading(2600, -600)}) == -1, "received 600 ms before: two arrivals");
  expect(arrival_pick({writing(0), reading(2600, 499)}) == 1, "received 499 ms apart: one arrival");

  // A long prompt is never waited for.
  expect(arrival_pick({writing(0), reading(kArrivalShort + 1, 10)}) == -1, "a long prompt is read beside the decoding");
  expect(arrival_pick({writing(0), reading(kArrivalShort, 10)}) == 1, "at kArrivalShort left it is still read ahead");

  // Only the globally shortest waiting prefill is ever forced, the order the scheduler's yield keeps, so a forced
  // prefill never yields to a shorter one (no turn without progress).
  expect(arrival_pick({reading(kArrivalShort + 5000), reading(300, 10)}) == 1, "the short one, not the long one");
  expect(arrival_pick({writing(0), reading(9000, 10), reading(300, 20)}) == 2, "shortest among peers");
  // A chunk in flight on the side stream is not waiting: the shortest of the rest is.
  ArrivalSeat side = reading(100, 10);
  side.side_flight = true;
  expect(arrival_pick({side, reading(2600, 20)}) == 1, "a prefill in flight on the side stream is skipped");
  expect(arrival_pick({side}) == -1, "only a side flight: none");

  // prefill_next: the oldest waiting prefill and the shortest waiting one take turns; in flight is not waiting.
  expect(next({reading(180000, 0), reading(3000, 50)}, true) == 1, "after the oldest's chunk, the shortest");
  expect(next({reading(180000, 0), reading(3000, 50)}, false) == 0, "after another chunk, the oldest");
  expect(next({reading(30000, 5000), reading(180000, 0), reading(101000, 10)}, true) == 0,
         "the shortest, not the first received, on the shortest's turn");
  expect(next({reading(800, 10), reading(800, 20), reading(90000, 30)}, true) == 0,
         "equal lengths: the first received");
  expect(next({writing(3), reading(180000, 0)}, true) == 1, "one waiting: it reads whoever went last");
  expect(next({writing(3), writing(0)}, false) == -1, "nothing waiting: none");
  ArrivalSeat flying = reading(500, 0);
  flying.side_flight = true;
  expect(next({flying, reading(40000, 10)}, false) == 1, "a prefill in flight is not waiting");
  ArrivalSeat held = reading(180000, 0);
  held.held = true;
  expect(next({held, reading(40000, 10), reading(900, 20)}, false) == 2,
         "the chosen prefill held by the floor: a short one reads in its hold");
  expect(next({held, reading(40000, 10)}, false) == 0, "no long prompt reads in the chosen one's hold");
  // The bound: a prefill that has waited kPrefillWaitBound since its last chunk reads next, the first received of
  // several; its turn, the append in a hold and the shortest wait.
  ArrivalSeat waited = reading(30000, 500);
  waited.waiting = t0 + seconds(1) - kPrefillWaitBound;
  expect(next({reading(180000, 0), waited, reading(900, 900)}, false) == 1 &&
             next({reading(180000, 0), waited, reading(900, 900)}, true) == 1,
         "neither oldest nor shortest, waited the bound: it reads on either turn");
  expect(next({held, waited, reading(900, 900)}, false) == 1, "a prefill that waited the bound goes before an append");
  ArrivalSeat waited_old = reading(101000, 200);
  waited_old.waiting = waited.waiting - seconds(30);
  expect(next({reading(180000, 0), waited, waited_old}, true) == 2 && next({reading(180000, 0), waited_old, waited}, true) == 1,
         "several waited the bound: the first received, not the longest waiting");
  ArrivalSeat almost = reading(30000, 500);
  almost.waiting = t0 + seconds(1) - kPrefillWaitBound + milliseconds(1);
  expect(next({reading(180000, 0), almost, reading(900, 900)}, true) == 2, "a millisecond under the bound: the turns");
  ArrivalSeat flying_waited = waited;
  flying_waited.side_flight = true;
  expect(next({reading(180000, 0), flying_waited}, true) == 0, "a chunk in flight is not waiting, whatever its clock");
  expect(prefill_oldest({held, reading(900, 20)}, 1) == false, "a short one in the hold leaves the oldest its turn");
  expect(prefill_oldest({flying, reading(40000, 10)}, 1) && !prefill_oldest({reading(9, 0), reading(9, 10)}, 1),
         "the oldest waiting seat");
  // The ten-conversation mix on a clock (eng-paged-long-starve f126-r2: this replay's order without the bound gives
  // cold first turns 30K 138/260/384 s, 100K 807/1230 s, 180K 2003/2766 s, measured 132/223/340, 766/1199, 2064/2969):
  // each chunk reads 1024 tokens in 1.2 s on the side stream, one at a time, and the floor then holds that prefill 3 s
  // (a new prompt too, from its arrival; an append is not held); the side stream waits out the chosen prefill's hold
  // unless an append reads in it. Received in stream order: three 2K, three 30K, two 101K and two 182K prompts; then
  // a one-chunk append every 6 s, a 31K follow-up read again from the start every 400 s from 300 s, and the two 100K
  // conversations' second turns read again from the start at 900 and 1100 s. With the bound every prompt moves: both
  // 182K prompts are read within 2400 s, the 100K ones within 1300 s, a 31K follow-up within 500 s of coming, an
  // append in a few seconds, no waiting prefill goes the bound + 10 s without a chunk, and the side stream still idles.
  {
    struct Sim {
      ArrivalSeat seat;
      double at = 0, ready = 0, last = 0, done = -1;
      int size = 0;
      bool later = false;  // received after the first turns
    };
    std::vector<Sim> s;
    const auto clock = [](double t) { return t0 + milliseconds(static_cast<long>(t * 1000)); };
    auto add = [&](int left, double at, bool later = false) {
      Sim m;
      m.seat = reading(left, static_cast<int>(at * 1000));
      m.at = m.last = at;
      m.later = later;
      m.size = left;
      m.ready = at + (left > 1024 ? 3 : 0);
      s.push_back(m);
    };
    for (int i = 0; i < 3; ++i) add(2000, 0.01 * i);
    for (int i = 0; i < 3; ++i) add(30000, 0.03 + 0.01 * i);
    for (int i = 0; i < 2; ++i) add(101000, 0.06 + 0.01 * i);
    for (int i = 0; i < 2; ++i) add(182000, 0.08 + 0.01 * i);
    std::vector<std::pair<double, int>> later;  // (time, prompt tokens)
    for (double t = 5; t < 3000; t += 6) later.push_back({t, 900});
    for (double t = 300; t < 3000; t += 400) later.push_back({t, 31000});
    later.push_back({900, 101000});
    later.push_back({1100, 101000});
    std::sort(later.begin(), later.end());
    size_t li = 0;
    double t = 0, idle = 0, longest_gap = 0, follow_up_worst = 0, append_worst = 0;
    bool last_oldest = false;
    while (t < 3000) {
      for (; li < later.size() && later[li].first <= t; ++li) add(later[li].second, later[li].first, true);
      const double next_at = li < later.size() ? later[li].first : 3000;
      std::vector<ArrivalSeat> seats;
      for (auto& m : s) {
        m.seat.held = m.seat.prefilling && t < m.ready;
        m.seat.waiting = clock(m.last);
        seats.push_back(m.seat);
      }
      const int i = prefill_next(seats, last_oldest, clock(t));
      if (i < 0) {
        t = next_at;
        continue;
      }
      if (t < s[i].ready) {  // the chosen prefill's hold: the side stream idles until it ends, or something comes
        const double until = std::min(s[i].ready, next_at);
        idle += until - t;
        t = until;
        if (t < s[i].ready) continue;
      }
      last_oldest = prefill_oldest(seats, i);
      for (const auto& m : s)
        if (m.seat.prefilling) longest_gap = std::max(longest_gap, t - m.last);
      Sim& m = s[i];
      t += 1.2;
      m.seat.left = std::max(0, m.seat.left - 1024);
      m.seat.prefilling = m.seat.left > 0;
      m.last = t;
      m.ready = t + (m.seat.left > 1024 ? 3 : 0);
      if (m.seat.prefilling) continue;
      m.done = t;
      if (m.later && m.size == 900) append_worst = std::max(append_worst, t - m.at);
      if (m.later && m.size == 31000) follow_up_worst = std::max(follow_up_worst, t - m.at);
    }
    std::printf("mix: 182K read at %.0f and %.0f s, 101K at %.0f and %.0f s, the slowest 31K follow-up %.0f s, the "
                "slowest append %.1f s, longest wait between chunks %.1f s, side stream reading %.0f %%\n",
                s[8].done, s[9].done, s[6].done, s[7].done, follow_up_worst, append_worst, longest_gap,
                100 * (1 - idle / t));
    expect(s[8].done > 0 && s[9].done > 0 && s[9].done < 2400, "both 182K prompts are read within 2400 s");
    expect(s[6].done > 0 && s[7].done > 0 && s[7].done < 1300, "both 101K prompts are read within 1300 s");
    expect(follow_up_worst > 0 && follow_up_worst < 500, "a 31K follow-up read again is read within 500 s");
    expect(append_worst < 30, "an append waits seconds");
    expect(longest_gap < std::chrono::duration<double>(kPrefillWaitBound).count() + 10,
           "no waiting prefill goes the bound + 10 s without a chunk");
    expect(idle / t > 0.1, "the side stream still idles in the floor's holds");
  }

  if (failures) return 1;
  std::printf("arrival tests passed\n");
  return 0;
}
