// Arrivals read together (serve/arrival.hpp); host only.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "serve/arrival.hpp"

namespace {

using namespace ragon::serve;
using std::chrono::milliseconds;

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
  return s;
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
  expect(prefill_next({reading(180000, 0), reading(3000, 50)}, true) == 1, "after the oldest's chunk, the shortest");
  expect(prefill_next({reading(180000, 0), reading(3000, 50)}, false) == 0, "after another chunk, the oldest");
  expect(prefill_next({reading(30000, 5000), reading(180000, 0), reading(101000, 10)}, true) == 0,
         "the shortest, not the first received, on the shortest's turn");
  expect(prefill_next({reading(800, 10), reading(800, 20), reading(90000, 30)}, true) == 0,
         "equal lengths: the first received");
  expect(prefill_next({writing(3), reading(180000, 0)}, true) == 1, "one waiting: it reads whoever went last");
  expect(prefill_next({writing(3), writing(0)}, false) == -1, "nothing waiting: none");
  ArrivalSeat flying = reading(500, 0);
  flying.side_flight = true;
  expect(prefill_next({flying, reading(40000, 10)}, false) == 1, "a prefill in flight is not waiting");
  ArrivalSeat held = reading(180000, 0);
  held.held = true;
  expect(prefill_next({held, reading(40000, 10), reading(900, 20)}, false) == 2,
         "the chosen prefill held by the floor: a short one reads in its hold");
  expect(prefill_next({held, reading(40000, 10)}, false) == 0, "no long prompt reads in the chosen one's hold");
  expect(prefill_oldest({held, reading(900, 20)}, 1) == false, "a short one in the hold leaves the oldest its turn");
  expect(prefill_oldest({flying, reading(40000, 10)}, 1) && !prefill_oldest({reading(9, 0), reading(9, 10)}, 1),
         "the oldest waiting seat");
  // The ten-conversation mix (eng-paged-long-starve r1, f13-r1) on a clock: each chunk reads 1024 tokens in 0.9 s on
  // the side stream, one at a time, and the floor then holds that prefill 3 s (a new prompt too, from its arrival; a
  // warm append is not held); the side stream waits out the chosen prefill's hold unless an append reads in it. A
  // 180K prompt is received first, then 101K, 101K and 30K prompts, a 31K follow-up read again from the start at
  // 300 s, and a one-chunk append every 6 s (three 2K and three 30K conversations' turns). The 180K prompt reads every
  // other chunk (under 1000 s: 109 tokens/s took 1671 s before), the 31K follow-up does not wait out the older long
  // prompts, the 100K prompts follow, an append reads in a hold and waits at most a few chunks, and the side stream
  // reads at least 40 % of the time.
  {
    struct Sim {
      ArrivalSeat seat;
      double ready = 0, done = -1;
    };
    std::vector<Sim> s;
    auto add = [&](int left, double at, double hold = 3) {
      Sim m;
      m.seat = reading(left, static_cast<int>(at * 1000));
      m.ready = at + hold;
      s.push_back(m);
    };
    add(182000, 0);
    add(101000, 1);
    add(101000, 2);
    add(30000, 3);
    double t = 0, next_append = 5, append_wait = 0, idle = 0;
    bool last_oldest = false;
    int follow_up = -1;
    int appends = 0;
    double first_done = -1;
    const auto prompts_left = [&] {
      for (const auto& m : s)
        if (m.seat.left != 900 && m.seat.prefilling) return true;
      return follow_up < 0;
    };
    while (prompts_left() && t < 5000) {
      for (; next_append <= t; next_append += 6) add(900, next_append, 0);
      if (follow_up < 0 && t >= 300) {
        follow_up = static_cast<int>(s.size());
        add(31000, 300);
      }
      std::vector<ArrivalSeat> seats;
      for (auto& m : s) {
        m.seat.held = m.seat.prefilling && t < m.ready;
        seats.push_back(m.seat);
      }
      const int i = prefill_next(seats, last_oldest);
      if (i < 0) {  // none waits (the 180K prompt is the first): until an append comes
        t = next_append;
        continue;
      }
      if (t < s[i].ready) {  // the chosen prefill's hold: the side stream idles until it ends, or an append comes
        const double until = std::min(s[i].ready, next_append);
        idle += until - t;
        t = until;
        if (t < s[i].ready) continue;
      }
      last_oldest = prefill_oldest(seats, i);
      Sim& m = s[i];
      if (m.seat.left == 900) {
        append_wait = std::max(append_wait, t - m.ready);
        ++appends;
      }
      t += 0.9;
      m.seat.left = std::max(0, m.seat.left - 1024);
      m.seat.prefilling = m.seat.left > 0;
      if (!m.seat.prefilling) m.done = t;
      if (i == 0 && !m.seat.prefilling) first_done = t;
      m.ready = t + 3;
    }
    const Sim& up = s[follow_up];
    std::printf("mix: 180K read at %.0f s, the 31K follow-up %.0f s after it came, the 100K prompts at %.0f and %.0f s, "
                "%d appends (longest wait %.1f s), side stream reading %.0f %%\n", first_done, up.done - 300, s[1].done,
                s[2].done, appends, append_wait, 100 * (1 - idle / t));
    expect(first_done > 0 && first_done < 1000, "the first-received long prompt is read within 1000 s");
    expect(up.done > 0 && up.done - 300 < 400 && up.done < s[1].done,
           "a 31K follow-up read again does not wait out the older long prompts");
    expect(s[1].done > 0 && s[2].done > 0 && s[2].done < 2000, "the 100K prompts are read by 2000 s");
    expect(append_wait < 3 * 0.9, "an append waits at most a few chunks");
    expect(idle / t < 0.6, "the side stream reads at least 40 % of the time");
  }

  if (failures) return 1;
  std::printf("arrival tests passed\n");
  return 0;
}
