// Arrivals read together (serve/arrival.hpp); host only.
#include <chrono>
#include <cstdio>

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

  // A fork whose prefill ends in its next pass waits for a sibling still being read, so the two prefill in one pass;
  // never longer than kSiblingHold.
  using ms = std::chrono::milliseconds;
  expect(sibling_hold(true, true, 1, false, ms(0)), "a fork waits while a request is being read");
  expect(sibling_hold(true, true, 1, false, ms(49)), "a sibling 49 ms behind is still waited for");
  expect(!sibling_hold(true, true, 1, false, kSiblingHold), "the wait ends at kSiblingHold");
  expect(kSiblingHold >= ms(50) && kSiblingHold <= ms(100), "the hold covers a 100K sibling and stays short");
  expect(!sibling_hold(true, true, 0, false, ms(0)), "no request being read: a lone fork starts at once");
  expect(!sibling_hold(true, false, 1, false, ms(0)), "a queued sibling is admitted, not waited for");
  expect(!sibling_hold(true, true, 1, true, ms(0)), "a decoding stream is never held");
  expect(!sibling_hold(false, true, 1, false, ms(0)), "only a fork whose prefill ends in its next pass waits");

  if (failures) return 1;
  std::printf("arrival tests passed\n");
  return 0;
}
