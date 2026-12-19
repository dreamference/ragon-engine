// The step-graph bound (core/graph_cap.hpp): the batch graphs' live count plateaus at the cap however many
// session orders appear, the least recently used goes first, and a destroyed entry is made again on its next use. Host only.
#include <cstdio>
#include <map>
#include <tuple>
#include <vector>

#include "core/graph_cap.hpp"

namespace {
using namespace ragon::core;
int failures = 0, live = 0, destroyed = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}
struct Fake {  // stands for a BatchGraphs: counts as live once "captured"
  int handle = 0;
};
void kill(Fake& f) {
  if (f.handle) {
    --live;
    ++destroyed;
    f.handle = 0;
  }
}
void use(GraphLru<std::vector<int>, Fake>& m, const std::vector<int>& order) {
  Fake& f = m.touch(order, kill);
  if (!f.handle) {
    f.handle = 1;
    ++live;
  }
}

void plateaus_at_the_cap() {
  GraphLru<std::vector<int>, Fake> m(8);
  // 12 sessions: every ordered pair and triple is a distinct order, far more than the cap.
  for (int a = 0; a < 12; ++a)
    for (int b = 0; b < 12; ++b)
      for (int c = 0; c < 12; ++c) {
        use(m, {a, b, c});
        expect(m.size() <= 8 && live <= 8, "never above the cap");
      }
  expect(m.size() == 8 && live == 8, "settles at the cap");
  expect(m.evictions() == 12 * 12 * 12 - 8, "one eviction per new order past the cap");
}

void least_recently_used_goes_first() {
  live = 0;
  GraphLru<std::vector<int>, Fake> m(3);
  use(m, {1});
  use(m, {2});
  use(m, {3});
  use(m, {1});  // 2 is now the oldest
  use(m, {4});
  const int before = destroyed;
  use(m, {1});
  use(m, {3});
  use(m, {4});
  expect(destroyed == before, "1, 3 and 4 are all still held");
  use(m, {2});  // evicts 1 (the oldest of 1, 3, 4 after the touches above is 1)
  expect(destroyed == before + 1, "2 was evicted and comes back as a new entry");
  expect(live == 3, "three live");
}

void unbounded_when_cap_is_zero() {
  live = 0;
  GraphLru<std::vector<int>, Fake> m(0);
  for (int i = 0; i < 500; ++i) use(m, {i});
  expect(m.size() == 500 && m.evictions() == 0, "cap 0 keeps everything (the old behaviour)");
  m.clear(kill);
  expect(m.size() == 0 && live == 0, "clear destroys all");
}

void small_maps_flush_at_the_cap() {
  std::map<std::tuple<int, int, int>, int> m;
  int flushed = 0;
  auto d = [&](int&) { ++flushed; };
  for (int i = 0; i < 100; ++i) {
    slot_in_capped(m, std::make_tuple(i, 0, 0), 10, d) = 1;
    expect(m.size() <= 10, "map within cap");
  }
  expect(m.size() == 10 && flushed == 90, "flushed 9 x 10 entries");
  const int f0 = flushed;
  slot_in_capped(m, std::make_tuple(99, 0, 0), 10, d);  // an existing key at the cap: no flush
  expect(flushed == f0, "a known key never flushes");
}
}  // namespace

int main() {
  plateaus_at_the_cap();
  least_recently_used_goes_first();
  unbounded_when_cap_is_zero();
  small_maps_flush_at_the_cap();
  if (failures) return 1;
  std::printf("graph cap: all passed\n");
  return 0;
}
