// The heap's idle trim (serve/idle_trim.hpp): once per idle period, kIdleTrimAfter after it began, never while a
// request is open; host only.
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "serve/idle_trim.hpp"

namespace {

using namespace ragon::serve;
using Clock = IdleTrim::Clock;
using std::chrono::milliseconds;
using std::chrono::seconds;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

const Clock::time_point t0{};

void fires_once_per_idle_period() {
  IdleTrim t;
  expect(!t.due(false, t0), "the period's first turn does not trim");
  expect(t.deadline() == t0 + kIdleTrimAfter, "the wait ends when the trim is due");
  expect(!t.due(false, t0 + kIdleTrimAfter - milliseconds(1)), "not before kIdleTrimAfter");
  expect(t.due(false, t0 + kIdleTrimAfter), "at kIdleTrimAfter it trims");
  expect(!t.deadline(), "after the trim the wait has no end");
  expect(!t.due(false, t0 + kIdleTrimAfter + seconds(1)), "no second trim in the same period");
  expect(!t.due(false, t0 + seconds(3600)), "not an hour later either");
}

void late_turn_trims_once() {
  // A turn that comes long after the deadline (a spurious wakeup, a slow host) trims once, then never again.
  IdleTrim t;
  t.due(false, t0);
  expect(t.due(false, t0 + seconds(300)), "a late turn trims");
  expect(!t.due(false, t0 + seconds(301)), "once");
}

void never_while_open() {
  IdleTrim t;
  // A request open for a whole minute: no trim at any turn, however long since start.
  for (int s = 0; s <= 60; ++s) expect(!t.due(true, t0 + seconds(s)), "never while a request is open");
  expect(!t.deadline(), "no deadline while a request is open");
  // It closes at 60 s: the period starts there, not at start.
  expect(!t.due(false, t0 + seconds(60)), "the period starts when the request closes");
  expect(!t.due(false, t0 + seconds(79)), "19 s after it closed: not yet");
  expect(t.due(false, t0 + seconds(80)), "20 s after it closed: trims");
}

void request_before_deadline_cancels() {
  IdleTrim t;
  t.due(false, t0);
  expect(!t.due(true, t0 + seconds(19)), "a request at 19 s: no trim");
  expect(!t.due(false, t0 + seconds(21)), "the idle period restarts at its end, the old deadline is gone");
  expect(t.deadline() == t0 + seconds(21) + kIdleTrimAfter, "the new deadline counts from the new period");
  expect(t.due(false, t0 + seconds(41)), "20 s into the new period: trims");
}

void rearms_after_each_request() {
  // Three idle periods separated by requests: one trim each.
  IdleTrim t;
  int trims = 0;
  Clock::time_point now = t0;
  for (int period = 0; period < 3; ++period) {
    for (int s = 0; s <= 45; ++s) trims += t.due(false, now + seconds(s));  // idle 45 s, a turn a second
    now += seconds(46);
    for (int s = 0; s < 5; ++s) trims += t.due(true, now + seconds(s));  // a request for 5 s
    now += seconds(5);
  }
  expect(trims == 3, "one trim per idle period");
}

void fixed_mmap_threshold() {
  // glibc's default raises the threshold to the largest mapped block freed, so after a 1 MiB block comes and goes a
  // 256 KiB block would come from the arenas; with the threshold fixed at 128 KiB it is still mapped on its own.
  fix_mmap_threshold();
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 33)  // mallinfo2
  // Each block goes through `sink`, so the compiler cannot drop the malloc/free pair.
  static void* volatile sink;
  sink = std::malloc(1 << 20);
  std::free(sink);
  const size_t mapped = mallinfo2().hblkhd;
  sink = std::malloc(256 * 1024);
  void* b = sink;
  expect(mallinfo2().hblkhd >= mapped + 256 * 1024, "a 256 KiB block is mapped after a 1 MiB block was freed");
  std::free(b);
  expect(mallinfo2().hblkhd == mapped, "and unmapped on free");
#endif
#endif
  trim_heap();  // runs (a no-op where the C library has no trim)
}

}  // namespace

int main() {
  fires_once_per_idle_period();
  late_turn_trims_once();
  never_while_open();
  request_before_deadline_cancels();
  rearms_after_each_request();
  fixed_mmap_threshold();
  if (failures) return 1;
  std::printf("idle trim: all passed (heap trim %s)\n", kHeapTrim ? "on" : "off on this C library");
  return 0;
}
