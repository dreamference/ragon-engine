// The heap's idle trim (serve/idle_trim.hpp): what the scheduler does at the end of a turn. One trim per idle
// period, kIdleTrimAfter after it began, never while a job runs or waits or an HTTP request is open; host only.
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

// A turn with nothing running and nothing queued.
IdleNext idle(IdleTrim& t, Clock::time_point now) { return t.next(false, false, now); }

void fires_once_per_idle_period() {
  IdleTrim t(true);
  expect(idle(t, t0) == IdleNext::Until, "the period's first turn waits for the deadline");
  expect(t.deadline() == t0 + kIdleTrimAfter, "the deadline is kIdleTrimAfter after the period began");
  expect(idle(t, t0 + kIdleTrimAfter - milliseconds(1)) == IdleNext::Until, "not before kIdleTrimAfter");
  expect(idle(t, t0 + kIdleTrimAfter) == IdleNext::Trim, "at kIdleTrimAfter it trims");
  expect(!t.deadline(), "after the trim nothing is owed");
  expect(idle(t, t0 + kIdleTrimAfter + seconds(1)) == IdleNext::Forever, "no second trim in the same period");
  expect(idle(t, t0 + seconds(3600)) == IdleNext::Forever, "not an hour later either");
}

void late_turn_trims_once() {
  // A turn long after the deadline (a slow host) trims once, then never again in that period.
  IdleTrim t(true);
  idle(t, t0);
  expect(idle(t, t0 + seconds(300)) == IdleNext::Trim, "a late turn trims");
  expect(idle(t, t0 + seconds(301)) == IdleNext::Forever, "once");
}

void never_while_a_job_runs_or_waits() {
  IdleTrim t(true);
  for (int s = 0; s <= 60; ++s) {
    expect(t.next(true, false, t0 + seconds(s)) == IdleNext::Run, "a running job: back to stepping");
    expect(t.next(false, true, t0 + seconds(s)) == IdleNext::Poll, "a waiting job: look again in a second");
  }
  expect(!t.deadline(), "nothing owed while jobs run or wait");
  expect(idle(t, t0 + seconds(60)) == IdleNext::Until, "the period starts when the last job is gone");
  expect(idle(t, t0 + seconds(79)) == IdleNext::Until, "19 s later: not yet");
  expect(idle(t, t0 + seconds(80)) == IdleNext::Trim, "20 s later: trims");
}

void never_while_an_http_request_is_open() {
  // A POST still sending its body (nothing queued yet): the scheduler waits for a notification, owes nothing.
  IdleTrim t(true);
  idle(t, t0);
  t.request_open();
  for (int s = 1; s <= 60; ++s) expect(idle(t, t0 + seconds(s)) == IdleNext::Forever, "an open request: no trim");
  expect(!t.deadline(), "nothing owed while a request is open");
  // It closes at 61 s (request_closed notifies): the period starts there.
  t.request_closed();
  expect(idle(t, t0 + seconds(61)) == IdleNext::Until, "the period starts when the request closes");
  expect(t.deadline() == t0 + seconds(81), "and its trim is due 20 s later");
  expect(idle(t, t0 + seconds(81)) == IdleNext::Trim, "trims then");
}

void a_whole_request_between_turns_restarts_the_period() {
  // A POST that opens and closes between two turns (answered with an error before any job, say) at 19 s: the old
  // deadline at 20 s must not trim; the period starts again at the turn its close wakes.
  IdleTrim t(true);
  expect(idle(t, t0) == IdleNext::Until, "idle from 0 s");
  t.request_open();
  t.request_closed();
  expect(idle(t, t0 + seconds(19)) == IdleNext::Until, "the turn its close wakes: a new period");
  expect(t.deadline() == t0 + seconds(39), "due 20 s after that turn, not at 20 s");
  expect(idle(t, t0 + seconds(20)) == IdleNext::Until, "no trim at the old deadline");
  expect(idle(t, t0 + seconds(39)) == IdleNext::Trim, "the new period's trim");
}

void a_whole_request_after_a_trim_owes_a_new_one() {
  // After the period's trim, a POST opens and closes between two turns: the next period owes its own trim, not an
  // untimed wait.
  IdleTrim t(true);
  idle(t, t0);
  expect(idle(t, t0 + seconds(20)) == IdleNext::Trim, "the first period's trim");
  expect(idle(t, t0 + seconds(30)) == IdleNext::Forever, "then nothing owed");
  t.request_open();
  t.request_closed();
  expect(idle(t, t0 + seconds(50)) == IdleNext::Until, "the request started a new period");
  expect(idle(t, t0 + seconds(70)) == IdleNext::Trim, "which trims 20 s on");
}

void cancelled_last_job() {
  // The review case: the only queued job is cancelled with nothing running. The turn that sees it waiting polls; the
  // next turn's pick() drops it, and that turn's next() (read after pick()) must start the idle period with a deadline,
  // not wait without one (which would never trim).
  IdleTrim t(true);
  expect(t.next(false, true, t0) == IdleNext::Poll, "a waiting job: poll");
  expect(idle(t, t0 + seconds(1)) == IdleNext::Until, "queue emptied by pick(): idle with a deadline");
  expect(t.deadline() == t0 + seconds(21), "the deadline counts from that turn");
  expect(idle(t, t0 + seconds(21)) == IdleNext::Trim, "and the trim comes");
}

void admission_ends_the_period() {
  // A job admitted at 10 s that ends within its own start (no turn saw it running): the old period's 20 s do not
  // carry over; the next period counts from the turn after it.
  IdleTrim t(true);
  idle(t, t0);
  t.busy();
  expect(idle(t, t0 + seconds(25)) == IdleNext::Until, "the old period is gone");
  expect(t.deadline() == t0 + seconds(45), "the new one counts from its first turn");
}

void rearms_after_each_request() {
  // Three idle periods of 45 s separated by 5 s requests, a turn a second: one trim each.
  IdleTrim t(true);
  int trims = 0;
  Clock::time_point now = t0;
  for (int period = 0; period < 3; ++period) {
    for (int s = 0; s <= 45; ++s) trims += idle(t, now + seconds(s)) == IdleNext::Trim;
    now += seconds(46);
    for (int s = 0; s < 5; ++s) trims += t.next(true, false, now + seconds(s)) == IdleNext::Trim;
    now += seconds(5);
  }
  expect(trims == 3, "one trim per idle period");
}

void off_waits_as_before() {
  // Without a trimming C library the scheduler waits as it always did: no deadline, no trim.
  IdleTrim t(false);
  for (int s = 0; s <= 120; ++s) expect(idle(t, t0 + seconds(s)) == IdleNext::Forever, "off: an untimed wait");
  expect(t.next(false, true, t0) == IdleNext::Poll, "off: a waiting job still polls");
  expect(!t.deadline(), "off: nothing owed");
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
  never_while_a_job_runs_or_waits();
  never_while_an_http_request_is_open();
  a_whole_request_between_turns_restarts_the_period();
  a_whole_request_after_a_trim_owes_a_new_one();
  cancelled_last_job();
  admission_ends_the_period();
  rearms_after_each_request();
  off_waits_as_before();
  fixed_mmap_threshold();
  if (failures) return 1;
  std::printf("idle trim: all passed (heap trim %s)\n", kHeapTrim ? "on" : "off on this C library");
  return 0;
}
