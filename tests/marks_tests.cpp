// Keep-alive marks (serve/marks.hpp) on a stand-in model's stream, with a clock the test moves: a mark whenever
// nothing was written for the interval, before the first token and after it (a tool call that goes out whole), never
// inside an event, never after the end, and the answer's bytes the same apart from the marks. Host only.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "serve/marks.hpp"

namespace {

using namespace ragon::serve;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

// The test's clock: it moves only when the event base runs what is due (Evb::run_until).
struct Clock {
  using rep = long long;
  using period = std::milli;
  using duration = std::chrono::milliseconds;
  using time_point = std::chrono::time_point<Clock>;
  static constexpr bool is_steady = true;
  static inline time_point t{};
  static time_point now() { return t; }
};

long long now_ms() { return Clock::now().time_since_epoch().count(); }

// The response as the client gets it: each write, whole, with its time.
struct Stream {
  std::string bytes;
  std::vector<std::pair<long long, std::string>> writes;
  void send(const std::string& piece) {
    writes.emplace_back(now_ms(), piece);
    bytes += piece;
  }
};

// The request's event base on one thread: closures in post order, timers at their time (a multimap keeps equal keys
// in insertion order).
struct Evb {
  std::multimap<long long, std::function<void()>> due;
  void runInEventBaseThread(std::function<void()> fn) { due.emplace(now_ms(), std::move(fn)); }
  bool tryRunAfterDelay(std::function<void()> fn, uint32_t ms) {
    due.emplace(now_ms() + ms, std::move(fn));
    return true;
  }
  void run_until(long long until) {
    while (!due.empty() && due.begin()->first <= until) {
      auto it = due.begin();
      Clock::t = Clock::time_point(std::chrono::milliseconds(it->first));
      std::function<void()> fn = std::move(it->second);
      due.erase(it);
      fn();
    }
    Clock::t = Clock::time_point(std::chrono::milliseconds(until));
  }
};

// The exchange's part the marks use (serve/exchange.hpp's Exchange).
struct Ex {
  using clock = Clock;
  Stream* downstream = nullptr;
  Evb* evb = nullptr;
  Marks<Clock> marks;
};

const std::string kMark = ": keep-alive\n\n";
constexpr long long kEvery = 15000;

// What the stand-in model writes and when (ms after the request), then the end of the stream.
struct Event {
  long long at;
  std::string bytes;
};

struct Run {
  Stream stream;
  std::vector<std::string> sent;  // what the model wrote, in order, the end included
  long long end = 0;
};

// Plays `script` as the engine thread would: each event posted at its time (exchange.hpp's post), then the end
// (end_stream: no mark after it), then the client's side of the end (Handler::finish), then a minute more.
// `leaves_at` > 0: the client goes away then instead (Handler::finish only).
Run play(const std::vector<Event>& script, long long end_at, long long every, long long leaves_at = 0) {
  Run run;
  Evb evb;
  Clock::t = Clock::time_point();
  auto ex = std::make_shared<Ex>();
  ex->downstream = &run.stream;
  ex->evb = &evb;
  arm_marks(ex, std::chrono::milliseconds(every), [](Stream* d) { d->send(kMark); });
  auto post = [&](std::string bytes, bool last) {
    evb.runInEventBaseThread([ex, bytes, last] {
      if (last) ex->marks.every = std::chrono::milliseconds(0);
      auto fn = [&bytes](Stream* d) { d->send(bytes); };
      write_now(*ex, fn);
    });
  };
  for (const Event& e : script) {
    if (leaves_at > 0 && e.at >= leaves_at) break;
    evb.run_until(e.at);
    post(e.bytes, false);
    run.sent.push_back(e.bytes);
  }
  if (leaves_at > 0) {
    evb.run_until(leaves_at);
    evb.runInEventBaseThread([ex] { ex->downstream = nullptr; });
  } else {
    evb.run_until(end_at);
    post("data: [DONE]\n\n", true);
    run.sent.push_back("data: [DONE]\n\n");
    evb.runInEventBaseThread([ex] { ex->downstream = nullptr; });
  }
  run.end = leaves_at > 0 ? leaves_at : end_at;
  evb.run_until(run.end + 60000);
  expect(evb.due.empty(), "the timer is gone a tick after the end");
  return run;
}

long long longest_gap(const Run& run) {
  long long last = 0, gap = 0;
  for (const auto& [at, piece] : run.stream.writes) {
    gap = std::max(gap, at - last);
    last = at;
  }
  return std::max(gap, run.end - last);
}

std::vector<long long> marks_at(const Run& run) {
  std::vector<long long> out;
  for (const auto& [at, piece] : run.stream.writes)
    if (piece == kMark) out.push_back(at);
  return out;
}

// The stream cut at every blank line: each piece is a mark or the model's next event, in order, and nothing is left.
bool marks_only_between_events(const Run& run) {
  size_t next = 0, at = 0;
  const std::string& b = run.stream.bytes;
  while (at < b.size()) {
    const size_t end = b.find("\n\n", at);
    if (end == std::string::npos) return false;
    const std::string piece = b.substr(at, end + 2 - at);
    at = end + 2;
    if (piece == kMark) continue;
    if (next >= run.sent.size() || piece != run.sent[next]) return false;
    ++next;
  }
  return next == run.sent.size();
}

std::string joined(const std::vector<std::string>& v) {
  std::string out;
  for (const std::string& s : v) out += s;
  return out;
}

std::string chunk(const std::string& delta) { return "data: {\"choices\":[{\"delta\":" + delta + "}]}\n\n"; }

// A long prompt (40 s before the first event), two tokens, then a tool call the parser holds 100 s and sends whole.
std::vector<Event> tool_call_script() {
  return {{40000, chunk("{\"role\":\"assistant\"}")},
          {40100, chunk("{\"content\":\"Let me\"}")},
          {40200, chunk("{\"content\":\" look.\"}")},
          {140200, chunk("{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"read\",\"arguments\":\"{...}\"}}]}")},
          {140300, chunk("{},\"finish_reason\":\"tool_calls\"")}};
}

void test_marks_after_the_first_token() {
  const Run run = play(tool_call_script(), 140300, kEvery);
  expect(longest_gap(run) <= kEvery, "a long tool call: no gap over the interval, after the first token too");
  const std::vector<long long> want = {15000, 30000, 55200, 70200, 85200, 100200, 115200, 130200};
  expect(marks_at(run) == want, "a mark 15 s after each last write: two in the prompt, six in the tool call");
  expect(marks_only_between_events(run), "a mark lands between events, never inside one");
  std::string bytes = run.stream.bytes;
  for (size_t at; (at = bytes.find(kMark)) != std::string::npos;) bytes.erase(at, kMark.size());
  expect(bytes == joined(run.sent), "the answer's bytes are the same, the marks taken out");
  expect(run.stream.writes.back().second == "data: [DONE]\n\n", "no mark after the end");
}

void test_the_first_and_only_event_is_a_tool_call() {
  // Thinking off: the first output is a call, written whole 70 s after the request, then the end.
  const Run run = play({{70000, chunk("{\"tool_calls\":[]}")}}, 70050, kEvery);
  expect(marks_at(run) == std::vector<long long>({15000, 30000, 45000, 60000}), "the only event: marks before it");
  expect(longest_gap(run) <= kEvery, "the only event: no gap over the interval");
  expect(marks_only_between_events(run), "the only event: whole");
}

void test_steady_tokens_get_no_mark() {
  std::vector<Event> script;
  for (long long t = 1000; t <= 100000; t += 14000) script.push_back({t, chunk("{\"content\":\"x\"}")});
  const Run run = play(script, 100500, kEvery);
  expect(marks_at(run).empty(), "a write at least every 14 s: no mark at all");
  expect(run.stream.bytes == joined(run.sent), "steady tokens: the bytes unchanged");
}

void test_marks_off() {
  const Run run = play(tool_call_script(), 140300, 0);
  expect(marks_at(run).empty() && run.stream.bytes == joined(run.sent), "--keepalive-seconds 0: no mark, same bytes");
}

void test_a_client_that_leaves() {
  // It leaves 50 s into the tool call: nothing is written after, and the timer ends.
  const Run run = play(tool_call_script(), 140300, kEvery, 90000);
  expect(run.stream.writes.back().first <= 90000, "nothing after the client left");
  expect(marks_at(run) == std::vector<long long>({15000, 30000, 55200, 70200, 85200}), "marks until it left");
}

}  // namespace

int main() {
  test_marks_after_the_first_token();
  test_the_first_and_only_event_is_a_tool_call();
  test_steady_tokens_get_no_mark();
  test_marks_off();
  test_a_client_that_leaves();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("marks: all passed\n");
  return 0;
}
