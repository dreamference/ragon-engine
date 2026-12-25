// Keep-alive marks (API §3, §4): a streamed answer is never silent for longer than `--keepalive-seconds`, from the
// request to its end. The request's event base writes a mark whenever nothing was written to the stream for that long:
// while the request waits in the queue, while its prompt is read, and after its first token too, while a tool call that
// goes out whole is written (the parser holds a call until it is complete: 4,000 tokens of arguments at 30 tokens/s are
// over two minutes without a byte). So a client with an idle timeout (Codex ends a stream after 300 s without an event)
// keeps the stream, and a primary can tell a hung node from a busy one: the node reports the interval as
// `marks_every_s` on /v1/models.
//
// Every write to the stream runs on the event base and writes one whole piece (an SSE event, or the mark itself), so a
// mark never lands inside an event, and the answer's bytes are the same with marks as without them, the marks taken
// out. The clock is the exchange's (Ex::clock), so tests/marks_tests.cpp drives the rule with its own; host only.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

namespace ragon::serve {

// When a stream was last written, and how often it gets a mark. Touched on the event base only.
template <class Clock>
struct Marks {
  std::chrono::milliseconds every{0};  // 0: no marks (not armed, or the stream has ended)
  typename Clock::time_point last{};   // the stream's last write of any kind

  bool on() const { return every.count() > 0; }
  void wrote(typename Clock::time_point now) { last = now; }
  // Whether a mark is due at `now`: nothing written for `every`.
  bool due(typename Clock::time_point now) const { return now - last >= every; }
  // How long the timer waits from `now`: until `every` after the last write (at least 1 ms, so it never spins).
  uint32_t wait(typename Clock::time_point now) const {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(last + every - now).count();
    return static_cast<uint32_t>(left < 1 ? 1 : left);
  }
};

// Runs one write `fn(downstream)` on the event base, unless the client is gone, and notes the time: a mark is due only
// `every` after it.
template <class Ex, class Fn>
void write_now(Ex& ex, Fn& fn) {
  if (!ex.downstream) return;
  fn(ex.downstream);
  ex.marks.wrote(Ex::clock::now());
}

// The timer: due, it writes `write(downstream)` and notes it as a write; then it waits until `every` after the last
// write. It ends by itself once the stream has ended (end_stream clears `every`) or the client is gone (Handler::finish
// clears `downstream`); runAfterDelay has no handle to cancel, so the closure is released at the next tick.
template <class Ex, class Write>
void mark_tick(std::shared_ptr<Ex> ex, Write write) {
  const uint32_t wait = ex->marks.wait(Ex::clock::now());
  ex->evb->tryRunAfterDelay(
      [ex, write] {
        if (!ex->downstream || !ex->marks.on()) return;
        const auto now = Ex::clock::now();
        if (ex->marks.due(now)) {
          write(ex->downstream);
          ex->marks.wrote(now);
        }
        mark_tick(ex, write);
      },
      wait);
}

// Arms the marks of a streamed request, on the handler's thread right before its job is submitted (its headers are
// out: that is its first write). `every` 0: none.
template <class Ex, class Write>
void arm_marks(const std::shared_ptr<Ex>& ex, std::chrono::milliseconds every, Write write) {
  if (every.count() <= 0) return;
  ex->marks.every = every;
  ex->marks.wrote(Ex::clock::now());
  mark_tick(ex, std::move(write));
}

}  // namespace ragon::serve
