// The span of one generation request (--telemetry ENDPOINT): opened when the request is admitted over HTTP, closed
// once when its response is over, and sent as one typed record to the node's local telemetry writer.
//
// - A record holds numbers, random IDs and words of the closed tables below, so no text of a request, no token, no
//   header and no name can be in one (tests/request_span_tests.cpp sends sentinels through and looks for them).
// - The engine has no exporter: ENDPOINT is a Unix socket (a named pipe on Windows) of this machine. What becomes of
//   the records is the writer's business.
// - Nothing here waits on a request's thread, for the writer or for a lock: a record that finds the queue full or in
//   use, or no writer, is dropped, and the writer is told how many were.
// - No failure leaves this code: a request whose span cannot be opened or recorded is answered all the same.
// - Without --telemetry no span is opened and no thread or socket exists.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace ragon::serve {

// A caller's trace: the W3C traceparent, version 00.
struct TraceParent {
  std::string trace_id, span_id;  // 32 and 16 lower-case hex digits, neither all zero
  bool sampled = false;
};

// Exactly 00-<32 hex>-<16 hex>-<2 hex>, else nothing. A header that parses is well formed, not trusted: the server
// continues it only for a caller that proved it holds the server's key.
std::optional<TraceParent> parse_traceparent(const std::string& header);

// Takes one record: a JSON object of telemetry schema version 1.
using SpanRecords = std::function<void(std::string_view record)>;

// Whether `endpoint` names a pipe of this machine: \\.\pipe\ and one name of letters, digits, '.', '-' and '_' that
// starts with a letter or digit. Windows opens files, devices and other machines' pipes through the same call and
// resolves '/', '\' and ".." in such a path, so everything else is refused. The same on every system.
bool local_pipe_name(std::string_view endpoint);

// One request's span. The handler's thread opens, admits and closes it; failed() and output_tokens() may come from the
// engine's thread, before it hands over the last write of the response.
class RequestSpan {
 public:
  // `parent`: the caller's trace to continue; without one the span is the root of a new trace. Throws when it can draw
  // no random ID; nothing after it throws or allocates.
  RequestSpan(SpanRecords records, const std::optional<TraceParent>& parent);

  // The request went to the scheduler. One that is over without it was refused.
  void admitted() noexcept { admitted_ = true; }
  // The request failed with this error code of the API; the first failure is the span's.
  void failed(std::string_view code) noexcept;
  // The answer's length, from the usage the client is sent; recorded only if the whole answer is delivered.
  void output_tokens(int n) noexcept { tokens_ = n; }
  // The response is over: `delivered` once its last byte was handed to the connection, false when the client left or
  // the server stopped first. Writes the record; every later call does nothing.
  void close(bool delivered) noexcept;

  struct Failure;

 private:
  SpanRecords records_;
  char trace_id_[33] = {}, span_id_[17] = {}, parent_id_[17] = {};  // hex digits; no parent: empty
  std::chrono::system_clock::time_point started_ = std::chrono::system_clock::now();
  std::chrono::steady_clock::time_point clock_ = std::chrono::steady_clock::now();
  std::atomic<const Failure*> failure_{nullptr};  // the first
  std::atomic<int> tokens_{-1};                   // -1: not known
  bool admitted_ = false, closed_ = false;
};

// Opens a request's span in `span`; it stays empty when none is to be recorded. It continues the caller's trace (the
// request's one traceparent header, else empty) only when `trusted()`, that is when the request carries the server's key:
// anyone else could attach it to a trace that is not theirs. A trace its caller does not record is not recorded here.
template <typename Trusted>
void open_span(std::optional<RequestSpan>& span, const SpanRecords& records, const std::string& traceparent,
               Trusted&& trusted) noexcept {
  try {
    const std::optional<TraceParent> parent = trusted() ? parse_traceparent(traceparent) : std::nullopt;
    if (!parent || parent->sampled) span.emplace(records, parent);
  } catch (...) {
  }
}

// Sends records to the writer's endpoint from its own thread, each as a 4-byte big-endian length and the JSON. The
// queue holds 256 records or 64 KiB.
class SpanSender {
 public:
  // Throws std::invalid_argument on a path no socket can have; on Windows, on anything but a local_pipe_name().
  explicit SpanSender(const std::string& endpoint);
  ~SpanSender() { finish(); }
  SpanSender(const SpanSender&) = delete;
  SpanSender& operator=(const SpanSender&) = delete;
  void send(std::string_view record) noexcept;  // returns at once
  // Takes no more records and waits up to a second for the queued ones and the last drop counts to go out: one
  // second from the first call, however often it is called (the destructor calls it again).
  void finish() noexcept;

  struct State;

 private:
  std::shared_ptr<State> state_;  // the thread's too
};

}  // namespace ragon::serve
