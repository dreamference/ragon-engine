// The span of one generation request (--telemetry ENDPOINT): opened when the request is admitted over HTTP, closed
// once when its response is over, and sent as one typed record to the node's local telemetry writer.
//
// - A record holds numbers, random IDs and words of the closed tables below, so no text of a request, no token, no
//   header and no name can be in one (tests/request_span_tests.cpp sends sentinels through and looks for them).
// - The engine has no exporter: ENDPOINT is a Unix socket (a named pipe on Windows) of this machine. What becomes of
//   the records is the writer's business.
// - Nothing here waits for the writer on a request's thread: a record that finds the queue full, or no writer, is
//   dropped, and the writer is told how many were.
// - Without --telemetry no span is opened and no thread or socket exists.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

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
using SpanRecords = std::function<void(const std::string& record)>;

// One request's span. Not locked: one thread's only (the HTTP handler's).
class RequestSpan {
 public:
  // `parent`: the caller's trace to continue; without one the span is the root of a new trace.
  RequestSpan(SpanRecords records, const std::optional<TraceParent>& parent);

  // The request went to the scheduler. One that is over without it was refused.
  void admitted() { admitted_ = true; }
  // The request failed with this error code of the API; the first failure is the span's.
  void failed(const std::string& code);
  // The answer's length, from the usage the client is sent.
  void output_tokens(int n) { tokens_ = n; }
  // The response is over: `delivered` once its last byte was handed to the connection, false when the client left
  // first. Writes the record; every later call does nothing.
  void close(bool delivered);

 private:
  SpanRecords records_;
  std::string trace_id_, span_id_, parent_id_;
  std::chrono::system_clock::time_point started_ = std::chrono::system_clock::now();
  std::chrono::steady_clock::time_point clock_ = std::chrono::steady_clock::now();
  const char* outcome_ = nullptr;  // of the first failure
  const char* error_kind_ = nullptr;
  std::optional<int> tokens_;
  bool admitted_ = false, closed_ = false;
};

// Sends records to the writer's endpoint from its own thread, each as a 4-byte big-endian length and the JSON. The
// queue holds 256 records or 64 KiB. Destroying it waits up to a second for what is queued.
class SpanSender {
 public:
  explicit SpanSender(const std::string& endpoint);  // throws std::invalid_argument on a path no socket can have
  ~SpanSender();
  SpanSender(const SpanSender&) = delete;
  SpanSender& operator=(const SpanSender&) = delete;
  void send(const std::string& record);  // returns at once

  struct State;

 private:
  std::shared_ptr<State> state_;  // the thread's too
};

}  // namespace ragon::serve
