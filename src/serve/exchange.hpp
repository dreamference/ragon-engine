// One HTTP request's exchange between its handler (the event base's thread) and the engine's thread, over either HTTP
// front, and the request span that rides on it with --telemetry.
//
// A request without a span pays nothing for them: Exchange has no room for one (the span is in TracedExchange), and the
// closures that end a response capture nothing of it (tests/request_span_tests.cpp counts their allocations). No
// function here that touches a span lets a failure out: the request is then answered without one.
#pragma once

#if RAGON_MINI_HTTP
// Builds without proxygen (the HIP engine): the same names over the built-in HTTP front.
#include "serve/mini_http.hpp"
#else
#include <folly/io/async/EventBase.h>
#include <proxygen/httpserver/RequestHandler.h>
#include <proxygen/httpserver/ResponseBuilder.h>
#endif

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "serve/marks.hpp"

#include "serve/request_span.hpp"

namespace ragon::serve {

// Lives as long as either the HTTP handler or the job needs it; touched only on the handler's thread.
struct Exchange {
  proxygen::ResponseHandler* downstream = nullptr;  // null once the client is gone
  folly::EventBase* evb = nullptr;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  using clock = std::chrono::steady_clock;
  Marks<clock> marks;      // a streamed answer's keep-alive marks (serve/marks.hpp): its last write, their interval
  bool traced = false;     // this is a TracedExchange; never changes
  bool left = false;       // the client was seen to leave (serve/left.hpp watch_left); on the event base only
  int seq = 0;             // the Responses route's sequence numbers, stamped in write order (emit_event)
};

// --telemetry: a generation request's.
struct TracedExchange : Exchange {
  TracedExchange() { traced = true; }
  std::string traceparent;          // the header, when the request has exactly one
  std::optional<RequestSpan> span;  // from open_span(), before the engine's thread sees the exchange
};

// Runs `fn` on the handler's thread, unless the client is gone by then; a keep-alive mark is due only an interval
// after it (serve/marks.hpp).
inline void post(const std::shared_ptr<Exchange>& ex, std::function<void(proxygen::ResponseHandler*)> fn) {
  ex->evb->runInEventBaseThread([ex, fn = std::move(fn)] { write_now(*ex, fn); });
}

// On the handler's thread: the response's last piece of body, if there is one, and its end; no keep-alive mark after it.
inline void finish_stream(Exchange& ex, const char* last) {
  ex.marks.every = std::chrono::milliseconds(0);
  if (!ex.downstream) return;
  proxygen::ResponseBuilder out(ex.downstream);
  if (last) out.body(last);
  out.sendWithEOM();
}

// Ends a streamed response, after a last piece of body if there is one (a literal: the closure holds the pointer).
inline void end_stream(const std::shared_ptr<Exchange>& ex, const char* last = nullptr) {
  ex->evb->runInEventBaseThread([ex, last] { finish_stream(*ex, last); });
}

// The same with a last piece built at run time (a stream's error).
inline void end_stream(const std::shared_ptr<Exchange>& ex, std::string last) {
  ex->evb->runInEventBaseThread([ex, last = std::move(last)] { finish_stream(*ex, last.c_str()); });
}

// The request's span; null without one.
inline RequestSpan* span_of(Exchange& ex) {
  if (!ex.traced) return nullptr;
  std::optional<RequestSpan>& span = static_cast<TracedExchange&>(ex).span;
  return span ? &*span : nullptr;
}

// Makes a new request's exchange one that can hold a span.
inline void make_traced(std::shared_ptr<Exchange>& ex, const proxygen::HTTPHeaders& headers) noexcept {
  try {
    auto traced = std::make_shared<TracedExchange>();
    if (headers.getNumberOfValues("traceparent") == 1) traced->traceparent = headers.getSingleOrEmpty("traceparent");
    ex = std::move(traced);
  } catch (...) {
  }
}

// Opens a traced exchange's span. It continues the caller's trace only when `trusted()`, that is when the request
// carries the server's key: anyone else could attach it to a trace that is not theirs. A trace its caller does not
// record is not recorded here.
template <typename Trusted>
void open_span(Exchange& ex, const SpanRecords& records, Trusted&& trusted) noexcept {
  if (!ex.traced) return;
  try {
    TracedExchange& t = static_cast<TracedExchange&>(ex);
    const std::optional<TraceParent> parent = trusted() ? parse_traceparent(t.traceparent) : std::nullopt;
    if (!parent || parent->sampled) t.span.emplace(records, parent);
  } catch (...) {
  }
}

}  // namespace ragon::serve
