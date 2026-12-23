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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "serve/request_span.hpp"

namespace ragon::serve {

// Lives as long as either the HTTP handler or the job needs it; touched only on the handler's thread.
struct Exchange {
  proxygen::ResponseHandler* downstream = nullptr;  // null once the client is gone
  folly::EventBase* evb = nullptr;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  bool keepalive = false;  // a keep-alive timer is armed (arm_keepalive); cleared by stop_keepalive
  bool traced = false;     // this is a TracedExchange; never changes
  int seq = 0;             // the Responses route's sequence numbers, stamped in write order (emit_event)
};

// --telemetry: a generation request's.
struct TracedExchange : Exchange {
  TracedExchange() { traced = true; }
  std::string traceparent;          // the header, when the request has exactly one
  std::optional<RequestSpan> span;  // from open_span(), before the engine's thread sees the exchange
};

// Runs `fn` on the handler's thread, unless the client is gone by then.
inline void post(const std::shared_ptr<Exchange>& ex, std::function<void(proxygen::ResponseHandler*)> fn) {
  ex->evb->runInEventBaseThread([ex, fn = std::move(fn)] {
    if (ex->downstream) fn(ex->downstream);
  });
}

// Ends a streamed response, after a last piece of body if there is one (a literal: the closure holds the pointer).
inline void end_stream(const std::shared_ptr<Exchange>& ex, const char* last = nullptr) {
  post(ex, [last](proxygen::ResponseHandler* d) {
    proxygen::ResponseBuilder out(d);
    if (last) out.body(last);
    out.sendWithEOM();
  });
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
