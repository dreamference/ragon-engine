// What the routes of ragon-serve write as JSON and as Responses events, and how a Responses request that fails is
// answered. Apart from main.cpp so that a test without a GPU runs the same code (tests/request_span_tests.cpp).
#pragma once

#include <memory>
#include <string>

#include "serve/api.hpp"
#include "serve/exchange.hpp"

namespace ragon::serve {

// Writes one Responses event, numbered in write order. The event base's thread only, with a client.
inline void emit_event(Exchange& ex, const std::string& type, json payload) {
  payload["type"] = type;
  payload["sequence_number"] = ex.seq++;
  proxygen::ResponseBuilder(ex.downstream).body("event: " + type + "\ndata: " + dump_json(payload) + "\n\n").send();
}

inline void send_json(proxygen::ResponseHandler* d, int status, const json& body, const std::string& drafter = "") {
  proxygen::ResponseBuilder out(d);
  out.status(status, status == 200   ? "OK"
                     : status == 400 ? "Bad Request"
                     : status == 401 ? "Unauthorized"
                     : status == 403 ? "Forbidden"
                     : status == 404 ? "Not Found"
                     : status == 413 ? "Payload Too Large"
                                     : "Error")
      .header("Content-Type", "application/json");
  if (!drafter.empty()) out.header("x-ragon-drafter", drafter);  // MULTI_DRAFTER §2.5: outside the body
  out.body(dump_json(body)).sendWithEOM();
}

inline json error_body(const std::string& msg, const std::string& type, const std::string& code = "") {
  json e = {{"message", msg}, {"type", type}};
  if (!code.empty()) e["code"] = code;
  return json{{"error", e}};
}

// The type that goes with an error code.
inline std::string error_type(const std::string& code) {
  return code == kContextLengthExceeded ? "invalid_request_error" : "server_error";
}

// Answers a Responses request with an error, from any thread, and notes it in the request's span. Streamed, that is
// response.failed carrying the code (context_length_exceeded is what makes Codex compact; server_error is retried), with
// `response` as far as it got; not streamed (`response` null), an HTTP error with the same code.
inline void fail_response(const std::shared_ptr<Exchange>& ex, json response, const std::string& msg, const std::string& code) {
  if (RequestSpan* span = span_of(*ex)) span->failed(code);
  if (!response.is_null()) {
    response["error"] = {{"code", code}, {"message", msg}};
    post(ex, [ex, failed = json{{"response", std::move(response)}}](proxygen::ResponseHandler*) {
      emit_event(*ex, "response.failed", failed);
    });
    end_stream(ex);
  } else {
    const int status = code == kContextLengthExceeded ? 400 : 500;
    post(ex, [error = error_body(msg, error_type(code), code), status](proxygen::ResponseHandler* d) { send_json(d, status, error); });
  }
}

}  // namespace ragon::serve
