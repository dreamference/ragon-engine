// A client that leaves while its prompt is read (FRONTDOOR R31: the node stops at once and the seat becomes free).
// The worker looks at the cancel flag of every request still reading its prompt before each unit of work, so such a
// request ends before its next chunk and its seat is free for the next request at most one chunk after the client
// left: the chunk then running finishes, a pass is not cut. Before, the flag was read only in the queue and as each
// token went out, so a client that left a 100,000-token prompt at its start held its seat for the whole read (49
// chunks of 2,048 tokens). A request past its prompt still ends as its next token goes out (emit), its answer finished
// as usual. Host only (tests/left_tests.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace ragon::serve {

// The running requests whose client left while their prompt is read, in seat order.
template <class Running>
std::vector<Running*> left_while_reading(const std::vector<std::unique_ptr<Running>>& running) {
  std::vector<Running*> out;
  for (const auto& r : running)
    if (r->prefilling && r->job.cancelled->load()) out.push_back(r.get());
  return out;
}

// Sees that the client left while nothing is written to it. proxygen keeps a response open when its client closes the
// connection (its session's readEOF tells no handler: the peer may have closed only its own direction), so the close
// was noticed at the next write at the earliest: a prompt of 60,000 tokens was read to its end for nobody. So the
// response's event base asks `gone(downstream)`, which looks at the socket, every kLeftEveryMs while the response is
// open; a client that is gone cancels its request and its response is aborted. A client that closes only its sending
// direction counts as gone, as with the built-in HTTP front, which looks for itself (mini_http.cpp peer_closed).
inline constexpr uint32_t kLeftEveryMs = 100;

template <class Ex, class Gone, class Abort>
void watch_left(std::shared_ptr<Ex> ex, Gone gone, Abort abort) {
  ex->evb->tryRunAfterDelay(
      [ex, gone, abort] {
        auto* const downstream = ex->downstream;
        if (!downstream) return;  // the response is over
        if (!gone(downstream)) return watch_left(ex, gone, abort);
        ex->left = true;
        ex->downstream = nullptr;  // no write follows the abort, also if the transport ends the response only later
        ex->cancelled->store(true);
        abort(downstream);
      },
      kLeftEveryMs);
}

}  // namespace ragon::serve
