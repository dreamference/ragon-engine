// A client that leaves while its prompt is read (FRONTDOOR R31: the node stops at once and the seat becomes free).
// The worker looks at the cancel flag of every request still reading its prompt before each unit of work, so such a
// request ends before its next chunk and its seat is free for the next request at most one chunk after the client
// left: the chunk then running finishes, a pass is not cut. Before, the flag was read only in the queue and as each
// token went out, so a client that left a 100,000-token prompt at its start held its seat for the whole read (49
// chunks of 2,048 tokens). A request past its prompt still ends as its next token goes out (emit), its answer finished
// as usual. Host only (tests/left_tests.cpp).
#pragma once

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

}  // namespace ragon::serve
