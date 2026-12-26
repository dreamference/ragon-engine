// In the tests of the built commands: the product's limits, but the wait for a reader that reads nothing is
// FIXTURE_STREAM_STALL_S seconds if that is set. One for the pair and for the chain of Macs.
#include <cstdlib>

#include "advisor/stage_output.hpp"

namespace ragon::advisor {
StreamLimits stream_limits() {
  const char* stall = std::getenv("FIXTURE_STREAM_STALL_S");
  return {size_t{8} << 20, std::chrono::seconds(stall ? std::atol(stall) : 300)};
}
}  // namespace ragon::advisor
