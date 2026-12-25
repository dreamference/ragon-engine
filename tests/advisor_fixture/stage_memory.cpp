// The memory a stage reads in the tests of the built commands, instead of the machine's: FIXTURE_HOST_MIB, or 1 TiB. What
// other programs hold on the machine then decides no test. One reading for the pair and for the chain of Macs.
#include <cstdlib>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
StageMemory stage_memory(bool) {
  const char* free_mb = std::getenv("FIXTURE_HOST_MIB");
  return {free_mb ? std::atol(free_mb) : 1L << 20};
}
}  // namespace ragon::advisor
