// The memory a stage reads in the tests of the built commands, instead of the machine's: FIXTURE_HOST_MIB, or 1 TiB. What
// other programs hold on the machine then decides no test. One reading for the pair and for the chain of Macs.
// FIXTURE_CPU_LISTS: a box whose kernel keeps free pages in lists per CPU, as Linux does.
#include <cstdlib>

#include "advisor/memory_guard.hpp"

namespace ragon::advisor {
StageMemory stage_memory(bool) {
  const char* free_mb = std::getenv("FIXTURE_HOST_MIB");
  StageMemory memory{free_mb ? std::atol(free_mb) : 1L << 20};
  memory.cpu_lists = std::getenv("FIXTURE_CPU_LISTS") != nullptr;
  return memory;
}
}  // namespace ragon::advisor
