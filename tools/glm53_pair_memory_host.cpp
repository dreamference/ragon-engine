#include "advisor/memory_guard.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory() {
#ifdef __linux__
  static const StageMemoryPolicy box = linux_stage_memory();
  return box.sample();
#else
  return {ragon::serve::host_available_mb()};
#endif
}
}  // namespace ragon::advisor
