#include "advisor/memory_guard.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory() {
  return {ragon::serve::host_available_mb()};
}
}  // namespace ragon::advisor
