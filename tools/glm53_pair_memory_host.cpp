#include "advisor/memory_guard.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory() {
  StageMemory m{ragon::serve::host_available_mb()};
  m.cold_mb = ragon::cold_cache_mb();
  return m;
}
}  // namespace ragon::advisor
