#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "advisor/memory_guard.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory([[maybe_unused]] bool mac_chain) {
#ifdef __APPLE__
  if (mac_chain) {
    int pressure = 0;
    size_t size = sizeof pressure;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nullptr, 0) != 0) return {-1L};
    return {mac_stage_available_mb(pressure, read_mac_memory())};
  }
#endif
#ifdef __linux__
  static const StageMemoryPolicy box = linux_stage_memory();
  return box.sample();
#else
  return {ragon::serve::host_available_mb()};
#endif
}
}  // namespace ragon::advisor
