#include "advisor/windows_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory(bool) { return windows_memory(); }
}  // namespace ragon::advisor
