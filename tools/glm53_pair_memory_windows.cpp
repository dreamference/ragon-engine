#include "advisor/glm53_stage.hpp"
#include "advisor/windows_memory.hpp"

namespace ragon::advisor {
StageMemory stage_memory(bool) { return windows_memory(Glm53StageModel::dedicated_memory); }
}  // namespace ragon::advisor
