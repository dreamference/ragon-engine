// The Windows half of src/backend/hip/mem_info.cpp itself, over the stand-ins of the DXGI and graphics-kernel headers in
// this folder: what a stage says and does when the adapter cannot be read is the product's code, only the system's
// answers are the test's. The standard headers come first, as this system's.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>

#define _WIN32 1
#include "../../../src/backend/hip/mem_info.cpp"
#undef _WIN32

#include "advisor/glm53_stage.hpp"

namespace ragon::advisor {
// As in src/advisor/glm53_stage.cu, which needs a GPU compiler.
void Glm53StageModel::dedicated_memory(long* free_mb, long* total_mb) {
  size_t free = 0, total = 0;
  *free_mb = *total_mb = -1;
  if (gpu::own_memory(&free, &total) != gpu::kSuccess || !total) return;
  *free_mb = static_cast<long>(free >> 20);
  *total_mb = static_cast<long>(total >> 20);
}
}  // namespace ragon::advisor
