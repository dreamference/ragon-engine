// device_own_memory (core/engine.hpp) in a file of its own: ragon-start-memory-tests links its own readings instead.
#include <cstdio>

#include "core/engine.hpp"

namespace ragon {

bool device_own_memory(size_t* free_b, size_t* total_b) {
  *free_b = *total_b = 0;
  const char* why = nullptr;
  const bool read = gpu::own_memory(free_b, total_b, &why) == gpu::kSuccess;
  if (why) std::fprintf(stderr, "%s\n", why);
  return read;
}

}  // namespace ragon
