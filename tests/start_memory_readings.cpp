// The memory readings of ragon-start-memory-tests, in MiB, instead of the machine's (cmake/start_memory_tests.cmake):
//   TEST_GPU_MEMORY="FREE TOTAL"   the GPU's own memory; FREE -1: what is in use cannot be read, TOTAL -1: nor its size
//   TEST_HOST_MEMORY="FREE TOTAL"  the machine's memory
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "core/engine.hpp"
#include "serve/host_memory.hpp"

namespace {
std::pair<long, long> given(const char* name) {
  const char* text = std::getenv(name);
  long free_mb = 0, total_mb = 0;
  if (!text || std::sscanf(text, "%ld %ld", &free_mb, &total_mb) != 2) {
    std::fprintf(stderr, "start_memory: %s is not \"FREE TOTAL\"\n", name);
    std::exit(99);
  }
  return {free_mb, total_mb};
}
}  // namespace

namespace ragon {
bool device_own_memory(size_t* free_b, size_t* total_b) {
  const auto [free_mb, total_mb] = given("TEST_GPU_MEMORY");
  *free_b = free_mb < 0 ? 0 : size_t(free_mb) << 20;
  *total_b = total_mb < 0 ? 0 : size_t(total_mb) << 20;
  return free_mb >= 0 && total_mb >= 0;
}
namespace serve {
long host_available_mb() { return given("TEST_HOST_MEMORY").first; }
long host_total_mb() { return given("TEST_HOST_MEMORY").second; }
}  // namespace serve
}  // namespace ragon
