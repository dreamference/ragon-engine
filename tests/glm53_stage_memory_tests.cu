// A stage whose constructor fails holds no device memory. The last stage of tests/glm53/tiny_ckpt.py's checkpoint, with
// its head, draft layer and 2-bit head, is built once for each device allocation it makes; the memory runs out there:
// that allocation and every later one fail (the loader halves a refused block and asks again), the constructor throws
// and all it took before is freed, in both weight forms. Built whole and dropped, it frees everything too. The linker
// sends every cudaMalloc and cudaFree of this program here. Usage: CHECKPOINTS_DIR
#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <set>
#include <string>

#include "advisor/glm53_stage.hpp"

namespace {
std::set<void*> live;
int count = 0, room = -1;  // allocations made; those the device has room for, -1 for all
}  // namespace
extern "C" {
cudaError_t __real_cudaMalloc(void** p, size_t n);
cudaError_t __real_cudaFree(void* p);
cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
  if (count++ >= room && room >= 0) return cudaErrorMemoryAllocation;
  const cudaError_t e = __real_cudaMalloc(p, n);
  if (e == cudaSuccess) live.insert(*p);
  return e;
}
cudaError_t __wrap_cudaFree(void* p) {
  live.erase(p);
  return __real_cudaFree(p);
}
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  using ragon::advisor::Glm53StageModel;
  int failures = 0;
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8}) {
    const char* name = ragon::glm53_weight_format_name(form);
    // The number of allocations a build makes before it throws, or in all.
    const auto build = [&](int allowed) {
      count = 0, room = allowed;
      bool threw = false;
      try {
        const Glm53StageModel st(std::string(argv[1]) + "/drafts", 3, 4, 8, 256, form, 1, {}, 3, false, true);
      } catch (const std::exception& e) {
        threw = true;
        if (allowed < 0) std::printf("%s: %s\n", name, e.what());
      }
      if (threw != (allowed >= 0) || !live.empty()) {
        ++failures;
        std::printf("FAIL: %s, room for %d allocations: %s, %zu still live\n", name, allowed,
                    threw ? "refused" : "built", live.size());
      }
      for (void* p : std::set<void*>(live)) __wrap_cudaFree(p);
      return count;
    };
    const int n = build(-1);
    if (n < 20) ++failures, std::printf("FAIL: %s: a build of %d allocations\n", name, n);
    for (int i = 0; i < n; ++i) build(i);
    std::printf("%s: %d allocations, out of memory at each\n", name, n);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
