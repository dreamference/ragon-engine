// A stage whose constructor fails holds no device memory. The last stage of tests/glm53/tiny_ckpt.py's checkpoint, with
// its head, draft layer and 2-bit head, is built once for each device allocation it makes; the memory runs out there:
// that allocation and every later one fail (the loader halves a refused block and asks again), the constructor throws
// and all it took before is freed, in both weight forms. The refusal is one of the loader's two messages where the
// loader asked (a block of weights, its scratch), the device's out of memory from the model or the stage at every later
// site, and nothing else. Built whole and dropped, the stage frees everything too. The linker sends every cudaMalloc
// and cudaFree of this program here.
// Usage: CHECKPOINTS_DIR
#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <set>
#include <string>

#include "advisor/glm53_stage.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_weights.hpp"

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
  const std::string no_memory = cudaGetErrorString(cudaErrorMemoryAllocation);
  const std::string dir = std::string(argv[1]) + "/drafts";
  const auto cfg = ragon::Glm53Config::from_file(dir + "/config.json");
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8}) {
    const char* name = ragon::glm53_weight_format_name(form);
    // The stage's first allocations are its weights': the loader's sites.
    count = 0, room = -1;
    { const ragon::Glm53Weights w(dir, cfg, {1, 3, 5, false, true, true, true}, form); }
    const int loads = count;
    int blocks = 0, scratches = 0;  // refusals of a block of weights and of the load's scratch
    // The number of allocations a build makes before it throws, or in all.
    const auto build = [&](int allowed) {
      count = 0, room = allowed;
      const std::string want = allowed < 0 ? "built" : allowed < loads ? "the loader's refusal" : "the stage's refusal";
      std::string got = "built", what;
      try {
        const Glm53StageModel st(dir, 3, 4, 8, 256, form, 1, {}, 3, true);
      } catch (const std::exception& e) {
        what = e.what();
        const bool block = what.starts_with("cudaMalloc load block: ");
        const bool scratch = what.starts_with("cudaMalloc load scratch: ");
        blocks += block, scratches += scratch;
        const bool later = (what.starts_with("glm53 model: ") || what.starts_with("glm53 stage: ")) &&
                           what.ends_with(": " + no_memory);
        got = block || scratch ? "the loader's refusal" : later ? "the stage's refusal" : "another exception";
      }
      if (got != want || !live.empty()) {
        ++failures;
        std::printf("FAIL: %s, room for %d allocations: %s (%s), want %s, %zu still live\n", name, allowed, got.c_str(),
                    what.c_str(), want.c_str(), live.size());
      }
      for (void* p : std::set<void*>(live)) __wrap_cudaFree(p);
      return count;
    };
    const int n = build(-1);
    if (loads < 1 || n < loads + 20)
      ++failures, std::printf("FAIL: %s: %d allocations, %d of the loader\n", name, n, loads);
    for (int i = 0; i < n; ++i) build(i);
    if (!blocks) ++failures, std::printf("FAIL: %s: no refused block of weights\n", name);
    std::printf("%s: %d allocations, out of memory at each; the loader refused %d blocks and %d scratch buffers\n", name,
                n, blocks, scratches);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
