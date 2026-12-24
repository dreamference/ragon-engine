// Memory that runs out while weights load keeps its type: std::bad_alloc, with the text of the call that found none.
// A stage of tests/glm53/tiny_ckpt.py's checkpoint is loaded once for each device call of the loader that can want
// memory (an allocation on the device or of pinned memory, a copy); from that call on the memory is gone. The refused
// calls include a block of weights, the uploader's scratch and the copies of Glm53Weights itself. Another failure of
// the same calls stays a std::runtime_error. No GPU: the linker sends every runtime call of the loader here, the
// device's memory is the host's and no kernel runs.
// Usage: CHECKPOINTS_DIR
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <string>

#include "core/glm53_config.hpp"
#include "core/glm53_weights.hpp"

namespace {
int count = 0, room = -1;                          // calls that can want memory; those that find it, -1 for all
cudaError_t refusal = cudaErrorMemoryAllocation;  // what the calls after them return
cudaError_t pending = cudaSuccess;                // the runtime's last error, until it is read
std::string first;                                // the first call refused
std::set<void*> live;

cudaError_t call(const char* name) {
  if (count++ < room || room < 0) return cudaSuccess;
  if (first.empty()) first = name;
  return pending = refusal;
}
cudaError_t take(const char* name, void** p, size_t n) {
  if (const cudaError_t e = call(name)) return e;
  live.insert(*p = std::calloc(1, n));
  return cudaSuccess;
}
cudaError_t drop(void* p) {
  if (live.erase(p)) std::free(p);
  return cudaSuccess;
}
cudaError_t copy(const char* name, void* d, const void* s, size_t n) {
  if (const cudaError_t e = call(name)) return e;
  std::memcpy(d, s, n);
  return cudaSuccess;
}
}  // namespace

extern "C" {
cudaError_t __wrap_cudaMalloc(void** p, size_t n) { return take("cudaMalloc", p, n); }
cudaError_t __wrap_cudaFree(void* p) { return drop(p); }
cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) { return take("cudaHostAlloc", p, n); }
cudaError_t __wrap_cudaFreeHost(void* p) { return drop(p); }
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { return copy("cudaMemcpy", d, s, n); }
cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
  return copy("cudaMemcpyAsync", d, s, n);
}
cudaError_t __wrap_cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) {
  std::memset(d, v, n);
  return cudaSuccess;
}
cudaError_t __wrap_cudaGetLastError() {
  const cudaError_t e = pending;
  pending = cudaSuccess;
  return e;
}
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t*, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t*, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) { return cudaSuccess; }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int failures = 0;
  const std::string dir = std::string(argv[1]) + "/good";
  const auto cfg = ragon::Glm53Config::from_file(dir + "/config.json");
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8}) {
    const char* name = ragon::glm53_weight_format_name(form);
    std::map<std::string, int> sites;  // the refusals, by the start of their text
    // Loads the stage with memory for `allowed` calls; the number of calls it made.
    const auto load = [&](int allowed, cudaError_t e) {
      count = 0, room = allowed, refusal = e, pending = cudaSuccess, first.clear();
      std::string got = "loaded", what;
      try {
        const ragon::Glm53Weights w(dir, cfg, {1, 3, 5, false, true}, form);
      } catch (const std::bad_alloc& x) {
        got = "std::bad_alloc", what = x.what();
      } catch (const std::runtime_error& x) {
        got = "std::runtime_error", what = x.what();
      }
      const bool block = what.starts_with("cudaMalloc load block: ") && what.ends_with(" bytes not free");
      const bool memory = e == cudaErrorMemoryAllocation || block;  // a refused block is asked for again, then given up
      const std::string want = allowed < 0 ? "loaded" : memory ? "std::bad_alloc" : "std::runtime_error";
      const bool said = allowed < 0 || block || what.ends_with(std::string(": ") + cudaGetErrorString(e));
      if (got != want || !said || !live.empty() || pending != cudaSuccess) {
        ++failures;
        std::printf("FAIL: %s, %s refused after %d calls: %s (%s), want %s; %zu still live, last error %d\n", name,
                    first.c_str(), allowed, got.c_str(), what.c_str(), want.c_str(), live.size(), int(pending));
      }
      if (allowed >= 0) ++sites[what.substr(0, what.find(':'))];
      for (void* p : std::set<void*>(live)) drop(p);
      return count;
    };
    const int n = load(-1, cudaErrorMemoryAllocation);
    for (const cudaError_t e : {cudaErrorMemoryAllocation, cudaErrorInvalidValue})
      for (int i = 0; i < n; ++i) load(i, e);
    for (const auto& [site, times] : sites) std::printf("%s: %d refused at %s\n", name, times, site.c_str());
    for (const char* site : {"cudaMalloc load block", "cudaMalloc load scratch", "pinned staging", "upload", "glm53"}) {
      if (form == ragon::Glm53WeightFormat::kBf16 && !std::strcmp(site, "glm53")) continue;  // it reads nothing back
      if (!sites.count(site)) ++failures, std::printf("FAIL: %s: nothing refused at %s\n", name, site);
    }
    std::printf("%s: %d calls\n", name, n);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
