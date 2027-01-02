// What a started ragon-serve asks of the CUDA runtime, for tests/server/tiny_flags.py. Preloaded into the server that
// ships, unchanged, it passes every call on. Each kernel launched with a launch configuration is written once to the file
// CUDA_WATCH_LOG: its number of launch attributes (1: programmatic dependent launch) and its name, template arguments
// included. The first such launch inside the graph capture number CUDA_WATCH_FAIL_CAPTURE fails. The captures are counted
// from the first one that launches a kernel with CUDA_WATCH_COUNT_FROM in its name, or from the first of all.
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace {
struct Watch {
  std::mutex mu;
  std::map<const void*, std::string> names;
  std::set<std::pair<int, const void*>> seen;
  int captures = 0;
  bool fail = false;
};
Watch& watch() {  // the first kernels are registered before this file's own globals would be made
  static Watch* const w = new Watch;
  return *w;
}
template <typename F>
F* next(F*, const char* name) {
  F* const f = reinterpret_cast<F*>(dlsym(RTLD_NEXT, name));
  if (!f) std::fprintf(stderr, "cuda_watch: no %s\n", name), std::abort();
  return f;
}
const char* const count_from = std::getenv("CUDA_WATCH_COUNT_FROM");
int fail_capture() {
  static const char* const nth = std::getenv("CUDA_WATCH_FAIL_CAPTURE");
  return nth ? std::atoi(nth) : 0;
}
}  // namespace

extern "C" {
void __cudaRegisterFunction(void** module, const char* host, char* device, const char* name, int limit, uint3* tid,
                            uint3* bid, dim3* block, dim3* grid, int* size) {
  {
    const std::lock_guard<std::mutex> l(watch().mu);
    watch().names[host] = name;
  }
  static const auto real = next(&__cudaRegisterFunction, "__cudaRegisterFunction");
  real(module, host, device, name, limit, tid, bid, block, grid, size);
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
  {
    const std::lock_guard<std::mutex> l(watch().mu);
    if (watch().captures > 0 || !count_from) watch().fail = ++watch().captures == fail_capture();
  }
  static const auto real = next(&cudaStreamBeginCapture, "cudaStreamBeginCapture");
  return real(stream, mode);
}

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* kernel, void** args) {
  {
    const std::lock_guard<std::mutex> l(watch().mu);
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (count_from && watch().captures == 0 && watch().names[kernel].find(count_from) != std::string::npos &&
        cudaStreamIsCapturing(config->stream, &capturing) == cudaSuccess && capturing == cudaStreamCaptureStatusActive)
      watch().fail = ++watch().captures == fail_capture();
    if (std::exchange(watch().fail, false)) return cudaErrorInvalidValue;
    static std::FILE* const log = std::getenv("CUDA_WATCH_LOG") ? std::fopen(std::getenv("CUDA_WATCH_LOG"), "w") : nullptr;
    if (log && watch().seen.insert({int(config->numAttrs), kernel}).second) {
      std::fprintf(log, "%d %s\n", int(config->numAttrs), watch().names[kernel].c_str());
      std::fflush(log);
    }
  }
  static const auto real = next(&cudaLaunchKernelExC, "cudaLaunchKernelExC");
  return real(config, kernel, args);
}
}
