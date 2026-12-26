// A test's device runs out of memory at a call it names. Rule: while g_calls >= 0 each wrapped runtime call takes one
// off, and the one that finds 0 reports that the device has no memory. As the runtime's own, a failed call stays the
// last error until it is read; a failure of cudaGetLastError itself is one that no call returned. The linker sends the
// calls here (CMakeLists.txt, ragon_device_faults: GNU ld only); without it nothing fails. One source file a program.
#pragma once

#include <utility>

inline int g_calls = -1, g_failed = 0, g_failed_launches = 0, g_failed_checks = 0, g_failed_memsets = 0,
           g_failed_waits = 0, g_failed_frees = 0;

// Device calls count against `calls` while this lives; what is left goes back to it.
struct Failing {
  int& calls;
  explicit Failing(int& c) : calls(c) { g_calls = c; }
  ~Failing() { calls = std::exchange(g_calls, -1); }
};

#ifdef RAGON_FAIL_DEVICE_CALLS
#include <cuda_runtime.h>

inline bool g_pending = false;
static bool fails() {
  if (g_calls < 0 || g_calls-- > 0) return false;
  ++g_failed;
  return true;
}
static bool fails_and_stays() {
  if (!fails()) return false;
  g_pending = true;
  return true;
}
extern "C" {
cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t __real_cudaDeviceSynchronize();
cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
cudaError_t __real_cudaFree(void*);
cudaError_t __real_cudaGetLastError();
cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpy(d, s, n, k);
}
cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t q) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpyAsync(d, s, n, k, q);
}
cudaError_t __wrap_cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k,
                                     cudaStream_t q) {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaMemcpy2DAsync(d, dp, s, sp, w, h, k, q);
}
cudaError_t __wrap_cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t q) {
  if (!fails_and_stays()) return __real_cudaMemsetAsync(d, v, n, q);
  ++g_failed_memsets;
  return cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaDeviceSynchronize() {
  return fails_and_stays() ? cudaErrorMemoryAllocation : __real_cudaDeviceSynchronize();
}
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t q) {
  if (!fails_and_stays()) return __real_cudaStreamSynchronize(q);
  ++g_failed_waits;
  return cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaFree(void* p) {  // the memory goes back also when the call reports an earlier kernel's failure
  const cudaError_t e = __real_cudaFree(p);
  if (!p || !fails_and_stays()) return e;
  ++g_failed_frees;
  return cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaGetLastError() {
  const cudaError_t e = __real_cudaGetLastError();
  if (std::exchange(g_pending, false)) return cudaErrorMemoryAllocation;
  if (!fails()) return e;
  ++g_failed_checks;
  return cudaErrorMemoryAllocation;
}
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* f, void** a) {
  if (!fails_and_stays()) return __real_cudaLaunchKernelExC(c, f, a);
  ++g_failed_launches;
  return cudaErrorMemoryAllocation;
}
}
#endif
