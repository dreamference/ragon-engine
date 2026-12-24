// GLM-5.3-Flash draft layer operators (glm53/draft.cuh).
#include "core/glm53/draft.cuh"

#include <algorithm>
#include <stdexcept>

#include "backend/call_error.hpp"
#include "backend/runtime.hpp"
#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

__global__ void add_kernel(gpu::bf16* __restrict__ x, const gpu::bf16* __restrict__ y, size_t n) {
  pdl_begin();
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride)
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

// One block per 1/1024 of the values; the block's maximum goes into *out by an atomic max on its bits (|x| >= 0, so
// the F32 order is the integer order).
__global__ void amax_kernel(const gpu::bf16* __restrict__ x, size_t quads, unsigned* __restrict__ out) {
  pdl_begin();
  __shared__ float red[32];
  float m = 0.f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < quads; i += stride) {
    const uint2 raw = reinterpret_cast<const uint2*>(x)[i];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const gpu::bf16x2*>(&raw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const gpu::bf16x2*>(&raw.y));
    m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
  }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    atomicMax(out, __float_as_uint(m));
  }
}

// Only a thread that met one writes, so a sound row costs its reads alone.
__global__ void nonfinite_kernel(const uint32_t* __restrict__ x, int n, int* __restrict__ at) {
  pdl_begin();
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    if ((x[i] & 0x7f800000u) == 0x7f800000u) {
      atomicMin(at, i);
      return;
    }
  }
}

}  // namespace

void add_bf16(gpu::bf16* x, const gpu::bf16* y, size_t n, gpu::Stream s) {
  if (n == 0) return;
  const unsigned grid = static_cast<unsigned>(std::min<size_t>((n + 255) / 256, 1024));
  launch_kernel("glm53_add_bf16", add_kernel, dim3(grid), dim3(256), 0, s, x, y, n);
}

void amax_bf16(const gpu::bf16* x, size_t n, float* out, gpu::Stream s) {
  if (n == 0 || n % 4) throw std::invalid_argument("glm53 amax_bf16: n % 4 == 0, n > 0");
  if (const gpu::Error e = gpu::memset_async(out, 0, sizeof(float), s); e != gpu::kSuccess)
    gpu::start_failed(e, "glm53 amax_bf16: memset");
  const unsigned grid = static_cast<unsigned>(std::min<size_t>((n / 4 + 255) / 256, 1024));
  launch_kernel("glm53_amax_bf16", amax_kernel, dim3(grid), dim3(256), 0, s, x, n / 4, reinterpret_cast<unsigned*>(out));
}

void first_nonfinite(const float* x, int n, int* at, gpu::Stream s) {
  if (n < 1) throw std::invalid_argument("glm53 first_nonfinite: no values");
  if (const gpu::Error e = gpu::memset_async(at, 0x7f, sizeof *at, s); e != gpu::kSuccess)
    gpu::call_failed(e, "glm53 first_nonfinite: memset");
  launch_kernel("glm53_first_nonfinite", nonfinite_kernel, dim3(static_cast<unsigned>(std::min((n + 255) / 256, 256))),
                dim3(256), 0, s, reinterpret_cast<const uint32_t*>(x), n, at);
}

}  // namespace ragon::kernels::glm53
