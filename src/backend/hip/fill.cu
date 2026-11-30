// gpu::fill_bytes on HIP: memset_sync and memset_async go through this kernel instead of hipMemset, whose fill runs at
// about 0.4 GB/s on gfx1151 under Windows (the 4.4 GB KV pool took 11 s per memset; the kernel writes at memory speed).
// Same contract as hipMemset(Async): every byte of [p, p + bytes) set to (unsigned char)v, ordered on the stream.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "backend/hip/runtime.hpp"

namespace ragon::gpu {
namespace {

// Blocks stride over the 16-byte words of the aligned body; block 0 also writes the unaligned head and tail bytes.
__global__ void fill_kernel(uint8_t* p, uint8_t v, size_t head, size_t words, size_t tail) {
  const uint32_t b = v * 0x01010101u;
  const uint4 w = make_uint4(b, b, b, b);
  uint4* body = reinterpret_cast<uint4*>(p + head);
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride) body[i] = w;
  if (blockIdx.x == 0) {
    if (threadIdx.x < head) p[threadIdx.x] = v;
    if (threadIdx.x < tail) p[head + words * 16 + threadIdx.x] = v;
  }
}

}  // namespace

Error fill_bytes(void* p, int v, size_t bytes, Stream s) {
  if (!bytes) return hipSuccess;
  uint8_t* q = static_cast<uint8_t*>(p);
  size_t head = (16 - (reinterpret_cast<uintptr_t>(q) & 15)) & 15;
  if (head > bytes) head = bytes;
  const size_t words = (bytes - head) / 16, tail = bytes - head - words * 16;
  constexpr int kThreads = 256;
  size_t blocks = (words + kThreads - 1) / kThreads;
  if (blocks < 1) blocks = 1;
  if (blocks > 4096) blocks = 4096;
  hipLaunchKernelGGL(fill_kernel, dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, s, q,
                     static_cast<uint8_t>(v), head, words, tail);
  return hipGetLastError();
}

}  // namespace ragon::gpu
