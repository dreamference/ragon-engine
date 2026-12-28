// The matrix-unit instructions the GLM-5.3-Flash kernels share. CUDA source files only.
//
// Fragments (NVIDIA's PTX manual, mma.m16n8k16): lane L of a warp, g = L / 4 and t = L % 4, holds of A the rows g and
// g + 8 at k = 2t, 2t + 1 and 2t + 8, 2t + 9; of B the column g at the same k; of C the rows g and g + 8 at columns 2t,
// 2t + 1.
#pragma once
#include <cstdint>

#include "backend/device.hpp"

namespace ragon::kernels::glm53::matrix {

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Byte offset of (row, 16-byte unit) in a tile whose rows are row_bytes long, a power of two: the unit XOR the row's low
// bits, so the 8 rows of an ldmatrix phase lie in 8 different banks (rows of 64 bytes: in 4). With 128-byte rows it is
// the copy engine's 128-byte swizzle.
__device__ __forceinline__ int swizzled(int row, int unit, int row_bytes) {
  return row * row_bytes + ((unit ^ (row & 7 & (row_bytes / 16 - 1))) << 4);
}

// Four 8 x 8 blocks of BF16 (or two). Plain: a register holds two neighbours of a row. Turned: two neighbours of a column.
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_turned(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// c += A B, 16 x 8 outputs over 16 values of k, F32 sums of BF16 products.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}  // namespace ragon::kernels::glm53::matrix
