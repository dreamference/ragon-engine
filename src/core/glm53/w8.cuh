// GLM-5.3-Flash 8-bit stored weights: the advisor's BF16 matrices at one byte an element (owner ruling D4, 12-21;
// the Windows pair needs it to fit 84 GiB). Rule: row n of a BF16 matrix [N][K] is stored as q[n][k], an int8 in
// [-127, 127], and one F32 scale s[n] = float(peak / 127) with peak = max |w[n][k]| (a zero row: s = 1; a tiny row:
// s >= 2^-149), q = round half to even of w / s in F64. This is the Windows packer's rule bit for bit, so
// |w - s q| <= s / 2. A row that holds a NaN or an infinity has no such scale: its s is NaN and w8_refuse_nonfinite
// rejects the matrix, as the Windows packer does (a max over magnitudes would drop the NaN and store a finite row). A
// kernel reads the element as s[n] * float(q) in F32 and then does what it did with the BF16 value. The front stage's
// 8.87 GB of BF16 matrices take 4.44 GB.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

struct W8 {
  const int8_t* q = nullptr;  // [N][K]
  const float* s = nullptr;   // [N]
};

// Packs a device BF16 matrix [N][K] into q [N][K] and s [N] on the stream. The caller owes w8_refuse_nonfinite on s
// once the stream has run.
void w8_pack(const gpu::bf16* w, int64_t N, int64_t K, int8_t* q, float* s, gpu::Stream st);
// The same rule on the host, BF16 given as its 16 bits (the tests' reference and the other loaders'); refuses a
// non-finite element of `name` itself.
void w8_pack_host(const uint16_t* w, int64_t N, int64_t K, int8_t* q, float* s, const std::string& name);
// Throws std::runtime_error naming `name` and its first bad row if a scale of s [N] (host memory) is not finite.
void w8_refuse_nonfinite(const float* s, int64_t N, const std::string& name);

// A launch's name by the weight type its kernel reads, so a trace, or a test that skips one, tells the two apart.
template <typename WT>
constexpr const char* launch_name(const char* bf16, const char* w8) {
  return std::is_same_v<WT, W8> ? w8 : bf16;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// The element a kernel reads, w[row][col] of a matrix [N][K]: the BF16 value, or s[row] * float(q) in F32. Kernels
// are written once over the weight type.
__device__ __forceinline__ float w_at(const gpu::bf16* w, size_t row, size_t K, size_t col) {
  return __bfloat162float(w[row * K + col]);
}
__device__ __forceinline__ float w_at(const W8& w, size_t row, size_t K, size_t col) {
  return w.s[row] * static_cast<float>(w.q[row * K + col]);
}
// Eight consecutive elements w[row][col .. col + 7] in one load (col % 8 == 0, K % 8 == 0: 16 or 8 aligned bytes).
__device__ __forceinline__ void w_load8(const gpu::bf16* w, size_t row, size_t K, size_t col, float* f) {
  const uint4 u = *reinterpret_cast<const uint4*>(w + row * K + col);
  const gpu::bf16x2* h = reinterpret_cast<const gpu::bf16x2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(h[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}
__device__ __forceinline__ void w_load8(const W8& w, size_t row, size_t K, size_t col, float* f) {
  const uint2 u = *reinterpret_cast<const uint2*>(w.q + row * K + col);
  const int8_t* q = reinterpret_cast<const int8_t*>(&u);
  const float s = w.s[row];
#pragma unroll
  for (int i = 0; i < 8; ++i) f[i] = s * static_cast<float>(q[i]);
}
#endif

}  // namespace ragon::kernels::glm53
