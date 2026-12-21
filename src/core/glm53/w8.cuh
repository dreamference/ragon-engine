// GLM-5.3-Flash 8-bit stored weights: the advisor's BF16 matrices at one byte an element (owner ruling D4, 12-21;
// the Windows pair needs it to fit 84 GiB). Rule: row n of a BF16 matrix [N][K] is stored as q[n][k], an int8 in
// [-127, 127], and one F32 scale s[n] = float(peak / 127) with peak = max |w[n][k]| (a zero row: s = 1; a tiny row:
// s >= 2^-149), q = round half to even of w / s in F64. This is the Windows packer's rule bit for bit, so
// |w - s q| <= s / 2. A kernel reads the element as s[n] * float(q) in F32 and then does what it did with the BF16
// value. The front stage's 8.87 GB of BF16 matrices take 4.44 GB.
#pragma once
#include <cstddef>
#include <cstdint>

#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

struct W8 {
  const int8_t* q = nullptr;  // [N][K]
  const float* s = nullptr;   // [N]
};

// Packs a device BF16 matrix [N][K] into q [N][K] and s [N] on the stream.
void w8_pack(const gpu::bf16* w, int64_t N, int64_t K, int8_t* q, float* s, gpu::Stream st);
// The same rule on the host, BF16 given as its 16 bits (the tests' reference and the other loaders').
void w8_pack_host(const uint16_t* w, int64_t N, int64_t K, int8_t* q, float* s);

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ float w8_at(const W8& w, size_t row, size_t K, size_t col) {
  return w.s[row] * static_cast<float>(w.q[row * K + col]);
}
#endif

}  // namespace ragon::kernels::glm53
