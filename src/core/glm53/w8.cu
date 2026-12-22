// GLM-5.3-Flash 8-bit stored weights (glm53/w8.cuh). The pack runs once at load, one block per row.
#include "core/glm53/w8.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kThreads = 256;

// An element's magnitude bits. They order as the magnitudes do, and every NaN and infinity lies at or above kInf, so
// a row's largest bits give both its peak and whether it is finite.
constexpr uint32_t kInf = 0x7f80;
__host__ __device__ inline uint32_t magnitude(uint16_t bits) { return bits & 0x7fffu; }

__host__ __device__ inline float value(uint32_t bits) {
  const uint32_t u = bits << 16;
  float v;
  memcpy(&v, &u, 4);
  return v;
}

// The scale from the row's largest magnitude bits, in F64 as the packer computes it; the F32 rounding is the stored
// value. NaN for a row with a non-finite element.
__host__ __device__ inline float scale_of(uint32_t peak_bits) {
  if (peak_bits >= kInf) return value(0x7fc0);
  const double peak = value(peak_bits);
  if (peak == 0.0) return 1.f;
  const double s = peak / 127.0;
  return static_cast<float>(s < 0x1p-149 ? 0x1p-149 : s);
}

__host__ __device__ inline int8_t quant(double w, float s) {
  double v = rint(w / static_cast<double>(s));  // the default rounding mode: half to even
  v = v > 127.0 ? 127.0 : (v < -127.0 ? -127.0 : v);
  return static_cast<int8_t>(v);
}

__global__ void __launch_bounds__(kThreads) pack_kernel(const uint16_t* __restrict__ w, int64_t K,
                                                        int8_t* __restrict__ q, float* __restrict__ s) {
  pdl_begin();
  __shared__ uint32_t red[kThreads / 32];
  __shared__ float scale;
  const int64_t n = blockIdx.x;
  const uint16_t* wr = w + n * K;
  uint32_t peak = 0;
  for (int64_t k = threadIdx.x; k < K; k += kThreads) peak = max(peak, magnitude(wr[k]));
  for (int o = 16; o; o >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = peak;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t m = 0;
    for (int i = 0; i < kThreads / 32; ++i) m = max(m, red[i]);
    scale = scale_of(m);
    s[n] = scale;
  }
  __syncthreads();
  const float sc = scale;
  for (int64_t k = threadIdx.x; k < K; k += kThreads) q[n * K + k] = quant(value(wr[k]), sc);
}

}  // namespace

void w8_pack(const gpu::bf16* w, int64_t N, int64_t K, int8_t* q, float* s, gpu::Stream st) {
  if (N <= 0 || K <= 0 || N > 0x7fffffff) throw std::invalid_argument("glm53 w8_pack: 0 < N < 2^31, K > 0");
  launch_kernel("glm53_w8_pack", pack_kernel, dim3(static_cast<unsigned>(N)), dim3(kThreads), 0, st,
                reinterpret_cast<const uint16_t*>(w), K, q, s);
}

void w8_pack_host(const uint16_t* w, int64_t N, int64_t K, int8_t* q, float* s, const std::string& name) {
  for (int64_t n = 0; n < N; ++n) {
    uint32_t peak = 0;
    for (int64_t k = 0; k < K; ++k) peak = std::max(peak, magnitude(w[n * K + k]));
    s[n] = scale_of(peak);
  }
  w8_refuse_nonfinite(s, N, name);
  for (int64_t n = 0; n < N; ++n)
    for (int64_t k = 0; k < K; ++k) q[n * K + k] = quant(value(w[n * K + k]), s[n]);
}

void w8_refuse_nonfinite(const float* s, int64_t N, const std::string& name) {
  for (int64_t n = 0; n < N; ++n)
    if (!std::isfinite(s[n]))
      throw std::runtime_error("glm53: " + name + " row " + std::to_string(n) + " holds a NaN or an infinity");
}

}  // namespace ragon::kernels::glm53
