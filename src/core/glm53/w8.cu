// GLM-5.3-Flash 8-bit stored weights (glm53/w8.cuh). The pack runs once at load, one block per row.
#include "core/glm53/w8.cuh"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/launch.cuh"

namespace ragon::kernels::glm53 {
namespace {

constexpr int kThreads = 256;

// The scale from the row's peak, in F64 as the packer computes it; the F32 rounding is the stored value.
__host__ __device__ inline float scale_of(double peak) {
  if (peak == 0.0) return 1.f;
  const double s = peak / 127.0;
  return static_cast<float>(s < 0x1p-149 ? 0x1p-149 : s);
}

__host__ __device__ inline int8_t quant(double w, float s) {
  double v = rint(w / static_cast<double>(s));  // the default rounding mode: half to even
  v = v > 127.0 ? 127.0 : (v < -127.0 ? -127.0 : v);
  return static_cast<int8_t>(v);
}

__global__ void __launch_bounds__(kThreads) pack_kernel(const gpu::bf16* __restrict__ w, int64_t K,
                                                        int8_t* __restrict__ q, float* __restrict__ s) {
  pdl_begin();
  __shared__ float red[kThreads / 32];
  __shared__ float scale;
  const int64_t n = blockIdx.x;
  const gpu::bf16* wr = w + n * K;
  float peak = 0.f;  // a max of BF16 magnitudes is exact in F32
  for (int64_t k = threadIdx.x; k < K; k += kThreads) peak = fmaxf(peak, fabsf(__bfloat162float(wr[k])));
  for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = peak;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = 0.f;
    for (int i = 0; i < kThreads / 32; ++i) m = fmaxf(m, red[i]);
    scale = scale_of(m);
    s[n] = scale;
  }
  __syncthreads();
  const float sc = scale;
  for (int64_t k = threadIdx.x; k < K; k += kThreads) q[n * K + k] = quant(__bfloat162float(wr[k]), sc);
}

}  // namespace

void w8_pack(const gpu::bf16* w, int64_t N, int64_t K, int8_t* q, float* s, gpu::Stream st) {
  if (N <= 0 || K <= 0 || N > 0x7fffffff) throw std::invalid_argument("glm53 w8_pack: 0 < N < 2^31, K > 0");
  launch_kernel("glm53_w8_pack", pack_kernel, dim3(static_cast<unsigned>(N)), dim3(kThreads), 0, st, w, K, q, s);
}

void w8_pack_host(const uint16_t* w, int64_t N, int64_t K, int8_t* q, float* s) {
  auto f = [](uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  };
  for (int64_t n = 0; n < N; ++n) {
    double peak = 0.0;
    for (int64_t k = 0; k < K; ++k) peak = std::fmax(peak, std::fabs(double(f(w[n * K + k]))));
    s[n] = scale_of(peak);
    for (int64_t k = 0; k < K; ++k) q[n * K + k] = quant(f(w[n * K + k]), s[n]);
  }
}

}  // namespace ragon::kernels::glm53
