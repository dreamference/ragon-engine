// GLM-5.3-Flash BF16 projections (glm53/linear.cuh). Rule: one warp per output column, each lane sums its strided
// 8-element slices of K in F32, then a fixed butterfly: the same order for every row and every M, so the result
// is row-invariant. Rows go 4 at a time so each weight load serves 4 rows (decode M = 1 reads W once).
#include "core/glm53/linear.cuh"

#include "core/launch.cuh"

#include <stdexcept>
#include <string>
#include <type_traits>

namespace ragon::kernels::glm53 {
namespace {

constexpr int kWarps = 8;
constexpr int kRows = 4;

template <typename OutT>
__device__ __forceinline__ void put(OutT* p, float v);
template <>
__device__ __forceinline__ void put<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void put<gpu::bf16>(gpu::bf16* p, float v) { *p = __float2bfloat16(v); }

__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
  const gpu::bf16x2* h = reinterpret_cast<const gpu::bf16x2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(h[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}

// Which row of W an output column reads: its own, or the one a list on the device names.
struct EveryRow {
  __device__ int operator()(int n) const { return n; }
};
struct ListedRow {
  const int* ids;
  __device__ int operator()(int n) const { return ids[n]; }
};

template <typename OutT, typename WT, typename Row>
__global__ void __launch_bounds__(kWarps * 32) linear_kernel(const gpu::bf16* __restrict__ x, int M, const WT w,
                                                             int N, int K, OutT* __restrict__ y, const Row row_of,
                                                             int rows) {
  pdl_begin();
  const int lane = threadIdx.x & 31, n = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (n >= N) return;
  const int row = row_of(n);
  if constexpr (std::is_same_v<Row, ListedRow>) {
    if (row < 0 || row >= rows) {  // an empty place of a top-k list names no row
      if (lane == 0)
        for (int m = 0; m < M; ++m) put(y + static_cast<size_t>(m) * N + n, __int_as_float(0x7fc00000));
      return;
    }
  }
  for (int m0 = 0; m0 < M; m0 += kRows) {
    float acc[kRows] = {0.f, 0.f, 0.f, 0.f};
    for (int k = lane * 8; k < K; k += 256) {
      float wf[8];
      w_load8(w, row, K, k, wf);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (m0 + r >= M) break;
        float xf[8];
        unpack8(*reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + r) * K + k), xf);
        float a = acc[r];
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaf(xf[i], wf[i], a);
        acc[r] = a;
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      float v = acc[r];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0 && m0 + r < M) put(y + static_cast<size_t>(m0 + r) * N + n, v);
    }
  }
}

template <typename WT>
__global__ void embed_kernel(const int* __restrict__ tokens, const WT embed, int D, gpu::bf16* __restrict__ streams) {
  pdl_begin();
  const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const gpu::bf16 v = __float2bfloat16(w_at(embed, static_cast<size_t>(tokens[t]), D, d));
#pragma unroll
  for (int n = 0; n < 4; ++n) streams[(static_cast<size_t>(t) * 4 + n) * D + d] = v;
}

void check(int M, int N, int K, const char* what) {
  if (M <= 0 || N <= 0 || K <= 0 || K % 8)
    throw std::invalid_argument(std::string("glm53 ") + what + ": M, N > 0 and K % 8 == 0");
}

template <typename OutT, typename WT>
void linear(const gpu::bf16* x, int M, const WT& w, int N, int K, OutT* y, gpu::Stream s, const char* name) {
  check(M, N, K, name);
  launch_kernel(name, linear_kernel<OutT, WT, EveryRow>, dim3((N + kWarps - 1) / kWarps), dim3(kWarps * 32), 0, s, x,
                M, w, N, K, y, EveryRow{}, N);
}

template <typename WT>
void listed(const gpu::bf16* x, const WT& w, int N, int K, const int* ids, int n, float* y, gpu::Stream s) {
  check(n, N, K, "linear_rows");
  launch_kernel(launch_name<WT>("glm53_linear_rows", "glm53_linear_rows_w8"), linear_kernel<float, WT, ListedRow>,
                dim3((n + kWarps - 1) / kWarps), dim3(kWarps * 32), 0, s, x, 1, w, n, K, y, ListedRow{ids}, N);
}

template <typename WT>
void embed(const int* tokens, int M, const WT& embed, int D, gpu::bf16* streams, gpu::Stream s) {
  if (M <= 0) throw std::invalid_argument("glm53 embed_streams: M > 0");
  launch_kernel(launch_name<WT>("glm53_embed", "glm53_embed_w8"), embed_kernel<WT>, dim3((D + 255) / 256, M), dim3(256),
                0, s, tokens, embed, D, streams);
}

}  // namespace

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  linear(x, M, w, N, K, y, s, "glm53_linear_bf16");
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  linear(x, M, w, N, K, y, s, "glm53_linear_f32");
}

void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  linear(x, M, w, N, K, y, s, "glm53_linear_w8");
}

void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s) {
  linear(x, M, w, N, K, y, s, "glm53_linear_w8_f32");
}

void linear_rows_f32out(const gpu::bf16* x, const gpu::bf16* w, int N, int K, const int* ids, int n, float* y,
                        gpu::Stream s) {
  listed(x, w, N, K, ids, n, y, s);
}
void linear_rows_f32out(const gpu::bf16* x, const W8& w, int N, int K, const int* ids, int n, float* y,
                        gpu::Stream s) {
  listed(x, w, N, K, ids, n, y, s);
}

void embed_streams(const int* tokens, int M, const gpu::bf16* e, int D, gpu::bf16* streams, gpu::Stream s) {
  embed(tokens, M, e, D, streams, s);
}

void embed_streams(const int* tokens, int M, const W8& e, int D, gpu::bf16* streams, gpu::Stream s) {
  embed(tokens, M, e, D, streams, s);
}

}  // namespace ragon::kernels::glm53
