// The projections' matrix-unit kernels (linear_matrix.hpp has the rule).
//
// Tiling: 8 warps compute BM rows x BN columns, 256 x 128 for prompt pieces and 16 x 256 for few rows, through two
// pipeline stages of 64 values of K. The copy engine (TMA) brings a stage's rows of x, and of a BF16 W, into shared
// memory, swizzled so that no ldmatrix phase meets a bank conflict and zero-filled past the last row. It cannot
// convert, so the threads load an 8-bit W themselves: each stage's integers are read into registers while the stage
// before it multiplies, then written to shared memory as BF16.
//
// An integer q of [-127, 127] becomes BF16 without a conversion instruction and without rounding: 128 + (q & 127) and
// 128 or 256 (by q's sign) are BF16 bit patterns made with a mask each, and their difference is q.
#include "core/glm53/linear_matrix.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backend/error.hpp"
#include "core/launch.cuh"

namespace ragon::kernels::glm53::matrix {
namespace {

constexpr int kThreads = 256, kStages = 2;
constexpr int kRowBytes = kStageK * 2;  // a row of a stage in shared memory
constexpr int kGroup = 4;               // row tiles whose blocks run side by side and share W's tiles in L2

// 8 warps, WM along the rows x WN along the columns.
template <int BM_, int BN_, int WM_>
struct Form {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = 8 / WM_;
  static constexpr int kRowsW = BM / WM, kColsW = BN / WN;    // a warp's share
  static constexpr int kMF = kRowsW / 16, kNF = kColsW / 8;   // its m16n8 tiles
  static constexpr int kBytesA = BM * kRowBytes, kBytesB = BN * kRowBytes, kBytes = kBytesA + kBytesB;
  static constexpr int kSmem = kStages * kBytes + 1024 + 16 * kStages;  // the tiles, their alignment, the barriers
  static_assert(kRowsW % 16 == 0 && kColsW % 16 == 0 && kBytesA % 1024 == 0 && kBytesB % 1024 == 0);
};
using Wide = Form<kWideRows, 128, 4>;
using Few = Form<kFewRows, 256, 1>;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Byte offset of (row, 16-byte unit) in a tile, as the copy engine's 128-byte swizzle lays it.
__device__ __forceinline__ int swizzled(int row, int unit) { return row * kRowBytes + ((unit ^ (row & 7)) << 4); }

__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Barriers in shared memory: `full` counts a stage's bytes, `empty` the warps that are done with it.
__device__ __forceinline__ void bar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_expect(uint32_t bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t bar, int parity) {
  asm volatile(
      "{\n\t.reg .pred ready;\n\tAGAIN:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n\t"
      "@!ready bra AGAIN;\n\t}" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void copy_tile(uint32_t dst, const CUtensorMap* map, int k, int row, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(row), "r"(bar)
      : "memory");
}

// Two of the four int8 of `v` (sel 0x4140: the first two, 0x4342: the last two) as BF16.
__device__ __forceinline__ uint32_t to_bf16(uint32_t v, uint32_t sel) {
  const uint32_t q = __byte_perm(v, 0u, sel);
  const uint32_t up = 0x43004300u | (q & 0x007f007fu), down = 0x43004300u | (q & 0x00800080u);
  const gpu::bf16x2 r = __hsub2(*reinterpret_cast<const gpu::bf16x2*>(&up), *reinterpret_cast<const gpu::bf16x2*>(&down));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// One thread's share of a stage's 8-bit W: kPieces times 16 integers.
template <typename F>
struct Ints {
  static constexpr int kPieces = F::BN * 4 / kThreads;
  const uint8_t* from[kPieces];
  int to[2 * kPieces];
  uint4 held[kPieces];

  // A column past N repeats the last one; its sums are not stored.
  __device__ __forceinline__ Ints(const W8& w, int N, int K, int col0) {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      const int i = threadIdx.x + p * kThreads, row = i >> 2, unit = i & 3;
      from[p] = reinterpret_cast<const uint8_t*>(w.q) + static_cast<size_t>(min(col0 + row, N - 1)) * K + unit * 16;
      to[2 * p] = swizzled(row, 2 * unit);
      to[2 * p + 1] = swizzled(row, 2 * unit + 1);
    }
  }
  __device__ __forceinline__ void load(int stage) {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) held[p] = *reinterpret_cast<const uint4*>(from[p] + stage * kStageK);
  }
  __device__ __forceinline__ void store(unsigned char* tile) const {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      const uint4 v = held[p];
      *reinterpret_cast<uint4*>(tile + to[2 * p]) =
          make_uint4(to_bf16(v.x, 0x4140u), to_bf16(v.x, 0x4342u), to_bf16(v.y, 0x4140u), to_bf16(v.y, 0x4342u));
      *reinterpret_cast<uint4*>(tile + to[2 * p + 1]) =
          make_uint4(to_bf16(v.z, 0x4140u), to_bf16(v.z, 0x4342u), to_bf16(v.w, 0x4140u), to_bf16(v.w, 0x4342u));
    }
  }
};

__device__ __forceinline__ float scale(const gpu::bf16*, int) { return 1.f; }
__device__ __forceinline__ float scale(const W8& w, int n) { return w.s[n]; }

__device__ __forceinline__ void put(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
__device__ __forceinline__ void put(gpu::bf16* p, float a, float b) {
  *reinterpret_cast<gpu::bf16x2*>(p) = __floats2bfloat162_rn(a, b);
}

// tx, tw: x and a BF16 W as tensor maps (an 8-bit W leaves tw unused).
template <typename F, typename WT, typename OutT>
__global__ void __launch_bounds__(kThreads)
    matrix_kernel(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw, const WT w, int M, int N,
                  int K, OutT* __restrict__ y) {
  constexpr bool kInts = std::is_same_v<WT, W8>;
  pdl_begin();
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / F::WN, wn = warp % F::WN;
  // Blocks in groups of kGroup row tiles, a group's blocks of one column tile next to each other.
  const int row_tiles = (M - 1) / F::BM + 1, col_tiles = (N - 1) / F::BN + 1, in_group = kGroup * col_tiles;
  const int first = blockIdx.x / in_group * kGroup, rows = min(row_tiles - first, kGroup), at = blockIdx.x % in_group;
  const int row0 = (first + at % rows) * F::BM, col0 = at / rows * F::BN;

  const uint32_t raw = smem_addr(smem_raw), base = (raw + 1023u) & ~1023u;  // the swizzle repeats every 1,024 bytes
  unsigned char* const tiles = smem_raw + (base - raw);
  const uint32_t full = base + kStages * F::kBytes, empty = full + 8 * kStages;
  const int stages = K / kStageK;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) bar_init(full + 8 * s, 1), bar_init(empty + 8 * s, F::WM * F::WN);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const auto issue = [&](int stage) {  // thread 0 alone
    const int slot = stage % kStages;
    const uint32_t dst = base + slot * F::kBytes, bar = full + 8 * slot;
    bar_expect(bar, kInts ? F::kBytesA : F::kBytes);
    copy_tile(dst, &tx, stage * kStageK, row0, bar);
    if constexpr (!kInts) copy_tile(dst + F::kBytesA, &tw, stage * kStageK, col0, bar);
  };
  if (tid == 0)
    for (int s = 0; s < kStages && s < stages; ++s) issue(s);

  float acc[F::kMF][F::kNF][4] = {};
  const int a_row = wm * F::kRowsW + (lane & 15), a_unit = lane >> 4;
  const int b_row = wn * F::kColsW + (lane & 7) + ((lane >> 4) << 3), b_unit = (lane >> 3) & 1;
  // A stage's sums, k ascending; fragments of the next 16 values load while these multiply.
  const auto multiply = [&](int stage) {
    const uint32_t at = base + (stage % kStages) * F::kBytes;
    uint32_t a[2][F::kMF][4], b[2][F::kNF / 2][4];
    const auto fragments = [&](int kk) {
#pragma unroll
      for (int m = 0; m < F::kMF; ++m) ldmatrix(a[kk & 1][m], at + swizzled(a_row + m * 16, kk * 2 + a_unit));
#pragma unroll
      for (int n = 0; n < F::kNF / 2; ++n)
        ldmatrix(b[kk & 1][n], at + F::kBytesA + swizzled(b_row + n * 16, kk * 2 + b_unit));
    };
    fragments(0);
#pragma unroll
    for (int kk = 0; kk < kStageK / 16; ++kk) {
      if (kk + 1 < kStageK / 16) fragments(kk + 1);
#pragma unroll
      for (int m = 0; m < F::kMF; ++m)
#pragma unroll
        for (int n = 0; n < F::kNF; ++n)
          mma(acc[m][n], a[kk & 1][m], b[kk & 1][n >> 1][(n & 1) * 2], b[kk & 1][n >> 1][(n & 1) * 2 + 1]);
    }
  };

  if constexpr (kInts) {
    // One block barrier a stage. Behind it this stage's W is written and the stage before is multiplied, so that one's
    // slot takes the next stage's x, and at the next turn its W.
    Ints<F> ints(w, N, K, col0);
    ints.load(0);
    for (int stage = 0; stage < stages; ++stage) {
      ints.store(tiles + (stage % kStages) * F::kBytes + F::kBytesA);
      if (stage + 1 < stages) ints.load(stage + 1);
      __syncthreads();
      if (tid == 0 && stage + 1 >= kStages && stage + 1 < stages) issue(stage + 1);
      bar_wait(full + 8 * (stage % kStages), (stage / kStages) & 1);
      multiply(stage);
    }
  } else {
    for (int stage = 0; stage < stages; ++stage) {
      const int slot = stage % kStages, turn = (stage / kStages) & 1;
      bar_wait(full + 8 * slot, turn);
      multiply(stage);
      __syncwarp();
      if (lane == 0) bar_arrive(empty + 8 * slot);
      if (tid == 0 && stage + kStages < stages) {
        bar_wait(empty + 8 * slot, turn);
        issue(stage + kStages);
      }
    }
  }

  const int group = lane >> 2, pair = (lane & 3) * 2;
#pragma unroll
  for (int n = 0; n < F::kNF; ++n) {
    const int col = col0 + wn * F::kColsW + n * 8 + pair;
    if (col >= N) continue;  // N is even: the pair is inside or outside
    const float s0 = scale(w, col), s1 = scale(w, col + 1);
#pragma unroll
    for (int m = 0; m < F::kMF; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row0 + wm * F::kRowsW + m * 16 + group + 8 * h;
        if (row < M) put(y + static_cast<size_t>(row) * N + col, acc[m][n][2 * h] * s0, acc[m][n][2 * h + 1] * s1);
      }
  }
}

// A row-major BF16 matrix [rows][K] for the copy engine, in tiles of tile_rows x 64.
CUtensorMap tensor_map(const gpu::bf16* p, int rows, int K, int tile_rows) {
  static const auto encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || !fn)
      throw std::runtime_error("glm53 matrix projection: cuTensorMapEncodeTiled not available");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint64_t dims[2] = {cuuint64_t(K), cuuint64_t(rows)}, strides[1] = {cuuint64_t(K) * 2};
  const cuuint32_t box[2] = {cuuint32_t(kStageK), cuuint32_t(tile_rows)}, step[2] = {1, 1};
  CUtensorMap m;
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<gpu::bf16*>(p), dims, strides, box, step,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS)
    throw std::runtime_error("glm53 matrix projection: cuTensorMapEncodeTiled failed: " + std::to_string(int(r)));
  return m;
}

template <typename F, typename WT, typename OutT>
void launch(const char* what, const gpu::bf16* x, int M, const WT& w, int N, int K, OutT* y, gpu::Stream s) {
  static const bool ready = [] {
    const cudaError_t e = cudaFuncSetAttribute(matrix_kernel<F, WT, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               F::kSmem);
    if (e != cudaSuccess) gpu::throw_error(e, "glm53 matrix projection: shared memory");
    return true;
  }();
  (void)ready;
  const CUtensorMap tx = tensor_map(x, M, K, F::BM);
  CUtensorMap tw = {};
  if constexpr (!std::is_same_v<WT, W8>) tw = tensor_map(w, N, K, F::BN);
  const int64_t blocks = (int64_t(M - 1) / F::BM + 1) * (int64_t(N - 1) / F::BN + 1);
  if (blocks > INT_MAX) throw std::invalid_argument("glm53 matrix projection: too many blocks");
  launch_kernel(what, matrix_kernel<F, WT, OutT>, dim3(unsigned(blocks)), dim3(kThreads), F::kSmem, s, tx, tw, w, M, N, K,
                y);
}

const void* values(const gpu::bf16* w) { return w; }
const void* values(const W8& w) { return w.q; }

template <typename WT, typename OutT>
void run(const char* what, const gpu::bf16* x, int M, const WT& w, int N, int K, OutT* y, gpu::Stream s) {
  if (M < 1 || !takes(N, K))
    throw std::invalid_argument("glm53 matrix projection: M > 0, N even and K % 64 == 0");
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(values(w))) % 16)
    throw std::invalid_argument("glm53 matrix projection: x and W lie on 16 bytes");
  if (M <= kFewRows) launch<Few>(what, x, M, w, N, K, y, s);
  else launch<Wide>(what, x, M, w, N, K, y, s);
}

}  // namespace

void linear_bf16(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_matrix_bf16", x, M, w, N, K, y, s);
}
void linear_bf16(const gpu::bf16* x, int M, const W8& w, int N, int K, gpu::bf16* y, gpu::Stream s) {
  run("glm53_matrix_w8", x, M, w, N, K, y, s);
}
void linear_bf16_f32out(const gpu::bf16* x, int M, const gpu::bf16* w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_matrix_f32", x, M, w, N, K, y, s);
}
void linear_bf16_f32out(const gpu::bf16* x, int M, const W8& w, int N, int K, float* y, gpu::Stream s) {
  run("glm53_matrix_w8_f32", x, M, w, N, K, y, s);
}

}  // namespace ragon::kernels::glm53::matrix
