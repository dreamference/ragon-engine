// The projections' matrix-unit kernels (linear_matrix.hpp has the rule).
//
// Tiling: a block computes BM rows x BN columns through pipeline stages of 64 values of K. Prompt pieces: 256 x 128, 8
// warps, two stages. Few rows: 16 x 32, two warps, eight stages, because there W's way from memory is the time: many small
// blocks fill every processor, and eight stages under way hide the memory's latency from a narrow W.
// The copy engine (TMA) brings a stage's rows of x, and of a BF16 W, into shared memory, swizzled so that no ldmatrix
// phase meets a bank conflict and zero-filled past the last row. It cannot convert, so the threads load an 8-bit W
// themselves: integers are read into registers while earlier stages multiply, then written to one of two places in shared
// memory as BF16.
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
#include "core/glm53/matrix_unit.cuh"
#include "core/launch.cuh"

namespace ragon::kernels::glm53::matrix {
namespace {

constexpr int kRowBytes = kStageK * 2;  // a row of a stage in shared memory
constexpr int kGroup = 4;               // row tiles whose blocks run side by side and share W's tiles in L2

// WM warps along the rows x WN along the columns; an 8-bit W is read kAhead stages before its turn.
template <int BM_, int BN_, int WM_, int WN_, int kStages_, int kAhead_>
struct Form {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, kStages = kStages_, kAhead = kAhead_;
  static constexpr int kThreads = WM * WN * 32;
  static constexpr int kRowsW = BM / WM, kColsW = BN / WN;    // a warp's share
  static constexpr int kMF = kRowsW / 16, kNF = kColsW / 8;   // its m16n8 tiles
  static constexpr int kBytesA = BM * kRowBytes, kBytesB = BN * kRowBytes, kAllA = kStages * kBytesA;
  static constexpr int slots(bool ints) { return ints ? 2 : kStages; }  // of W
  static constexpr int tiles(bool ints) { return kAllA + slots(ints) * kBytesB; }
  static constexpr int smem(bool ints) { return tiles(ints) + 1024 + 16 * kStages; }  // + alignment, barriers
  static_assert(kRowsW % 16 == 0 && kColsW % 16 == 0 && kBytesA % 1024 == 0 && kBytesB % 1024 == 0);
};
using Wide = Form<kWideRows, 128, 4, 2, 2, 1>;
using Narrow = Form<64, 64, 2, 2, 4, 1>;
using Few = Form<kFewRows, 32, 1, 2, 8, 8>;

// Byte offset in a tile, as the copy engine's 128-byte swizzle lays it.
__device__ __forceinline__ int at_unit(int row, int unit) { return swizzled(row, unit, kRowBytes); }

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
// Both tiles land in the issuing block. Cluster destinations reserve over 1 GiB on first use.
__device__ __forceinline__ void copy_rows(uint32_t dst, const CUtensorMap* map, int k, int head, int row, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(head), "r"(row), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void copy_tile(uint32_t dst, const CUtensorMap* map, int k, int row, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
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
  static constexpr int kPieces = F::BN * 4 / F::kThreads;
  const uint8_t* from[kPieces];
  int to[2 * kPieces];
  uint4 held[F::kAhead][kPieces];

  // A column past N repeats the last one; its sums are not stored.
  __device__ __forceinline__ Ints(const W8& w, int w0, int N, int K, int col0) {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      const int i = threadIdx.x + p * F::kThreads, row = i >> 2, unit = i & 3;
      from[p] = reinterpret_cast<const uint8_t*>(w.q) + static_cast<size_t>(w0 + min(col0 + row, N - 1)) * K + unit * 16;
      to[2 * p] = at_unit(row, 2 * unit);
      to[2 * p + 1] = at_unit(row, 2 * unit + 1);
    }
  }
  __device__ __forceinline__ void load(int stage, int place) {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) held[place][p] = *reinterpret_cast<const uint4*>(from[p] + stage * kStageK);
  }
  __device__ __forceinline__ void store(unsigned char* tile, int place) const {
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      const uint4 v = held[place][p];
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

// One product a head (a projection has one head): head h multiplies the rows x[m][h] by the N rows of W from
// first + h * step on.
struct Heads {
  int count = 1, first = 0, step = 0;
};

// tx, tw: x [M][heads][K] and a BF16 W as tensor maps (an 8-bit W leaves tw unused). blockIdx.y is the head.
template <typename F, typename WT, typename OutT>
__global__ void __launch_bounds__(F::kThreads)
    matrix_kernel(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw, const WT w, int M, int N,
                  int K, const Heads heads, OutT* __restrict__ y) {
  constexpr bool kInts = std::is_same_v<WT, W8>;
  constexpr int kStages = F::kStages, kAhead = F::kAhead, kSlots = F::slots(kInts);
  pdl_begin();
  extern __shared__ unsigned char smem_raw[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / F::WN, wn = warp % F::WN;
  // Blocks in groups of kGroup row tiles, a group's blocks of one column tile next to each other.
  const int row_tiles = (M - 1) / F::BM + 1, col_tiles = (N - 1) / F::BN + 1, in_group = kGroup * col_tiles;
  const int first = blockIdx.x / in_group * kGroup, rows = min(row_tiles - first, kGroup), at = blockIdx.x % in_group;
  const int row0 = (first + at % rows) * F::BM, col0 = at / rows * F::BN;
  const int head = blockIdx.y, w0 = heads.first + head * heads.step;

  const uint32_t raw = smem_addr(smem_raw), base = (raw + 1023u) & ~1023u;  // the swizzle repeats every 1,024 bytes
  unsigned char* const tiles = smem_raw + (base - raw);
  const uint32_t full = base + F::tiles(kInts), empty = full + 8 * kStages;
  const int stages = K / kStageK;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) bar_init(full + 8 * s, 1), bar_init(empty + 8 * s, F::WM * F::WN);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const auto issue = [&](int stage) {  // thread 0 alone
    const int slot = stage % kStages;
    const uint32_t bar = full + 8 * slot;
    bar_expect(bar, kInts ? F::kBytesA : F::kBytesA + F::kBytesB);
    copy_rows(base + slot * F::kBytesA, &tx, stage * kStageK, head, row0, bar);
    if constexpr (!kInts) copy_tile(base + F::kAllA + slot * F::kBytesB, &tw, stage * kStageK, w0 + col0, bar);
  };
  if (tid == 0)
    for (int s = 0; s < kStages && s < stages; ++s) issue(s);

  float acc[F::kMF][F::kNF][4] = {};
  const int a_row = wm * F::kRowsW + (lane & 15), a_unit = lane >> 4;
  const int b_row = wn * F::kColsW + (lane & 7) + ((lane >> 4) << 3), b_unit = (lane >> 3) & 1;
  // A stage's sums, k ascending; fragments of the next 16 values load while these multiply.
  const auto multiply = [&](int stage) {
    const uint32_t at_a = base + stage % kStages * F::kBytesA;
    const uint32_t at_b = base + F::kAllA + stage % kSlots * F::kBytesB;
    uint32_t a[2][F::kMF][4], b[2][F::kNF / 2][4];
    const auto fragments = [&](int kk) {
#pragma unroll
      for (int m = 0; m < F::kMF; ++m) ldmatrix(a[kk & 1][m], at_a + at_unit(a_row + m * 16, kk * 2 + a_unit));
#pragma unroll
      for (int n = 0; n < F::kNF / 2; ++n)
        ldmatrix(b[kk & 1][n], at_b + at_unit(b_row + n * 16, kk * 2 + b_unit));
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
    // slot takes the next x still to come, and in its turn a W.
    Ints<F> ints(w, w0, N, K, col0);
#pragma unroll
    for (int p = 0; p < kAhead; ++p)
      if (p < stages) ints.load(p, p);
    for (int turn = 0; turn < stages; turn += kAhead)
#pragma unroll
      for (int p = 0; p < kAhead; ++p) {  // unrolled, so that the integers' place is a set of registers
        const int stage = turn + p;
        if (stage >= stages) break;
        ints.store(tiles + F::kAllA + stage % kSlots * F::kBytesB, p);
        if (stage + kAhead < stages) ints.load(stage + kAhead, p);
        __syncthreads();
        if (tid == 0 && stage > 0 && stage - 1 + kStages < stages) issue(stage - 1 + kStages);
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
    const float s0 = scale(w, w0 + col), s1 = scale(w, w0 + col + 1);
#pragma unroll
    for (int m = 0; m < F::kMF; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row0 + wm * F::kRowsW + m * 16 + group + 8 * h;
        if (row < M)
          put(y + (static_cast<size_t>(row) * heads.count + head) * N + col, acc[m][n][2 * h] * s0,
              acc[m][n][2 * h + 1] * s1);
      }
  }
}

// A BF16 array for the copy engine: [rows][K] in tiles of tile_rows x 64, or [rows][heads][K] in such tiles of one head.
CUtensorMap tensor_map(const gpu::bf16* p, int rows, int heads, int K, int tile_rows) {
  static const auto encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || !fn)
      throw std::runtime_error("glm53 matrix projection: cuTensorMapEncodeTiled not available");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint64_t line = cuuint64_t(K) * 2, dims[3] = {cuuint64_t(K), cuuint64_t(heads ? heads : rows), cuuint64_t(rows)};
  const cuuint64_t strides[2] = {line, line * heads};
  const cuuint32_t box[3] = {cuuint32_t(kStageK), cuuint32_t(heads ? 1 : tile_rows), cuuint32_t(tile_rows)};
  const cuuint32_t step[3] = {1, 1, 1};
  CUtensorMap m;
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, heads ? 3 : 2, const_cast<gpu::bf16*>(p), dims, strides,
                            box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS)
    throw std::runtime_error("glm53 matrix projection: cuTensorMapEncodeTiled failed: " + std::to_string(int(r)));
  return m;
}

template <typename F, typename WT, typename OutT>
void launch(const char* what, const gpu::bf16* x, int M, const WT& w, int N, int K, Heads heads, OutT* y,
            gpu::Stream s) {
  static const bool ready = [] {
    const cudaError_t e = cudaFuncSetAttribute(matrix_kernel<F, WT, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               F::smem(std::is_same_v<WT, W8>));
    if (e != cudaSuccess) gpu::throw_error(e, "glm53 matrix projection: shared memory");
    return true;
  }();
  (void)ready;
  const CUtensorMap tx = tensor_map(x, M, heads.count, K, F::BM);
  CUtensorMap tw = {};
  if constexpr (!std::is_same_v<WT, W8>) tw = tensor_map(w, heads.first + (heads.count - 1) * heads.step + N, 0, K, F::BN);
  const int64_t blocks = (int64_t(M - 1) / F::BM + 1) * (int64_t(N - 1) / F::BN + 1);
  if (blocks > INT_MAX) throw std::invalid_argument("glm53 matrix projection: too many blocks");
  launch_kernel(what, matrix_kernel<F, WT, OutT>, dim3(unsigned(blocks), heads.count), dim3(F::kThreads),
                F::smem(std::is_same_v<WT, W8>), s, tx, tw, w, M, N, K, heads, y);
}

const void* values(const gpu::bf16* w) { return w; }
const void* values(const W8& w) { return w.q; }

template <typename WT, typename OutT>
void run(const char* what, const gpu::bf16* x, int M, const WT& w, int N, int K, OutT* y, gpu::Stream s,
         Heads heads = {}) {
  if (M < 1 || !takes(N, K) || heads.count < 1 || heads.count > 65535 || heads.first < 0 || heads.step < 0)
    throw std::invalid_argument("glm53 matrix projection: M > 0, N even, K % 64 == 0 and 1 to 65,535 heads");
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(values(w))) % 16)
    throw std::invalid_argument("glm53 matrix projection: x and W lie on 16 bytes");
  if (reinterpret_cast<uintptr_t>(y) % (2 * sizeof(OutT)))
    throw std::invalid_argument("glm53 matrix projection: y lies on two of its values");
  if (int64_t(heads.count - 1) * heads.step + heads.first + N > INT_MAX - kWideRows)
    throw std::invalid_argument("glm53 matrix projection: the heads' rows of W pass 2^31");
  if (M <= kFewRows) launch<Few>(what, x, M, w, N, K, heads, y, s);
  // With only one wide column tile, take 64 rows per block so more blocks can read the prompt together.
  else if (N <= Wide::BN) launch<Narrow>(what, x, M, w, N, K, heads, y, s);
  else launch<Wide>(what, x, M, w, N, K, heads, y, s);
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

void heads_bf16(const gpu::bf16* x, int M, int heads, const gpu::bf16* w, int first, int step, int N, int K, gpu::bf16* y,
                gpu::Stream s) {
  run("glm53_mla_expand", x, M, w, N, K, y, s, Heads{heads, first, step});
}
void heads_bf16(const gpu::bf16* x, int M, int heads, const W8& w, int first, int step, int N, int K, gpu::bf16* y,
                gpu::Stream s) {
  run("glm53_mla_expand_w8", x, M, w, N, K, y, s, Heads{heads, first, step});
}

}  // namespace ragon::kernels::glm53::matrix
