// The weights of one stage of the Mac advisor chain in Metal buffers (Qwen3.8-Flash-Next-NVFP4): which bytes of which
// shard, in how many buffers, and what that holds in memory, planned before a byte is mapped. Rule: neighbouring
// tensors of the stage share one run of whole file pages, which one buffer wraps without a copy. Reason: a buffer per
// tensor would be about 98,000 of them, each rounded up to its own pages; the runs are 182 at most and hold 0.02 GiB
// more than the tensors. The planner, the mapping and the table's windows are POSIX host code, tested without a GPU;
// stage_buffers.mm makes the Metal buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ragon::metal {

struct StageTensor {
  std::string name, shard, dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;  // in the shard's file, header included
  uint64_t bytes = 0;
};

// One Metal buffer. A mapped one wraps whole pages of `shard` from `offset`; a copied one (no shard) is memory of its
// own that tensors are read into.
struct StageBuffer {
  std::string shard;
  uint64_t offset = 0, length = 0;
};

struct StagePlan {
  struct Place {
    uint32_t buffer = 0;
    uint64_t offset = 0;  // in the buffer
    StageTensor tensor;
  };
  std::vector<StageBuffer> buffers;
  std::map<std::string, Place> tensors;
  uint64_t mapped = 0, copied = 0;
  uint64_t resident() const { return mapped + copied; }
};

// Every kernel of a stage loads its weights as 4-byte words (packed vectors), so a tensor at a 4-byte boundary of its
// file is used in place. The node's 16-byte rule would copy the whole stage: the checkpoint's matrices sit at 8 mod 16.
inline constexpr uint64_t kStageAlign = 4;

// The scales a stage may hold. The GPU reads a float below 2^-126 as zero, so a scale is accepted only where every value
// on the way to a result is a normal float or exactly zero, whatever the weights.
// The n-gram table's global scale: a code times its row's scale is 0 or 2^-10 to 2688, so 2^-116 would do; the
// checkpoint has 3.3e-5.
inline constexpr float kTableScaleMin = 0x1p-100f, kTableScaleMax = 0x1p100f;
// NVFP4's global and input scales (the experts' matrices); the checkpoint has 2.1e-5 to 1.31. A weight by its row's scale
// and an activation over the input scale are both 0 or 2^-10 to 2688, so every sum of their products is 0 or at least
// 2^(-20 - 40 - 40) = 2^-100, and for a row of up to 2^20 values below 2^(20 + 23 + 10 + 10) = 2^63. The experts multiply two
// such sums, below 2^126; what that product loses under 2^-126 is zero after the rounding that follows, whose smallest
// step is 2^-50.
inline constexpr float kNvfp4ScaleMin = 0x1p-40f, kNvfp4ScaleMax = 0x1p10f;
// MXFP8's scale bytes, 2^(byte - 127): 2^-80 to 2^40; the checkpoint has 59 to 120. It holds for activations whose
// blocks of 32 have a largest value of 0 or 2^-20 to 2^64 (layer 0: 2^-10 to 2^4), in rows of up to kMxfp8Width.
// Weights are multiples of 2^-9 and the activations of such a block of 2^-37, so every sum, a lane's or a row's, is 0 or
// at least 2^(-9 - 80 - 37) = 2^-126, and at most 2^13 * 448 * 2^40 * 2^64 < 2^128. In a block of smaller activations each
// addition can lose what is below 2^-126, no more.
inline constexpr uint8_t kMxfp8ScaleMin = 47, kMxfp8ScaleMax = 167;
// MXFP8's longest row; the checkpoint has 6144. Each of 32 lanes adds up one block in 32, and an addition can be off by
// 2^-24 of the sum so far: 8 of them by 4.8e-7 of the sum of |w x|, inside the 1e-6 a product may be off. Rows of 32768
// make it 32 additions, and 1.8e-6 was seen.
inline constexpr uint64_t kMxfp8Width = 8192;
// The rules above for the loader and for whoever encodes a kernel. Each throws std::runtime_error with `name` and the
// value: for a row that is not whole blocks of 32 or is longer than kMxfp8Width, and for a scale outside its range.
void check_mxfp8_row(const std::string& name, uint64_t width);
void check_table_scale(const std::string& name, float scale);
void check_nvfp4_scale(const std::string& name, float scale);

// Groups `tensors` into buffers of at most `max_buffer` bytes (the device's maxBufferLength; 38.88 GiB on a 64 GB
// Mac). A tensor off the 4-byte boundary is copied, and then no run is made for it: it is charged once. Throws
// std::runtime_error for a tensor no buffer can hold, or a name given twice.
StagePlan plan_stage(const std::vector<StageTensor>& tensors, uint64_t page, uint64_t max_buffer);

// Throws std::runtime_error unless every packed matrix has the scales its format needs, in the format's type and
// shape: NVFP4 (U8, two values a byte) one E4M3 byte per 16 values, an F32 global scale, and a calibrated input scale
// on all of the matrices or on none; MXFP8 (F8_E4M3) one power-of-two byte per 32 values, in rows of at most
// kMxfp8Width. A scale without its matrix throws too.
void check_scale_shapes(const std::vector<StageTensor>& tensors);

// The buffers a stage's weights live in. Each successful call adds one buffer, in the plan's order.
class StageBuffers {
 public:
  virtual ~StageBuffers() = default;
  virtual bool wrap(const void* pages, size_t bytes) = 0;  // no copy; false when the device refuses
  virtual void* add(size_t bytes) = 0;                     // memory of its own; null when there is none (the loader throws MemoryError)
};

// The planned ranges mapped and wrapped, for the life of the object. A range the device refuses to wrap is unmapped
// and read into a buffer of its own: still charged once. The constructor also reads every scale and throws
// std::runtime_error on one no quantizer writes (NaN, negative, or a global or input scale that is not positive), or one
// outside the kernels' range. Weights are not read: an MXFP8 code that is not a number gives such a product.
class StageWeights {
 public:
  StageWeights(const std::string& dir, StagePlan plan, std::unique_ptr<StageBuffers> buffers);

  const StagePlan& plan() const { return plan_; }
  const StagePlan::Place& at(const std::string& name) const;  // throws for a tensor the stage does not hold
  bool has(const std::string& name) const;
  const uint8_t* host(const StagePlan::Place& p) const { return bases_[p.buffer] + p.offset; }
  float scalar(const std::string& name) const;                // an F32 tensor's first value
  StageBuffers& buffers() { return *buffers_; }

 private:
  void check_scales() const;

  struct Unmap {
    size_t bytes = 0;
    void operator()(void* p) const;
  };
  StagePlan plan_;
  std::vector<std::unique_ptr<void, Unmap>> maps_;
  std::unique_ptr<StageBuffers> buffers_;  // after maps_: the buffers go before the pages they wrap
  std::vector<const uint8_t*> bases_;
};

// The NVFP4 matrix `prefix` of the stage as a projection y = W x: x has `in` values a row and y has `out`. Throws
// std::runtime_error for a matrix the kernel cannot read: another format, rows that are not whole 32-value steps, or a
// dimension over 32 bits.
struct Nvfp4Matrix {
  const StagePlan::Place *weights = nullptr, *scales = nullptr;
  float scale = 0;  // the global scale
  uint32_t out = 0, in = 0;
};
Nvfp4Matrix nvfp4_matrix(const StageWeights& w, const std::string& prefix);
// Throws std::length_error unless x and y hold `rows` f32 rows. The dimensions are the checkpoint's, so whoever writes
// y asks here first, whatever size the caller expected.
void check_room(const Nvfp4Matrix& m, uint64_t rows, uint64_t x_bytes, uint64_t y_bytes);

// The tensors of the n-gram table by shard, for whoever turns a row number into bytes of a file. Throws
// std::runtime_error unless all kShards are there, alike, with their scales and the global one: only then is every
// dimension there and not zero.
struct TableShards {
  static constexpr int kShards = 128;
  std::vector<const StageTensor*> weights, scales;  // into the vector given to table_shards
  const StageTensor* global = nullptr;
  uint64_t rows = 0;  // in one shard
};
TableShards table_shards(const std::vector<StageTensor>& table);

// Stage 0's n-gram table: 320,001,536 rows of 160 values in 128 shards, 26.8 GiB, which would not fit beside the
// layers. It stays in its files; rows are read through at most kWindows windows, the least recently used one unmapped
// first, so the pages it can hold are bounded whatever is looked up. Not thread-safe.
class TableWindows {
 public:
  static constexpr int kShards = TableShards::kShards;
  static constexpr uint64_t kWindow = uint64_t{1} << 20;
  static constexpr size_t kWindows = 1024;
  static constexpr uint64_t kBudget = kWindow * kWindows;

  // Throws std::runtime_error for a table table_shards refuses, or a global scale outside the kernel's range.
  TableWindows(const std::string& dir, const std::vector<StageTensor>& table, size_t windows = kWindows);
  ~TableWindows();
  TableWindows(const TableWindows&) = delete;
  TableWindows& operator=(const TableWindows&) = delete;

  uint64_t rows() const { return rows_ * kShards; }
  size_t row_weights() const { return width_; }       // bytes of packed values in a row
  size_t row_scales() const { return scale_width_; }  // E4M3 bytes in a row
  float scale() const { return scale_; }              // the table's global scale
  // Copies the packed rows and their scales, in the order asked. Nothing is copied when it throws: std::out_of_range
  // for a row past the table, std::length_error for a destination that is too small, std::runtime_error for a row with
  // a scale no quantizer writes. The table's scales are judged here, row by row: reading all of them at the start
  // would pull 3 GiB through the windows.
  void gather(std::span<const uint64_t> ids, std::span<uint8_t> weights, std::span<uint8_t> scales);
  uint64_t mapped() const { return mapped_; }
  uint64_t peak() const { return peak_; }

 private:
  struct Span {
    int file = -1;
    uint64_t offset = 0;
  };
  struct Window {
    uint64_t key = 0;
    const uint8_t* base = nullptr;
    size_t bytes = 0;
  };
  void read(Span at, size_t n, uint8_t* dst);
  const uint8_t* window(int file, uint64_t number);
  void drop_last();

  struct File {
    int fd = -1;
    uint64_t size = 0;
  };
  std::vector<File> files_;
  std::vector<Span> weights_, scales_;
  uint64_t rows_ = 0;
  size_t width_ = 0, scale_width_ = 0, max_windows_ = 0;
  float scale_ = 0;
  std::list<Window> lru_;  // most recent first
  std::unordered_map<uint64_t, std::list<Window>::iterator> open_;
  uint64_t mapped_ = 0, peak_ = 0;
};

}  // namespace ragon::metal
