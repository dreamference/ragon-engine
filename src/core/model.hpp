// The model's weights on the GPU, in the checkpoint's own encodings, and its shape from config.json.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "backend/backend.hpp"  // gpu::bf16
#include "backend/device_blocks.hpp"
#include "backend/runtime.hpp"  // gpu::Event (the uploader)

namespace ragon {

class Checkpoint;
struct TensorView;

// Puts a load's weights on the device. Device memory comes from one block per load, each tensor a 4 KiB-aligned
// slice of it, the block appended to `owned` for the owner to free. The owner says up front how many bytes it will
// place (expect()) and the block is that size, the KV pool included (load_block_cap(): no cap unless
// RAGON_LOAD_BLOCK_MB names one; 0 = a block per tensor; past a cap, or past the expected bytes, further blocks hold
// what is still to come, 64 MiB when nothing is). No default cap because a load split in two failed on a carve-out:
// on gfx1151 under Windows (96 GiB reserved, 31.6 GiB RAM) a 64 GiB block and a 2.39 GB second one aborted the
// process (0xC0000409) in 13 of 20 starts from an idle pagefile, the same 71.08 GB in one block in 0 of 20.
// One block because on gfx1151 under Windows a large device allocation costs ~0.06 s per GiB while no other large
// one is live and 0.17-0.23 s per GiB of its own size while one is (allocprobe seq, 12-04): the 20.15 GB target
// took 1.0 s in one block, 1.70 s in 8 GiB blocks. Under memory pressure a block the device cannot give in one piece is halved
// down to the slice that needs it; only when not even that fits does the load fail.
// Host bytes go through a ring of pinned staging buffers (RAGON_LOAD_STAGING_MB each, default 64;
// RAGON_LOAD_STAGING_N of them, default 4; made on the first put(), freed by done(), so an uploader shared by several
// loads holds nothing pinned between them) with asynchronous copies on one stream: the host fills one buffer (a few
// threads, RAGON_LOAD_THREADS, default 4, at most 8) while the device copies the last; a checkpoint tensor is read
// from its file into the buffer, never copied out of the mapped view (on Windows 21.9 GB took 1.45 s read, 4.9 s
// copied and unmapped). The repack kernels run on the same
// stream, so a copy, the kernel that reads it and the next copy into the same scratch keep their order. A source
// may be freed as soon as put() returns. done() waits for the stream and throws when a copy failed, so every load ends
// with it; the destructor waits too, but never throws: it also runs while a failed load is unwound.
class Uploader {
 public:
  explicit Uploader(std::vector<void*>& owned);
  ~Uploader();
  Uploader(const Uploader&) = delete;
  Uploader& operator=(const Uploader&) = delete;

  void expect(size_t bytes) { expect_ = bytes; }           // the bytes the owner will alloc() in all (sizes blocks)
  static size_t slice(size_t bytes);                       // what alloc(bytes) takes of a block (for expect())
  static size_t staging_bytes();                           // the pinned staging ring put() makes
  static size_t scratch_slot_bytes(int slot, size_t bytes);  // what scratch(slot, bytes) allocates
  size_t held() const { return held_; }                    // the bytes of the blocks made so far
  void* alloc(size_t bytes);                               // a slice of a block, for the owner's lifetime
  void* alloc_back(size_t bytes);                          // a slice from the block's end (writable memory last)
  size_t room() const { return cur_ ? cap_ - used_ : 0; }  // bytes of the current block not handed out
  void put(void* dst, const TensorView& src);              // a tensor's bytes (read from its file), ordered on stream()
  void put(void* dst, const void* src, size_t bytes);      // host bytes, the same way
  uint8_t* scratch(int slot, size_t bytes);                // device scratch (slots 0-2) for a repack's inputs
  gpu::Stream stream() const { return stream_; }
  void finish();
  void done();  // finish(), then the staging ring and the scratch are freed (a later put() makes the ring again)

 private:
  std::vector<void*>& owned_;
  size_t block_ = 0, used_ = 0, cap_ = 0;
  size_t expect_ = 0, handed_ = 0, held_ = 0;  // bytes expected, handed out as slices, held in blocks
  int blocks_ = 0;
  uint8_t* cur_ = nullptr;
  gpu::Stream stream_ = nullptr;
  std::vector<void*> pinned_;
  std::vector<gpu::Event> done_;
  void block(size_t n);
  void free_buffers();
  size_t staging_ = 0, staging_n_ = 0;
  int next_ = 0, threads_ = 1;
  void* scratch_[3] = {nullptr, nullptr, nullptr};
  size_t scratch_bytes_[3] = {0, 0, 0};
};

// Uploads a checkpoint's NVFP4 (values and scales) or FP8 matrix and rewrites it on the GPU into the tiled
// layout; returns the tiled device buffer (a slice of up's blocks) and adds its size to *bytes.
// The size of a load's next block: the bytes still to come (`left`, from expect(); 0 when not given or used up), at
// most `max`, never less than the slice that needs it (`need`). With nothing left to plan by a block is 64 MiB, at
// most `max`: at most that much stays unused (the fixed 1 GiB blocks before left up to 1 GiB). `max` 0: `need`.
size_t load_block_bytes(size_t need, size_t left, size_t max);
// The cap on a load's blocks: RAGON_LOAD_BLOCK_MB in bytes when set, else none.
size_t load_block_cap();
// A device block of `bytes` through `try_alloc` (true when it got one); when the device cannot give that much in one
// piece the size is halved (4 KiB multiples) down to `need`. Sets `bytes` to what it got; std::bad_alloc when not
// even `need`.
void* alloc_block(size_t& bytes, size_t need, const std::function<bool(void**, size_t)>& try_alloc);

const uint8_t* upload_tiled(Uploader& up, const TensorView& values, const TensorView* scales, int N, int K,
                            size_t* bytes);
// An NVFP4 matrix with its scales as 6-bit codes when they take at most 64 values (B26, kernels.cuh): the coded
// blob, its 64-byte table and the raw scales for the prefill path, each a slice of up's blocks; else (or with
// RAGON_SCALE_CODES=0, or allow_codes false) the raw blob of upload_tiled and no table or scales.
struct Fp4Upload {
  const uint8_t* w = nullptr;
  const uint8_t* table = nullptr;
  const uint8_t* scales = nullptr;
};
Fp4Upload upload_nvfp4(Uploader& up, const TensorView& values, const TensorView& scales, int N, int K, size_t* bytes,
                       bool allow_codes = true);
// The same through an Uploader of its own, the device buffers appended to `owned` (complete when it returns).
Fp4Upload upload_nvfp4(const TensorView& values, const TensorView& scales, int N, int K, size_t* bytes,
                       std::vector<void*>& owned, bool allow_codes = true);

// BACKLOG 33: a BF16 matrix [N][K] (K a multiple of 16, on the host) rounded to NVFP4 in the checkpoints' layout,
// bit for bit as bench/quant/drafter_variants.py's nvfp4_codes: the global scale g = amax / (448 * 6), each block of
// 16 an E4M3 scale amax16 / 6 / g (at least 2^-9, rounded to nearest even), each value the E2M1 code nearest to
// x / (scale * g), a value halfway between two codes taking the smaller magnitude; two codes a byte, the first in the
// low nibble. The arithmetic is FP32 as there, row by row on a few host threads.
struct Nvfp4Host {
  std::vector<uint8_t> values;  // [N][K / 2] E2M1 codes
  std::vector<uint8_t> scales;  // [N][K / 16] E4M3
  float scale2 = 0.f;           // g
  double rel_sq_error = 0;      // sum (dequantized - w)^2 / sum w^2
};
Nvfp4Host quantize_nvfp4(const gpu::bf16* w, int N, int K);

struct ModelConfig {
  int hidden = 0;            // 5120
  int intermediate = 0;      // 17408
  int layers = 0;            // 64
  int vocab = 0;             // 248320
  int heads = 0;             // 24 query heads (full attention)
  int kv_heads = 0;          // 4
  int head_dim = 0;          // 256
  int rotary_dim = 0;        // head_dim * partial_rotary_factor = 64
  float rope_theta = 0.f;    // 1e7
  float eps = 1e-6f;
  int lin_k_heads = 0;       // 16
  int lin_v_heads = 0;       // 48
  int lin_k_dim = 0;         // 128
  int lin_v_dim = 0;         // 128
  int conv_kernel = 0;       // 4
  std::vector<bool> full_attention;  // per layer
  int eos_token = 0;

  int lin_conv_channels() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
  int lin_value_size() const { return lin_v_heads * lin_v_dim; }
  static ModelConfig from_file(const std::string& config_json);
};

// NVFP4: E2M1 values with one E4M3 scale per 16 and one FP32 global scale. `w` is the tiled blob
// (values and block scales together, kernels::retile_nvfp4), the order stream_gemm reads.
struct Fp4Weight {
  const uint8_t* w = nullptr;
  const uint8_t* table = nullptr;   // B26: the scale-code table of a coded blob (nullptr: raw scales in the blob)
  const uint8_t* scales = nullptr;  // B26: a coded blob's raw scales, for the prefill GEMM
  float scale2 = 0.f;
  float in_scale = 1.f;  // the activations' global scale (input_scale), for the prefill GEMM
  int N = 0, K = 0;
};

// A projection of the attention and DeltaNet mixers. FP8 E4M3 with one FP32 per-tensor scale; `w` is tiled
// (kernels::retile_fp8). LOWBIT §8 a1: with a checkpoint that stores the projection in NVFP4, fp4 is set and the
// fields are Fp4Weight's: `w` the tiled NVFP4 blob, table and scales as there, `scale` the global scale (scale2) and
// in_scale the activations' global scale (the prefill path quantizes them to NVFP4 with dynamic block scales).
struct Fp8Weight {
  const uint8_t* w = nullptr;
  float scale = 0.f;
  float in_scale = 1.f;  // the activations' static per-tensor scale (input_scale), for the prefill GEMM
  int N = 0, K = 0;
  bool fp4 = false;
  const uint8_t* table = nullptr;   // fp4: as Fp4Weight::table
  const uint8_t* scales = nullptr;  // fp4: as Fp4Weight::scales
};

struct Bf16Weight {
  const gpu::bf16* w = nullptr;
  int N = 0, K = 0;
};

struct LayerWeights {
  bool full = false;
  const gpu::bf16* input_norm = nullptr;
  const gpu::bf16* post_norm = nullptr;
  Fp4Weight gate, up, down;
  // Gated DeltaNet
  Fp8Weight in_qkv, in_z, out;
  Bf16Weight in_a, in_b;
  const gpu::bf16* conv = nullptr;   // [C][4]
  const gpu::bf16* A_log = nullptr;
  const gpu::bf16* dt_bias = nullptr;
  const gpu::bf16* lin_norm = nullptr;
  // Full attention
  Fp8Weight q, k, v, o;
  const gpu::bf16* q_norm = nullptr;
  const gpu::bf16* k_norm = nullptr;
};

class Model {
 public:
  // Loads the text model from a checkpoint directory onto the current GPU.
  // `shared`: the uploader of a load that also places other bytes (Engine: the drafter, the KV pool); its owner sized
  // it (text_upload_bytes) and frees its blocks. Without one the Model makes its own and owns the blocks.
  explicit Model(const std::string& dir, Uploader* shared = nullptr);
  // The bytes the Model's uploads slice (Uploader::expect) for the checkpoint in `dir`.
  static size_t text_upload_bytes(const Checkpoint& ck);
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const ModelConfig& config() const { return cfg_; }
  const std::vector<LayerWeights>& layers() const { return layers_; }
  const gpu::bf16* embed() const { return embed_; }
  const gpu::bf16* final_norm() const { return final_norm_; }
  const Fp4Weight& lm_head() const { return lm_head_; }
  size_t device_bytes() const { return bytes_; }
  const std::string& dir() const { return dir_; }

 private:
  const void* upload(const Checkpoint& ck, const std::string& name, const std::string& dtype);
  const void* put_host(const std::string& label, const void* host, size_t bytes);
  const void* put(const std::string& label, const TensorView& src);  // a slice of up_'s blocks, filled from src
  float scalar(const Checkpoint& ck, const std::string& name);
  Fp4Weight fp4(const Checkpoint& ck, const std::string& prefix, bool codes = true);
  Fp8Weight fp8(const Checkpoint& ck, const std::string& prefix, bool codes = true);
  Bf16Weight bf16(const Checkpoint& ck, const std::string& name);
  Bf16Weight bf16_linear(const Checkpoint& ck, const std::string& prefix);

  std::string dir_;
  std::string prefix_;  // "model.language_model." (the served checkpoint) or "model." (a text-only one)
  ModelConfig cfg_;
  std::vector<LayerWeights> layers_;
  const gpu::bf16* embed_ = nullptr;
  const gpu::bf16* final_norm_ = nullptr;
  Fp4Weight lm_head_;
  gpu::DeviceBlocks allocations_;
  std::unique_ptr<Uploader> own_up_;  // during the constructor only, without a shared uploader
  Uploader* up_ = nullptr;           // own_up_ or the shared one, during the constructor only
  size_t bytes_ = 0;
};

}  // namespace ragon
