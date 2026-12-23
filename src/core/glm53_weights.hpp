// GLM-5.3-Flash: one stage's weights on the device (docs/glm53-advisor-seq.md sections 2 and 6). Model layer.
// Every tensor of the stage's layers is uploaded as the checkpoint stores it (BF16, F32), except the NVFP4 MLPs,
// whose bytes are reordered into the expert store's order at load (one layout for dense and routed experts), and
// the BF16 matrices (every rank-2 BF16 tensor), which Glm53WeightFormat::kW8 stores at 8 bits a weight (glm53/w8.cuh).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "backend/device.hpp"
#include "core/glm53/w2.cuh"
#include "core/glm53/w8.cuh"
#include "core/glm53_config.hpp"

namespace ragon {

class Checkpoint;
class Uploader;
struct TensorView;
using W8 = kernels::glm53::W8;
// A BF16 matrix of the checkpoint as the stage holds it; every matrix of a stage's layers, its embedding and its head
// have the same alternative.
using Glm53Matrix = std::variant<const gpu::bf16*, W8>;

// NVFP4 SwiGLU MLPs of one width in the expert store's order (kernels/glm53/moe.cuh, retile_expert_nvfp4: the
// checkpoint's bytes, reordered at load): the 288 routed experts of an MoE layer, or the one dense MLP of layers 0-2.
struct Glm53ExpertSet {
  const uint8_t* const* blocks = nullptr;  // device [n]: expert e's gate | up | down
  const float* scale2 = nullptr;           // device [n][3]: weight_scale_2 of gate, up, down
  float a13 = 0.f, a2 = 0.f;               // input_scale of the gate/up products and of the down product
  int n = 0, width = 0;
};

struct Glm53Hc {  // one hyper-connection: fn [24][4D], base F32 [24], scale F32 [3]
  Glm53Matrix fn;
  const float* base = nullptr;
  const float* scale = nullptr;
};

struct Glm53Kda {
  Glm53Matrix q, k, v;                                                  // [8192][4096]
  const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;  // [8192][4] F32
  Glm53Matrix f_a, f_b;                                                 // [128][4096], [8192][128]
  Glm53Matrix g_a, g_b;                                                 // [128][4096], [8192][128]
  Glm53Matrix b;                                                        // [64][4096]
  const float *dt_bias = nullptr, *A_log = nullptr;                     // [8192], [64]
  const gpu::bf16* o_norm = nullptr;                                    // [128]
  Glm53Matrix o;                                                        // [4096][8192]
};

struct Glm53Dsa {
  Glm53Matrix q_a, q_b;                                      // [1536][4096], [16384][1536]
  const gpu::bf16* q_a_norm = nullptr;                       // [1536]
  Glm53Matrix kv_a, kv_b;                                    // [512][4096], [32768][512]
  const gpu::bf16* kv_a_norm = nullptr;                      // [512]
  Glm53Matrix o;                                             // [4096][16384]
  Glm53Matrix wq_b, wk;                                      // [4096][1536], [128][4096]
  const gpu::bf16 *k_norm_w = nullptr, *k_norm_b = nullptr;  // [128] each
  Glm53Matrix compress_gate, ape;                            // [128][4096], [4][128]
  Glm53Matrix weights_proj;                                  // [32][4096]
};

struct Glm53Experts {
  Glm53Matrix gate;             // router [288][4096]
  const float* bias = nullptr;  // e_score_correction_bias [288]
  Glm53ExpertSet routed;        // 288 experts of width 2048
  Glm53Matrix shared_gu;        // [2 * 2048][4096]: shared gate_proj rows, then up_proj rows
  Glm53Matrix shared_down;      // [4096][2048]
};

struct Glm53Layer {
  int index = 0;
  Glm53Mixer mixer = Glm53Mixer::kKda;
  Glm53Mlp mlp = Glm53Mlp::kDense;
  Glm53Hc attn_hc, ffn_hc;
  const gpu::bf16 *input_norm = nullptr, *post_norm = nullptr;
  Glm53Kda kda;          // mixer == kKda
  Glm53Dsa dsa;          // mixer == kDsa
  Glm53ExpertSet dense;  // mlp == kDense: one MLP of width 12288
  Glm53Experts moe;      // mlp == kMoe
};

// The draft layer (checkpoint layer 45, tests/glm53/ref_draft.py): x = eh_proj([enorm(embed(next token)),
// hnorm(hidden)]), plain residuals around a DSA attention and a MoE (`layer`: no hyper-connections), then
// shared_head.norm; the logits are the target's lm_head. The checkpoint keeps it BF16; its 288 experts are quantized
// to NVFP4 at load (14.5 GB -> 4.08 GB, so the last stage fits one box) with layer 44's input scales: drafts are only
// proposals the target checks, so their rounding moves the acceptance rate, never the output. `layer`'s matrices are held
// in the stage's form like every layer's; `embed` (its rows are copied) and `eh_proj` stay BF16 in both forms.
struct Glm53Draft {
  Glm53Layer layer;
  const gpu::bf16 *embed = nullptr, *eh_proj = nullptr, *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
};

// What loading a stage takes on the device, before it loads: `held`, the slices of its weights, exact (the load
// takes them as one block); `transient`, the uploader's pinned staging ring and the expert repack's three scratch
// slots, held during the load only.
struct Glm53LoadPlan {
  size_t held = 0, transient = 0;
};

class Glm53Weights {
 public:
  // Uploads target layers [stage.layer_begin, stage.layer_end) of the checkpoint in `dir`, plus the embedding
  // (stage.embed) or the final norm and lm_head (stage.head). Throws on a missing tensor, an unexpected shape or a
  // payload of another length (before any device memory is taken), and in kW8 on a matrix with a NaN or an infinity.
  Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage, Glm53WeightFormat format,
               const std::vector<std::string>& local_shards = {});
  ~Glm53Weights();
  // Only the layers' kinds, no tensor and no device memory: what the model's scratch and session sizing read
  // (tests without a checkpoint).
  static Glm53Weights shape_only(const Glm53Config& cfg, const Glm53Stage& stage);
  // The plan of the same load from the checkpoint's headers (no device memory is touched).
  static Glm53LoadPlan plan(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
                            Glm53WeightFormat format, const std::vector<std::string>& local_shards = {});
  Glm53Weights(const Glm53Weights&) = delete;
  Glm53Weights& operator=(const Glm53Weights&) = delete;

  const Glm53Config& config() const { return cfg_; }
  const Glm53Stage& stage() const { return stage_; }
  const std::vector<Glm53Layer>& layers() const { return layers_; }
  const Glm53Matrix& embed() const { return embed_; }      // [vocab][4096] (stage 0)
  const gpu::bf16* norm() const { return norm_; }          // [4096] (last stage)
  const Glm53Matrix& lm_head() const { return lm_head_; }  // [vocab][4096] (last stage)
  const kernels::glm53::W2* low_head() const { return stage_.low_head ? &low_head_ : nullptr; }  // stage.low_head
  const Glm53Draft* draft() const { return stage_.draft ? &draft_ : nullptr; }  // stage.draft
  size_t device_bytes() const { return bytes_; }           // the bytes stored (8-bit matrices at their packed size)
  size_t held_bytes() const { return held_; }              // the device blocks that hold them

 private:
  Glm53Config cfg_;
  Glm53Stage stage_;
  Glm53WeightFormat format_;
  std::vector<Glm53Layer> layers_;
  Glm53Draft draft_;
  Glm53Matrix embed_, lm_head_;
  kernels::glm53::W2 low_head_;
  const gpu::bf16* norm_ = nullptr;
  size_t bytes_ = 0, held_ = 0;
  std::vector<void*> allocations_;
  struct Packed {  // a matrix packed on the stream, its scales still to be checked
    std::string name;
    const float* scales;
    int64_t rows;
  };
  std::vector<Packed> packed_;
  std::unique_ptr<Uploader> up_;
  bool planning_ = false;  // walk() counts plan_ only: no uploader, no device memory
  Glm53LoadPlan plan_;     // while loading, plan_.held counts the slices taken (checked against the plan)
  size_t scratch_[3] = {0, 0, 0};  // the repack's scratch slots (Uploader::scratch)

  // The empty object the other two fill: once it exists a throw of theirs runs the destructor, which frees the blocks.
  Glm53Weights(const Glm53Config& cfg, const Glm53Stage& stage, Glm53WeightFormat format);
  Glm53Weights(const Checkpoint& ck, const Glm53Config& cfg, const Glm53Stage& stage,
               Glm53WeightFormat format);  // planning
  Glm53Weights(const Glm53Config& cfg, const Glm53Stage& stage);  // shape_only
  void walk(const Checkpoint& ck);
  void* take(size_t bytes);  // a slice for the load (nullptr while planning)

  const void* put(const Checkpoint& ck, const std::string& name, const char* dtype,
                  std::initializer_list<int64_t> shape);
  const gpu::bf16* bf16(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const float* f32(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  // BF16 matrices of one shape [rows][K], stacked in order into one, held in format_. kW8: each is packed on the device
  // from scratch slot 0 (glm53/w8.cuh).
  Glm53Matrix matrix(const Checkpoint& ck, std::initializer_list<std::string> names,
                     std::initializer_list<int64_t> shape);
  Glm53Matrix matrix(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape) {
    return matrix(ck, {name}, shape);
  }
  // The 2-bit copy of the head walk() has just loaded, packed on the device from the head's BF16 bytes.
  void pack_low_head();
  const TensorView& checked(const Checkpoint& ck, const std::string& name, const char* dtype,
                           std::initializer_list<int64_t> shape) const;
  float scalar(const Checkpoint& ck, const std::string& name) const;
  // The MLPs at `prefixes` (each holding gate_proj, up_proj, down_proj) into one set of width `width`.
  Glm53ExpertSet expert_set(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width);
  // The same from BF16 projections, quantized here (weight_scale_2 = amax / (6 * 448) per projection) with the given
  // activation scales.
  Glm53ExpertSet expert_set_bf16(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width, float a13,
                                 float a2);
  Glm53Layer layer(const Checkpoint& ck, int i);  // target layer i, or the draft layer (i == cfg.layers)
};

}  // namespace ragon
