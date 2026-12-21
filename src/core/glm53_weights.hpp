// GLM-5.3-Flash: one stage's weights on the device (docs/glm53-advisor-seq.md sections 2 and 6). Model layer.
// Every tensor of the stage's layers is uploaded as the checkpoint stores it (BF16, F32), except the NVFP4 MLPs,
// whose bytes are reordered into the expert store's order at load (one layout for dense and routed experts), and
// the BF16 matrices (every rank-2 BF16 tensor), stored at 8 bits a weight (W8, kernels/glm53/w8.cuh).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/device.hpp"
#include "core/glm53/w8.cuh"
#include "core/glm53_config.hpp"

namespace ragon {

class Checkpoint;
class Uploader;
struct TensorView;
using W8 = kernels::glm53::W8;

// NVFP4 SwiGLU MLPs of one width in the expert store's order (kernels/glm53/moe.cuh, retile_expert_nvfp4: the
// checkpoint's bytes, reordered at load): the 288 routed experts of an MoE layer, or the one dense MLP of layers 0-2.
struct Glm53ExpertSet {
  const uint8_t* const* blocks = nullptr;  // device [n]: expert e's gate | up | down
  const float* scale2 = nullptr;           // device [n][3]: weight_scale_2 of gate, up, down
  float a13 = 0.f, a2 = 0.f;               // input_scale of the gate/up products and of the down product
  int n = 0, width = 0;
};

struct Glm53Hc {  // one hyper-connection: fn [24][4D], base F32 [24], scale F32 [3]
  W8 fn;
  const float* base = nullptr;
  const float* scale = nullptr;
};

struct Glm53Kda {
  W8 q, k, v;                                                           // [8192][4096]
  const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;  // [8192][4] F32
  W8 f_a, f_b;                                                          // [128][4096], [8192][128]
  W8 g_a, g_b;                                                          // [128][4096], [8192][128]
  W8 b;                                                                 // [64][4096]
  const float *dt_bias = nullptr, *A_log = nullptr;                     // [8192], [64]
  const gpu::bf16* o_norm = nullptr;                                    // [128]
  W8 o;                                                                 // [4096][8192]
};

struct Glm53Dsa {
  W8 q_a, q_b;                                                              // [1536][4096], [16384][1536]
  const gpu::bf16* q_a_norm = nullptr;                                      // [1536]
  W8 kv_a, kv_b;                                                            // [512][4096], [32768][512]
  const gpu::bf16* kv_a_norm = nullptr;                                     // [512]
  W8 o;                                                                     // [4096][16384]
  W8 wq_b, wk;                                                              // [4096][1536], [128][4096]
  const gpu::bf16 *k_norm_w = nullptr, *k_norm_b = nullptr;                 // [128] each
  W8 compress_gate, ape;                                                    // [128][4096], [4][128]
  W8 weights_proj;                                                          // [32][4096]
};

struct Glm53Experts {
  W8 gate;                          // router [288][4096]
  const float* bias = nullptr;      // e_score_correction_bias [288]
  Glm53ExpertSet routed;            // 288 experts of width 2048
  W8 shared_gu;                     // [2 * 2048][4096]: shared gate_proj rows, then up_proj rows
  W8 shared_down;                   // [4096][2048]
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

// What loading a stage takes on the device, before it loads: `held`, the slices of its weights, exact (the load
// takes them as one block); `transient`, the uploader's pinned staging ring and the expert repack's two scratch
// slots, held during the load only.
struct Glm53LoadPlan {
  size_t held = 0, transient = 0;
};

class Glm53Weights {
 public:
  // Uploads target layers [stage.layer_begin, stage.layer_end) of the checkpoint in `dir`, plus the embedding
  // (stage.embed) or the final norm and lm_head (stage.head). Throws on a missing tensor or an unexpected shape.
  Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
               const std::vector<std::string>& local_shards = {});
  ~Glm53Weights();
  // The plan of the same load from the checkpoint's headers (no device memory is touched).
  static Glm53LoadPlan plan(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
                            const std::vector<std::string>& local_shards = {});
  Glm53Weights(const Glm53Weights&) = delete;
  Glm53Weights& operator=(const Glm53Weights&) = delete;

  const Glm53Config& config() const { return cfg_; }
  const Glm53Stage& stage() const { return stage_; }
  const std::vector<Glm53Layer>& layers() const { return layers_; }
  const W8& embed() const { return embed_; }             // [vocab][4096] (stage 0)
  const gpu::bf16* norm() const { return norm_; }        // [4096] (last stage)
  const W8& lm_head() const { return lm_head_; }         // [vocab][4096] (last stage)
  size_t device_bytes() const { return bytes_; }         // the bytes stored (8-bit matrices at their packed size)
  size_t held_bytes() const { return held_; }            // the device blocks that hold them

 private:
  Glm53Config cfg_;
  Glm53Stage stage_;
  std::vector<Glm53Layer> layers_;
  W8 embed_, lm_head_;
  const gpu::bf16* norm_ = nullptr;
  size_t bytes_ = 0, held_ = 0;
  std::vector<void*> allocations_;
  std::unique_ptr<Uploader> up_;
  bool planning_ = false;  // walk() counts plan_ only: no uploader, no device memory
  Glm53LoadPlan plan_;     // while loading, plan_.held counts the slices taken (checked against the plan)
  size_t scratch_[2] = {0, 0};

  Glm53Weights(const Checkpoint& ck, const Glm53Config& cfg, const Glm53Stage& stage, std::nullptr_t);  // planning
  void walk(const Checkpoint& ck);
  void* take(size_t bytes);  // a slice for the load (nullptr while planning)

  const void* put(const Checkpoint& ck, const std::string& name, const char* dtype,
                  std::initializer_list<int64_t> shape);
  const gpu::bf16* bf16(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const float* f32(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  // BF16 matrices [rows][K] (checked), stacked in order into one 8-bit matrix: each packed on the device from
  // scratch slot 0 (glm53/w8.cuh).
  W8 w8(const Checkpoint& ck, std::initializer_list<const TensorView*> parts, int64_t K, const std::string& what);
  W8 w8(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const TensorView& checked(const Checkpoint& ck, const std::string& name, const char* dtype,
                           std::initializer_list<int64_t> shape) const;
  // The MLPs at `prefixes` (each holding gate_proj, up_proj, down_proj) into one set of width `width`.
  Glm53ExpertSet expert_set(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width);
};

}  // namespace ragon
