// GLM-5.3-Flash: one stage's weights on the device (docs/glm53-advisor-seq.md sections 2 and 6). Model layer.
// Every tensor of the stage's layers is uploaded as the checkpoint stores it (BF16, F32), except the NVFP4 MLPs,
// whose bytes are reordered into the expert store's order at load (one layout for dense and routed experts).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/device.hpp"
#include "core/glm53_config.hpp"

namespace ragon {

class Checkpoint;
class Uploader;
struct TensorView;

// NVFP4 SwiGLU MLPs of one width in the expert store's order (kernels/glm53/moe.cuh, retile_expert_nvfp4: the
// checkpoint's bytes, reordered at load): the 288 routed experts of an MoE layer, or the one dense MLP of layers 0-2.
struct Glm53ExpertSet {
  const uint8_t* const* blocks = nullptr;  // device [n]: expert e's gate | up | down
  const float* scale2 = nullptr;           // device [n][3]: weight_scale_2 of gate, up, down
  float a13 = 0.f, a2 = 0.f;               // input_scale of the gate/up products and of the down product
  int n = 0, width = 0;
};

struct Glm53Hc {  // one hyper-connection: fn BF16 [24][4D], base F32 [24], scale F32 [3]
  const gpu::bf16* fn = nullptr;
  const float* base = nullptr;
  const float* scale = nullptr;
};

struct Glm53Kda {
  const gpu::bf16 *q = nullptr, *k = nullptr, *v = nullptr;            // [8192][4096]
  const float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;  // [8192][4] F32
  const gpu::bf16 *f_a = nullptr, *f_b = nullptr;                       // [128][4096], [8192][128]
  const gpu::bf16 *g_a = nullptr, *g_b = nullptr;                       // [128][4096], [8192][128]
  const gpu::bf16* b = nullptr;                                         // [64][4096]
  const float *dt_bias = nullptr, *A_log = nullptr;                     // [8192], [64]
  const gpu::bf16* o_norm = nullptr;                                    // [128]
  const gpu::bf16* o = nullptr;                                         // [4096][8192]
};

struct Glm53Dsa {
  const gpu::bf16 *q_a = nullptr, *q_a_norm = nullptr, *q_b = nullptr;      // [1536][4096], [1536], [16384][1536]
  const gpu::bf16 *kv_a = nullptr, *kv_a_norm = nullptr, *kv_b = nullptr;   // [512][4096], [512], [32768][512]
  const gpu::bf16* o = nullptr;                                             // [4096][16384]
  const gpu::bf16 *wq_b = nullptr, *wk = nullptr;                           // [4096][1536], [128][4096]
  const gpu::bf16 *k_norm_w = nullptr, *k_norm_b = nullptr;                 // [128] each
  const gpu::bf16 *compress_gate = nullptr, *ape = nullptr;                 // [128][4096], [4][128]
  const gpu::bf16* weights_proj = nullptr;                                  // [32][4096]
};

struct Glm53Experts {
  const gpu::bf16* gate = nullptr;  // router [288][4096]
  const float* bias = nullptr;      // e_score_correction_bias [288]
  Glm53ExpertSet routed;            // 288 experts of width 2048
  const gpu::bf16* shared_gu = nullptr;    // [2 * 2048][4096]: shared gate_proj rows, then up_proj rows
  const gpu::bf16* shared_down = nullptr;  // [4096][2048]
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
// proposals the target checks, so their rounding moves the acceptance rate, never the output.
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
  // (stage.embed) or the final norm and lm_head (stage.head). Throws on a missing tensor or an unexpected shape.
  Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
               const std::vector<std::string>& local_shards = {});
  ~Glm53Weights();
  // Only the layers' kinds, no tensor and no device memory: what the model's scratch and session sizing read
  // (tests without a checkpoint).
  static Glm53Weights shape_only(const Glm53Config& cfg, const Glm53Stage& stage);
  // The plan of the same load from the checkpoint's headers (no device memory is touched).
  static Glm53LoadPlan plan(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage,
                            const std::vector<std::string>& local_shards = {});
  Glm53Weights(const Glm53Weights&) = delete;
  Glm53Weights& operator=(const Glm53Weights&) = delete;

  const Glm53Config& config() const { return cfg_; }
  const Glm53Stage& stage() const { return stage_; }
  const std::vector<Glm53Layer>& layers() const { return layers_; }
  const gpu::bf16* embed() const { return embed_; }      // [vocab][4096] (stage 0)
  const gpu::bf16* norm() const { return norm_; }        // [4096] (last stage)
  const gpu::bf16* lm_head() const { return lm_head_; }  // [vocab][4096] (last stage)
  const Glm53Draft* draft() const { return stage_.draft ? &draft_ : nullptr; }  // stage.draft
  size_t device_bytes() const { return bytes_; }         // the checkpoint bytes uploaded
  size_t held_bytes() const { return held_; }            // the device blocks that hold them

 private:
  Glm53Config cfg_;
  Glm53Stage stage_;
  std::vector<Glm53Layer> layers_;
  Glm53Draft draft_;
  const gpu::bf16 *embed_ = nullptr, *norm_ = nullptr, *lm_head_ = nullptr;
  size_t bytes_ = 0, held_ = 0;
  std::vector<void*> allocations_;
  std::unique_ptr<Uploader> up_;
  bool planning_ = false;  // walk() counts plan_ only: no uploader, no device memory
  Glm53LoadPlan plan_;     // while loading, plan_.held counts the slices taken (checked against the plan)
  size_t scratch_[3] = {0, 0, 0};  // the repack's scratch slots (Uploader::scratch)

  Glm53Weights(const Checkpoint& ck, const Glm53Config& cfg, const Glm53Stage& stage, std::nullptr_t);  // planning
  Glm53Weights(const Glm53Config& cfg, const Glm53Stage& stage);  // shape_only
  void walk(const Checkpoint& ck);
  void* take(size_t bytes);  // a slice for the load (nullptr while planning)

  const void* put(const Checkpoint& ck, const std::string& name, const char* dtype,
                  std::initializer_list<int64_t> shape);
  const gpu::bf16* bf16(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const float* f32(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const TensorView& checked(const Checkpoint& ck, const std::string& name, const char* dtype,
                           std::initializer_list<int64_t> shape) const;
  // The MLPs at `prefixes` (each holding gate_proj, up_proj, down_proj) into one set of width `width`.
  Glm53ExpertSet expert_set(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width);
  // The same from BF16 projections, quantized here (weight_scale_2 = amax / (6 * 448) per projection) with the given
  // activation scales.
  Glm53ExpertSet expert_set_bf16(const Checkpoint& ck, const std::vector<std::string>& prefixes, int width, float a13,
                                 float a2);
  Glm53Layer layer(const Checkpoint& ck, int i);  // target layer i, or the draft layer (i == cfg.layers)
};

}  // namespace ragon
