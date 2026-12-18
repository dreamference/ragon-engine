// GLM-5.3-Flash: one stage's weights on the device (docs/glm53-advisor-seq.md sections 2 and 6). Model layer.
// Every tensor of the stage's layers is uploaded as the checkpoint stores it (BF16, F32, NVFP4 values + E4M3 block
// scales + the two F32 scalars); a kernel that wants another layout rewrites it at load, in its own module.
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

// An NVFP4 linear: y = (x quantized with 1 / input_scale) . W^T * scale2, the checkpoint's codes and E4M3 block
// scales retiled at load for the block-scaled GEMM (kernels::retile_nvfp4; the same bytes, another order).
struct Glm53Nvfp4 {
  const uint8_t* tiled = nullptr;
  float scale2 = 0.f;              // weight_scale_2
  float input_scale = 0.f;         // the activation's static global scale
  int N = 0, K = 0;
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
  std::vector<Glm53Nvfp4> gate_proj, up_proj, down_proj;  // per expert: [2048][4096], [2048][4096], [4096][2048]
  const gpu::bf16 *shared_gate = nullptr, *shared_up = nullptr, *shared_down = nullptr;
};

struct Glm53Layer {
  int index = 0;
  Glm53Mixer mixer = Glm53Mixer::kKda;
  Glm53Mlp mlp = Glm53Mlp::kDense;
  Glm53Hc attn_hc, ffn_hc;
  const gpu::bf16 *input_norm = nullptr, *post_norm = nullptr;
  Glm53Kda kda;          // mixer == kKda
  Glm53Dsa dsa;          // mixer == kDsa
  Glm53Nvfp4 dense[3];   // mlp == kDense: gate, up, down
  Glm53Experts moe;      // mlp == kMoe
};

class Glm53Weights {
 public:
  // Uploads target layers [stage.layer_begin, stage.layer_end) of the checkpoint in `dir`, plus the embedding
  // (stage.embed) or the final norm and lm_head (stage.head). Throws on a missing tensor or an unexpected shape.
  Glm53Weights(const std::string& dir, const Glm53Config& cfg, const Glm53Stage& stage);
  ~Glm53Weights();
  Glm53Weights(const Glm53Weights&) = delete;
  Glm53Weights& operator=(const Glm53Weights&) = delete;

  const Glm53Config& config() const { return cfg_; }
  const Glm53Stage& stage() const { return stage_; }
  const std::vector<Glm53Layer>& layers() const { return layers_; }
  const gpu::bf16* embed() const { return embed_; }      // [vocab][4096] (stage 0)
  const gpu::bf16* norm() const { return norm_; }        // [4096] (last stage)
  const gpu::bf16* lm_head() const { return lm_head_; }  // [vocab][4096] (last stage)
  size_t device_bytes() const { return bytes_; }         // the checkpoint bytes uploaded

 private:
  Glm53Config cfg_;
  Glm53Stage stage_;
  std::vector<Glm53Layer> layers_;
  const gpu::bf16 *embed_ = nullptr, *norm_ = nullptr, *lm_head_ = nullptr;
  size_t bytes_ = 0;
  std::vector<void*> allocations_;
  std::unique_ptr<Uploader> up_;

  const void* put(const Checkpoint& ck, const std::string& name, const char* dtype,
                  std::initializer_list<int64_t> shape);
  const gpu::bf16* bf16(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  const float* f32(const Checkpoint& ck, const std::string& name, std::initializer_list<int64_t> shape);
  Glm53Nvfp4 nvfp4(const Checkpoint& ck, const std::string& prefix, int N, int K);
};

}  // namespace ragon
