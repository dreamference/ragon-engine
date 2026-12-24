// The DFlash2 drafter's weights on the GPU (maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal): five
// sliding-window attention layers with NVFP4 projections, DFlash2's grouped convolutions around each
// sublayer, the fc projection of the target's hidden states, and the candidate selector's codebooks. It
// has no embedding or head of its own: it uses the target's.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "backend/backend.hpp"  // gpu::bf16
#include "backend/device_blocks.hpp"

#include "core/model.hpp"

namespace ragon {

struct DraftConfig {
  int hidden = 0;        // 5120
  int intermediate = 0;  // 17408
  int layers = 0;        // 5
  int heads = 0;         // 32
  int kv_heads = 0;      // 8
  int head_dim = 0;      // 128
  float rope_theta = 0.f;
  float eps = 1e-6f;
  int sliding_window = 0;  // 2048 keys, the query's own position included
  int trained_block = 0;   // 8
  int mask_token = 0;
  int conv_groups = 0;  // hidden / conv_group_size
  int conv_taps = 0;    // 2
  int selector_rank = 0;   // 256
  int selector_top_k = 0;  // 16
  std::vector<int> target_layers;  // the target layers whose outputs it conditions on: 5, 19, 33, 47, 61

  static DraftConfig from_file(const std::string& config_json);
};

struct DraftLayer {
  const gpu::bf16* input_norm = nullptr;
  const gpu::bf16* post_norm = nullptr;
  Fp4Weight q, k, v, o, gate, up, down;
  const gpu::bf16* q_norm = nullptr;
  const gpu::bf16* k_norm = nullptr;
  Bf16Weight attn_kproj, mlp_kproj;  // [2 * taps * groups][hidden]; w null when the NVFP4 copies replace them
  // BACKLOG 33: the conv kernel projections in NVFP4, rounded at load (w null with the copies off). The block's rows
  // path reads them instead of the BF16 originals, which are then not kept: every drafter pass has at most
  // kMaxStreamRows rows.
  Fp4Weight attn_kproj4, mlp_kproj4;
  const gpu::bf16* attn_base = nullptr;  // [2][taps][hidden]
  const gpu::bf16* mlp_base = nullptr;
};

// The host half of a drafter's load (BACKLOG 33): the fc and the conv kernel projections rounded to NVFP4, by tensor
// name; empty with the copies off. It needs no GPU, so the engine runs it beside the target's upload (0.65 s of host
// work on the 27B model's drafter).
using DraftRoundings = std::map<std::string, Nvfp4Host>;
DraftRoundings round_drafter(const std::string& dir, bool nvfp4_copies);
// The bytes DraftModel's uploads slice (Uploader::expect): every tensor and the NVFP4 copies, less the convolution
// projections the copies replace (fc keeps its BF16 matrix). From the checkpoint's header alone, before any rounding.
size_t draft_upload_bytes(const std::string& dir, bool nvfp4_copies);

class DraftModel {
 public:
  // nvfp4_copies (BACKLOG 33): the fc and the conv kernel projections in NVFP4 for the rows path, from `rounded`
  // (round_drafter of the same dir).
  // `shared`: the uploader of a load that also places other bytes (Engine: the target, the KV pool), sized by its
  // owner (draft_upload_bytes), who frees its blocks; without one the drafter makes its own.
  DraftModel(const std::string& dir, bool nvfp4_copies, DraftRoundings rounded, Uploader* shared = nullptr);
  DraftModel(const DraftModel&) = delete;
  DraftModel& operator=(const DraftModel&) = delete;

  const DraftConfig& config() const { return cfg_; }
  const std::vector<DraftLayer>& layers() const { return layers_; }
  const Bf16Weight& fc() const { return fc_; }  // [hidden][features * hidden]
  // BACKLOG 33: the fc's NVFP4 copy for at most kMaxStreamRows rows (w null with the copies off); the BF16 fc stays
  // for the prompt's longer chunks.
  const Fp4Weight& fc4() const { return fc4_; }
  bool nvfp4_copies() const { return fc4_.w != nullptr; }
  double nvfp4_rel_sq_error() const { return rel_sq_error_; }  // the largest of the copies' relative squared errors
  const gpu::bf16* hidden_norm() const { return hidden_norm_; }
  const gpu::bf16* norm() const { return norm_; }
  const Bf16Weight& selector_projection() const { return sel_proj_; }  // [rank][hidden]
  const gpu::bf16* predecessor_codebook() const { return pred_; }   // [vocab][rank]
  const gpu::bf16* successor_codebook() const { return succ_; }
  size_t device_bytes() const { return bytes_; }

 private:
  DraftConfig cfg_;
  std::vector<DraftLayer> layers_;
  Bf16Weight fc_, sel_proj_;
  Fp4Weight fc4_;
  double rel_sq_error_ = 0;
  const gpu::bf16* hidden_norm_ = nullptr;
  const gpu::bf16* norm_ = nullptr;
  const gpu::bf16* pred_ = nullptr;
  const gpu::bf16* succ_ = nullptr;
  gpu::DeviceBlocks allocations_;
  size_t bytes_ = 0;
};

}  // namespace ragon
