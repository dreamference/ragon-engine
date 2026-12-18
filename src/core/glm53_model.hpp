// GLM-5.3-Flash: one stage's forward pass (docs/glm53-advisor-seq.md sections 1-4). Model layer: it composes the
// operators in src/core/glm53/ over a stage's weights (glm53_weights.hpp) and per-conversation state.
// Stage 0 starts from token ids (the embedding into four streams); every stage maps the streams [M][4][4096] BF16
// in place through its layers; the last stage ends with head() (stream mean, norm, lm_head).
#pragma once
#include <cstddef>
#include <functional>
#include <vector>

#include "backend/device.hpp"
#include "core/glm53/mlp.cuh"
#include "core/glm53_weights.hpp"

namespace ragon {

// One conversation's state in one stage: the KDA layers' recurrent state and conv windows, the DSA layers' caches.
struct Glm53Session {
  int pos = 0;                     // tokens already through this stage
  std::vector<float*> kda_state;   // per KDA layer: [64][128][128] F32
  std::vector<float*> kda_conv;    // per KDA layer: q, k, v windows, [3][3][8192] F32
  std::vector<gpu::bf16*> latent;  // per DSA layer: [max_context][512] BF16
};

// What one layer leaves for a comparison (tests/glm53/ref_real.py's names), each [M][4096] BF16.
struct Glm53Taps {
  const gpu::bf16 *attn_in, *attn, *mlp_in, *mlp;
  // KDA layers only: the projections [q, k, v, f, gate: M x H*K each][f_a, g_a: M x K each][b: M x H] and the
  // gated-norm output before o_proj [M][H*K].
  const gpu::bf16 *kda_proj, *kda_out;
};

class Glm53Model {
 public:
  // `max_chunk`: the most tokens one forward() takes (prefill chunk); `max_context`: a session's token limit.
  Glm53Model(const Glm53Weights& w, int max_chunk, int max_context);
  ~Glm53Model();
  Glm53Model(const Glm53Model&) = delete;
  Glm53Model& operator=(const Glm53Model&) = delete;

  Glm53Session open_session();
  void close_session(Glm53Session& s);
  size_t session_bytes() const;  // device bytes one session holds
  size_t scratch_bytes() const { return scratch_bytes_; }

  // Stage 0: tokens (device, M ids) -> streams [M][4][D].
  void embed(const int* tokens, int M, gpu::bf16* streams, gpu::Stream s) const;
  // The stage's layer `i` (0-based within the stage) on streams [M][4][D] in place, at session.pos (not advanced).
  void layer(int i, gpu::bf16* streams, int M, Glm53Session& session, gpu::Stream s);
  // Every layer of the stage, then session.pos += M. `after_layer(i, taps)` runs after each layer (same stream).
  void forward(gpu::bf16* streams, int M, Glm53Session& session, gpu::Stream s,
               const std::function<void(int, const Glm53Taps&)>& after_layer = {});
  // Last stage: logits [M][vocab] F32 of the streams after the last layer.
  void head(const gpu::bf16* streams, int M, float* logits, gpu::Stream s);
  // Checker hooks: layer i's mixer on x = its normed input [M][D] (session state advances as in layer(); pos not
  // advanced), or its MLP / MoE on x = its normed input. The result is taps().attn / taps().mlp.
  void mixer_from(int i, const gpu::bf16* x, int M, Glm53Session& session, gpu::Stream s);
  void mlp_from(int i, const gpu::bf16* x, int M, gpu::Stream s);
  // The last layer()'s taps (valid until the next call).
  Glm53Taps taps() const { return {h_, y_, h2_, m_, proj_, o_}; }
  // The last MoE layer's choices [M][experts_per_token] and weights (host copies).
  const std::vector<int>& last_experts() const { return experts_; }
  const std::vector<float>& last_expert_weights() const { return expert_w_; }

  const Glm53Weights& weights() const { return w_; }

 private:
  int mixer_index(int i) const;  // layer i's slot among the stage's KDA or DSA layers
  const Glm53Weights& w_;
  int max_chunk_, max_context_;
  size_t scratch_bytes_ = 0;
  std::vector<void*> owned_;
  float *post_ = nullptr, *comb_ = nullptr;
  gpu::bf16 *col_ = nullptr, *h_ = nullptr, *h2_ = nullptr, *y_ = nullptr, *m_ = nullptr;
  gpu::bf16* proj_ = nullptr;  // the mixer's projections (KDA: q, k, v, f, gate [M][8192] each, then f_a, g_a, b)
  gpu::bf16* o_ = nullptr;     // the mixer's core output [M][16384]
  void* mlp_scratch_ = nullptr;
  void* moe_scratch_ = nullptr;
  void* mla_scratch_ = nullptr;
  std::vector<std::vector<kernels::glm53::Nvfp4Linear>> experts_ops_;  // per stage layer: gate[E], up[E], down[E]
  std::vector<int> experts_;
  std::vector<float> expert_w_;
  void* alloc(size_t bytes);
  void kda(const Glm53Layer& L, int kda_i, const gpu::bf16* x, int M, Glm53Session& s, gpu::Stream st);
  void dsa(const Glm53Layer& L, int dsa_i, const gpu::bf16* x, int M, Glm53Session& s, gpu::Stream st);
  void mlp(const Glm53Layer& L, const gpu::bf16* x, int M, gpu::Stream st);
};

}  // namespace ragon
