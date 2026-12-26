// GLM-5.3-Flash: one stage's forward pass (docs/glm53-advisor-seq.md sections 1-4). Model layer: it composes the
// operators in src/core/glm53/ over a stage's weights (glm53_weights.hpp) and per-conversation state.
// Stage 0 starts from token ids (the embedding into four streams); every stage maps the streams [M][4][4096] BF16
// in place through its layers; the last stage ends with head() (stream mean, norm, lm_head).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "backend/device.hpp"
#include "backend/device_blocks.hpp"
#include "core/glm53/dsa.cuh"
#include "core/glm53_weights.hpp"

namespace ragon {

// One conversation's state in one stage: the KDA layers' recurrent state and conv windows, the DSA layers' caches.
struct Glm53Session {
  std::vector<std::pair<void*, size_t>> blocks;  // its device memory and the bytes of each; what follows points into it
  int pos = 0;                     // tokens already through this stage
  std::vector<float*> kda_state;   // per KDA layer: [64][128][128] F32
  std::vector<float*> kda_conv;    // per KDA layer: q, k, v windows, [3][3][8192] F32
  std::vector<kernels::glm53::DsaCache> dsa;  // per DSA layer: latents, pooled indexer keys, the unfinished group
  // Speculation (a model built with draft_rows > 0). A run of at most draft_rows rows keeps what rewind() needs: per
  // DSA layer the tail before the run then each row's key and gate; per KDA layer the state after each row but the
  // last, kda_step_floats each. run_start < 0: the last run kept nothing (a prompt chunk, or rewound already).
  // Rule: the KDA states are the session's own, but on the stage with the head they are the model's one set
  // (Glm53Model::kda_steps_). That stage drops a batch's rejected rows before another session runs; any other stage
  // learns which were rejected only after the head's answer, when other sessions may have run.
  std::vector<gpu::bf16*> dsa_keep;
  std::vector<float*> kda_steps;
  int run_start = -1, run_rows = 0;
  // The draft layer's cache (dsa.back() when the stage has the draft layer): its position, and the tail as it was at
  // draft_mark, where the next draft() starts again.
  int draft_pos = 0, draft_mark_pos = -1;
  gpu::bf16* draft_mark_tail = nullptr;
  // What a restored draft layer replays (keep_hidden; null in a stage without a reuse store): the target's final hidden
  // of the last index_kpool committed rows, row p in slot p % index_kpool, and the committed position, which the draft
  // steps never move. The rows are the conversation's own: a chunk of 2 rows holds half of them, and another
  // conversation may run before the next chunk.
  gpu::bf16* draft_hidden = nullptr;  // [index_kpool][4096]
  int draft_done = 0;
};

// What one layer leaves for a comparison (tests/glm53/ref_real.py's names), each [M][4096] BF16.
struct Glm53Taps {
  const gpu::bf16 *attn_in, *attn, *mlp_in, *mlp;
  // The mixer's projections: KDA [q, k, v, f, gate: M x H*K each][f_a, g_a: M x K each][b: M x H]; DSA q [M][H*256].
  const gpu::bf16* proj;
  // The mixer's core output before o_proj: KDA (gated norm) [M][H*K]; DSA [M][H*256].
  const gpu::bf16* core;
  // DSA only: q_abs [M][H][512], then o_lat [M][H][512].
  const gpu::bf16* lat;
  // DSA only: q_resid [M][q_lora_rank], the q_a norm output q_b and wq_b take.
  const gpu::bf16* q_resid;
};

// The two largest logits of a row, the larger first and the lower token first among equals (topk.cu).
struct Glm53Top2 {
  float value[2];
  int token[2];
};

// Where a session's device memory comes from (the device unless a test replaces it to fail an allocation).
struct Glm53SessionMemory {
  virtual ~Glm53SessionMemory() = default;
  virtual gpu::Error alloc(void** p, size_t bytes) = 0;
  virtual void free(void* p) = 0;
};

class Glm53Model {
 public:
  // `max_chunk`: the most tokens one forward() takes (prefill chunk); `max_context`: a session's token limit.
  // `draft_rows`: the largest drafted batch (k drafts + 1); 0 = no speculation (nothing kept for rewind()).
  // `reuse`: the stage has a reuse store, so with the draft layer its sessions keep the rows a restore replays.
  Glm53Model(const Glm53Weights& w, int max_chunk, int max_context, int draft_rows = 0, bool reuse = false);
  ~Glm53Model();
  Glm53Model(const Glm53Model&) = delete;
  Glm53Model& operator=(const Glm53Model&) = delete;

  // Throws with nothing of the failed session left on the device.
  Glm53Session open_session();
  void set_session_memory(Glm53SessionMemory* m) { session_mem_ = m; }
  // The session as open_session() returned it, every byte zero, in the memory it has.
  void reset_session(Glm53Session& s);
  void close_session(Glm53Session& s);
  size_t session_bytes() const;  // device bytes one session holds
  size_t scratch_bytes() const { return scratch_bytes_; }
  // The same two figures before the weights load (the stages' memory plan, advisor/memory_guard.hpp).
  static size_t session_plan(const Glm53Config& c, const Glm53Stage& st, int max_context, int draft_rows = 0,
                             bool reuse = false);
  static size_t scratch_plan(const Glm53Config& c, const Glm53Stage& st, int max_chunk, int max_context,
                             int draft_rows = 0);

  // Stage 0: tokens (device, M ids) -> streams [M][4][D].
  void embed(const int* tokens, int M, gpu::bf16* streams, gpu::Stream s) const;
  // The stage's layer `i` (0-based within the stage) on streams [M][4][D] in place, at session.pos (not advanced).
  void layer(int i, gpu::bf16* streams, int M, Glm53Session& session, gpu::Stream s);
  // Every layer of the stage, then session.pos += M. `after_layer(i, taps)` runs after each layer (same stream).
  void forward(gpu::bf16* streams, int M, Glm53Session& session, gpu::Stream s,
               const std::function<void(int, const Glm53Taps&)>& after_layer = {});
  // Last stage: logits [M][vocab] F32 of the streams after the last layer.
  void head(const gpu::bf16* streams, int M, float* logits, gpu::Stream s);
  // Last stage: the hidden the head reads, [M][4096] BF16 (stream mean, final norm), into out.
  void final_hidden(const gpu::bf16* streams, int M, gpu::bf16* out, gpu::Stream s);
  // Drops the rows after `pos` of the session's last run (run_start < pos <= session.pos), which kept what this needs.
  // On the stage with the head only before another session's run of at most draft_rows rows, which writes over them.
  void rewind(Glm53Session& session, int pos, gpu::Stream s);
  // The draft layer (stage.draft) on n rows at its cache position `pos`: hidden [n][4096] BF16 (the target's final
  // hidden at positions pos.., or the previous draft step's output), next[n] the host ids of the tokens at pos+1..
  // Rows past `pos` are dropped first: pos is the session's draft_pos, or its draft_mark_pos. Writes draft_out()
  // [n][4096] (the next draft step's hidden) and the last row's logits [vocab] F32.
  void draft(const gpu::bf16* hidden, const uint32_t* next, int n, int pos, Glm53Session& session, float* logits,
             gpu::Stream s);
  // The top 2 of each of `rows` rows [vocab] of logits on the device, on the host (null stream; synchronises). A NaN is
  // never among them; a row with fewer than two numbers leaves a token past the vocabulary.
  std::vector<Glm53Top2> top2(const float* logits, int rows);
  // The last draft()'s token from the logits it wrote. Throws std::domain_error at the first of
  // them that is not finite, in the words of the verified rows' picks.
  uint32_t draft_token(const float* logits);
  // Keeps the draft cache's tail at its current position: the drafts after it are steps the next draft() drops.
  void draft_mark(Glm53Session& session, gpu::Stream s);
  // After draft() over the n committed rows that end at the session's draft_pos: keeps their last hidden rows (`hidden`
  // [n][4096], as draft() took it) and the committed position. Nothing without a reuse store.
  void keep_hidden(const gpu::bf16* hidden, int n, Glm53Session& session, gpu::Stream s);
  bool keeps_hidden() const { return keeps_hidden_; }
  const gpu::bf16* draft_out() const { return dout_; }
  // Checker hooks: layer i's mixer on x = its normed input [M][D] (session state advances as in layer(); pos not
  // advanced), or its MLP / MoE on x = its normed input. The result is taps().attn / taps().mlp.
  void mixer_from(int i, const gpu::bf16* x, int M, Glm53Session& session, gpu::Stream s);
  void mlp_from(int i, const gpu::bf16* x, int M, gpu::Stream s);
  // The last layer()'s taps (valid until the next call).
  Glm53Taps taps() const { return {h_, y_, h2_, m_, proj_, o_, static_cast<const gpu::bf16*>(attend_scratch_), qr_}; }
  // The last MoE layer's choices [M][experts_per_token] (ascending) and weights, copied to the host (synchronises).
  void last_experts(std::vector<int>* experts, std::vector<float>* weights) const;

  const Glm53Weights& weights() const { return w_; }

  // Diagnosis only (the rung c checker): the mixer kernel writes its internals here. KDA: its conv outputs and o,
  // [M][4][C] BF16 (kernels::glm53::kda_core); DSA: the rounded softmax weights, [M][H][kDsaMaxAttend] BF16
  // (kernels::glm53::dsa_attend).
  void set_trace(gpu::bf16* p) { trace_ = p; }

 private:
  gpu::bf16* trace_ = nullptr;
  int mixer_index(int i) const;  // layer i's slot among the stage's KDA or DSA layers
  const Glm53Weights& w_;
  int max_chunk_, max_context_, draft_rows_ = 0;
  bool keeps_hidden_ = false;  // the draft layer and a reuse store: the one condition for the replay's rows
  bool keep_ = false;  // the current forward() keeps what rewind() needs
  // The stage with the head: every session's kda_steps, and the session whose run wrote them last. One set for all: on
  // a DGX Spark pair's second box a set is 205 MiB at 3 drafts.
  std::vector<float*> kda_steps_;
  const Glm53Session* kept_ = nullptr;
  gpu::bf16 *cat_ = nullptr, *dx_ = nullptr, *dout_ = nullptr;  // the draft layer's input [M][8192], residual, out
  float* top2_ = nullptr;  // the last stage's top2(): values [max_chunk][2], tokens [max_chunk][2], the lists
  size_t scratch_bytes_ = 0;
  gpu::DeviceBlocks owned_;
  float *post_ = nullptr, *comb_ = nullptr, *hc_parts_ = nullptr;
  gpu::bf16 *col_ = nullptr, *h_ = nullptr, *h2_ = nullptr, *y_ = nullptr, *m_ = nullptr;
  gpu::bf16* proj_ = nullptr;  // the mixer's projections (KDA: q, k, v, f, gate [M][8192] each, then f_a, g_a, b; DSA: q)
  gpu::bf16* o_ = nullptr;     // the mixer's core output [M][16384]
  void* moe_scratch_ = nullptr;  // kernels::glm53::moe_scratch, shared by the dense and the MoE layers
  int moe_rows_ = 0;             // M of the last MoE call
  // DSA: the projections (q_a, q_resid, kv, ik, gate, qi, wi; q is in proj_), the selection [M][kDsaMaxAttend],
  // the scratches.
  gpu::bf16 *qa_ = nullptr, *qr_ = nullptr, *kv_ = nullptr, *ik_ = nullptr, *ig_ = nullptr, *qi_ = nullptr,
            *wi_ = nullptr;
  int* sel_ = nullptr;
  void *select_scratch_ = nullptr, *attend_scratch_ = nullptr;
  void* alloc(size_t bytes);
  Glm53SessionMemory* session_mem_ = nullptr;
  void* session_alloc(Glm53Session& s, size_t bytes, const char* what);  // zeroed, in s.blocks
  void kda(const Glm53Layer& L, int kda_i, const gpu::bf16* x, int M, Glm53Session& s, gpu::Stream st);
  void dsa(const Glm53Layer& L, int dsa_i, const gpu::bf16* x, int M, int pos, Glm53Session& s, gpu::Stream st);
  void mlp(const Glm53Layer& L, const gpu::bf16* x, int M, gpu::Stream st);
};

}  // namespace ragon
