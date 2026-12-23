// GLM-5.3-Flash sparse-attention (DSA) layer kernels: the per-session cache of a DSA layer and NoPE multi-head
// latent attention over it (docs/glm53-advisor-seq.md section 1.2). The layer's BF16 projections (q_a, q_b, kv_a,
// wq_b, wk, compress_gate, weights_proj, o_proj) run outside; these kernels take their outputs.
//
// Attention runs in the absorbed form: the query is taken into the latent space through kv_b's key rows, attends
// over the cached latents, and the result is expanded through kv_b's value rows. The model code expands every
// cached token instead; that costs T * heads * 512 * 512 multiply-adds per step (34 G per layer at 2,051 tokens)
// against 2 * heads * 256 * 512 here. Rounding points: q_abs = bf16(q . kv_b_k); scores and softmax in F32, the
// probabilities rounded to BF16 for the value sum as the serving kernels do; o_lat = bf16(sum_j p_j c_j); out =
// bf16(o_lat . kv_b_v). On the fixture this is closer to the exact math than the model code's own BF16 roundings
// (tests/glm53_dsa_tests.cu).
#pragma once
#include <cstddef>

#include "backend/device.hpp"
#include "core/glm53/w8.cuh"

namespace ragon::kernels::glm53 {

constexpr int kMlaHeadDim = 256;   // qk_nope_head_dim = v_head_dim (no rotary part)
constexpr int kMlaLatent = 512;    // kv_lora_rank: the only per-token KV
constexpr int kIndexKeyDim = 128;  // index_head_dim
constexpr int kIndexPool = 4;      // index_kpool: tokens pooled into one indexer key
constexpr int kIndexTopk = 2048;   // index_topk, in tokens (512 groups)
// The most tokens one query attends: the top groups plus the unfinished group's tokens.
constexpr int kDsaMaxAttend = kIndexTopk + kIndexPool - 1;

// One DSA layer's cache for one conversation. Milestone 1: flat buffers indexed by position. The paged pool
// later keeps the same rows in pages (latent rows and pooled keys by page table; the tail stays per session),
// so only the address of row j changes.
struct DsaCache {
  gpu::bf16* latent;  // [capacity][512]: kv_a_layernorm(kv_a x)
  gpu::bf16* pooled;  // [capacity / 4][128]: one indexer key per complete group of 4 positions
  gpu::bf16* tail;    // [2][4][128]: the unfinished group's keys (after k_norm), then its gates, slot = pos % 4.
                      // Only the slots of positions in the unfinished group hold data.
};

// Appends the tokens at positions p .. p+M-1 (M >= 1): kv [M][512] = kv_a(x) (normed here with kv_a_norm, eps
// 1e-5), ik [M][128] = wk(x) (LayerNorm with k_norm_w / k_norm_b, eps 1e-6), gate [M][128] = compress_gate(x),
// ape [4][128]; every group of 4 the append completes is pooled into `pooled`. A prompt in one call, in chunks or
// one token at a time leaves the same bits.
// keys (a drafted batch, nullptr otherwise): [M][2][128], each row's normed indexer key and its gate, so the tail can
// be rebuilt when the batch's later rows are dropped (dsa_rewind_tail).
void dsa_append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
                const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const gpu::bf16* ape,
                gpu::Stream s, gpu::bf16* keys = nullptr);
// The same with ape stored at 8 bits (w8.cuh): each element read as s[slot] * q in F32.
void dsa_append(const DsaCache& c, int p, int M, const gpu::bf16* kv, const gpu::bf16* kv_a_norm, const gpu::bf16* ik,
                const gpu::bf16* k_norm_w, const gpu::bf16* k_norm_b, const gpu::bf16* gate, const W8& ape,
                gpu::Stream s, gpu::bf16* keys = nullptr);

// Bytes of the tail ([2][4][128] BF16) and of one row of dsa_append's `keys`.
constexpr size_t kDsaTailBytes = size_t(2) * kIndexPool * kIndexKeyDim * 2;
constexpr size_t kDsaKeyRowBytes = size_t(2) * kIndexKeyDim * 2;
// Drops the rows after `pos` of a batch appended at [start, end) (start < pos <= end): latents and pooled keys are
// kept by position (a later append overwrites them; a group is pooled again when it completes again), but the tail
// holds the unfinished group and the batch may have moved it on. It is rebuilt for positions [pos - pos % 4, pos)
// from `before` (the tail as it was before the batch, for positions before start) and `keys` (the batch's rows).
void dsa_rewind_tail(const DsaCache& c, const gpu::bf16* before, const gpu::bf16* keys, int start, int pos,
                     gpu::Stream s);

// The indexer's selection: the tokens each query attends, sel [M][kDsaMaxAttend], ascending token ids, -1 after the
// last. For the query at position p + m: the top 512 complete groups by sum_h (wi_h / sqrt(heads)) relu((qi_h . K_g)
// / sqrt(128)) (ties: the lower group first), expanded into their 4 tokens, then the unfinished group's tokens; while
// at most 512 groups are complete that is every causal token. qi [M][heads][128] = wq_b(q_resid), wi [M][heads] =
// weights_proj(x), both BF16; heads <= 32. Call after dsa_append for the same tokens. Scratch:
// dsa_select_scratch_bytes(p, M).
size_t dsa_select_scratch_bytes(int p, int M);
void dsa_select(const DsaCache& c, int p, int M, const gpu::bf16* qi, const gpu::bf16* wi, int heads, void* scratch,
                int* sel, gpu::Stream s);

// Scratch for dsa_attend: q_abs [M][heads][512] then o_lat [M][heads][512], BF16.
size_t dsa_scratch_bytes(int M, int heads);

// out [M][heads][256] BF16 (o_proj's input) for queries q [M][heads][256] = q_b(q_resid) attending the latents of
// their `sel` rows; kv_b [heads * 512][512] (per head 256 key rows, then 256 value rows); scale 256^-0.5. A row's
// result depends only on its own query and selection, never on M (the decode step and the prompt chunk give the
// same bits). trace (diagnosis only, nullptr in serving): [M][heads][kDsaMaxAttend] BF16, the rounded softmax weights
// p_j the value sum uses, at the row's selection index j < its count (later entries untouched).
void dsa_attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const gpu::bf16* kv_b, int M, int heads,
                void* scratch, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace = nullptr);
// The same with kv_b stored at 8 bits (w8.cuh): element [row][r] read as s[row] * q in F32 inside both sums.
void dsa_attend(const gpu::bf16* q, const DsaCache& c, const int* sel, const W8& kv_b, int M, int heads,
                void* scratch, gpu::bf16* out, gpu::Stream s, gpu::bf16* trace = nullptr);

}  // namespace ragon::kernels::glm53
