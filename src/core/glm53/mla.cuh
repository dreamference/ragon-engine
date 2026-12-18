// GLM-5.3-Flash DSA layers, dense form (exact while the context is within the indexer's budget plus its open group,
// 2051 tokens): NoPE MLA as upstream's eager attention computes it. q = q_b(norm(q_a x)) [H][dn]; the per-token
// cache is the latent c = norm(kv_a x) [R]; kv_b expands every cached latent to keys [H][dn] and values [H][dv];
// scores q.k * dn^-0.5 and their softmax in F32, P rounded to BF16, out = bf16(P . v), then o_proj: the serving
// kernels' attention (the rented model's, ruling 6) rather than upstream torch's eager BF16 scores
// (tests/glm53/ref_layers.py mla_layer; the norms bf16(w * bf16(norm(x))), checked against upstream).
#pragma once
#include <cstddef>

#include "backend/device.hpp"

namespace ragon::kernels::glm53 {

// q [M][H][dn], kv [pos0 + M][H][dn + dv] (keys then values per head), the M queries at positions pos0.. ->
// out [M][H][dv]. dn == dv == 256; pos0 + M <= 12288.
void mla_dense_attention(const gpu::bf16* q, const gpu::bf16* kv, int M, int pos0, int H, int dn, int dv,
                         gpu::bf16* out, gpu::Stream s);

struct MlaWeights {
  const gpu::bf16 *q_a = nullptr, *q_a_norm = nullptr, *q_b = nullptr;     // [Rq][D], [Rq], [H dn][Rq]
  const gpu::bf16 *kv_a = nullptr, *kv_a_norm = nullptr, *kv_b = nullptr;  // [R][D], [R], [H (dn + dv)][R]
  const gpu::bf16* o = nullptr;                                            // [D][H dv]
  int D = 0, Rq = 0, R = 0, H = 0, dn = 0, dv = 0;
  float eps = 0.f;
};

struct MlaScratch {
  static size_t bytes(int M, int max_context, const MlaWeights& w);
  static MlaScratch carve(void* base, int M, int max_context, const MlaWeights& w);
  gpu::bf16 *qa = nullptr, *qr = nullptr, *q = nullptr, *ca = nullptr, *kv = nullptr, *o = nullptr;
};

// One dense MLA mixer over x [M][D] at positions pos..pos+M-1: appends the M latents to `latent` [max][R] (rows
// pos..) and writes y [M][D].
void mla_dense_layer(const gpu::bf16* x, int M, int pos, const MlaWeights& w, gpu::bf16* latent, const MlaScratch& t,
                     gpu::bf16* y, gpu::Stream s);

}  // namespace ragon::kernels::glm53
