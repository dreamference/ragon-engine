// The latent attention of GLM-5.3-Flash's DSA layers on the GPU's matrix units: the middle of dsa_attend (dsa.cuh).
//
// Rule: one pass over a query row's selected tokens, 64 at a time in the order of the selection. Of each 64: the scores
// s = (q . c) / 16; the largest score so far, by which the sums already held are scaled down when it rises; the weights
// e = exp(s - largest), summed in F32 and rounded to BF16 for the value sum. At the end o = bf16(sum / sum of e). So a
// selected row is loaded once for all heads and for both products, where two passes load it twice.
// A head's result depends on its query and on the row's selection alone: not on the rows beside it, nor on how many
// heads share a block, so a token has the same bits in a prompt piece and when writing. They are not the bits of dsa.cu.
#pragma once
#include "backend/device.hpp"

namespace ragon::kernels::glm53::matrix {

// o_lat [M][heads][512] BF16 for the absorbed queries q_abs [M][heads][512] over latent [capacity][512]; sel
// [M][kDsaMaxAttend] ascending, -1 after the last, at least one each. M > 0, heads > 0 a multiple of 16.
// trace (diagnosis only): [M][heads][kDsaMaxAttend] BF16, the weight of each selected token over their sum.
void attend(const gpu::bf16* q_abs, const gpu::bf16* latent, const int* sel, int M, int heads, gpu::bf16* o_lat,
            gpu::Stream s, gpu::bf16* trace = nullptr);

}  // namespace ragon::kernels::glm53::matrix
