// The argument structs of kernels.metal as the host writes them (field for field the kernels' structs), and the
// host side of a tree verify's descriptor. Shared by the model and the kernel tests.
#pragma once
#include <cstdint>

#include "core/tree.hpp"

namespace ragon::metal {

struct GemvArgs {
  uint32_t N, K, ldx, ldy, rows;
  float scale;
  uint32_t add;
  float eps;
  uint32_t npart;
};

struct NormArgs {
  uint32_t n, rpt, ldt, ldh, ldo_t, ldo_h;
  float eps;
  uint32_t mode;
  float scale;
  uint32_t half_out, tvalid;
};

struct GdnArgs {
  uint32_t T, Hk, Hv, Dk, Dv, ldc, keep;
};

struct RopeArgs {
  uint32_t heads, ldt, ldh, half_rot, pos0;
};

struct PrefAttnArgs {
  uint32_t T, Tp, H, D, ldq, qh, pos0, kvp;
  float scale;
};

struct AttnArgs {
  uint32_t H, KV, D, ldq, qh, pos0, chunk, nchunks;
  float scale;
};

// kernels.metal's TreeDesc (one tree verify): ancestor masks, depths, parents and the recurrence's walk.
constexpr uint32_t kTreeLeaf = 1u << 8, kTreeWrite = 1u << 9, kTreeReset = 1u << 10;
struct TreeDesc {
  uint32_t anc[16], depth[16];
  int32_t parent[16];
  uint32_t nsteps, step[64];
};
static_assert(kTreeLeaf == uint32_t(kernels::TreeDesc::kLeaf) && kTreeWrite == uint32_t(kernels::TreeDesc::kWrite));

// The descriptor of tree t (core/tree.hpp's walk, each path starting again from the step's state); false when the
// walk is longer than the descriptor's 64 steps (the step then verifies the chain alone).
inline bool tree_desc(const DraftTree& t, TreeDesc& td) {
  kernels::TreeDesc d;
  describe_tree(t, d);
  td.nsteps = 0;
  for (int p = 0; p < d.ngdn; ++p)
    for (int i = 0; i < d.gdn_len[p]; ++i) {
      if (td.nsteps == 64) return false;
      td.step[td.nsteps++] = uint32_t(d.gdn_step[p][i]) | (i == 0 ? kTreeReset : 0u);
    }
  for (int r = 0; r < t.rows(); ++r) {
    td.depth[r] = uint32_t(t.depth[r]);
    td.parent[r] = t.parent[r];
    td.anc[r] = (1u << r) | (r ? td.anc[t.parent[r]] : 0u);
  }
  return true;
}

}  // namespace ragon::metal
