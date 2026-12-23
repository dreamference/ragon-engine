// Routed experts over the resident pack: the router's choice, the pairs in expert order, and the W4A4 projections.
// A pair is (token, slot): pair = token * chosen + slot, with a token's slots in ascending expert order. A dense MLP
// is a group of one expert with one pair per token.
#pragma once
#include "advisor/packed_ops.hpp"

namespace ragon::advisor::packed {
// One work item per token. A tie goes to the lower expert, as a stable descending sort gives. The scores are kept, so that
// a check can compare them. e^-x is taken in double and rounded once, because every backend's expf rounds differently: so
// a score has one right value, except where e^-x lies within double's own error of the middle of two F32 values.
struct Route {
  const float *logits, *bias;
  int experts, chosen;
  int* picks;      // [M][chosen], ascending
  float* weights;  // [M][chosen], score / sum of the chosen scores * 2.5
  float* scores;   // [M][experts], without the bias
  PACKED_HD void operator()(int m) const {
    float* const score = scores + size_t(m) * experts;
    for (int e = 0; e < experts; ++e) score[e] = 1.f / (1.f + float(exp(-double(logits[size_t(m) * experts + e]))));
    int* out = picks + size_t(m) * chosen;
    for (int n = 0; n < chosen; ++n) {
      int best = -1;
      float top = 0;
      for (int e = 0; e < experts; ++e) {
        bool taken = false;
        for (int i = 0; i < n; ++i) taken = taken || out[i] == e;
        const float v = score[e] + bias[e];
        if (!taken && (best < 0 || v > top)) best = e, top = v;
      }
      int at = n;
      for (; at > 0 && out[at - 1] > best; --at) out[at] = out[at - 1];
      out[at] = best;
    }
    float sum = 0;
    for (int i = 0; i < chosen; ++i) sum += score[out[i]];
    for (int i = 0; i < chosen; ++i) weights[size_t(m) * chosen + i] = score[out[i]] / (sum + 1e-20f) * 2.5f;
  }
};

// Place each pair behind every pair of a lower expert, so that neighbouring work items read the same weights.
struct GroupPairs {
  const int* picks;
  int pairs;
  int* order;
  PACKED_HD void operator()(int p) const {
    int rank = 0;
    for (int q = 0; q < pairs; ++q) rank += picks[q] < picks[p] || (picks[q] == picks[p] && q < p);
    order[rank] = p;
  }
};

// One work item per output. Sixteen rows of one pair, then the same rows of the next pair in expert order.
struct ExpertProject {
  const uint64_t* blocks;  // device address of each expert's gate | up | down tiles
  const float* scales;     // [experts][3]
  const int *picks, *order;
  const uint8_t* x;  // activation tiles, one row per token (gate, up) or per pair (down)
  Bf* y;             // [pairs][rows]
  size_t skip;       // bytes of the projections before this one
  float input;
  int projection, pairs, rows, columns, slots;  // slots: pairs that share one activation row
  PACKED_HD void operator()(int index) const {
    const int span = 16 * pairs, pair = order[index % span / 16], r = index / span * 16 + index % 16;
    const int e = picks[pair];
    const Matrix w{reinterpret_cast<const uint8_t*>(blocks[e]) + skip, nullptr, scales + 3 * e + projection, columns,
                   true};
    const uint8_t* row = x + size_t(pair / slots) * (columns / 16) * 9;
    float sum = 0;
    for (int k = 0; k < columns; ++k) {
      const uint8_t* tile = row + (k / 16) * 9;
      sum += w.unit(r, k) * (fp4(tile[(k % 16) / 2] >> (4 * (k & 1))) * fp8(tile[8]));
    }
    y[size_t(pair) * rows + r] = bf(sum * (input * w.scale_at(r)));
  }
};

// Each weighted row is rounded, then added in BF16 in ascending expert order; the shared expert comes last.
struct Combine {
  const Bf* y;
  const float* weights;
  const Bf* shared;
  Bf* out;
  int width, chosen;
  PACKED_HD void operator()(int index) const {
    const int m = index / width, d = index % width;
    float sum = 0;
    for (int i = 0; i < chosen; ++i) {
      const size_t pair = size_t(m) * chosen + i;
      sum = rounded(sum + rounded(real(y[pair * width + d]) * weights[pair]));
    }
    out[index] = bf(sum + real(shared[index]));
  }
};
}  // namespace ragon::advisor::packed
