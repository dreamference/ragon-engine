// Sparse latent attention over the resident pack. The cache of a layer holds one latent row per token, one pooled
// indexer key per complete group of four tokens, and the keys and gates of the unfinished group. A query attends the
// best `budget` groups plus the unfinished group's tokens; while no more groups are complete, that is every token.
// Rounding points are those of core/glm53/dsa.cuh. Every sum runs in an order fixed by the row alone.
#pragma once
#include "advisor/packed_ops.hpp"

namespace ragon::advisor::packed {
constexpr int kPool = 4;

struct SparseState {
  Bf* latent;  // [context][latent width]
  Bf* pooled;  // [context / 4 + 1][index width]
  Bf* tail;    // [2][4][index width]: keys, then gates, of the unfinished group, slot = position % 4
};

// The indexer key of one token: a LayerNorm in F32 with one rounding. One work item per row.
struct IndexKey {
  const Bf *x, *weight, *bias;
  Bf* out;
  int width;
  PACKED_HD void operator()(int m) const {
    const Bf* row = x + size_t(m) * width;
    float mean = 0, var = 0;
    for (int d = 0; d < width; ++d) mean += real(row[d]);
    mean /= width;
    for (int d = 0; d < width; ++d) var += (real(row[d]) - mean) * (real(row[d]) - mean);
    const float inv = 1.f / sqrtf(var / width + 1e-6f);
    for (int d = 0; d < width; ++d)
      out[size_t(m) * width + d] = bf((real(row[d]) - mean) * inv * real(weight[d]) + real(bias[d]));
  }
};

// Pool the groups that the rows at `start`.. complete. Positions before `start` come from the tail.
struct PoolKeys {
  const Bf *keys, *gates;
  Matrix position;
  SparseState cache;
  int start, width;
  PACKED_HD void operator()(int index) const {
    const int group = start / kPool + index / width, d = index % width;
    float key[kPool], z[kPool], top = -INFINITY, sum = 0, out = 0;
    for (int s = 0; s < kPool; ++s) {
      const int at = group * kPool + s - start;
      const size_t i = size_t(at < 0 ? s : at) * width + d;
      key[s] = real(at < 0 ? cache.tail[i] : keys[i]);
      z[s] = real(at < 0 ? cache.tail[kPool * width + i] : gates[i]) + position.unit(s, d) * position.scale_at(s);
      top = fmaxf(top, z[s]);
    }
    for (int s = 0; s < kPool; ++s) sum += (z[s] = expf(z[s] - top));
    for (int s = 0; s < kPool; ++s) out += rounded(rounded(z[s] / sum) * key[s]);
    cache.pooled[size_t(group) * width + d] = bf(out);
  }
};
// Runs after PoolKeys has read the old tail. One work item per slot and channel.
struct KeepTail {
  const Bf *keys, *gates;
  Bf* tail;
  int start, rows, width;
  PACKED_HD void operator()(int index) const {
    const int end = start + rows, at = end - end % kPool + index / width - start;
    if (at < 0 || at >= rows) return;
    const size_t from = size_t(at) * width + index % width;
    tail[index] = keys[from];
    tail[kPool * width + index] = gates[from];
  }
};

// The score of one complete group for one query. Zero is stored as +0, so ties compare as a stable sort does.
struct GroupScore {
  const Bf *queries, *weights, *pooled;
  float* scores;
  int start, stride, heads, width;
  PACKED_HD void operator()(int index) const {
    const int m = index / stride, g = index % stride;
    if (g >= (start + m + 1) / kPool) return;
    const Bf* key = pooled + size_t(g) * width;
    const float head_scale = 1.f / sqrtf(float(heads)), dot_scale = 1.f / sqrtf(float(width));
    float score = 0;
    for (int h = 0; h < heads; ++h) {
      const Bf* q = queries + (size_t(m) * heads + h) * width;
      float dot = 0;
      for (int d = 0; d < width; ++d) dot += real(q[d]) * real(key[d]);
      score += real(weights[size_t(m) * heads + h]) * head_scale * fmaxf(dot * dot_scale, 0.f);
    }
    scores[index] = score == 0.f ? 0.f : score;
  }
};

// One work item per query: the best `budget` groups (a tie goes to the lower group) in ascending order, found by a
// radix select on the scores' order keys, then the unfinished group's tokens. Entries past the count are untouched.
struct SelectTokens {
  const float* scores;
  int start, stride, budget;
  int* tokens;  // [M][budget * 4 + 3]
  int* counts;  // [M]
  PACKED_HD static uint32_t order(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof u);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
  }
  PACKED_HD void operator()(int m) const {
    const int seen = start + m + 1, groups = seen / kPool;
    const float* row = scores + size_t(m) * stride;
    int* out = tokens + size_t(m) * (budget * kPool + kPool - 1);
    uint32_t threshold = 0;
    int ties = groups;
    if (groups > budget) {
      ties = budget;
      for (int shift = 28; shift >= 0; shift -= 4) {
        int seen_with[16] = {};
        const uint32_t mask = shift == 28 ? 0u : ~0u << (shift + 4);
        for (int g = 0; g < groups; ++g) {
          const uint32_t k = order(row[g]);
          if ((k & mask) == threshold) ++seen_with[(k >> shift) & 15];
        }
        int digit = 15;
        for (; seen_with[digit] < ties; --digit) ties -= seen_with[digit];
        threshold |= uint32_t(digit) << shift;
      }
    }
    int n = 0;
    for (int g = 0; g < groups; ++g) {
      const uint32_t k = groups > budget ? order(row[g]) : 0u;
      if (k < threshold || (k == threshold && ties-- <= 0)) continue;
      for (int s = 0; s < kPool; ++s) out[n++] = g * kPool + s;
    }
    for (int t = groups * kPool; t < seen; ++t) out[n++] = t;
    counts[m] = n;
  }
};

// The query in latent space, through the key half of the head's rows. kv_b holds, per head, `dim` key rows and then
// `dim` value rows.
struct Absorb {
  Matrix kv;
  const Bf* q;  // [M][heads][dim]
  Bf* out;      // [M][heads][latent]
  int heads, dim;
  PACKED_HD void operator()(int index) const {
    const int row = index / kv.columns, r = index % kv.columns, h = row % heads;
    float sum = 0;
    for (int d = 0; d < dim; ++d) sum += real(q[size_t(row) * dim + d]) * kv.unit(h * 2 * dim + d, r);
    out[index] = bf(sum * kv.scale_at(0));
  }
};
struct AttendScore {
  const Bf *q, *latent;
  const int *tokens, *counts;
  float* scores;  // [M][heads][limit]
  int heads, dim, width, limit;
  PACKED_HD void operator()(int index) const {
    const int row = index / limit, j = index % limit, m = row / heads;
    if (j >= counts[m]) return;
    const Bf* c = latent + size_t(tokens[size_t(m) * limit + j]) * width;
    const Bf* a = q + size_t(row) * width;
    float sum = 0;
    for (int r = 0; r < width; ++r) sum += real(a[r]) * real(c[r]);
    scores[index] = sum * (1.f / sqrtf(float(dim)));
  }
};
// The probabilities in place, each rounded to BF16. One work item per query and head.
struct AttendSoftmax {
  const int* counts;
  float* scores;
  int heads, limit;
  PACKED_HD void operator()(int row) const {
    float* s = scores + size_t(row) * limit;
    const int n = counts[row / heads];
    float top = -INFINITY, sum = 0;
    for (int j = 0; j < n; ++j) top = fmaxf(top, s[j]);
    for (int j = 0; j < n; ++j) sum += (s[j] = expf(s[j] - top));
    for (int j = 0; j < n; ++j) s[j] = rounded(s[j] / sum);
  }
};
struct AttendValue {
  const Bf* latent;
  const int *tokens, *counts;
  const float* scores;
  Bf* out;  // [M][heads][latent]
  int heads, width, limit;
  PACKED_HD void operator()(int index) const {
    const int row = index / width, r = index % width, m = row / heads;
    const int* at = tokens + size_t(m) * limit;
    const float* p = scores + size_t(row) * limit;
    float sum = 0;
    for (int j = 0; j < counts[m]; ++j) sum += p[j] * real(latent[size_t(at[j]) * width + r]);
    out[index] = bf(sum);
  }
};
struct Expand {
  Matrix kv;
  const Bf* x;  // [M][heads][latent]
  Bf* out;      // [M][heads][dim]
  int heads, dim;
  PACKED_HD void operator()(int index) const {
    const int row = index / dim, r = (row % heads) * 2 * dim + dim + index % dim;
    float sum = 0;
    for (int k = 0; k < kv.columns; ++k) sum += real(x[size_t(row) * kv.columns + k]) * kv.unit(r, k);
    out[index] = bf(sum * kv.scale_at(r));
  }
};

// The four streams' mean, the last stage's input to its norm and head.
struct StreamMean {
  const Bf* x;
  Bf* out;
  int width;
  PACKED_HD void operator()(int index) const {
    const Bf* row = x + size_t(index / width) * 4 * width + index % width;
    float sum = 0;
    for (int i = 0; i < 4; ++i) sum += real(row[size_t(i) * width]);
    out[index] = bf(sum / 4);
  }
};
}  // namespace ragon::advisor::packed
