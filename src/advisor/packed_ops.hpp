// The same per-output operations execute on a HIP/CUDA work item and in the weight-free host tests.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define PACKED_HD __host__ __device__
#else
#define PACKED_HD
#endif

namespace ragon::advisor::packed {
using Bf = uint16_t;
// The builtin, because HIP has no memcpy for device code.
PACKED_HD inline float real(Bf b) {
  uint32_t bits = uint32_t(b) << 16;
  float f;
  __builtin_memcpy(&f, &bits, sizeof f);
  return f;
}
PACKED_HD inline Bf bf(float f) {
  uint32_t bits;
  __builtin_memcpy(&bits, &f, sizeof bits);
  return Bf((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
PACKED_HD inline float rounded(float x) { return real(bf(x)); }
PACKED_HD inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
PACKED_HD inline float from_bits(uint32_t bits) {
  float f;
  __builtin_memcpy(&f, &bits, sizeof f);
  return f;
}
// 0 0.5 1 1.5 2 3 4 6 and their negatives. Without a table: a GPU would read it from memory for every weight.
PACKED_HD inline float fp4(unsigned x) {
  return from_bits((x & 8u) << 28 | 0x3f000000u) * float(0xc8643210u >> (4 * (x & 7)) & 15u);
}
PACKED_HD inline float fp8(unsigned b) {
  return b < 8 ? float(b) * 0x1p-9f : from_bits(((b >> 3) + 120u) << 23 | (b & 7u) << 20);
}
// Nearest even with saturation, including the subnormal range of the unsigned E4M3 block scale.
PACKED_HD inline unsigned encode8(float x) {
  unsigned lo = 0, hi = 126;
  while (lo < hi) {
    unsigned mid = (lo + hi) / 2;
    if (fp8(mid) < x)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (!lo) return 0;
  float d = x - fp8(lo - 1), u = fp8(lo) - x;
  return d < u || (d == u && (lo & 1)) ? lo - 1 : lo;
}
PACKED_HD inline unsigned encode4(float x) {
  const float v = fabsf(x);
  unsigned best = 0;
  for (unsigned i = 1; i < 8; ++i) {
    float a = fabsf(v - fp4(best)), b = fabsf(v - fp4(i));
    if (b < a || (a == b && !(i & 1))) best = i;
  }
  return best | (x < 0 ? 8u : 0u);
}

struct Matrix {
  const uint8_t* values;
  const uint8_t* blocks;  // null + tiled means a 9-byte expert tile, null otherwise means I8
  const float* scale;
  int columns;
  bool tiled;
  PACKED_HD float unit(int r, int c) const {
    const size_t i = size_t(r) * columns + c;
    if (!blocks && !tiled) return reinterpret_cast<const int8_t*>(values)[i];
    const unsigned pair = tiled ? values[(i / 16) * 9 + (i % 16) / 2] : values[i / 2];
    const unsigned s = tiled ? values[(i / 16) * 9 + 8] : blocks[i / 16];
    return fp4(pair >> (4 * (i & 1))) * fp8(s);
  }
  // unit() of the 16 columns from c on; c and the matrix's columns are multiples of 16. A GPU lane that fetches its
  // row byte by byte takes 40 to 80 times as long as with one read for 16 weights (measured on a Radeon 8060S).
  PACKED_HD void units(int r, int c, float* out) const {
    const size_t block = (size_t(r) * columns + c) / 16;
    uint32_t words[4];
    if (!blocks && !tiled) {
      __builtin_memcpy(words, values + block * 16, 16);
      for (int j = 0; j < 16; ++j) out[j] = float(int8_t(words[j / 4] >> (8 * (j % 4))));
      return;
    }
    __builtin_memcpy(words, values + block * (tiled ? 9 : 8), 8);
    const float s = fp8(tiled ? values[block * 9 + 8] : blocks[block]);
    for (int j = 0; j < 16; ++j) out[j] = fp4(words[j / 8] >> (4 * (j % 8)) & 15u) * s;
  }
  PACKED_HD float scale_at(int r) const { return scale[blocks || tiled ? 0 : r]; }
};

struct Linear {
  Matrix w;
  const Bf* x;
  Bf* y;
  float* floats;
  int rows_per_input = 0;
  PACKED_HD void operator()(int index) const {
    int r = rows_per_input ? index % rows_per_input : index;
    const Bf* input = x + (rows_per_input ? size_t(index / rows_per_input) * w.columns : 0);
    float sum = 0;
    const int whole = w.columns % 16 ? 0 : w.columns;
    for (int k = 0; k < whole; k += 16) {
      float weights[16];
      Bf values[16];
      w.units(r, k, weights);
      __builtin_memcpy(values, input + k, sizeof values);
      for (int j = 0; j < 16; ++j) sum += real(values[j]) * weights[j];
    }
    for (int k = whole; k < w.columns; ++k) sum += real(input[k]) * w.unit(r, k);
    float v = sum * w.scale_at(r);
    if (floats)
      floats[index] = v;
    else
      y[index] = bf(v);
  }
};

struct CopyRow {
  const Bf* src;
  Bf* dst;
  PACKED_HD void operator()(int i) const { dst[i] = src[i]; }
};
struct CopyBytes {
  const uint8_t* src;
  uint8_t* dst;
  PACKED_HD void operator()(int i) const { dst[i] = src[i]; }
};
struct Fill {
  int* out;
  int value;
  PACKED_HD void operator()(int i) const { out[i] = value; }
};
struct Lookup {
  Matrix w;
  int row;
  Bf* output;
  int streams;
  PACKED_HD void operator()(int c) const {
    Bf v = bf(w.unit(row, c) * w.scale_at(row));
    for (int s = 0; s < streams; ++s) output[s * w.columns + c] = v;
  }
};

// One work item per row. The row's arithmetic is the same in a prompt chunk and in a decode step.
// The sum is F64: 16,384 squares added one by one in F32 end up to 6e-6 off, enough to move BF16 roundings.
struct Norm {
  const Bf* input;
  const Bf* weight;
  Bf* out;
  int size;
  float* inverse;
  PACKED_HD void operator()(int m) const {
    const Bf* row = input + size_t(m) * size;
    double sum = 0;
    for (int d = 0; d < size; ++d) sum += real(row[d]) * real(row[d]);
    const float inv = 1.f / sqrtf(float(sum / size) + 1e-5f);
    if (inverse) inverse[m] = inv;
    if (out)
      for (int d = 0; d < size; ++d) out[size_t(m) * size + d] = bf(rounded(real(row[d]) * inv) * real(weight[d]));
  }
};

// F64 for the same reason as Norm: these 24 sums set the weights of whole streams.
struct HcProject {
  Matrix fn;
  const Bf* x;
  const float* inverse;
  float* f;
  PACKED_HD void operator()(int index) const {
    const int m = index / 24, j = index % 24;
    const Bf* row = x + size_t(m) * fn.columns;
    double sum = 0;
    for (int i = 0; i < fn.columns; ++i) sum += (real(row[i]) * inverse[m]) * fn.unit(j, i);
    f[index] = float(sum) * fn.scale_at(j);
  }
};
struct HcMix {
  const float *gates, *scale, *base;
  float *pres, *posts, *combs;
  PACKED_HD void operator()(int m) const {
    constexpr float eps = 1e-6f;
    const float* f = gates + 24 * m;
    float *pre = pres + 4 * m, *post = posts + 4 * m, *comb = combs + 16 * m;
    for (int i = 0; i < 4; ++i) {
      pre[i] = sigmoid(f[i] * scale[0] + base[i]) + eps;
      post[i] = 2 * sigmoid(f[4 + i] * scale[1] + base[4 + i]);
      float mx = -INFINITY, sum = 0;
      for (int j = 0; j < 4; ++j) {
        int k = 4 * i + j;
        comb[k] = f[8 + k] * scale[2] + base[8 + k];
        mx = fmaxf(mx, comb[k]);
      }
      for (int j = 0; j < 4; ++j) sum += (comb[4 * i + j] = expf(comb[4 * i + j] - mx));
      for (int j = 0; j < 4; ++j) comb[4 * i + j] = comb[4 * i + j] / sum + eps;
    }
    for (int pass = 0; pass < 39; ++pass)
      for (int i = 0; i < 4; ++i) {
        float sum = 0;
        for (int j = 0; j < 4; ++j) sum += comb[(pass & 1) ? 4 * i + j : 4 * j + i];
        for (int j = 0; j < 4; ++j) comb[(pass & 1) ? 4 * i + j : 4 * j + i] /= (sum + eps);
      }
  }
};
struct Collapse {
  const Bf* x;
  const float* pre;
  Bf* out;
  int width;
  PACKED_HD void operator()(int index) const {
    const int m = index / width, d = index % width;
    const Bf* row = x + size_t(m) * 4 * width;
    float v = 0;
    for (int i = 0; i < 4; ++i) v += pre[4 * m + i] * real(row[i * width + d]);
    out[index] = bf(v);
  }
};
struct HcPost {
  Bf* x;
  const Bf* y;
  const float *post, *comb;
  int width;
  PACKED_HD void operator()(int index) const {
    const int m = index / width, d = index % width;
    Bf* row = x + size_t(m) * 4 * width;
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = real(row[i * width + d]);
    for (int j = 0; j < 4; ++j) {
      float v = 0;
      for (int i = 0; i < 4; ++i) v += r[i] * rounded(comb[16 * m + 4 * i + j]);
      row[j * width + d] = bf(rounded(rounded(post[4 * m + j]) * real(y[index])) + rounded(v));
    }
  }
};

struct Conv {
  Bf* x;
  float* history;
  const float* weights;
  int channels, rows;
  PACKED_HD void operator()(int c) const {
    for (int t = 0; t < rows; ++t) {
      Bf& at = x[size_t(t) * channels + c];
      const float v = real(at);
      float sum = 0;
      for (int i = 0; i < 3; ++i) sum += history[i * channels + c] * weights[c * 4 + i];
      sum += v * weights[c * 4 + 3];
      for (int i = 0; i < 2; ++i) history[i * channels + c] = history[(i + 1) * channels + c];
      history[2 * channels + c] = v;
      at = bf(sum * sigmoid(sum));
    }
  }
};
struct KdaNorm {
  const Bf *q, *k;
  float *qn, *kn;
  int dim;
  PACKED_HD void operator()(int h) const {
    float a = 0, b = 0;
    for (int i = h * dim; i < (h + 1) * dim; ++i) {
      a += real(q[i]) * real(q[i]);
      b += real(k[i]) * real(k[i]);
    }
    qn[h] = 1.f / sqrtf(a + 1e-6f) / sqrtf(float(dim));
    kn[h] = 1.f / sqrtf(b + 1e-6f);
  }
};
// One work item per state column. It walks the chunk's tokens in order, so the state is always one token behind.
struct KdaUpdate {
  const Bf *q, *k, *v, *f, *b;
  const float *dt, *alog, *qn, *kn;
  float* state;
  Bf* output;
  int dim, heads, rows;
  PACKED_HD void operator()(int c) const {
    const size_t channels = size_t(heads) * dim;
    for (int t = 0; t < rows; ++t) {
      const size_t at = t * channels;
      KdaUpdate{q + at, k + at, v + at, f + at, b + size_t(t) * heads, dt, alog, qn + size_t(t) * heads,
                kn + size_t(t) * heads, state, output + at, dim, heads, 1}
          .step(c);
    }
  }
  PACKED_HD void step(int c) const {
    int h = c / dim;
    float kv = 0;
    float* column = state + size_t(h) * dim * dim + c % dim;
    for (int i = 0; i < dim; ++i) {
      int channel = h * dim + i;
      float decay = expf(-5.f * sigmoid(expf(alog[h]) * (real(f[channel]) + dt[channel])));
      column[i * dim] *= decay;
      kv += column[i * dim] * (real(k[channel]) * kn[h]);
    }
    float delta = (real(v[c]) - kv) * rounded(sigmoid(real(b[h]))), out = 0;
    for (int i = 0; i < dim; ++i) {
      int channel = h * dim + i;
      column[i * dim] += (real(k[channel]) * kn[h]) * delta;
      out += column[i * dim] * (real(q[channel]) * qn[h]);
    }
    output[c] = bf(out);
  }
};
struct KdaGate {
  Bf* x;
  const Bf *gate, *weight;  // the norm weight is shared by every head and row
  int dim;
  PACKED_HD void operator()(int h) const {
    float sum = 0;
    for (int c = h * dim; c < (h + 1) * dim; ++c) sum += real(x[c]) * real(x[c]);
    float inv = 1.f / sqrtf(sum / dim + 1e-5f);
    for (int j = 0; j < dim; ++j) {
      int c = h * dim + j;
      x[c] = bf(real(weight[j]) * (real(x[c]) * inv) * sigmoid(real(gate[c])));
    }
  }
};

// W4A4 uses the checkpoint's activation scale. Converted attention weights take BF16 activations.
// The value scale is 1 / (block * (1 / (1 / input))), the checkpoint's own order: for an input scale that is not a
// power of two, 1 / (block * input) picks another code for some values near a rounding boundary.
struct Quantize {
  const Bf* x;
  float input;
  uint8_t* tiles;
  PACKED_HD void operator()(int block) const {
    const Bf* row = x + size_t(16) * block;
    float peak = 0;
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(real(row[i])));
    auto* out = tiles + size_t(9) * block;
    const float gain = 1.f / input;
    out[8] = encode8((peak * (1.f / 6.f)) * gain);
    const float scale = fp8(out[8]) * (1.f / gain);
    const float inv = scale ? 1.f / scale : 0;
    for (int i = 0; i < 8; ++i) out[i] = encode4(real(row[i * 2]) * inv) | (encode4(real(row[i * 2 + 1]) * inv) << 4);
  }
};
struct SwiGlu {
  Bf* gate;
  const Bf* up;
  PACKED_HD void operator()(int i) const {
    const double g = fminf(real(gate[i]), 10.f);
    const float u = fminf(fmaxf(real(up[i]), -10.f), 10.f);
    gate[i] = bf(rounded(float(g / (1. + exp(-g)))) * u);
  }
};
}  // namespace ragon::advisor::packed
