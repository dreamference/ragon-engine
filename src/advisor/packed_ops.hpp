// The same per-output operations execute on a HIP/CUDA work item and in the weight-free host tests.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define PACKED_HD __host__ __device__
#else
#define PACKED_HD
#endif

namespace ragon::advisor::packed {
using Bf = uint16_t;
PACKED_HD inline float real(Bf b) {
  uint32_t bits = uint32_t(b) << 16;
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}
PACKED_HD inline Bf bf(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof bits);
  return Bf((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
PACKED_HD inline float rounded(float x) { return real(bf(x)); }
PACKED_HD inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
PACKED_HD inline float fp4(unsigned x) {
  constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return (x & 8 ? -1.f : 1.f) * mag[x & 7];
}
PACKED_HD inline float fp8(unsigned b) {
  return b < 8 ? ldexpf(float(b), -9) : ldexpf(1.f + float(b & 7) / 8.f, int(b >> 3) - 7);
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
    for (int k = 0; k < w.columns; ++k) sum += real(input[k]) * w.unit(r, k);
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

struct Norm {
  const Bf* input;
  const Bf* weight;
  Bf* out;
  int size;
  float* inverse;
  PACKED_HD void operator()(int) const {
    float sum = 0;
    for (int d = 0; d < size; ++d) sum += real(input[d]) * real(input[d]);
    *inverse = 1.f / sqrtf(sum / size + 1e-5f);
    if (out)
      for (int d = 0; d < size; ++d) out[d] = bf(rounded(real(input[d]) * (*inverse)) * real(weight[d]));
  }
};

struct HcProject {
  Matrix fn;
  const Bf* x;
  const float* inverse;
  float* f;
  PACKED_HD void operator()(int j) const {
    float sum = 0;
    for (int i = 0; i < fn.columns; ++i) sum += (real(x[i]) * (*inverse)) * fn.unit(j, i);
    f[j] = sum * fn.scale_at(j);
  }
};
struct HcMix {
  const float *f, *scale, *base;
  float *pre, *post, *comb;
  PACKED_HD void operator()(int) const {
    constexpr float eps = 1e-6f;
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
  PACKED_HD void operator()(int d) const {
    float v = 0;
    for (int i = 0; i < 4; ++i) v += pre[i] * real(x[i * width + d]);
    out[d] = bf(v);
  }
};
struct HcPost {
  Bf* x;
  const Bf* y;
  const float *post, *comb;
  int width;
  PACKED_HD void operator()(int d) const {
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = real(x[i * width + d]);
    for (int j = 0; j < 4; ++j) {
      float v = 0;
      for (int i = 0; i < 4; ++i) v += r[i] * rounded(comb[4 * i + j]);
      x[j * width + d] = bf(rounded(rounded(post[j]) * real(y[d])) + rounded(v));
    }
  }
};

struct Conv {
  Bf* x;
  float* history;
  const float* weights;
  int channels;
  PACKED_HD void operator()(int c) const {
    const float v = real(x[c]);
    float sum = 0;
    for (int i = 0; i < 3; ++i) sum += history[i * channels + c] * weights[c * 4 + i];
    sum += v * weights[c * 4 + 3];
    for (int i = 0; i < 2; ++i) history[i * channels + c] = history[(i + 1) * channels + c];
    history[2 * channels + c] = v;
    x[c] = bf(sum * sigmoid(sum));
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
struct KdaUpdate {
  const Bf *q, *k, *v, *f, *b;
  const float *dt, *alog, *qn, *kn;
  float* state;
  Bf* output;
  int dim;
  PACKED_HD void operator()(int c) const {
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
  const Bf *gate, *weight;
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
struct Quantize {
  const Bf* x;
  float input;
  uint8_t* tiles;
  PACKED_HD void operator()(int block) const {
    const Bf* row = x + 16 * block;
    float peak = 0;
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(real(row[i])));
    auto* out = tiles + 9 * block;
    out[8] = encode8((peak * (1.f / 6.f)) * (1.f / input));
    float scale = fp8(out[8]) * input;
    float inv = scale ? 1.f / scale : 0;
    for (int i = 0; i < 8; ++i) out[i] = encode4(real(row[i * 2]) * inv) | (encode4(real(row[i * 2 + 1]) * inv) << 4);
  }
};
struct DenseProject {
  Matrix w;
  const uint8_t* x;
  float input;
  Bf* y;
  PACKED_HD void operator()(int r) const {
    float sum = 0;
    for (int k = 0; k < w.columns; ++k) {
      const auto* tile = x + (k / 16) * 9;
      sum += w.unit(r, k) * (fp4(tile[(k % 16) / 2] >> (4 * (k & 1))) * fp8(tile[8]));
    }
    y[r] = bf(sum * (input * w.scale_at(r)));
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
#undef PACKED_HD
