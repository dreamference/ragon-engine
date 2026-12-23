// The Metal backend's kernels (METAL spec, first lane): the M=1 decode path and a row-blocked prefill path.
// Activations are f32, the KV cache bfloat, the GDN state f32. Weights are read as the checkpoint ships them:
//   NVFP4  [N][K/2] bytes, two e2m1 codes a byte (low nibble first), one e4m3 scale per 16 values [N][K/16],
//          times a global f32 scale (weight_scale_2);
//   FP8    [N][K] e4m3 bytes times a per-tensor f32 scale;
//   BF16   [N][K]. Small vectors (norm weights, conv taps, A_log, dt_bias) arrive as f32 from the loader.
// e2m1 and e4m3 are decoded in registers by moving their bits into an IEEE half and rescaling once:
//   e4m3 bits s.eeee.mmm -> half bits s.0eeee.mmm0000000, value * 2^8;
//   e2m1 bits s.ee.m     -> half bits s.000ee.m000000000, value * 2^14 (subnormal codes land on half subnormals).
#include <metal_stdlib>
using namespace metal;

constant uint kRows [[function_constant(0)]];  // activation rows per GEMV pass (1 for decode, up to 8 for prefill)
// Decode (kRows 1): the residual-stream rmsnorm folded into the GEMVs around it. The GEMV that adds into the
// residual (kFoldOut) also writes the next norm's input times its weight, xw = h * (1 + w), and per threadgroup
// the sum of h*h over its 8 rows; the GEMVs that read the normed row (kFoldIn) dot with xw and scale by
// rsqrt(mean(h*h) + eps) from those partial sums. No norm pass and no barrier for it between the big GEMVs.
constant bool kFoldIn [[function_constant(1)]];
constant bool kFold = is_function_constant_defined(kFoldIn) && kFoldIn;
constant bool kFoldOutIn [[function_constant(2)]];
constant bool kFoldOut = is_function_constant_defined(kFoldOutIn) && kFoldOutIn;
// The advisor's weights stay where the checkpoint's file puts them, at 8 mod 16: gemv_nvfp4 and gemv_bf16 then load them
// as packed vectors, which need a 4-byte boundary only.
constant bool kPackedIn [[function_constant(3)]];
constant bool kPacked = is_function_constant_defined(kPackedIn) && kPackedIn;

constant float kFp8Unscale = 256.0f;
constant float kFp4Unscale = 16384.0f;

inline float2 fp8x2(uint w) {  // the two low bytes of w, unscaled (times 2^-8)
  uint h = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
  return float2(as_type<half2>(h));
}

inline float2 fp4x2(uint v) {  // the two low nibbles of v, unscaled (times 2^-14)
  uint h = ((v & 0x7u) << 9) | ((v & 0x8u) << 12) | ((v & 0x70u) << 21) | ((v & 0x80u) << 24);
  return float2(as_type<half2>(h));
}

inline float e4m3(uint b) {
  return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)))) * kFp8Unscale;
}

inline float2 bf16x2(uint w) { return float2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u)); }

struct GemvArgs {
  uint N, K;       // y[m][n] for n < N, reduction over K
  uint ldx, ldy;   // row strides of x and y (floats)
  uint rows;       // activation rows in total; threadgroup row y takes rows 8y .. 8y+7 (kRows of them)
  float scale;     // global scale (NVFP4 scale_2, the FP8 per-tensor scale, 1 for BF16)
  uint add;        // 1: y += result (the residual adds)
  float eps;       // kFold: the rmsnorm epsilon
  uint npart;      // kFold: partial sums to add (K / 8)
};

// Fold buffers: kFoldIn reads the partial sums at 6; kFoldOut reads the next norm's weight at 7 and writes xw at 8
// and the partial sums at 9.
#define FOLD_ARGS                                                                                          \
  device const float *fpart [[buffer(6)]], device const float *fnw [[buffer(7)]],                          \
      device float *fxw [[buffer(8)]], device float *fpo [[buffer(9)]]

// The 8 simdgroups of the threadgroup share the partial sums' read (N is a multiple of 8 when kFold is on).
inline void fold_scale(thread float* acc, device const float* part, constant GemvArgs& a, uint lane, uint sg,
                       threadgroup float* tp) {
  if (!kFold) return;
  float ss = 0;
  for (uint i = sg * 32 + lane; i < a.npart; i += 256) ss += part[i];
  ss = simd_sum(ss);
  if (lane == 0) tp[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (uint i = 0; i < 8; ++i) t += tp[i];
  acc[0] *= rsqrt(t / float(a.K) + a.eps);
}

inline void gemv_store(device float* y, constant GemvArgs& a, uint rows, uint n, thread float* acc, float unscale,
                       uint lane, threadgroup float* tp = nullptr, device const float* nw = nullptr,
                       device float* xw = nullptr, device float* po = nullptr, uint sg = 0, uint tgx = 0) {
  for (uint m = 0; m < kRows; ++m) {
    if (m >= rows) break;
    const float r = simd_sum(acc[m]) * a.scale * unscale;
    if (lane == 0) {
      device float* p = y + (ulong)m * a.ldy + n;
      const float v = a.add ? *p + r : r;
      *p = v;
      if (kFoldOut) {
        xw[n] = v * (1.0f + nw[n]);
        tp[sg] = v * v;
      }
    }
  }
  if (kFoldOut) {  // N is a multiple of 8 here: every simdgroup of the threadgroup has a row
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
      float t = 0;
      for (uint i = 0; i < 8; ++i) t += tp[i];
      po[tgx] = t;
    }
  }
}

// One simdgroup per output row n, 8 rows a threadgroup; each lane takes 16 weight bytes (32 values) a step.
kernel void gemv_nvfp4(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
                       device const uchar* sc [[buffer(2)]], device float* y [[buffer(3)]],
                       constant GemvArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], FOLD_ARGS) {
  threadgroup float ftp[8];
  const uint n = tg.x * 8 + sg;
  if (n >= a.N) return;
  const uint rows = min(kRows, a.rows - tg.y * 8);
  x += (ulong)tg.y * 8 * a.ldx;
  y += (ulong)tg.y * 8 * a.ldy;
  device const uint4* wr = (device const uint4*)(w + (ulong)n * (a.K / 2));
  device const packed_uint4* wp = (device const packed_uint4*)(w + (ulong)n * (a.K / 2));
  device const ushort* sr = (device const ushort*)(sc + (ulong)n * (a.K / 16));
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint steps = a.K / 32;
  for (uint s = lane; s < steps; s += 32) {
    const uint4 q = kPacked ? uint4(wp[s]) : wr[s];
    const uint sv = sr[s];
    const float s0 = e4m3(sv & 0xFFu), s1 = e4m3(sv >> 8);
    float2 v[16];  // v[k] = values 2k, 2k+1 of the 32
    for (uint i = 0; i < 4; ++i)
      for (uint j = 0; j < 4; ++j) v[i * 4 + j] = fp4x2(q[i] >> (8 * j));
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = (device const float4*)(x + (ulong)m * a.ldx + s * 32);
      float b0 = 0, b1 = 0;
      for (uint i = 0; i < 4; ++i) {
        const float4 xa = xr[i];
        b0 += dot(v[2 * i], xa.xy) + dot(v[2 * i + 1], xa.zw);
        const float4 xb = xr[i + 4];
        b1 += dot(v[8 + 2 * i], xb.xy) + dot(v[8 + 2 * i + 1], xb.zw);
      }
      acc[m] += s0 * b0 + s1 * b1;
    }
  }
  fold_scale(acc, fpart, a, lane, sg, ftp);
  gemv_store(y, a, rows, n, acc, kFp4Unscale, lane, ftp, fnw, fxw, fpo, sg, tg.x);
}

// FP8 rows: each lane takes 16 weight bytes (16 values) a step.
kernel void gemv_fp8(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
                     device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], FOLD_ARGS) {
  threadgroup float ftp[8];
  const uint n = tg.x * 8 + sg;
  if (n >= a.N) return;
  const uint rows = min(kRows, a.rows - tg.y * 8);
  x += (ulong)tg.y * 8 * a.ldx;
  y += (ulong)tg.y * 8 * a.ldy;
  device const uint4* wr = (device const uint4*)(w + (ulong)n * a.K);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint steps = a.K / 16;
  for (uint s = lane; s < steps; s += 32) {
    const uint4 q = wr[s];
    float2 v[8];
    for (uint i = 0; i < 4; ++i) {
      v[2 * i] = fp8x2(q[i]);
      v[2 * i + 1] = fp8x2(q[i] >> 16);
    }
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = (device const float4*)(x + (ulong)m * a.ldx + s * 16);
      float b = 0;
      for (uint i = 0; i < 4; ++i) {
        const float4 xa = xr[i];
        b += dot(v[2 * i], xa.xy) + dot(v[2 * i + 1], xa.zw);
      }
      acc[m] += b;
    }
  }
  fold_scale(acc, fpart, a, lane, sg, ftp);
  gemv_store(y, a, rows, n, acc, kFp8Unscale, lane, ftp, fnw, fxw, fpo, sg, tg.x);
}

// ---- Q4: the Mac-native 4-bit projection format, the default (affine, groups of 64) -------------------
// Built at load time from an FP8 projection (q4_quant). Layout per row n:
//   w  [N][K/2] bytes: each 32-bit word holds 8 values; value 2j sits in nibble j, value 2j+1 in nibble j+4, so
//      (word >> 4j) & 0x000F000F gives the pair (2j, 2j+1) as the low bits of two halves;
//   sb [N][K/64] half2 (scale, bias) in raw e4m3 units: value = scale * q + bias; the per-tensor FP8 scale stays
//      in GemvArgs.scale / mm_store.
// A nibble n becomes a half via the bits 0x6400 | n = 1024 + n, minus 1024 (exact).
inline half2 q4x2(uint w, uint j) { return as_type<half2>(0x64006400u | ((w >> (4 * j)) & 0x000F000Fu)) - half2(1024.0h); }

// One simdgroup per output row n, 8 rows a threadgroup; each lane takes 16 weight bytes (32 values, half a group)
// a step: acc += scale * sum(q x) + bias * sum(x).
kernel void gemv_q4(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
                    device const uchar* sb [[buffer(2)]], device float* y [[buffer(3)]],
                    constant GemvArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], FOLD_ARGS) {
  threadgroup float ftp[8];
  const uint n = tg.x * 8 + sg;
  if (n >= a.N) return;
  const uint rows = min(kRows, a.rows - tg.y * 8);
  x += (ulong)tg.y * 8 * a.ldx;
  y += (ulong)tg.y * 8 * a.ldy;
  device const uint4* wr = (device const uint4*)(w + (ulong)n * (a.K / 2));
  device const half2* sr = (device const half2*)(sb + (ulong)n * (a.K / 64) * 4);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint steps = a.K / 32;
  for (uint s = lane; s < steps; s += 32) {
    const uint4 q = wr[s];
    const float2 cb = float2(sr[s >> 1]);
    half2 v[16];  // v[4i + j] = values 8i + 2j, 8i + 2j + 1 of the 32
    for (uint i = 0; i < 4; ++i)
      for (uint j = 0; j < 4; ++j) v[i * 4 + j] = q4x2(q[i], j);
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = (device const float4*)(x + (ulong)m * a.ldx + s * 32);
      float b = 0, sx = 0;
      for (uint i = 0; i < 8; ++i) {
        const float4 xa = xr[i];
        b += dot(float2(v[2 * i]), xa.xy) + dot(float2(v[2 * i + 1]), xa.zw);
        sx += (xa.x + xa.y) + (xa.z + xa.w);
      }
      acc[m] += cb.x * b + cb.y * sx;
    }
  }
  fold_scale(acc, fpart, a, lane, sg, ftp);
  gemv_store(y, a, rows, n, acc, 1.0f, lane, ftp, fnw, fxw, fpo, sg, tg.x);
}

// Q4 [N][K] -> half [N][K] (raw units, without the per-tensor scale): one thread per 32 values.
kernel void dq_q4(device const uchar* w [[buffer(0)]], device const uchar* sb [[buffer(1)]],
                  device half* out [[buffer(2)]], constant uint& n32 [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
  if (i >= n32) return;
  const uint4 q = ((device const uint4*)w)[i];
  const float2 cb = float2(((device const half2*)sb)[i >> 1]);
  device half2* o = (device half2*)(out + (ulong)i * 32);
  for (uint k = 0; k < 4; ++k)
    for (uint j = 0; j < 4; ++j) o[k * 4 + j] = half2(float2(q4x2(q[k], j)) * cb.x + cb.y);
}

// FP8 [N][K] -> Q4: one thread per group of 64 values. Searches a shrunken [min, max] range for the least squared
// error, refines (scale, bias) by least squares on the chosen codes, and quantizes with the half-rounded pair.
kernel void q4_quant(device const uchar* src [[buffer(0)]], device uchar* w [[buffer(1)]],
                     device half2* sb [[buffer(2)]], constant uint& ngroups [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= ngroups) return;
  device const uint4* sr = (device const uint4*)(src + (ulong)i * 64);
  float v[64];
  for (uint k = 0; k < 4; ++k) {
    const uint4 q = sr[k];
    for (uint t = 0; t < 4; ++t) {
      const float2 a = fp8x2(q[t]) * kFp8Unscale, b = fp8x2(q[t] >> 16) * kFp8Unscale;
      v[k * 16 + t * 4 + 0] = a.x;
      v[k * 16 + t * 4 + 1] = a.y;
      v[k * 16 + t * 4 + 2] = b.x;
      v[k * 16 + t * 4 + 3] = b.y;
    }
  }
  float mn = v[0], mx = v[0];
  for (uint k = 1; k < 64; ++k) {
    mn = min(mn, v[k]);
    mx = max(mx, v[k]);
  }
  float bs = 1.0f, bb = mn, be = INFINITY;
  if (mx > mn) {
    for (uint f = 0; f < 16; ++f) {
      const float sh = 1.0f - 0.0125f * f;
      const float lo = mn * sh, sc = (mx * sh - lo) / 15.0f;
      if (!(sc > 0)) continue;
      // candidate: the shrunken range, then one least-squares refinement on its codes
      for (uint r = 0; r < 2; ++r) {
        float s = sc, b = lo;
        if (r == 1) {
          float Sq = 0, Sqq = 0, Sv = 0, Sqv = 0;
          for (uint k = 0; k < 64; ++k) {
            const float q = clamp(rint((v[k] - lo) / sc), 0.0f, 15.0f);
            Sq += q;
            Sqq += q * q;
            Sv += v[k];
            Sqv += q * v[k];
          }
          const float det = 64.0f * Sqq - Sq * Sq;
          if (!(det > 0)) continue;
          s = (64.0f * Sqv - Sq * Sv) / det;
          b = (Sv - s * Sq) / 64.0f;
          if (!(s > 0)) continue;
        }
        s = float(half(s));
        b = float(half(b));
        if (!(s > 0)) continue;
        float e = 0;
        for (uint k = 0; k < 64; ++k) {
          const float q = clamp(rint((v[k] - b) / s), 0.0f, 15.0f);
          const float d = q * s + b - v[k];
          e += d * d;
        }
        if (e < be) {
          be = e;
          bs = s;
          bb = b;
        }
      }
    }
  }
  if (!(be < INFINITY)) {  // constant group (or no valid candidate): every code 0, bias = the value
    bs = 1.0f;
    bb = float(half(mn));
  }
  sb[i] = half2(half(bs), half(bb));
  device uint* wo = (device uint*)(w + (ulong)i * 32);
  for (uint word = 0; word < 8; ++word) {
    uint o = 0;
    for (uint j = 0; j < 4; ++j) {
      const uint q0 = uint(clamp(rint((v[word * 8 + 2 * j] - bb) / bs), 0.0f, 15.0f));
      const uint q1 = uint(clamp(rint((v[word * 8 + 2 * j + 1] - bb) / bs), 0.0f, 15.0f));
      o |= (q0 << (4 * j)) | (q1 << (16 + 4 * j));
    }
    wo[word] = o;
  }
}

// BF16 rows: each lane takes 16 bytes (8 values) a step.
kernel void gemv_bf16(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
                      device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], FOLD_ARGS) {
  threadgroup float ftp[8];
  const uint n = tg.x * 8 + sg;
  if (n >= a.N) return;
  const uint rows = min(kRows, a.rows - tg.y * 8);
  x += (ulong)tg.y * 8 * a.ldx;
  y += (ulong)tg.y * 8 * a.ldy;
  device const uint4* wr = (device const uint4*)(w + (ulong)n * a.K * 2);
  device const packed_uint4* wp = (device const packed_uint4*)(w + (ulong)n * a.K * 2);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint steps = a.K / 8;
  for (uint s = lane; s < steps; s += 32) {
    const uint4 q = kPacked ? uint4(wp[s]) : wr[s];
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = (device const float4*)(x + (ulong)m * a.ldx + s * 8);
      const float4 xa = xr[0], xb = xr[1];
      acc[m] += dot(bf16x2(q[0]), xa.xy) + dot(bf16x2(q[1]), xa.zw) + dot(bf16x2(q[2]), xb.xy) +
                dot(bf16x2(q[3]), xb.zw);
    }
  }
  fold_scale(acc, fpart, a, lane, sg, ftp);
  gemv_store(y, a, rows, n, acc, 1.0f, lane, ftp, fnw, fxw, fpo, sg, tg.x);
}

// ---- embedding, norms, elementwise ----------------------------------------------------------------

kernel void embed_bf16(device const uint* ids [[buffer(0)]], device const ushort* emb [[buffer(1)]],
                       device float* h [[buffer(2)]], constant uint& dim [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= dim) return;
  const ulong row = ids[gid.y];
  h[(ulong)gid.y * dim + gid.x] = as_type<float>(uint(emb[row * dim + gid.x]) << 16);
}

struct NormArgs {
  uint n;          // row length
  uint rpt;        // rows a token (heads)
  uint ldt, ldh;   // token stride and head stride of x (and z)
  uint ldo_t, ldo_h;
  float eps;
  uint mode;       // 0: x*rms*(1+w); 1: x*rms*w*silu(z); 2: x/|x| * scale (no weight); 3: x*rms*w
  float scale;
  uint half_out;   // 1: also write half(out) to oh at the same offset (the next matmul's A, see x_half)
  uint tvalid;     // with half_out: rows of tokens >= tvalid (the pad to 64) only zero oh
};

// One threadgroup (256 threads) a row; x and out may alias (in place).
kernel void rmsnorm_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* z [[buffer(2)]], device float* out [[buffer(3)]],
                         constant NormArgs& a [[buffer(4)]], device half* oh [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const ulong xo = (ulong)(row / a.rpt) * a.ldt + (ulong)(row % a.rpt) * a.ldh;
  const ulong oo = (ulong)(row / a.rpt) * a.ldo_t + (ulong)(row % a.rpt) * a.ldo_h;
  if (a.half_out && row / a.rpt >= a.tvalid) {
    for (uint i = tid; i < a.n; i += 256) oh[oo + i] = half(0);
    return;
  }
  float ss = 0;
  for (uint i = tid; i < a.n; i += 256) {
    const float v = x[xo + i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  float r;
  if (a.mode == 2) r = a.scale * rsqrt(tot + a.eps);
  else r = rsqrt(tot / float(a.n) + a.eps);
  for (uint i = tid; i < a.n; i += 256) {
    float v = x[xo + i] * r;
    if (a.mode != 2) {
      const float wv = w[i];
      if (a.mode == 0) v *= 1.0f + wv;
      else v *= wv;
      if (a.mode == 1) {
        const float zv = z[xo + i];
        v *= zv / (1.0f + exp(-zv));
      }
    }
    out[oo + i] = v;
    if (a.half_out) oh[oo + i] = half(clamp(v, -65504.0f, 65504.0f));
  }
}

kernel void silu_mul(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const float v = g[i];
  out[i] = v / (1.0f + exp(-v)) * u[i];
}

// o[t][h*D + d] *= sigmoid(qg[t][h*2D + D + d]) (the attention output gate)
kernel void sigmoid_gate(device float* o [[buffer(0)]], device const float* qg [[buffer(1)]],
                         constant uint3& hd [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint H = hd.x, D = hd.y;
  if (gid.x >= H * D) return;
  const uint h = gid.x / D, d = gid.x % D;
  const float g = qg[(ulong)gid.y * H * 2 * D + h * 2 * D + D + d];
  o[(ulong)gid.y * H * D + gid.x] *= 1.0f / (1.0f + exp(-g));
}

// ---- attention ----------------------------------------------------------------------------------

struct RopeArgs {
  uint heads, ldt, ldh;  // rows a token, token stride, head stride (floats)
  uint half_rot;         // rotated pairs (i, i + half_rot), i < half_rot
  uint pos0;             // position of the first token
};

// The verify rows as a tree (Model::speculate; the CUDA design in core/tree.hpp): row m of a step sits at position
// pos0 + depth[m], its key and value at cache slot pos0 + m, and every ancestor of a row has a lower index. The host
// writes one TreeDesc a step; a chain is the tree whose rows are their own depths.
constant constexpr uint kTreeLeaf = 1u << 8, kTreeWrite = 1u << 9, kTreeReset = 1u << 10;
struct TreeDesc {
  uint anc[16];     // row m: bit j set when row j is m or one of its ancestors
  uint depth[16];
  int parent[16];   // -1 for the anchor (row 0)
  uint nsteps;      // the recurrence's walk: row | kTreeLeaf (computed from the state, not advancing it) |
  uint step[64];    // kTreeWrite (writes the row's output) | kTreeReset (starts again from the step's state)
};

// x[.. + i], x[.. + i + half] rotated by the host's cos/sin table [pos][half_rot]. TREE: row t at pos0 + depth[t].
template <bool TREE>
kernel void rope_rows(device float* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                      device const float* sn [[buffer(2)]], constant RopeArgs& a [[buffer(3)]],
                      device const TreeDesc& tr [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  if (i >= a.half_rot) return;
  const uint t = gid.y / a.heads, h = gid.y % a.heads;
  device float* p = x + (ulong)t * a.ldt + (ulong)h * a.ldh;
  const ulong ti = (ulong)(a.pos0 + (TREE ? tr.depth[t] : t)) * a.half_rot + i;
  const float c = cs[ti], s = sn[ti];
  const float x1 = p[i], x2 = p[i + a.half_rot];
  p[i] = x1 * c - x2 * s;
  p[i + a.half_rot] = x2 * c + x1 * s;
}
template [[host_name("rope_rows")]] kernel void rope_rows<false>(device float*, device const float*, device const float*,
                                                                 constant RopeArgs&, device const TreeDesc&, uint2);
template [[host_name("rope_rows_tree")]] kernel void rope_rows<true>(device float*, device const float*,
                                                                     device const float*, constant RopeArgs&,
                                                                     device const TreeDesc&, uint2);

// Rows path[d] -> d for d < n (path[0] = 0) of a [rows][ld] array, in place: the accepted path of a tree verify
// moved to its depths before the commit. One thread a column, depths in order: path[d] >= d grows with d, so a row
// is read before any write reaches it.
template <typename T>
kernel void gather_rows(device T* x [[buffer(0)]], constant uint4& a [[buffer(1)]],  // a: cols, n, ld
                        constant uint* path [[buffer(2)]], uint c [[thread_position_in_grid]]) {
  if (c >= a.x) return;
  for (uint d = 1; d < a.y; ++d)
    if (path[d] != d) x[(ulong)d * a.z + c] = x[(ulong)path[d] * a.z + c];
}
template [[host_name("gather_rows_f32")]] kernel void gather_rows<float>(device float*, constant uint4&, constant uint*, uint);
template [[host_name("gather_rows_bf16")]] kernel void gather_rows<bfloat>(device bfloat*, constant uint4&, constant uint*, uint);

// k, v rows [T][KV*D] f32 -> the layer's cache [pos][KV*D] bfloat
kernel void kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                     device bfloat* kc [[buffer(2)]], device bfloat* vc [[buffer(3)]],
                     constant uint2& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint width = a.x, pos0 = a.y;
  if (gid.x >= width) return;
  const ulong src = (ulong)gid.y * width + gid.x, dst = (ulong)(pos0 + gid.y) * width + gid.x;
  kc[dst] = bfloat(k[src]);
  vc[dst] = bfloat(v[src]);
}

struct AttnArgs {
  uint H, KV, D;     // query heads, kv heads, head dim (D == 256: 8 dims a lane)
  uint ldq;          // token stride of q (floats); q head h at h * qh
  uint qh;           // head stride of q
  uint pos0;         // position of the first query row; row t sees keys 0 .. pos0 + t
  uint chunk;        // keys a threadgroup
  uint nchunks;
  float scale;
};

// Partial softmax-attention over one key chunk: grid (nchunks, H, T), 256 threads; part = [T][H][nchunks] x (m, l, D).
kernel void attn_partial(device const float* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                         device const bfloat* vc [[buffer(2)]], device float* part [[buffer(3)]],
                         constant AttnArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint c = tg.x, h = tg.y, t = tg.z;
  const uint kvh = h / (a.H / a.KV);
  const uint last = a.pos0 + t;  // inclusive
  const uint j0 = c * a.chunk;
  const uint j1 = min(j0 + a.chunk, last + 1);
  device const float* qr = q + (ulong)t * a.ldq + (ulong)h * a.qh + lane * 8;
  float qv[8];
  for (uint i = 0; i < 8; ++i) qv[i] = qr[i] * a.scale;
  float m = -INFINITY, l = 0, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint W = a.KV * a.D;
  for (uint j = j0 + sg; j < j1; j += 8) {
    device const bfloat* kr = kc + (ulong)j * W + kvh * a.D + lane * 8;
    float s = 0;
    for (uint i = 0; i < 8; ++i) s += qv[i] * float(kr[i]);
    s = simd_sum(s);
    const float mn = max(m, s);
    const float corr = exp(m - mn), p = exp(s - mn);
    device const bfloat* vr = vc + (ulong)j * W + kvh * a.D + lane * 8;
    for (uint i = 0; i < 8; ++i) acc[i] = acc[i] * corr + p * float(vr[i]);
    l = l * corr + p;
    m = mn;
  }
  threadgroup float tm[8], tl[8];
  threadgroup float tacc[8][256];
  if (lane == 0) {
    tm[sg] = m;
    tl[sg] = l;
  }
  for (uint i = 0; i < 8; ++i) tacc[sg][lane * 8 + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint d = sg * 32 + lane;  // 256 threads, one output dim each
  float M = -INFINITY;
  for (uint g = 0; g < 8; ++g) M = max(M, tm[g]);
  float L = 0, A = 0;
  if (M > -INFINITY) {
    for (uint g = 0; g < 8; ++g) {
      const float f = tm[g] > -INFINITY ? exp(tm[g] - M) : 0.0f;
      L += tl[g] * f;
      A += tacc[g][d] * f;
    }
  }
  device float* pr = part + (((ulong)t * a.H + h) * a.nchunks + c) * (2 + a.D);
  if (d == 0) {
    pr[0] = M;
    pr[1] = L;
  }
  pr[2 + d] = A;
}

// Combine the chunks: grid (H, T), 256 threads (one per dim); out [T][H*D].
kernel void attn_combine(device const float* part [[buffer(0)]], device float* out [[buffer(1)]],
                         constant AttnArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]]) {
  const uint h = tg.x, t = tg.y, d = tid.x;
  device const float* pr = part + ((ulong)t * a.H + h) * a.nchunks * (2 + a.D);
  float M = -INFINITY;
  for (uint c = 0; c < a.nchunks; ++c) M = max(M, pr[c * (2 + a.D)]);
  float L = 0, A = 0;
  for (uint c = 0; c < a.nchunks; ++c) {
    device const float* p = pr + c * (2 + a.D);
    if (p[0] == -INFINITY) continue;
    const float f = exp(p[0] - M);
    L += p[1] * f;
    A += p[2 + d] * f;
  }
  out[(ulong)t * a.H * a.D + h * a.D + d] = A / L;
}

// GQA-fused partial attention (decode and short rows): one threadgroup serves the G query heads of one kv head over
// one key chunk, so each K/V row is read once instead of G times. Grid (nchunks, KV, T), 256 threads; D == 256
// (8 dims a lane). Each simdgroup takes blocks of 4 consecutive keys (loads issued together, one max/rescale a
// block); scores are kept in the log2 domain. Writes the same part layout as attn_partial (m in natural log units),
// so attn_combine folds the chunks unchanged. Q8: the int8 KV cache option (int8 [pos][KV*D] with one f32 scale a
// row and kv head, ks/vs [pos][KV]); otherwise bfloat.
template <bool Q8>
inline void kv_row8(device const uchar* c, device const float* cs, uint j, uint W, uint KV, uint kvh, uint off,
                    thread float* o) {
  if (Q8) {
    const uint2 r = *(device const uint2*)(c + (ulong)j * W + off);
    const float sc = cs[(ulong)j * KV + kvh];
    const float4 a = float4(as_type<char4>(r.x)) * sc, b = float4(as_type<char4>(r.y)) * sc;
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
  } else {
    const uint4 r = *(device const uint4*)(c + ((ulong)j * W + off) * 2);
    const float2 a = bf16x2(r.x), b = bf16x2(r.y), d = bf16x2(r.z), e = bf16x2(r.w);
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y; o[4] = d.x; o[5] = d.y; o[6] = e.x; o[7] = e.y;
  }
}

template <uint G, bool Q8>
kernel void attn_gqa(device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]],
                     device const uchar* vc [[buffer(2)]], device float* part [[buffer(3)]],
                     constant AttnArgs& a [[buffer(4)]], device const float* ks [[buffer(5)]],
                     device const float* vs [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint c = tg.x, kvh = tg.y, t = tg.z;
  const uint last = a.pos0 + t;  // inclusive
  const uint j0 = c * a.chunk;
  const uint j1 = min(j0 + a.chunk, last + 1);
  const float qs = a.scale * M_LOG2E_F;
  float qv[G][8];
  for (uint g = 0; g < G; ++g) {
    device const float4* qr = (device const float4*)(q + (ulong)t * a.ldq + (ulong)(kvh * G + g) * a.qh + lane * 8);
    const float4 q0 = qr[0], q1 = qr[1];
    qv[g][0] = q0.x * qs; qv[g][1] = q0.y * qs; qv[g][2] = q0.z * qs; qv[g][3] = q0.w * qs;
    qv[g][4] = q1.x * qs; qv[g][5] = q1.y * qs; qv[g][6] = q1.z * qs; qv[g][7] = q1.w * qs;
  }
  float m[G], l[G], acc[G][8];
  for (uint g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0;
    for (uint i = 0; i < 8; ++i) acc[g][i] = 0;
  }
  const uint W = a.KV * a.D, off = kvh * a.D + lane * 8;
  for (uint jb = j0 + sg * 4; jb < j1; jb += 32) {
    float kr[4][8];
    for (uint u = 0; u < 4; ++u) kv_row8<Q8>(kc, ks, min(jb + u, j1 - 1), W, a.KV, kvh, off, kr[u]);
    float s[G][4];
    for (uint u = 0; u < 4; ++u)
      for (uint g = 0; g < G; ++g) {
        float d = 0;
        for (uint i = 0; i < 8; ++i) d += qv[g][i] * kr[u][i];
        s[g][u] = simd_sum(d);
      }
    float vr[4][8];
    for (uint u = 0; u < 4; ++u) kv_row8<Q8>(vc, vs, min(jb + u, j1 - 1), W, a.KV, kvh, off, vr[u]);
    const uint nv = min(4u, j1 - jb);
    for (uint g = 0; g < G; ++g) {
      float bm = s[g][0];
      for (uint u = 1; u < nv; ++u) bm = max(bm, s[g][u]);
      const float mn = max(m[g], bm);
      const float corr = exp2(m[g] - mn);
      float p[4];
      for (uint u = 0; u < 4; ++u) p[u] = u < nv ? exp2(s[g][u] - mn) : 0.0f;
      l[g] = l[g] * corr + p[0] + p[1] + p[2] + p[3];
      m[g] = mn;
      for (uint i = 0; i < 8; ++i)
        acc[g][i] = acc[g][i] * corr + p[0] * vr[0][i] + p[1] * vr[1][i] + p[2] * vr[2][i] + p[3] * vr[3][i];
    }
  }
  threadgroup float tm[8], tl[8];
  threadgroup float tacc[8][256];
  const uint d = sg * 32 + lane;  // 256 threads, one output dim each
  for (uint g = 0; g < G; ++g) {
    if (g) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      tm[sg] = m[g];
      tl[sg] = l[g];
    }
    for (uint i = 0; i < 8; ++i) tacc[sg][lane * 8 + i] = acc[g][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint r = 0; r < 8; ++r) M = max(M, tm[r]);
    float L = 0, A = 0;
    if (M > -INFINITY) {
      for (uint r = 0; r < 8; ++r) {
        const float f = tm[r] > -INFINITY ? exp2(tm[r] - M) : 0.0f;
        L += tl[r] * f;
        A += tacc[r][d] * f;
      }
    }
    device float* pr = part + (((ulong)t * a.H + kvh * G + g) * a.nchunks + c) * (2 + a.D);
    if (d == 0) {
      pr[0] = M * M_LN2_F;
      pr[1] = L;
    }
    pr[2 + d] = A;
  }
}
template [[host_name("attn_gqa6")]] kernel void attn_gqa<6, false>(device const float*, device const uchar*,
                                                                   device const uchar*, device float*,
                                                                   constant AttnArgs&, device const float*,
                                                                   device const float*, uint3, uint, uint);
template [[host_name("attn_gqa6_q8")]] kernel void attn_gqa<6, true>(device const float*, device const uchar*,
                                                                     device const uchar*, device float*,
                                                                     constant AttnArgs&, device const float*,
                                                                     device const float*, uint3, uint, uint);

// int8 KV cache write: grid (KV, T) threadgroups of D == 256 threads; symmetric per row and kv head (absmax / 127).
kernel void kv_write8(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                      device char* kc [[buffer(2)]], device char* vc [[buffer(3)]], device float* ks [[buffer(4)]],
                      device float* vs [[buffer(5)]], constant uint4& a [[buffer(6)]],  // (KV, D, pos0, -)
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tg.x, t = tg.y, W = a.x * a.y;
  const ulong src = (ulong)t * W + kvh * a.y + tid, dst = (ulong)(a.z + t) * W + kvh * a.y + tid;
  const float kx = k[src], vx = v[src];
  threadgroup float rk[8], rv[8];
  const float mk = simd_max(fabs(kx)), mv = simd_max(fabs(vx));
  if (lane == 0) {
    rk[sg] = mk;
    rv[sg] = mv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ak = 0, av = 0;
  for (uint i = 0; i < 8; ++i) {
    ak = max(ak, rk[i]);
    av = max(av, rv[i]);
  }
  const float sk = ak > 0 ? ak / 127.0f : 1.0f, sv = av > 0 ? av / 127.0f : 1.0f;
  kc[dst] = char(clamp(rint(kx / sk), -127.0f, 127.0f));
  vc[dst] = char(clamp(rint(vx / sv), -127.0f, 127.0f));
  if (tid == 0) {
    const ulong si = (ulong)(a.z + t) * a.x + kvh;
    ks[si] = sk;
    vs[si] = sv;
  }
}

// int8 KV -> bfloat scratch for the prefill matmuls: grid (KV*D, kvp); rows >= n zero.
kernel void kv_dq8(device const char* kc [[buffer(0)]], device const char* vc [[buffer(1)]],
                   device const float* ks [[buffer(2)]], device const float* vs [[buffer(3)]],
                   device bfloat* ko [[buffer(4)]], device bfloat* vo [[buffer(5)]],
                   constant uint4& a [[buffer(6)]],  // (KV, D, n, -)
                   uint2 gid [[thread_position_in_grid]]) {
  const uint W = a.x * a.y;
  if (gid.x >= W) return;
  const ulong i = (ulong)gid.y * W + gid.x, si = (ulong)gid.y * a.x + gid.x / a.y;
  const bool in = gid.y < a.z;
  ko[i] = bfloat(in ? float(kc[i]) * ks[si] : 0.0f);
  vo[i] = bfloat(in ? float(vc[i]) * vs[si] : 0.0f);
}

// ---- gated delta net ----------------------------------------------------------------------------

// Causal depthwise conv (kernel 4) over [state(3), x(T)] then SiLU; state keeps the last 3 inputs. One thread a channel.
kernel void gdn_conv(device float* x [[buffer(0)]], device float* state [[buffer(1)]],
                     device const float* w [[buffer(2)]], constant uint4& a [[buffer(3)]],
                     uint c [[thread_position_in_grid]]) {
  const uint C = a.x, T = a.y;  // a.z: 1 = keep the state as is (the verify rows; the commit replays them)
  if (c >= C) return;
  const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
  for (uint t = 0; t < T; ++t) {
    const float v = x[(ulong)t * C + c];
    const float o = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
    x[(ulong)t * C + c] = o / (1.0f + exp(-o));
    s0 = s1;
    s1 = s2;
    s2 = v;
  }
  if (a.z) return;
  state[c] = s0;
  state[C + c] = s1;
  state[2 * C + c] = s2;
}

// gdn_conv over the verify rows of a tree: a row's taps are its ancestors' inputs (raw, the rows before the conv),
// then the state, in the order and with the arithmetic of the chain holding its path. The state is kept.
kernel void gdn_conv_tree(device float* x [[buffer(0)]], device const float* state [[buffer(1)]],
                          device const float* w [[buffer(2)]], constant uint4& a [[buffer(3)]],
                          device const float* raw [[buffer(4)]], device const TreeDesc& tr [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
  const uint C = a.x, T = a.y;
  if (c >= C) return;
  const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  const float st[3] = {state[c], state[C + c], state[2 * C + c]};
  for (uint t = 0; t < T; ++t) {
    float v[4];
    v[3] = raw[(ulong)t * C + c];
    int p = tr.parent[t], si = 2;
    for (int k = 2; k >= 0; --k) {
      if (p >= 0) {
        v[k] = raw[(ulong)p * C + c];
        p = tr.parent[p];
      } else {
        v[k] = st[si--];
      }
    }
    const float o = w0 * v[0] + w1 * v[1] + w2 * v[2] + w3 * v[3];
    x[(ulong)t * C + c] = o / (1.0f + exp(-o));
  }
}

// g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b); in place over a [T][H] and b [T][H].
kernel void gdn_gates(device float* av [[buffer(0)]], device float* bv [[buffer(1)]],
                      device const float* A_log [[buffer(2)]], device const float* dt_bias [[buffer(3)]],
                      constant uint2& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint H = a.x, T = a.y;
  if (i >= H * T) return;
  const uint h = i % H;
  const float A = exp(A_log[h]);
  const float x = av[i] + dt_bias[h];
  const float sp = x > 20.0f ? x : log(1.0f + exp(x));
  av[i] = exp(-A * sp);
  bv[i] = 1.0f / (1.0f + exp(-bv[i]));
}

struct GdnArgs {
  uint T, Hk, Hv, Dk, Dv;  // Dk == 128: 4 k dims a lane
  uint ldc;                // token stride of the conv output (q | k | v)
  uint keep;               // gdn_recurrent: 1 = leave S as it was (the verify rows)
};

// The recurrence, one simdgroup a state row (v head h, row r): S_r *= g; kv = S_r.k; S_r += (v_r - kv) beta k;
// y_r = S_r.q. q and k are normalized here (l2, q times Dk^-0.5). grid: Hv*Dv/8 threadgroups of 256.
kernel void gdn_recurrent(device const float* conv [[buffer(0)]], device const float* g [[buffer(1)]],
                          device const float* beta [[buffer(2)]], device float* S [[buffer(3)]],
                          device float* y [[buffer(4)]], constant GdnArgs& a [[buffer(5)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg * 8 + sg;  // h * Dv + r
  const uint h = row / a.Dv, r = row % a.Dv;
  const uint hk = h / (a.Hv / a.Hk);
  device float* Sr = S + (ulong)row * a.Dk + lane * 4;
  float4 s = *(device float4*)Sr;
  const float qscale = rsqrt(float(a.Dk));
  for (uint t = 0; t < a.T; ++t) {
    device const float* ct = conv + (ulong)t * a.ldc;
    float4 q = *(device const float4*)(ct + hk * a.Dk + lane * 4);
    float4 k = *(device const float4*)(ct + a.Hk * a.Dk + hk * a.Dk + lane * 4);
    const float vr = ct[2 * a.Hk * a.Dk + h * a.Dv + r];
    const float qn = simd_sum(dot(q, q)), kn = simd_sum(dot(k, k));
    q *= qscale * rsqrt(qn + 1e-6f);
    k *= rsqrt(kn + 1e-6f);
    s *= g[t * a.Hv + h];
    const float kv = simd_sum(dot(s, k));
    s += k * ((vr - kv) * beta[t * a.Hv + h]);
    const float o = simd_sum(dot(s, q));
    if (lane == 0) y[(ulong)t * a.Hv * a.Dv + row] = o;
  }
  if (!a.keep) *(device float4*)Sr = s;
}

// gdn_recurrent over the verify rows of a tree, S kept: the host's walk (TreeDesc.step) advances the state along
// root-to-node paths, each from S again (kTreeReset); a leaf is computed from its parent's state without advancing
// it. Every row's arithmetic is the chain's for its path.
kernel void gdn_recurrent_tree(device const float* conv [[buffer(0)]], device const float* g [[buffer(1)]],
                               device const float* beta [[buffer(2)]], device const float* S [[buffer(3)]],
                               device float* y [[buffer(4)]], constant GdnArgs& a [[buffer(5)]],
                               device const TreeDesc& tr [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg * 8 + sg;  // h * Dv + r
  const uint h = row / a.Dv, r = row % a.Dv;
  const uint hk = h / (a.Hv / a.Hk);
  const float4 s0 = *(device const float4*)(S + (ulong)row * a.Dk + lane * 4);
  float4 s = s0;
  const float qscale = rsqrt(float(a.Dk));
  for (uint i = 0; i < tr.nsteps; ++i) {
    const uint st = tr.step[i], t = st & 255u;
    if (st & kTreeReset) s = s0;
    device const float* ct = conv + (ulong)t * a.ldc;
    float4 q = *(device const float4*)(ct + hk * a.Dk + lane * 4);
    float4 k = *(device const float4*)(ct + a.Hk * a.Dk + hk * a.Dk + lane * 4);
    const float vr = ct[2 * a.Hk * a.Dk + h * a.Dv + r];
    const float qn = simd_sum(dot(q, q)), kn = simd_sum(dot(k, k));
    q *= qscale * rsqrt(qn + 1e-6f);
    k *= rsqrt(kn + 1e-6f);
    float4 u = s * g[t * a.Hv + h];
    const float kv = simd_sum(dot(u, k));
    u += k * ((vr - kv) * beta[t * a.Hv + h]);
    const float o = simd_sum(dot(u, q));
    if ((st & kTreeWrite) && lane == 0) y[(ulong)t * a.Hv * a.Dv + row] = o;
    if (!(st & kTreeLeaf)) s = u;
  }
}

// ---- prefill: Metal 4 tensor-op matmul (MetalPerformancePrimitives) ---------------------------------------------
// Prefill chunks of 64+ rows run the projections and attention as tiled matmuls on the GPU's matrix units: the
// NVFP4/FP8 weights are expanded to half once a chunk (exact: e2m1 x e4m3 and e4m3 fit a half), activations are
// rounded to half, accumulation is f32. Attention runs as S = Q K^T, a masked softmax, O = P V in bfloat (the
// KV cache's type). Every extent is padded to the 64x64 tile.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct MmArgs {
  uint M, N, K;        // C[M][N] = A[M][K] B, all multiples of 64
  uint lda, ldb, ldc;  // row strides (elements)
  uint sa, sb, sc;     // batch strides (elements); batch z reads B batch z / bdiv (grouped-query attention)
  uint bdiv;
};

// B is [N][K] (C = A B^T: weights, keys)
template <typename T>
kernel void mm_nt(device T* A [[buffer(0)]], device T* B [[buffer(1)]], device float* C [[buffer(2)]],
                  constant MmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  device T* Ab = A + (ulong)tg.z * a.sa;
  device T* Bb = B + (ulong)(tg.z / a.bdiv) * a.sb;
  device float* Cb = C + (ulong)tg.z * a.sc;
  auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Ab, dextents<int32_t, 2>(a.K, a.M),
                                                                  array<int32_t, 2>{1, int(a.lda)});
  auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Bb, dextents<int32_t, 2>(a.K, a.N),
                                                                  array<int32_t, 2>{1, int(a.ldb)});
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Cb, dextents<int32_t, 2>(a.N, a.M),
                                                                      array<int32_t, 2>{1, int(a.ldc)});
  constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto mA = tA.slice(0, tg.y * 64);
  auto mB = tB.slice(0, tg.x * 64);
  auto mC = tC.slice(tg.x * 64, tg.y * 64);
  op.run(mA, mB, mC);
}

// B is [K][N] (C = A B: probabilities times values)
template <typename T>
kernel void mm_nn(device T* A [[buffer(0)]], device T* B [[buffer(1)]], device float* C [[buffer(2)]],
                  constant MmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
  device T* Ab = A + (ulong)tg.z * a.sa;
  device T* Bb = B + (ulong)(tg.z / a.bdiv) * a.sb;
  device float* Cb = C + (ulong)tg.z * a.sc;
  auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Ab, dextents<int32_t, 2>(a.K, a.M),
                                                                  array<int32_t, 2>{1, int(a.lda)});
  auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Bb, dextents<int32_t, 2>(a.N, a.K),
                                                                  array<int32_t, 2>{1, int(a.ldb)});
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Cb, dextents<int32_t, 2>(a.N, a.M),
                                                                      array<int32_t, 2>{1, int(a.ldc)});
  constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto mA = tA.slice(0, tg.y * 64);
  auto mB = tB.slice(tg.x * 64, 0);
  auto mC = tC.slice(tg.x * 64, tg.y * 64);
  op.run(mA, mB, mC);
}

template [[host_name("mm_nt_h")]] kernel void mm_nt<half>(device half*, device half*, device float*,
                                                          constant MmArgs&, uint3);
template [[host_name("mm_nt_b")]] kernel void mm_nt<bfloat>(device bfloat*, device bfloat*, device float*,
                                                            constant MmArgs&, uint3);
template [[host_name("mm_nn_b")]] kernel void mm_nn<bfloat>(device bfloat*, device bfloat*, device float*,
                                                            constant MmArgs&, uint3);

// Prefill weight matmul with the store fused in: y[t][n] = scale * c (mode 0), y + scale * c (mode 1) or
// silu(y) * scale * c (mode 2, the MLP up projection writing over the gate) for t < T; c = A[t][:] . W[n][:].
// A is half [Mp][K] (Mp a multiple of BM), W half [N][K]. The y tensor's extents (N, T) clip the tail rows.
struct EpArgs {
  uint M, N, K, T, ldy, mode;
  float scale;
  uint ldw;  // W's row length: K, or the full row when the matmul takes the leading K columns of it
};
template <uint BM, uint BN, uint NSG>
kernel void mm_ep(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* y [[buffer(2)]],
                  constant EpArgs& a [[buffer(3)]], device half* yh [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]]) {
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(a.K, a.M));
  auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(a.K, a.N),
                                                                      array<int32_t, 2>{1, int(a.ldw)});
  auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y, dextents<int32_t, 2>(a.N, a.T),
                                                                      array<int32_t, 2>{1, int(a.ldy)});
  constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<NSG>> op;
  auto mA = tA.slice(0, tg.y * BM);
  auto mW = tW.slice(0, tg.x * BN);
  auto mY = tY.slice(tg.x * BN, tg.y * BM);
  auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), float>();
  op.run(mA, mW, cT);
  if (a.mode == 0) {
#pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
      if (cT.is_valid_element(i)) cT[i] *= a.scale;
  } else {
    auto yT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), float>();
    yT.load(mY);
    if (a.mode == 1) {
#pragma unroll
      for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = a.scale * cT[i] + yT[i];
    } else {
#pragma unroll
      for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) {
          const float g = yT[i];
          cT[i] = g / (1.0f + exp(-g)) * (a.scale * cT[i]);
        }
      if (a.mode == 3) {
        // the half copy only, [M][N] with zero rows from T: the next matmul's A (the MLP down projection)
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
          if (cT.is_valid_element(i)) {
            const auto ix = cT.get_multidimensional_index(i);
            const uint r = tg.y * BM + uint(ix[1]);
            yh[(ulong)r * a.N + tg.x * BN + uint(ix[0])] = r < a.T ? half(clamp(cT[i], -65504.0f, 65504.0f)) : half(0);
          }
        return;
      }
    }
  }
  cT.store(mY);
}
template [[host_name("mm_ep_64x128")]] kernel void mm_ep<64, 128, 4>(device half*, device half*, device float*,
                                                                     constant EpArgs&, device half*, uint2);
template [[host_name("mm_ep_64x64")]] kernel void mm_ep<64, 64, 4>(device half*, device half*, device float*,
                                                                   constant EpArgs&, device half*, uint2);

// ---- Small-T GEMV (2..16 activation rows: the speculative verify, the drafter) on the matrix units ------------
// y[t][n] (=|+=) scale * x[t] . W[n] for t < rows. One simdgroup multiplies the 16 rows of x (half, rows from
// a.rows zero) against 16 output columns, 64 k at a time (matmul2d); the NVFP4 (F 0) or Q4 (F 1) weights are decoded
// straight into the matmul's right-input registers, so each weight is read and decoded once for all 16 rows and
// nothing goes through threadgroup memory. A 2K verify step on the M5 Pro costs 86.5 ms with 16 rows here against
// 200 ms with 16 rows on the simdgroup-matrix ALUs, so rows 9..16 (tree, lookup) cost about what 8 do.
// Register layout: lane l holds k = 4c + e + 16j (e, j < 4; c = l bit 0 | l bit 3 << 1) of the columns
// nb + 8i (nb = l bits 1-2 | l bit 4 << 2). A dot product does not depend on the order of k, so x_half_t stores x
// with k permuted so that the lane's 16 values of a column are one 8-byte load of the weight row, under one scale.
inline uint tc_phys(uint F, uint psi) {  // nibble psi (0..15) of a lane's 8 weight bytes: its k among their 16
  if (F == 0) return psi;  // NVFP4: byte b holds k = 2b, 2b + 1
  const uint w = psi >> 3, j = psi & 7u;  // Q4: q4x2(word, j) holds k = 2j, 2j + 1 as nibbles j, j + 4
  return 8 * w + (j < 4 ? 2 * j : 2 * (j - 4) + 1);
}
template <uint F>
kernel void x_half_t(device const float* x [[buffer(0)]], device half* out [[buffer(1)]],
                     constant uint4& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {  // a: K, T, ldx
  const uint kl = gid.x, r = gid.y;
  if (kl >= a.x) return;
  const uint t = kl & 63u, c = (t & 15u) >> 2, e = t & 3u, j = t >> 4;
  const uint k = (kl - t) + 16 * c + tc_phys(F, 4 * j + e);
  const float v = r < a.y ? x[(ulong)r * a.z + k] : 0.0f;
  out[(ulong)r * a.x + kl] = half(clamp(v, -65504.0f, 65504.0f));
}
template [[host_name("x_half_t_nvfp4")]] kernel void x_half_t<0>(device const float*, device half*, constant uint4&, uint2);
template [[host_name("x_half_t_q4")]] kernel void x_half_t<1>(device const float*, device half*, constant uint4&, uint2);

// A threadgroup = 8 simdgroups on the same 16 columns, taking every 8th 64-k slice, added up in a fixed order at the
// end: K split 8 ways keeps enough simdgroups in flight (MLP 47 ms at 8 rows vs 55 with 4 per threadgroup, 2K step).
// G = 1 (the drafter's sparse head): output column j is weight row gr[j] for j < gnr[0], -inf past it.
constant constexpr uint kTcCols = 16, kTcSg = 8;
template <uint F, uint G, bool Pair>
kernel void gemv_tc(device half* xh [[buffer(0)]], device const uchar* w [[buffer(1)]],
                    device const uchar* sc [[buffer(2)]], device float* y [[buffer(3)]],
                    constant GemvArgs& a [[buffer(4)]], device const uint* gr [[buffer(5)]],
                    device const uint* gnr [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KS = 64, NI = kTcCols / 8;
  constexpr auto d = matmul2d_descriptor(16, kTcCols, KS, false, true, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  threadgroup float red[kTcSg - 1][kTcCols / 2 * 32];
  // Pair (the M2 layout): a lane's registers hold other columns and k than the ones it decodes, so the simdgroup
  // exchanges the decoded tile through this array and every register takes its own coordinate. Without it the error is
  // 145 on outputs of 86.
  threadgroup half weights[Pair ? kTcSg : 1][Pair ? kTcCols : 1][Pair ? KS : 1];
  const uint n0 = tg * kTcCols, nr = G ? gnr[0] : a.N;
  if (G && n0 >= nr) {  // columns past the selection: -inf for the top 16
    if (sg == 0 && lane < kTcCols && n0 + lane < a.N)
      for (uint r = 0; r < a.rows; ++r) y[(ulong)r * a.ldy + n0 + lane] = -INFINITY;
    return;
  }
  auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(xh, dextents<int32_t, 2>(a.K, 16));
  auto cR = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto mX0 = tX.slice(0, 0);
  auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(cR), float>();
#pragma unroll
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  const uint c = (lane & 1u) | (((lane >> 3) & 1u) << 1), nb = ((lane >> 1) & 3u) | (((lane >> 4) & 1u) << 2);
  uint wn[NI];
#pragma unroll
  for (uint ni = 0; ni < NI; ++ni) {
    const uint j = min(n0 + nb + 8 * ni, nr - 1);
    wn[ni] = G ? gr[j] : j;
  }
  for (uint k0 = sg * KS; k0 < a.K; k0 += kTcSg * KS) {
    half v[NI][16];  // v[ni][psi]: column nb + 8 ni, nibble psi of the lane's 8 bytes
#pragma unroll
    for (uint ni = 0; ni < NI; ++ni) {
      const uint n = wn[ni];
      if (F == 2) {  // FP8: the lane's 16 k are 16 bytes, exact in a half; the per-tensor scale is a.scale
        const uint4 q8 = *(device const uint4*)(w + (ulong)n * a.K + k0 + 16 * c);
#pragma unroll
        for (uint b = 0; b < 16; ++b) v[ni][b] = half(e4m3((q8[b >> 2] >> (8 * (b & 3u))) & 0xFFu));
        continue;
      }
      const uint2 q = *(device const uint2*)(w + (ulong)n * (a.K / 2) + k0 / 2 + 8 * c);
      if (F == 0) {
        const float s = e4m3(sc[(ulong)n * (a.K / 16) + k0 / 16 + c]) * kFp4Unscale;
#pragma unroll
        for (uint b = 0; b < 8; ++b) {
          const float2 f = fp4x2((b < 4 ? q.x : q.y) >> (8 * (b & 3u))) * s;
          v[ni][2 * b] = half(f.x);
          v[ni][2 * b + 1] = half(f.y);
        }
      } else {
        const half2 cb = ((device const half2*)(sc + (ulong)n * (a.K / 64) * 4))[k0 / 64];
#pragma unroll
        for (uint wd = 0; wd < 2; ++wd)
#pragma unroll
          for (uint j = 0; j < 4; ++j) {
            const half2 f = q4x2(wd ? q.y : q.x, j) * half2(cb.x) + half2(cb.y);
            v[ni][8 * wd + j] = f.x;
            v[ni][8 * wd + j + 4] = f.y;
          }
      }
    }
    if constexpr (Pair) {
      for (uint ni = 0; ni < NI; ++ni)
        for (uint psi = 0; psi < 16; ++psi)
          weights[sg][nb + 8 * ni][4 * c + 16 * (psi >> 2) + (psi & 3u)] = v[ni][psi];
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < cR.get_capacity(); ++i) {
      if (Pair && !cR.is_valid_element(i)) continue;
      const auto ix = cR.get_multidimensional_index(i);  // (k, column) inside the 64 x 16 slice
      const uint kk = uint(ix[0]);
      if constexpr (Pair) cR[i] = weights[sg][uint(ix[1])][kk];
      else cR[i] = v[uint(ix[1]) >> 3][4 * (kk >> 4) + (kk & 3u)];
    }
    if constexpr (Pair) simdgroup_barrier(mem_flags::mem_threadgroup);
    auto mX = tX.slice(k0, 0);
    op.run(mX, cR, cT);
  }
  if (sg > 0)
#pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) red[sg - 1][i * 32 + lane] = cT[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0) return;
#pragma unroll
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      float acc = cT[i];
#pragma unroll
      for (uint s2 = 0; s2 + 1 < kTcSg; ++s2) acc += red[s2][i * 32 + lane];
      const auto ix = cT.get_multidimensional_index(i);  // (column, row)
      const uint n = n0 + uint(ix[0]), r = uint(ix[1]);
      if (r >= a.rows || n >= a.N) continue;
      device float* p = y + (ulong)r * a.ldy + n;
      if (G) *p = n < nr ? acc * a.scale : -INFINITY;
      else *p = a.add ? *p + acc * a.scale : acc * a.scale;
    }
}
#define GEMV_TC_INST(NAME, F, G, PAIR)                                                                               \
  template [[host_name(NAME)]] kernel void gemv_tc<F, G, PAIR>(device half*, device const uchar*, device const uchar*,\
                                                         device float*, constant GemvArgs&, device const uint*,      \
                                                         device const uint*, uint, uint, uint);
GEMV_TC_INST("gemv_tc_nvfp4", 0, 0, false)
GEMV_TC_INST("gemv_tc_nvfp4_pair", 0, 0, true)
GEMV_TC_INST("gemv_tc_q4", 1, 0, false)
GEMV_TC_INST("gemv_tc_q4_pair", 1, 0, true)
GEMV_TC_INST("gemv_tcg_nvfp4", 0, 1, false)
GEMV_TC_INST("gemv_tcg_nvfp4_pair", 0, 1, true)
GEMV_TC_INST("gemv_tcg_q4", 1, 1, false)
GEMV_TC_INST("gemv_tcg_q4_pair", 1, 1, true)
GEMV_TC_INST("gemv_tc_fp8", 2, 0, false)  // x in NVFP4's layout; only the verify switch in model.mm uses it
GEMV_TC_INST("gemv_tc_fp8_pair", 2, 0, true)

// NVFP4 [N][K] -> half [N][K] (without the global scale): one thread per 32 values.
kernel void dq_nvfp4(device const uchar* w [[buffer(0)]], device const uchar* sc [[buffer(1)]],
                     device half* out [[buffer(2)]], constant uint& n32 [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= n32) return;
  const uint4 q = ((device const uint4*)w)[i];
  const uint sv = ((device const ushort*)sc)[i];
  const float s0 = e4m3(sv & 0xFFu) * kFp4Unscale, s1 = e4m3(sv >> 8) * kFp4Unscale;
  device half2* o = (device half2*)(out + (ulong)i * 32);
  for (uint k = 0; k < 4; ++k)
    for (uint j = 0; j < 4; ++j) o[k * 4 + j] = half2(fp4x2(q[k] >> (8 * j)) * (k < 2 ? s0 : s1));
}

// FP8 [N][K] -> half [N][K] (without the per-tensor scale): one thread per 16 values.
kernel void dq_fp8(device const uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
                   constant uint& n16 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= n16) return;
  const uint4 q = ((device const uint4*)w)[i];
  device half2* o = (device half2*)(out + (ulong)i * 16);
  for (uint k = 0; k < 4; ++k) {
    o[2 * k] = half2(fp8x2(q[k]) * kFp8Unscale);
    o[2 * k + 1] = half2(fp8x2(q[k] >> 16) * kFp8Unscale);
  }
}

// x [T][ldx] f32 -> half [Mpad][K] (rows >= T zero; saturated to the half range).
kernel void x_half(device const float* x [[buffer(0)]], device half* out [[buffer(1)]],
                   constant uint4& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {  // a = (K, T, ldx, -)
  if (gid.x >= a.x) return;
  const float v = gid.y < a.y ? x[(ulong)gid.y * a.z + gid.x] : 0.0f;
  out[(ulong)gid.y * a.x + gid.x] = half(clamp(v, -65504.0f, 65504.0f));
}

// The same for a bfloat A (the drafter's fc matmul): x [T][ldx] f32 -> out [Mp][K] bfloat, rows from T zero.
kernel void x_bf16(device const float* x [[buffer(0)]], device bfloat* out [[buffer(1)]],
                   constant uint4& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {  // a = (K, T, ldx, -)
  if (gid.x >= a.x) return;
  const float v = gid.y < a.y ? x[(ulong)gid.y * a.z + gid.x] : 0.0f;
  out[(ulong)gid.y * a.x + gid.x] = bfloat(v);
}

// y[t][n] (=|+=) scale * c[t][n] for t < T.
kernel void mm_store(device const float* c [[buffer(0)]], device float* y [[buffer(1)]],
                     constant uint4& a [[buffer(2)]], constant float2& f [[buffer(3)]],  // a = (N, T, ldy, add)
                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.x || gid.y >= a.y) return;
  const float r = c[(ulong)gid.y * a.x + gid.x] * f.x;
  device float* p = y + (ulong)gid.y * a.z + gid.x;
  *p = a.w ? *p + r : r;
}

struct PrefAttnArgs {
  uint T, Tp, H, D, ldq, qh, pos0, kvp;  // kvp: padded key count (row stride of S and P)
  float scale;
};

// q [T][ldq] (head h at h * qh) -> bfloat [H][Tp][D] times the softmax scale (rows >= T zero).
kernel void q_bf16(device const float* q [[buffer(0)]], device bfloat* out [[buffer(1)]],
                   constant PrefAttnArgs& a [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, t = gid.y, h = gid.z;
  if (d >= a.D) return;
  const float v = t < a.T ? q[(ulong)t * a.ldq + h * a.qh + d] * a.scale : 0.0f;
  out[((ulong)h * a.Tp + t) * a.D + d] = bfloat(v);
}

// q [T][ldq] -> bfloat [KV][Tp * G][D] times the softmax scale, row t * G + g = query head kvh * G + g at token t
// (rows of tokens >= T zero): the grouped layout of attn_flash. Grid (D, Tp, H).
kernel void q_bf16g(device const float* q [[buffer(0)]], device bfloat* out [[buffer(1)]],
                    constant PrefAttnArgs& a [[buffer(2)]], constant uint& G [[buffer(3)]],
                    uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, t = gid.y, h = gid.z;
  if (d >= a.D) return;
  const float v = t < a.T ? q[(ulong)t * a.ldq + h * a.qh + d] * a.scale : 0.0f;
  out[(((ulong)(h / G) * a.Tp + t) * G + h % G) * a.D + d] = bfloat(v);
}

// Flash prefill attention: the G query heads of one kv head are the rows r = t * G + g of one [Tp * G][256] block, so
// a 64-row tile reads each key and value once for all its heads. Per 64-key block: S = Q K^T into threadgroup memory
// (tensor-op matmul), the online softmax in the log2 domain by simdgroups, P (bfloat) into threadgroup memory, and
// O += P V into the matmul's cooperative destination, rescaled per row first. Nothing of size T x keys reaches
// device memory. Grid (Tp * G / 64, KV), 32 * NSG threads. Writes o [Tp][H * 256] (rows of tokens >= T zero).
template <uint G, uint NSG, uint BR, uint BC>
kernel void attn_flash(device bfloat* qg [[buffer(0)]], device bfloat* kc [[buffer(1)]],
                       device bfloat* vc [[buffer(2)]], device float* o [[buffer(3)]],
                       constant PrefAttnArgs& a [[buffer(4)]], constant uint& dbg [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256, RPS = BR / NSG, E = (BC + 31) / 32;
  threadgroup float sS[BR * BC];
  threadgroup bfloat sP[BR * BC];
  threadgroup float sm[BR], sl[BR], sa[BR];
  const uint kvh = tg.y, r0 = tg.x * BR, rows = a.Tp * G, kw = (a.H / G) * D;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      qg + (ulong)kvh * rows * D, dextents<int32_t, 2>(D, rows), array<int32_t, 2>{1, int(D)});
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sS, dextents<int32_t, 2>(BC, BR),
                                                                           array<int32_t, 2>{1, int(BC)});
  auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(BC, BR),
                                                                            array<int32_t, 2>{1, int(BC)});
  constexpr auto d1 = matmul2d_descriptor(BR, BC, D, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(BR, D, BC, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  matmul2d<d2, execution_simdgroups<NSG>> op2;
  auto mQ = tQ.slice(0, r0);
  auto mV0 = tV.slice(0, 0);
  auto cO = op2.template get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0.0f;
  if (tid < BR) {
    sm[tid] = -INFINITY;
    sl[tid] = 0.0f;
  }
  const uint tfirst = r0 / G;
  const uint kend = tfirst < a.T ? a.pos0 + min((r0 + BR - 1) / G, a.T - 1) + 1 : 0;  // keys [0, kend)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j0 = 0; j0 < kend; j0 += BC) {
    auto mK = tK.slice(0, j0);
    if (dbg & 8) {
      auto cS = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
      op1.run(mQ, mK, cS);
      cS.store(tS);
    } else if (!(dbg & 16)) {
      op1.run(mQ, mK, tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(dbg & 4)) for (uint i = 0; i < RPS; ++i) {
      const uint r = sg * RPS + i;
      const uint t = (r0 + r) / G;
      const uint n = t < a.T ? a.pos0 + t + 1 : 0;  // valid keys j < n
      float sv[E];
      float mx = -INFINITY;
      for (uint e = 0; e < E; ++e) {
        const uint c = lane + 32 * e;
        sv[e] = c < BC && j0 + c < n ? sS[r * BC + c] * M_LOG2E_F : -INFINITY;
        mx = max(mx, sv[e]);
      }
      const float mo = sm[r];
      const float mn = max(mo, simd_max(mx));
      const bool none = mn == -INFINITY;
      const float al = none ? 1.0f : exp2(mo - mn);
      float pl = 0.0f;
      for (uint e = 0; e < E; ++e) {
        const uint c = lane + 32 * e;
        const float pv = none ? 0.0f : exp2(sv[e] - mn);
        if (c < BC) sP[r * BC + c] = bfloat(pv);
        pl += c < BC ? pv : 0.0f;
      }
      const float ps = simd_sum(pl);
      if (lane == 0) {
        sm[r] = mn;
        sl[r] = sl[r] * al + ps;
        sa[r] = al;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(dbg & 1)) {
#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
      if (cO.is_valid_element(i)) {
        const auto ix = cO.get_multidimensional_index(i);
        cO[i] *= sa[ix[1]];
      }
    }
    auto mV = tV.slice(0, j0);
    if (!(dbg & 2)) op2.run(tP, mV, cO);
  }
  const uint H = a.H;
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) {
      const auto ix = cO.get_multidimensional_index(i);
      const uint r = r0 + uint(ix[1]), t = r / G, c = uint(ix[0]);
      const float l = sl[ix[1]];
      o[(ulong)t * H * D + (kvh * G + r % G) * D + c] = t < a.T && l > 0.0f ? cO[i] / l : 0.0f;
    }
}

template [[host_name("attn_flash6")]] kernel void attn_flash<6, 4, 64, 64>(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&, uint2, uint, uint, uint);
template [[host_name("attn_flash6_8")]] kernel void attn_flash<6, 8, 64, 64>(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&, uint2, uint, uint, uint);
template [[host_name("attn_flash6_128")]] kernel void attn_flash<6, 8, 128, 32>(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&, uint2, uint, uint, uint);
template [[host_name("attn_flash6_192")]] kernel void attn_flash<6, 12, 192, 16>(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&, uint2, uint, uint, uint);

// attn_flash2: as attn_flash, with the online softmax on the QK^T cooperative tile in registers (no S round trip
// through threadgroup memory), per-thread partial row sums (combined once at the end), and a lazy rescale: a row's
// reference max moves only when the block max exceeds it by more than 2^8 (log2 domain), so O is rescaled only in the
// blocks where some row's max moved that far. Exact math: the final division uses the same reference max as the
// numerator. The row max exceeds the reference by TAU iff one of the row's 16-column chunks does, and the lanes holding
// a chunk see that alone; so each block writes P with the current reference into one of two P buffers and sets a
// per-parity flag if any chunk needs a new max, and only flagged blocks (the first of every tile, rarely a later one)
// exchange the row maxima across simdgroups, rewrite P and rescale O. One barrier a block instead of two: 2048 rows
// at 32K keys take 12 % less time on an M5 Pro, and P, l and O are the same bit for bit. Layout of the MPP destination (measured for 64x64 and 64x128
// over 8 simdgroups; 128-key blocks were slower, register pressure): elements 4g..4g+3 of a thread are 4 consecutive columns of one row, and lanes l, l^1, l^8, l^9
// hold the same row's 16 consecutive columns starting at a multiple of 16 (a column chunk).
// SPLIT (the verify rows, T <= 10): one 64-row tile, keys split in chunks of sp.x over grid x (sp.y chunks); o is
// then the attn_combine partials [T][H][nchunks][2 + D] (m in natural log units, the row sum, the unnormalized O).
// LAY 0 (Apple 9/10, measured on M5 Max and M5 Pro): as described above. LAY 1 (measured on an M2 Ultra, Apple 8):
// elements 4g..4g+3 of a thread are columns c, c+1, c+32, c+33 of one row, and lanes l, l^1, l^8, l^9 hold that row's
// columns c0..c0+7 and c0+32..c0+39 (c0 a multiple of 8 below 32): the same 16-column chunks, interleaved. The engine
// measures the layout at start (layout_probe) and runs the variant that matches, or none.
template <uint LAY> inline uint f2_col(uint e) { return LAY == 0 ? e : (e & 1u) + (e >> 1) * 32u; }
template <uint LAY> inline uint f2_chunk(uint c) { return LAY == 0 ? c / 16 : (c % 32) / 8; }
template <uint LAY> inline void f2_store(threadgroup bfloat* p, float4 v) {  // a thread's 4 P values of one row
  if (LAY == 0) {
    *(threadgroup bfloat4*)p = bfloat4(v);
  } else {
    *(threadgroup bfloat2*)p = bfloat2(v.xy);
    *(threadgroup bfloat2*)(p + 32) = bfloat2(v.zw);
  }
}
// TREE (a tree verify, rows in groups of 8): row t of this group is the step's row tb.y + t; of the step's own keys
// (slots tb.x ..) it sees its ancestors' and its own (TreeDesc.anc), the masked keys scoring -inf as past a chain's
// end, so a chain row's arithmetic is unchanged.
template <uint G, uint BC, bool SPLIT, uint LAY, bool TREE>
kernel void attn_flash2(device bfloat* qg [[buffer(0)]], device bfloat* kc [[buffer(1)]],
                        device bfloat* vc [[buffer(2)]], device float* o [[buffer(3)]],
                        constant PrefAttnArgs& a [[buffer(4)]], constant uint& dbg [[buffer(5)]],
                        constant uint2& sp [[buffer(6)]], device const TreeDesc& tr [[buffer(7)]],
                        constant uint2& tb [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256, BR = 64, NSG = 8, NG = BR * BC / (32 * NSG * 4), NCH = BC / 16;
  constexpr float TAU = 8.0f;
  static_assert(LAY == 0 || BC == 64, "the pair layout is measured for 64-key blocks");
  threadgroup bfloat sP[2][BR * BC];  // block it writes sP[it & 1] while others may still read the other one
  threadgroup float smx[NCH * BR];  // per column chunk row maxima, then the final per chunk row sums
  threadgroup float sa[BR];
  threadgroup uint sflag, sneed[2];
  const uint kvh = tg.y, r0 = SPLIT ? 0 : tg.x * BR, rows = a.Tp * G, kw = (a.H / G) * D;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      qg + (ulong)kvh * rows * D, dextents<int32_t, 2>(D, rows), array<int32_t, 2>{1, int(D)});
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tP0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP[0], dextents<int32_t, 2>(BC, BR),
                                                                             array<int32_t, 2>{1, int(BC)});
  auto tP1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP[1], dextents<int32_t, 2>(BC, BR),
                                                                             array<int32_t, 2>{1, int(BC)});
  constexpr auto d1 = matmul2d_descriptor(BR, BC, D, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(BR, D, BC, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  matmul2d<d2, execution_simdgroups<NSG>> op2;
  auto mQ = tQ.slice(0, r0);
  auto mK0 = tK.slice(0, 0);
  auto mV0 = tV.slice(0, 0);
  auto cO = op2.template get_destination_cooperative_tensor<decltype(tP0), decltype(mV0), float>();
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0.0f;
  auto cS = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
  // this thread's element groups: row, first column, valid key count (fixed for every block); per group row state
  uint rr[NG], cc[NG], nn[NG];
  float m[NG], l[NG], xs[NG], ps[NG];
  uint an[NG];
#pragma unroll
  for (uint k = 0; k < NG; ++k) {
    const auto ix = cS.get_multidimensional_index(uint16_t(4 * k));
    rr[k] = uint(ix[1]);
    cc[k] = uint(ix[0]);
    const uint t = (r0 + rr[k]) / G;
    nn[k] = t < a.T ? a.pos0 + t + 1 : 0;  // valid keys j < nn
    an[k] = TREE && t < a.T ? tr.anc[tb.y + t] : 0u;
    m[k] = -INFINITY;
    l[k] = 0.0f;
  }
  const bool wr = (lane & 9) == 0;
  if (tid == 0) sflag = sneed[0] = sneed[1] = ~0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tfirst = r0 / G;
  const uint kend = tfirst < a.T ? a.pos0 + min((r0 + BR - 1) / G, a.T - 1) + 1 : 0;  // keys [0, kend)
  // blocks ending at or below nmin need no mask (a tree: none of the step's own keys)
  const uint nmin = tfirst < a.T ? (TREE ? min(tb.x, a.pos0 + tfirst + 1) : a.pos0 + tfirst + 1) : 0;
  const uint jb = SPLIT ? tg.x * sp.x : 0, je = SPLIT ? min(kend, jb + sp.x) : kend;
  for (uint j0 = jb, it = 0; j0 < je; j0 += BC, ++it) {
    threadgroup bfloat* P = sP[it & 1];
    auto mK = tK.slice(0, j0);
    op1.run(mQ, mK, cS);
    const bool full = j0 + BC <= nmin;
    bool need = false;
#pragma unroll
    for (uint k = 0; k < NG; ++k) {
      float x = -INFINITY;
      float4 p4;
#pragma unroll
      for (uint e = 0; e < 4; ++e) {
        const uint i = 4 * k + e;
        const uint j = j0 + cc[k] + f2_col<LAY>(e);
        const bool vis = full || (j < nn[k] && (!TREE || j < tb.x || ((an[k] >> (j - tb.x)) & 1u)));
        const float s = vis ? cS[i] * M_LOG2E_F : -INFINITY;
        cS[i] = s;
        x = max(x, s);
        p4[e] = m[k] == -INFINITY ? 0.0f : exp2(s - m[k]);
      }
      x = max(x, simd_shuffle_xor(x, 1));
      x = max(x, simd_shuffle_xor(x, 8));
      xs[k] = x;
      need = need || x > m[k] + TAU;
      f2_store<LAY>(P + rr[k] * BC + cc[k], p4);
      ps[k] = p4[0] + p4[1] + p4[2] + p4[3];
    }
    if (need) sneed[it & 1] = it;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sneed[it & 1] == it) {  // the same value in every thread: exchange the row maxima, rewrite P, rescale O
      if (wr) {
#pragma unroll
        for (uint k = 0; k < NG; ++k) smx[f2_chunk<LAY>(cc[k]) * BR + rr[k]] = xs[k];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      bool resc = false;
#pragma unroll
      for (uint k = 0; k < NG; ++k) {
        const uint r = rr[k];
        float mx = smx[r];
#pragma unroll
        for (uint c = 1; c < NCH; ++c) mx = max(mx, smx[c * BR + r]);
        float al = 1.0f;
        if (mx > m[k] + TAU) {  // also the first finite block (m = -inf); O and l are still 0 then
          if (m[k] != -INFINITY) {
            al = exp2(m[k] - mx);
            resc = true;
          }
          m[k] = mx;
        }
        float4 p4;
#pragma unroll
        for (uint e = 0; e < 4; ++e) p4[e] = m[k] == -INFINITY ? 0.0f : exp2(cS[4 * k + e] - m[k]);
        f2_store<LAY>(P + r * BC + cc[k], p4);
        l[k] = l[k] * al + (p4[0] + p4[1] + p4[2] + p4[3]);
        if (wr && f2_chunk<LAY>(cc[k]) == 0) sa[r] = al;
      }
      if (resc) sflag = it;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sflag == it) {
#pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i)
          if (cO.is_valid_element(i)) cO[i] *= sa[cO.get_multidimensional_index(i)[1]];
      }
    } else {
#pragma unroll
      for (uint k = 0; k < NG; ++k) l[k] = l[k] * 1.0f + ps[k];
    }
    auto mV = tV.slice(0, j0);
    if (it & 1)
      op2.run(tP1, mV, cO);
    else
      op2.run(tP0, mV, cO);
  }
  // row sums: lanes, then column chunks
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint k = 0; k < NG; ++k) {
    float x = l[k];
    x += simd_shuffle_xor(x, 1);
    x += simd_shuffle_xor(x, 8);
    if (wr) smx[f2_chunk<LAY>(cc[k]) * BR + rr[k]] = x;
    if (SPLIT && wr && f2_chunk<LAY>(cc[k]) == 0) sa[rr[k]] = m[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint H = a.H;
  if (SPLIT) {
#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
      if (cO.is_valid_element(i)) {
        const auto ix = cO.get_multidimensional_index(i);
        const uint rl = uint(ix[1]), t = rl / G, c = uint(ix[0]);
        if (t >= a.T) continue;
        device float* pr = o + (((ulong)t * H + kvh * G + rl % G) * sp.y + tg.x) * (2 + D);
        pr[2 + c] = cO[i];
        if (c == 0) {
          float s = 0.0f;
#pragma unroll
          for (uint q = 0; q < NCH; ++q) s += smx[q * BR + rl];
          pr[0] = sa[rl] == -INFINITY ? -INFINITY : sa[rl] * M_LN2_F;
          pr[1] = s;
        }
      }
    return;
  }
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) {
      const auto ix = cO.get_multidimensional_index(i);
      const uint rl = uint(ix[1]), r = r0 + rl, t = r / G, c = uint(ix[0]);
      float s = 0.0f;
#pragma unroll
      for (uint q = 0; q < NCH; ++q) s += smx[q * BR + rl];
      o[(ulong)t * H * D + (kvh * G + r % G) * D + c] = t < a.T && s > 0.0f ? cO[i] / s : 0.0f;
    }
}
// attn_flash2w (prefill rows, LAY 0): attn_flash2 taking 128 keys an iteration as two of its 64-key blocks, A then B,
// because the tensor units run a 64x128 QK^T and a K = 128 P V much faster than two 64-key ones (matmuls alone: 19 vs
// 29 ms for 2048 rows at 32K keys on an M5 Max). QK^T is one 64x128 matmul: the thread holding (r, c) of block A holds
// (r, c + 64) of block B, in its element groups g(k) = k/2*4 + k%2 and g(k) + 2 (measured with layout_probe's method).
// When neither block moves a row's max, P of both goes through one K = 128 matmul with V; otherwise block A runs
// attn_flash2's exchange and its own P V, and block B is tested again against the max after A. P, l and O are
// attn_flash2's bit for bit (the kernel test compares them); P sits in one [64][128] buffer, so two barriers a
// 128 keys, as attn_flash2 has one a 64. The block passes are macros: written as lambdas over the cooperative tensor
// the kernel took x1.14 the time (no faster than attn_flash2_6, M5 Pro).
#define F2W_FAST(CS, GO, J, COFF, XS, PS, NEED, FULL)                                                       \
  _Pragma("unroll") for (uint k = 0; k < NG; ++k) {                                                    \
    float x = -INFINITY;                                                                               \
    float4 p4;                                                                                         \
    _Pragma("unroll") for (uint e = 0; e < 4; ++e) {                                                   \
      const uint i = 4 * ((k / 2) * 4 + k % 2 + (GO)) + e;                                             \
      const float s = (FULL || (J) + cc[k] + e < nn[k]) ? CS[i] * M_LOG2E_F : -INFINITY;               \
      CS[i] = s;                                                                                       \
      x = max(x, s);                                                                                   \
      p4[e] = m[k] == -INFINITY ? 0.0f : exp2(s - m[k]);                                               \
    }                                                                                                  \
    x = max(x, simd_shuffle_xor(x, 1));                                                                \
    x = max(x, simd_shuffle_xor(x, 8));                                                                \
    XS[k] = x;                                                                                         \
    NEED = NEED || x > m[k] + TAU;                                                                     \
    *(threadgroup bfloat4*)(sP + F2W_PADDR(rr[k], (COFF), cc[k])) = bfloat4(p4);                           \
    PS[k] = p4[0] + p4[1] + p4[2] + p4[3];                                                             \
  }
#define F2W_SLOW(CS, GO, XS, COFF, TOK)                                                                     \
  {                                                                                                    \
    _Pragma("unroll") for (uint k = 0; k < NG; ++k) if (wr) smx[(cc[k] / 16) * BR + rr[k]] = XS[k];    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    bool resc = false;                                                                                 \
    _Pragma("unroll") for (uint k = 0; k < NG; ++k) {                                                  \
      const uint r = rr[k];                                                                            \
      float mx = smx[r];                                                                               \
      _Pragma("unroll") for (uint c = 1; c < NCH; ++c) mx = max(mx, smx[c * BR + r]);                 \
      float al = 1.0f;                                                                                 \
      if (mx > m[k] + TAU) {                                                                           \
        if (m[k] != -INFINITY) {                                                                       \
          al = exp2(m[k] - mx);                                                                        \
          resc = true;                                                                                 \
        }                                                                                              \
        m[k] = mx;                                                                                     \
      }                                                                                                \
      float4 p4;                                                                                       \
      _Pragma("unroll") for (uint e = 0; e < 4; ++e) p4[e] = m[k] == -INFINITY ? 0.0f : exp2(CS[4 * ((k / 2) * 4 + k % 2 + (GO)) + e] - m[k]); \
      *(threadgroup bfloat4*)(sP + F2W_PADDR(r, (COFF), cc[k])) = bfloat4(p4);                             \
      l[k] = l[k] * al + (p4[0] + p4[1] + p4[2] + p4[3]);                                              \
      if (wr && cc[k] / 16 == 0) sa[r] = al;                                                           \
    }                                                                                                  \
    if (resc) sflag = TOK;                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (sflag == TOK) {                                                                                \
      _Pragma("unroll") for (uint16_t i = 0; i < cO.get_capacity(); ++i)                              \
        if (cO.is_valid_element(i)) cO[i] *= sa[cO.get_multidimensional_index(i)[1]];                  \
    }                                                                                                  \
  }
#define F2W_PADDR(R, COFF, C) ((R) * W2 + (COFF) + (C))
template <uint G>
kernel void attn_flash2w(device bfloat* qg [[buffer(0)]], device bfloat* kc [[buffer(1)]],
                        device bfloat* vc [[buffer(2)]], device float* o [[buffer(3)]],
                        constant PrefAttnArgs& a [[buffer(4)]], constant uint& dbg [[buffer(5)]],
                        constant uint2& sp [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256, BC = 64, W2 = 2 * BC, BR = 64, NSG = 8, NG = BR * BC / (32 * NSG * 4), NCH = BC / 16;
  constexpr float TAU = 8.0f;
  threadgroup bfloat sP[BR * W2];
  threadgroup float smx[NCH * BR];
  threadgroup float sa[BR];
  threadgroup uint sflag, sneed[2], sre;
  const uint kvh = tg.y, r0 = tg.x * BR, rows = a.Tp * G, kw = (a.H / G) * D;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      qg + (ulong)kvh * rows * D, dextents<int32_t, 2>(D, rows), array<int32_t, 2>{1, int(D)});
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vc + kvh * D, dextents<int32_t, 2>(D, a.kvp),
                                                                       array<int32_t, 2>{1, int(kw)});
  auto tPW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(W2, BR),
                                                                             array<int32_t, 2>{1, int(W2)});
  auto tPA = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(BC, BR),
                                                                             array<int32_t, 2>{1, int(W2)});
  auto tPB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP + BC, dextents<int32_t, 2>(BC, BR),
                                                                             array<int32_t, 2>{1, int(W2)});
  constexpr auto d1 = matmul2d_descriptor(BR, W2, D, false, true, false);
  constexpr auto d2 = matmul2d_descriptor(BR, D, BC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d2w = matmul2d_descriptor(BR, D, W2, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  matmul2d<d2, execution_simdgroups<NSG>> op2;
  matmul2d<d2w, execution_simdgroups<NSG>> op2w;
  auto mQ = tQ.slice(0, r0);
  auto mK0 = tK.slice(0, 0);
  auto mV0 = tV.slice(0, 0);
  auto cO = op2.template get_destination_cooperative_tensor<decltype(tPA), decltype(mV0), float>();
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0.0f;
  auto cS = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
  uint rr[NG], cc[NG], nn[NG];
  float m[NG], l[NG], xa[NG], xb[NG], pa[NG], pb[NG];
#pragma unroll
  for (uint k = 0; k < NG; ++k) {
    const auto ix = cS.get_multidimensional_index(uint16_t(4 * ((k / 2) * 4 + k % 2)));  // half A's group k
    rr[k] = uint(ix[1]);
    cc[k] = uint(ix[0]);
    const uint t = (r0 + rr[k]) / G;
    nn[k] = t < a.T ? a.pos0 + t + 1 : 0;
    m[k] = -INFINITY;
    l[k] = 0.0f;
  }
  const bool wr = (lane & 9) == 0;
  if (tid == 0) sflag = sneed[0] = sneed[1] = sre = ~0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tfirst = r0 / G;
  const uint kend = tfirst < a.T ? a.pos0 + min((r0 + BR - 1) / G, a.T - 1) + 1 : 0;
  const uint nmin = tfirst < a.T ? a.pos0 + tfirst + 1 : 0;
  for (uint j0 = 0, it = 0; j0 < kend; j0 += W2, ++it) {
    const bool two = j0 + BC < kend;  // attn_flash2 runs a block at j0 + 64 too
    const uint tokA = 2 * it, tokB = 2 * it + 1;
    auto mKA = tK.slice(0, j0);
    auto mVA = tV.slice(0, j0);
    auto mVB = tV.slice(0, j0 + BC);
    op1.run(mQ, mKA, cS);  // both halves: the thread holding (r, c) of half A holds (r, c + 64) of half B
    bool needA = false, needB = false;
    F2W_FAST(cS, 0, j0, 0, xa, pa, needA, j0 + BC <= nmin)
    if (two) { F2W_FAST(cS, 2, j0 + BC, BC, xb, pb, needB, j0 + W2 <= nmin) }
    if (needA) sneed[0] = tokA;
    if (needB) sneed[1] = tokB;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool slowA = sneed[0] == tokA, slowB = sneed[1] == tokB;
    if (!slowA && !slowB) {
#pragma unroll
      for (uint k = 0; k < NG; ++k) {
        l[k] = l[k] * 1.0f + pa[k];
        if (two) l[k] = l[k] * 1.0f + pb[k];
      }
      if (two)
        op2w.run(tPW, mVA, cO);
      else
        op2.run(tPA, mVA, cO);
    } else {
      if (slowA) F2W_SLOW(cS, 0, xa, 0, tokA)
      else {
#pragma unroll
        for (uint k = 0; k < NG; ++k) l[k] = l[k] * 1.0f + pa[k];
      }
      op2.run(tPA, mVA, cO);
      if (two) {
        // half B against the max after half A: P_B again with the current m (the fast pass used the old one)
        bool nb = false;
#pragma unroll
        for (uint k = 0; k < NG; ++k) {
          nb = nb || xb[k] > m[k] + TAU;
          float4 p4;
#pragma unroll
          for (uint e = 0; e < 4; ++e) p4[e] = m[k] == -INFINITY ? 0.0f : exp2(cS[4 * ((k / 2) * 4 + k % 2 + 2) + e] - m[k]);
          *(threadgroup bfloat4*)(sP + F2W_PADDR(rr[k], BC, cc[k])) = bfloat4(p4);
          pb[k] = p4[0] + p4[1] + p4[2] + p4[3];
        }
        if (nb) sre = tokB;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sre == tokB) F2W_SLOW(cS, 2, xb, BC, tokB)
        else {
#pragma unroll
          for (uint k = 0; k < NG; ++k) l[k] = l[k] * 1.0f + pb[k];
        }
        op2.run(tPB, mVB, cO);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup is done with sP before the next fast pass
  }
#pragma unroll
  for (uint k = 0; k < NG; ++k) {
    float x = l[k];
    x += simd_shuffle_xor(x, 1);
    x += simd_shuffle_xor(x, 8);
    if (wr) smx[(cc[k] / 16) * BR + rr[k]] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint H = a.H;
#pragma unroll
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) {
      const auto ix = cO.get_multidimensional_index(i);
      const uint rl = uint(ix[1]), r = r0 + rl, t = r / G, c = uint(ix[0]);
      float s = 0.0f;
#pragma unroll
      for (uint q = 0; q < NCH; ++q) s += smx[q * BR + rl];
      o[(ulong)t * H * D + (kvh * G + r % G) * D + c] = t < a.T && s > 0.0f ? cO[i] / s : 0.0f;
    }
}
#undef F2W_FAST
#undef F2W_SLOW
#undef F2W_PADDR
template [[host_name("attn_flash2_6w")]] kernel void attn_flash2w<6>(device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&, constant uint2&, uint2, uint, uint, uint);
#define FLASH2_INST(NAME, SPLIT, LAY, TREE)                                                                              \
  template [[host_name(NAME)]] kernel void attn_flash2<6, 64, SPLIT, LAY, TREE>(                                         \
      device bfloat*, device bfloat*, device bfloat*, device float*, constant PrefAttnArgs&, constant uint&,         \
      constant uint2&, device const TreeDesc&, constant uint2&, uint2, uint, uint, uint);
FLASH2_INST("attn_flash2_6", false, 0, false)
FLASH2_INST("attn_flash2_6s", true, 0, false)
FLASH2_INST("attn_flash2_6st", true, 0, true)
FLASH2_INST("attn_flash2_6p", false, 1, false)
FLASH2_INST("attn_flash2_6sp", true, 1, false)
FLASH2_INST("attn_flash2_6spt", true, 1, true)

// Causal softmax over S [H][Tp][kvp] f32 -> P bfloat (masked and padded entries 0). Grid (Tp, H), 256 threads.
kernel void softmax_causal(device const float* S [[buffer(0)]], device bfloat* P [[buffer(1)]],
                           constant PrefAttnArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg.x, h = tg.y;
  const ulong row = ((ulong)h * a.Tp + t) * a.kvp;
  const uint n = t < a.T ? a.pos0 + t + 1 : 0;
  threadgroup float red[8];
  float m = -INFINITY;
  for (uint j = tid; j < n; j += 256) m = max(m, S[row + j]);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = red[0];
  for (uint g = 1; g < 8; ++g) m = max(m, red[g]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float l = 0;
  for (uint j = tid; j < n; j += 256) l += exp(S[row + j] - m);
  l = simd_sum(l);
  if (lane == 0) red[sg] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  l = 0;
  for (uint g = 0; g < 8; ++g) l += red[g];
  const float inv = n ? 1.0f / l : 0.0f;
  for (uint j = tid; j < a.kvp; j += 256) P[row + j] = bfloat(j < n ? exp(S[row + j] - m) * inv : 0.0f);
}

// gdn_recurrent for prefill chunks: four state rows of one head per simdgroup, so the q/k loads and norms are shared
// and the four rows' reductions overlap. Grid Hv*Dv/32 threadgroups of 256 threads.
kernel void gdn_recurrent4(device const float* conv [[buffer(0)]], device const float* g [[buffer(1)]],
                           device const float* beta [[buffer(2)]], device float* S [[buffer(3)]],
                           device float* y [[buffer(4)]], constant GdnArgs& a [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg * 8 + sg) * 4;  // h * Dv + r, four consecutive r of one head (Dv % 4 == 0)
  const uint h = row0 / a.Dv;
  const uint hk = h / (a.Hv / a.Hk);
  float4 s[4];
  for (uint i = 0; i < 4; ++i) s[i] = *(device float4*)(S + (ulong)(row0 + i) * a.Dk + lane * 4);
  const float qscale = rsqrt(float(a.Dk));
  for (uint t = 0; t < a.T; ++t) {
    device const float* ct = conv + (ulong)t * a.ldc;
    float4 q = *(device const float4*)(ct + hk * a.Dk + lane * 4);
    float4 k = *(device const float4*)(ct + a.Hk * a.Dk + hk * a.Dk + lane * 4);
    const float4 vr = *(device const float4*)(ct + 2 * a.Hk * a.Dk + row0);
    const float gt = g[t * a.Hv + h], bt = beta[t * a.Hv + h];
    const float qn = simd_sum(dot(q, q)), kn = simd_sum(dot(k, k));
    q *= qscale * rsqrt(qn + 1e-6f);
    k *= rsqrt(kn + 1e-6f);
    float kv[4], o[4];
    for (uint i = 0; i < 4; ++i) {
      s[i] *= gt;
      kv[i] = simd_sum(dot(s[i], k));
    }
    for (uint i = 0; i < 4; ++i) {
      s[i] += k * ((vr[i] - kv[i]) * bt);
      o[i] = simd_sum(dot(s[i], q));
    }
    if (lane == 0) *(device float4*)(y + (ulong)t * a.Hv * a.Dv + row0) = float4(o[0], o[1], o[2], o[3]);
  }
  for (uint i = 0; i < 4; ++i) *(device float4*)(S + (ulong)(row0 + i) * a.Dk + lane * 4) = s[i];
}

// ---- chunked GDN recurrence for prefill (Dk = Dv = 128, sub-chunks of 64 tokens) -------------------------------------
// Per sub-chunk c and v head h, with lg the cumulative log gate inside the sub-chunk (G_t = exp(lg_t)), q and k
// normalized, A the strictly lower beta_t (G_t/G_j) k_t.k_j and X = (I + A)^-1 (f32 forward substitution):
//   U = X diag(beta) V - X diag(beta G) K S^T = Uv - W S^T,  O = diag(G) Q S^T + (Q K^T * G_t/G_j, j <= t) U,
//   S <- G_C S + (diag(G_C/G) U)^T K.
// gdn_conv_h runs the conv in token blocks and writes raw q, k, v as half (pad rows zero); gdn_chunk_prep folds the
// l2 norms (q times Dk^-0.5) into its scalars and builds Uv, W (X diag(..) as hi + lo halves, so the factor keeps ~f32
// precision), A2 = [G Q | masked Q K^T] and the S-update scales for every (c, h) in parallel; gdn_chunk_seq walks
// the sub-chunks of one head and a block of state rows with S in registers (f32).
// Pad rows (t >= T) carry beta 0, gate 1 and zero q/k/v: an exact identity on S.
struct GdnChunkArgs {
  uint T, Hk, Hv, ldc;  // ldc: channels of the conv output (q | k | v)
};

// grid (ldc, token blocks of 64 over the padded chunk). The conv state moves in gdn_conv_state (several blocks) or
// here (one block).
kernel void gdn_conv_h(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                       device const float* w [[buffer(2)]], device half* qr [[buffer(3)]], device half* kr [[buffer(4)]],
                       device half* vr [[buffer(5)]], constant GdnChunkArgs& a [[buffer(6)]],
                       uint2 pos [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const uint C = a.ldc, c = pos.x, t0 = pos.y * 64, qw = a.Hk * 128;
  if (c >= C) return;
  const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  float s0, s1, s2;
  if (t0 == 0) {
    s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
  } else {
    s0 = x[(ulong)(t0 - 3) * C + c], s1 = x[(ulong)(t0 - 2) * C + c], s2 = x[(ulong)(t0 - 1) * C + c];
  }
  device half* dst = c < qw ? qr + c : (c < 2 * qw ? kr + (c - qw) : vr + (c - 2 * qw));
  const uint ld = c < 2 * qw ? qw : a.Hv * 128;
  for (uint t = t0; t < t0 + 64; ++t) {
    float o = 0.0f;
    if (t < a.T) {
      const float v = x[(ulong)t * C + c];
      o = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
      o = o / (1.0f + exp(-o));
      s0 = s1;
      s1 = s2;
      s2 = v;
    }
    dst[(ulong)t * ld] = half(o);
  }
  if (grid.y == 1) {
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
  }
}

// After a multi-block gdn_conv_h (T >= 3): the state is the last three inputs.
kernel void gdn_conv_state(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                           constant GdnChunkArgs& a [[buffer(2)]], uint c [[thread_position_in_grid]]) {
  const uint C = a.ldc;
  if (c >= C) return;
  for (uint i = 0; i < 3; ++i) state[i * C + c] = x[(ulong)(a.T - 3 + i) * C + c];
}

// grid (sub-chunks, Hv), 256 threads. Outputs a block (c, h) = c * Hv + h: W [64][128], Uv [64][128], A2 [64][192] half,
// sc [128] f32: [0, 64) the S-update scale G_C/G_t / |k_t|, [64] G_C.
kernel void gdn_chunk_prep(device const half* qr [[buffer(0)]], device const half* kr [[buffer(1)]],
                           device const half* vr [[buffer(2)]], device const float* g [[buffer(3)]],
                           device const float* beta [[buffer(4)]], device half* W [[buffer(5)]],
                           device half* Uv [[buffer(6)]], device half* A2 [[buffer(7)]], device float* sco [[buffer(8)]],
                           constant GdnChunkArgs& a [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64, D = 128, NSG = 8;
  threadgroup float sX[C * C];  // A; then two half matrices (hi | lo)
  threadgroup float sLg[C], sBe[C], sRq[C], sRk[C];
  const uint c = tg.x, h = tg.y, hk = h / (a.Hv / a.Hk), t0 = c * C;
  const ulong blk = (ulong)c * a.Hv + h;
  const uint ldk = a.Hk * D, ldv = a.Hv * D;
  {  // inverse norms: q rows by threads 0..127, k rows by 128..255, two lanes a row
    const uint isk = tid >> 7, r = (tid >> 1) & 63, p = tid & 1;
    device const half* src = (isk ? kr : qr) + (ulong)(t0 + r) * ldk + hk * D + p * 64;
    float n = 0.0f;
    for (uint k = 0; k < 64; k += 4) {
      const float4 v = float4(*(device const half4*)(src + k));
      n += dot(v, v);
    }
    n += simd_shuffle_xor(n, 1);
    if (p == 0) (isk ? sRk : sRq)[r] = rsqrt(n + 1e-6f) * (isk ? 1.0f : rsqrt(float(D)));
  }
  if (sg == 0) {
    float x[2], b[2];
    for (uint u = 0; u < 2; ++u) {
      const uint t = t0 + lane + 32 * u;
      x[u] = t < a.T ? max(log(g[(ulong)t * a.Hv + h]), -80.0f) : 0.0f;
      b[u] = t < a.T ? beta[(ulong)t * a.Hv + h] : 0.0f;
    }
    const float p0 = simd_prefix_inclusive_sum(x[0]);
    const float p1 = simd_prefix_inclusive_sum(x[1]) + simd_broadcast(p0, 31);
    sLg[lane] = p0;
    sLg[lane + 32] = p1;
    sBe[lane] = b[0];
    sBe[lane + 32] = b[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) {
    const float lgC = sLg[C - 1];
    sco[blk * 2 * C + tid] = exp(lgC - sLg[tid]) * sRk[tid];
    if (tid == 0) sco[blk * 2 * C + C] = exp(lgC);
  }
  auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)kr + (ulong)t0 * ldk + hk * D,
                                                                    dextents<int32_t, 2>(D, C), array<int32_t, 2>{1, int(ldk)});
  auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)qr + (ulong)t0 * ldk + hk * D,
                                                                    dextents<int32_t, 2>(D, C), array<int32_t, 2>{1, int(ldk)});
  auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)vr + (ulong)t0 * ldv + h * D,
                                                                    dextents<int32_t, 2>(D, C), array<int32_t, 2>{1, int(ldv)});
  auto mK = tK.slice(0, 0);
  auto mQ = tQ.slice(0, 0);
  auto mV = tV.slice(0, 0);
  constexpr auto d1 = matmul2d_descriptor(C, C, D, false, true, false);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  device half* a2 = A2 + blk * C * 192;
  {
    auto cK = op1.template get_destination_cooperative_tensor<decltype(mK), decltype(mK), float>();
    op1.run(mK, mK, cK);
#pragma unroll
    for (uint16_t i = 0; i < cK.get_capacity(); ++i)
      if (cK.is_valid_element(i)) {
        const auto ix = cK.get_multidimensional_index(i);
        const uint j = uint(ix[0]), r = uint(ix[1]);
        sX[r * C + j] = j < r ? sBe[r] * exp(sLg[r] - sLg[j]) * sRk[r] * sRk[j] * cK[i] : 0.0f;
      }
    auto cQ = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    op1.run(mQ, mK, cQ);
#pragma unroll
    for (uint16_t i = 0; i < cQ.get_capacity(); ++i)
      if (cQ.is_valid_element(i)) {
        const auto ix = cQ.get_multidimensional_index(i);
        const uint j = uint(ix[0]), r = uint(ix[1]);
        a2[r * 192 + 128 + j] = half(j <= r ? exp(sLg[r] - sLg[j]) * sRq[r] * sRk[j] * cQ[i] : 0.0f);
      }
  }
  for (uint e = tid; e < C * D / 4; e += 256) {
    const uint r = e / (D / 4), k = (e % (D / 4)) * 4;
    const float4 v = float4(*(device const half4*)(qr + (ulong)(t0 + r) * ldk + hk * D + k));
    *(device half4*)(a2 + r * 192 + k) = half4(exp(sLg[r]) * sRq[r] * v);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // X = (I + A)^-1 by forward substitution, X_ic = d_ic - sum_{j < i} A_ij X_jc: simdgroup sg owns columns 8 sg..8 sg+7,
  // lane l rows l and l + 32 (registers), one simd_sum a row and column, no barriers.
  float x0[8], x1[8];
#pragma unroll
  for (uint m = 0; m < 8; ++m) x0[m] = x1[m] = 0.0f;
  for (uint i = 0; i < C; ++i) {
    const float a0 = sX[i * C + lane], a1 = sX[i * C + lane + 32];
#pragma unroll
    for (uint m = 0; m < 8; ++m) {
      const float v = (i == sg * 8 + m ? 1.0f : 0.0f) - simd_sum(a0 * x0[m] + a1 * x1[m]);
      if (i == lane) x0[m] = v;
      if (i == lane + 32) x1[m] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup half* sH = (threadgroup half*)sX;
  auto tHi = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sH, dextents<int32_t, 2>(C, C), array<int32_t, 2>{1, int(C)});
  auto tLo = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sH + C * C, dextents<int32_t, 2>(C, C), array<int32_t, 2>{1, int(C)});
  constexpr auto d2 = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d2, execution_simdgroups<NSG>> op2;
  for (uint pass = 0; pass < 2; ++pass) {  // 0: Uv = X diag(beta) V, 1: W = X diag(beta G / |k|) K
#pragma unroll
    for (uint m = 0; m < 8; ++m) {
      const uint j = sg * 8 + m;
      const float fj = sBe[j] * (pass ? exp(sLg[j]) * sRk[j] : 1.0f);
      const float f0 = x0[m] * fj, f1 = x1[m] * fj;
      const half h0 = half(f0), h1 = half(f1);
      sH[lane * C + j] = h0;
      sH[(lane + 32) * C + j] = h1;
      sH[C * C + lane * C + j] = half(f0 - float(h0));
      sH[C * C + (lane + 32) * C + j] = half(f1 - float(h1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cU = op2.template get_destination_cooperative_tensor<decltype(tHi), decltype(mV), float>();
#pragma unroll
    for (uint16_t i = 0; i < cU.get_capacity(); ++i)
      if (cU.is_valid_element(i)) cU[i] = 0.0f;
    if (pass == 0) {
      op2.run(tHi, mV, cU);
      op2.run(tLo, mV, cU);
    } else {
      op2.run(tHi, mK, cU);
      op2.run(tLo, mK, cU);
    }
    device half* dst = (pass ? W : Uv) + blk * C * D;
#pragma unroll
    for (uint16_t i = 0; i < cU.get_capacity(); ++i)
      if (cU.is_valid_element(i)) {
        const auto ix = cU.get_multidimensional_index(i);
        dst[uint(ix[1]) * D + uint(ix[0])] = half(cU[i]);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// grid (Dv / 32, Hv), 128 threads: one head's 32 state rows through every sub-chunk; y [T][Hv * Dv] f32.
kernel void gdn_chunk_seq(device const half* kr [[buffer(0)]], device const half* W [[buffer(1)]],
                          device const half* Uv [[buffer(2)]], device const half* A2 [[buffer(3)]],
                          device const float* sc [[buffer(4)]], device float* S [[buffer(5)]], device float* y [[buffer(6)]],
                          constant GdnChunkArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr uint C = 64, D = 128, R = 32, NSG = 4, LB = D + C;
  threadgroup half sB[R * LB];  // row r: [half S[r][0..127] | U[0..63][r]]
  threadgroup half sUd[R * C];  // row r: U[t][r] G_C / G_t
  const uint rb = tg.x, h = tg.y, hk = h / (a.Hv / a.Hk), ldk = a.Hk * D, ldy = a.Hv * D;
  const uint nc = (a.T + C - 1) / C;
  auto tS = tensor<device float, dextents<int32_t, 2>, tensor_inline>(S + ((ulong)h * D + rb * R) * D,
                                                                     dextents<int32_t, 2>(D, R), array<int32_t, 2>{1, int(D)});
  auto tSh = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(D, R), array<int32_t, 2>{1, int(LB)});
  auto tBa = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(LB, R), array<int32_t, 2>{1, int(LB)});
  auto tUd = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sUd, dextents<int32_t, 2>(C, R), array<int32_t, 2>{1, int(C)});
  constexpr auto dA = matmul2d_descriptor(C, R, D, false, true, false);
  constexpr auto dO = matmul2d_descriptor(C, R, LB, false, true, false);
  constexpr auto dS = matmul2d_descriptor(R, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dA, execution_simdgroups<NSG>> opA;
  matmul2d<dO, execution_simdgroups<NSG>> opO;
  matmul2d<dS, execution_simdgroups<NSG>> opS;
  auto tK0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)kr + hk * D, dextents<int32_t, 2>(D, C),
                                                                     array<int32_t, 2>{1, int(ldk)});
  auto cS = opS.template get_destination_cooperative_tensor<decltype(tUd), decltype(tK0), float>();
  cS.load(tS);
  for (uint c = 0; c < nc; ++c) {
    const ulong blk = (ulong)c * a.Hv + h;
#pragma unroll
    for (uint16_t i = 0; i < cS.get_capacity(); ++i)
      if (cS.is_valid_element(i)) {
        const auto ix = cS.get_multidimensional_index(i);
        sB[uint(ix[1]) * LB + uint(ix[0])] = half(cS[i]);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mW = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)W + blk * C * D, dextents<int32_t, 2>(D, C),
                                                                      array<int32_t, 2>{1, int(D)});
    auto cP = opA.template get_destination_cooperative_tensor<decltype(mW), decltype(tSh), float>();
    opA.run(mW, tSh, cP);
    device const float* scb = sc + blk * 2 * C;
#pragma unroll
    for (uint16_t i = 0; i < cP.get_capacity(); ++i)
      if (cP.is_valid_element(i)) {
        const auto ix = cP.get_multidimensional_index(i);
        const uint r = uint(ix[0]), t = uint(ix[1]);
        const float u = float(Uv[(blk * C + t) * D + rb * R + r]) - cP[i];
        sB[r * LB + D + t] = half(u);
        sUd[r * C + t] = half(u * scb[t]);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA2 = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)A2 + blk * C * LB, dextents<int32_t, 2>(LB, C),
                                                                       array<int32_t, 2>{1, int(LB)});
    auto cO = opO.template get_destination_cooperative_tensor<decltype(mA2), decltype(tBa), float>();
    opO.run(mA2, tBa, cO);
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + (ulong)c * C * ldy + h * D + rb * R,
                                                                       dextents<int32_t, 2>(R, int(min(C, a.T - c * C))),
                                                                       array<int32_t, 2>{1, int(ldy)});
    cO.store(tY);
    const float gC = scb[C];
#pragma unroll
    for (uint16_t i = 0; i < cS.get_capacity(); ++i)
      if (cS.is_valid_element(i)) cS[i] *= gC;
    auto mK = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)kr + (ulong)c * C * ldk + hk * D,
                                                                      dextents<int32_t, 2>(D, C), array<int32_t, 2>{1, int(ldk)});
    opS.run(tUd, mK, cS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  cS.store(tS);
}

// ---- greedy pick on the GPU (pipelined decode) ---------------------------------------------------------------
// One threadgroup of 1024 threads over the logits: the largest value (lowest index on ties, as the host loop) and the
// second largest of the multiset, skipping the banned ids. Writes the id to ids[0] (the next step's embedding input)
// and {id, top, second} to out.
struct Top2Args {
  uint n, nb;
  uint banned[8];
};
struct Top2 {
  float v, s;
  uint id;
};
inline Top2 top2_merge(Top2 a, Top2 b) {
  const bool bw = b.v > a.v || (b.v == a.v && b.id < a.id);  // ties: the lower index
  Top2 r;
  r.v = bw ? b.v : a.v;
  r.id = bw ? b.id : a.id;
  r.s = bw ? max(a.v, b.s) : max(a.s, b.v);
  return r;
}
kernel void top2_ban(device const float* x [[buffer(0)]], device uint* ids [[buffer(1)]],
                     device uint* out [[buffer(2)]], constant Top2Args& a [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]]) {
  Top2 t{-INFINITY, -INFINITY, 0};
  const uint per = (a.n + 1023) / 1024, i0 = tid * per, i1 = min(i0 + per, a.n);  // a contiguous slice a thread
  for (uint i = i0; i < i1; ++i) {
    const float v = x[i];
    if (!(v > t.s)) continue;
    bool ban = false;
    for (uint b = 0; b < a.nb; ++b) ban = ban || a.banned[b] == i;
    if (ban) continue;
    if (v > t.v) {
      t.s = t.v;
      t.v = v;
      t.id = i;
    } else {
      t.s = v;
    }
  }
  threadgroup Top2 sh[1024];
  sh[tid] = t;
  for (uint w = 512; w > 0; w >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < w) sh[tid] = top2_merge(sh[tid], sh[tid + w]);
  }
  if (tid == 0) {
    ids[0] = sh[0].id;
    out[0] = sh[0].id;
    out[1] = as_type<uint>(sh[0].v);
    out[2] = as_type<uint>(sh[0].s);
  }
}

// ---- the DFlash2 drafter (speculative decode) ----------------------------------------------------------------
// Rows of a strided f32 matrix to another: dst[r][c] = src[r][c] (the target's feature capture, the verify's saved
// GDN inputs). grid (cols, rows).
struct CopyArgs {
  uint cols, lds, ldd;
};
kernel void copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.cols) return;
  dst[(ulong)gid.y * a.ldd + gid.x] = src[(ulong)gid.y * a.lds + gid.x];
}

// The drafter's grouped convolution around attention and MLP: out[n][c] = (base[2s][c] + cf[g]) h[n][c] +
// (n % block >= 1 ? (base[2s+1][c] + cf[groups + g]) h[n-1][c] : 0), g = c / (C / groups), cf = coef[n] + 2s groups.
struct GconvArgs {
  uint C, groups, block, side;
};
kernel void draft_gconv(device const float* h [[buffer(0)]], device const float* coef [[buffer(1)]],
                        device const float* base [[buffer(2)]], device float* out [[buffer(3)]],
                        constant GconvArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, n = gid.y;
  if (c >= a.C) return;
  const uint grp = c / (a.C / a.groups);
  device const float* cf = coef + (ulong)n * 4 * a.groups + a.side * 2 * a.groups;
  float v = (base[(a.side * 2) * a.C + c] + cf[grp]) * h[(ulong)n * a.C + c];
  if (n % a.block >= 1) v = fma(base[(a.side * 2 + 1) * a.C + c] + cf[a.groups + grp], h[(ulong)(n - 1) * a.C + c], v);
  out[(ulong)n * a.C + c] = v;
}

// Per-head RMSNorm (plain weight) and NeoX RoPE over the whole 128-dim head at positions pos0 + row, in place.
// One threadgroup of 128 per (head, row).
struct DRopeArgs {
  uint ld, pos0;
  float theta, eps;
};
kernel void draft_qk_rope(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          constant DRopeArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4], xs[128];
  device float* p = x + (ulong)tg.y * a.ld + tg.x * 128;
  const float v = p[d];
  const float ss = simd_sum(v * v);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = red[0] + red[1] + red[2] + red[3];
  xs[d] = v * rsqrt(tot / 128.0f + a.eps) * w[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint i = d % 64;
  const float inv_freq = pow(a.theta, -2.0f * float(i) / 128.0f);
  const float ang = float(a.pos0 + tg.y) * inv_freq;
  const float sn = precise::sin(ang), cs = precise::cos(ang);
  p[d] = d < 64 ? xs[d] * cs - xs[d + 64] * sn : xs[d] * cs + xs[d - 64] * sn;
}

// k, v rows [n][KV*128] -> the ring [slot][KV*128], slot = (pos0 + row) % ring. grid (KV*128, n).
struct DStoreArgs {
  uint w, pos0, ring;
};
kernel void draft_store_kv(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                           device float* kc [[buffer(2)]], device float* vc [[buffer(3)]],
                           constant DStoreArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.w) return;
  const ulong s = (ulong)((a.pos0 + gid.y) % a.ring) * a.w + gid.x;
  kc[s] = k[(ulong)gid.y * a.w + gid.x];
  vc[s] = v[(ulong)gid.y * a.w + gid.x];
}

// Non-causal block attention: query row j (position L + j) over the ring's positions max(0, L + j - wl) .. L + B - 1
// (the block's own keys were stored at L .. L + B - 1 first). One threadgroup per (row, kv head), one simdgroup per
// query head of the group (G = 4), 8 keys interleaved over 8 lanes' groups... kept simple: each simdgroup walks all
// keys with an online softmax, lane l owning dims 4l .. 4l + 3, and 8 simdgroups split the keys (2 per head) and merge.
struct DAttnArgs {
  uint L, B, wl, ring, Hq, KV;
};
kernel void draft_attn(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],
                       device const float* vc [[buffer(2)]], device float* out [[buffer(3)]],
                       constant DAttnArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float wm[8], wl[8], wacc[8][128];
  const uint j = tg.x, kvh = tg.y, g = sg % 4, half_ = sg / 4;  // 8 simdgroups: head g, key half half_
  const uint w = a.KV * 128;
  const int lo = max(0, int(a.L + j) - int(a.wl));
  const uint hi = a.L + a.B;
  const uint n = hi - uint(lo), mid = uint(lo) + n / 2;
  const uint k0 = half_ ? mid : uint(lo), k1 = half_ ? hi : mid;
  float4 qv = *(device const float4*)(q + ((ulong)j * a.Hq + kvh * 4 + g) * 128 + lane * 4) * rsqrt(128.0f);
  float4 acc = 0;
  float mx = -INFINITY, l = 0;
  for (uint p = k0; p < k1; ++p) {
    const ulong o = (ulong)(p % a.ring) * w + kvh * 128 + lane * 4;
    const float s = simd_sum(dot(qv, *(device const float4*)(kc + o)));
    const float m2 = max(mx, s);
    const float f = exp(mx - m2), e = exp(s - m2);
    l = l * f + e;
    acc = acc * f + e * *(device const float4*)(vc + o);
    mx = m2;
  }
  if (lane == 0) { wm[sg] = mx; wl[sg] = l; }
  *(threadgroup float4*)(&wacc[sg][lane * 4]) = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half_) return;
  const uint o2 = sg + 4;
  const float m = max(wm[sg], wm[o2]);
  const float f0 = wm[sg] == -INFINITY ? 0.0f : exp(wm[sg] - m), f1 = wm[o2] == -INFINITY ? 0.0f : exp(wm[o2] - m);
  const float lt = wl[sg] * f0 + wl[o2] * f1;
  const float4 r = (*(threadgroup float4*)(&wacc[sg][lane * 4]) * f0 + *(threadgroup float4*)(&wacc[o2][lane * 4]) * f1) / lt;
  *(device float4*)(out + ((ulong)j * a.Hq + kvh * 4 + g) * 128 + lane * 4) = r;
}

// The top 16 of each logits row, largest first (ties to the lower id). One threadgroup of 1024 per row: a sorted
// top 16 a thread over a contiguous slice, then 16 rounds of a threadgroup argmax over the threads' heads.
struct TopkArgs {
  uint n;
};
inline bool tk_better(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }
kernel void topk16_rows(device const float* x [[buffer(0)]], device float* vals [[buffer(1)]],
                        device uint* ids [[buffer(2)]], constant TopkArgs& a [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint nt [[threads_per_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  // nt is the pipeline's limit rounded to whole simdgroups (1024 on Apple 9/10, 832 on an M2 Ultra), at most 32 simdgroups
  float tv[16];
  uint ti[16];
  for (uint k = 0; k < 16; ++k) { tv[k] = -INFINITY; ti[k] = 0xFFFFFFFFu; }
  device const float* xr = x + (ulong)row * a.n;
  const uint per = (a.n + nt - 1) / nt, i0 = min(tid * per, a.n), i1 = min(i0 + per, a.n);
  for (uint i = i0; i < i1; ++i) {
    const float v = xr[i];
    if (!(v > tv[15])) continue;  // ids rise within a slice: an equal value never displaces an earlier one
    uint k = 15;
    while (k > 0 && v > tv[k - 1]) { tv[k] = tv[k - 1]; ti[k] = ti[k - 1]; --k; }
    tv[k] = v;
    ti[k] = i;
  }
  threadgroup float sv[32];
  threadgroup uint si[32], win[1];
  uint head = 0;
  for (uint r = 0; r < 16; ++r) {
    float bv = head < 16 ? tv[head] : -INFINITY;
    uint bi = head < 16 ? ti[head] : 0xFFFFFFFFu;
    for (uint off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (tk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float b = sv[0];
      uint bix = si[0];
      for (uint s = 1; s < nsg; ++s)
        if (tk_better(sv[s], si[s], b, bix)) { b = sv[s]; bix = si[s]; }
      vals[row * 16 + r] = b;
      ids[row * 16 + r] = bix;
      win[0] = bix;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head < 16 && ti[head] == win[0]) ++head;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// The selector's lattice: score[e][p][c] = unary[e][c] + sum_r P[pred(e, p)][r] hp[e][r] S[cand[e][c]][r],
// pred(0, p) = the anchor, pred(e, p) = cand[e - 1][p]. Codebooks bfloat [vocab][256]. One threadgroup of 256 per e.
kernel void selector_lattice(device const float* hp [[buffer(0)]], device const uint* cand [[buffer(1)]],
                             device const float* unary [[buffer(2)]], device const ushort* P [[buffer(3)]],
                             device const ushort* S [[buffer(4)]], device float* scores [[buffer(5)]],
                             constant uint& anchor [[buffer(6)]], uint e [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  threadgroup float Ps[16][256], Ss[16][256];  // Ps premultiplied by hp: 32 KB, the threadgroup limit
  const float hv = hp[e * 256 + t];
  for (uint i = 0; i < 16; ++i) {
    const uint pid = e == 0 ? anchor : cand[(e - 1) * 16 + i];
    const uint cid = cand[e * 16 + i];
    Ps[i][t] = as_type<float>(uint(P[(ulong)pid * 256 + t]) << 16) * hv;
    Ss[i][t] = as_type<float>(uint(S[(ulong)cid * 256 + t]) << 16);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p = t / 16, c = t % 16;
  float sum = 0;
  for (uint r = 0; r < 256; ++r) sum = fma(Ps[p][r], Ss[c][r], sum);
  scores[(e * 16 + p) * 16 + c] = unary[e * 16 + c] + sum;
}

// x[i] += y[i] (the drafter's residual).
kernel void add_rows(device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
  if (i < n) x[i] += y[i];
}

// ---- The drafter's sparse head (BACKLOG 19; the CUDA path is core/sparse_head.cu) ----
// Per draft step: p = h . vt^T (E x 256), approx[n] = max over the E rows of p[m] . us[n], the `dynamic` best rows
// that no mask marks (a two-level 12-bit radix select on order-preserving keys, every tie at 24 bits taken), joined
// with the marked rows (the fixed list and the session's context vocabulary) in id order and clamped to cap. The
// head then scores only those rows (gemv_tcg, the full head's arithmetic per row) and the top 16 maps back to ids.
struct ShArgs {
  uint N, K, E, cap, dynamic, level, ntg, pad;
};
inline uint sh_key(float f) {
  const uint b = as_type<uint>(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// one simdgroup per rank row r
kernel void sh_proj(device const float* x [[buffer(0)]], device const bfloat* vt [[buffer(1)]],
                    device float* p [[buffer(2)]], constant ShArgs& a [[buffer(3)]],
                    uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float acc[16];
  for (uint m = 0; m < 16; ++m) acc[m] = 0.0f;
  device const bfloat4* v4 = (device const bfloat4*)(vt + (ulong)r * a.K);
  for (uint k4 = lane; k4 < a.K / 4; k4 += 32) {
    const float4 w = float4(v4[k4]);
    for (uint m = 0; m < a.E; ++m) acc[m] += dot(w, ((device const float4*)(x + (ulong)m * a.K))[k4]);
  }
  for (uint m = 0; m < a.E; ++m) {
    const float t = simd_sum(acc[m]);
    if (lane == 0) p[m * 256 + r] = t;
  }
}
// keys[n]: 0 for a marked row, else the key of max_m p[m] . us[n]; a simdgroup per row, 8 rank values a lane
kernel void sh_approx(device const float* p [[buffer(0)]], device const bfloat* us [[buffer(1)]],
                      device const uchar* mask [[buffer(2)]], device uint* keys [[buffer(3)]],
                      constant ShArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ps[16 * 256];
  for (uint i = tid; i < a.E * 256; i += 256) ps[i] = p[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < 16; ++q) {  // 128 rows a threadgroup: p is read once per 128 rows
    const uint n = (tg * 8 + sg) * 16 + q;
    if (n >= a.N) return;
    if (mask[n]) {
      if (lane == 0) keys[n] = 0;
      continue;
    }
    device const bfloat4* u4 = (device const bfloat4*)(us + (ulong)n * 256) + lane * 2;
    const float4 u0 = float4(u4[0]), u1 = float4(u4[1]);
    float best = -INFINITY;
    for (uint m = 0; m < a.E; ++m) {
      threadgroup const float4* pm = (threadgroup const float4*)(ps + m * 256) + lane * 2;
      best = max(best, simd_sum(dot(u0, pm[0]) + dot(u1, pm[1])));
    }
    if (lane == 0) keys[n] = sh_key(best);
  }
}
// level 0: bins of the top 12 bits; level 1: bits 8..19 of the keys whose top 12 match state[0]
kernel void sh_hist(device const uint* keys [[buffer(0)]], device atomic_uint* hist [[buffer(1)]],
                    device const uint* state [[buffer(2)]], constant ShArgs& a [[buffer(3)]],
                    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint h[4096];
  for (uint i = tid; i < 4096; i += 1024) atomic_store_explicit(&h[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint shift = a.level ? 8u : 20u, pmask = a.level ? 0xFFF00000u : 0u, prefix = a.level ? state[0] : 0u;
  for (uint n = gid; n < a.N; n += gsz) {
    const uint k = keys[n];
    if (k != 0 && (k & pmask) == prefix) atomic_fetch_add_explicit(&h[(k >> shift) & 4095u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 4096; i += 1024) {
    const uint c = atomic_load_explicit(&h[i], memory_order_relaxed);
    if (c) atomic_fetch_add_explicit(&hist[a.level * 4096 + i], c, memory_order_relaxed);
  }
}
// one threadgroup of 1024: the bin the dynamic-th best key falls in; clears the level's bins for the next step.
// state: [0] the prefix, [1] the keys still wanted, [2] the threshold (level 1)
kernel void sh_find(device uint* hist [[buffer(0)]], device uint* state [[buffer(1)]], constant ShArgs& a [[buffer(2)]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint part[1024];
  device uint* h = hist + a.level * 4096;
  const uint b0 = tid * 4;
  const uint c0 = h[b0], c1 = h[b0 + 1], c2 = h[b0 + 2], c3 = h[b0 + 3];
  part[tid] = c0 + c1 + c2 + c3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const uint want = a.level ? state[1] : a.dynamic;
    uint above = 0;
    int c = 1023;
    for (; c > 0 && above + part[c] < want; --c) above += part[c];
    int b = c * 4 + 3;
    for (; b > c * 4 && above + h[b] < want; --b) above += h[b];
    const uint shift = a.level ? 8u : 20u;
    const uint prefix = (a.level ? state[0] : 0u) | (uint(b) << shift);
    state[0] = prefix;
    state[1] = want > above ? want - above : 0;
    if (a.level) state[2] = prefix;
  }
  threadgroup_barrier(mem_flags::mem_device);
  h[b0] = 0;
  h[b0 + 1] = 0;
  h[b0 + 2] = 0;
  h[b0 + 3] = 0;
}
inline bool sh_flag(device const uint* keys, device const uchar* mask, uint n, uint thr) {
  return mask[n] != 0 || (keys[n] != 0 && thr != 0 && keys[n] >= thr);
}
// threadgroups of 1024 rows: the count of selected rows in each
kernel void sh_count(device const uint* keys [[buffer(0)]], device const uchar* mask [[buffer(1)]],
                     device const uint* state [[buffer(2)]], device uint* counts [[buffer(3)]],
                     constant ShArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint ss[32];
  const uint n = tg * 1024 + tid;
  const uint f = n < a.N && sh_flag(keys, mask, n, state[2]) ? 1u : 0u;
  const uint s = simd_sum(f);
  if (lane == 0) ss[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint t = 0;
    for (uint i = 0; i < 32; ++i) t += ss[i];
    counts[tg] = t;
  }
}
// the selected rows' ids in id order (each block's offset the sum of the counts before it), clamped to cap
kernel void sh_write(device const uint* keys [[buffer(0)]], device const uchar* mask [[buffer(1)]],
                     device const uint* state [[buffer(2)]], device const uint* counts [[buffer(3)]],
                     device uint* rows [[buffer(4)]], device uint* nrows [[buffer(5)]], constant ShArgs& a [[buffer(6)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint ss[32], so[32];
  threadgroup uint offs;
  // the offset: the counts of the blocks before this one
  uint c = 0;
  for (uint i = tid; i < tg; i += 1024) c += counts[i];
  c = simd_sum(c);
  if (lane == 0) ss[sg] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint t = 0;
    for (uint i = 0; i < 32; ++i) t += ss[i];
    offs = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = tg * 1024 + tid;
  const uint f = n < a.N && sh_flag(keys, mask, n, state[2]) ? 1u : 0u;
  const uint ex = simd_prefix_exclusive_sum(f), tot = simd_sum(f);
  if (lane == 0) ss[sg] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint t = offs;
    for (uint i = 0; i < 32; ++i) {
      so[i] = t;
      t += ss[i];
    }
    if (tg == a.ntg - 1) nrows[0] = min(t, a.cap);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint idx = so[sg] + ex;
  if (f && idx < a.cap) rows[idx] = n;
}
// the top 16's columns back to token ids
kernel void sh_ids(device const uint* rows [[buffer(0)]], device uint* ids [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
  if (i < n) ids[i] = rows[ids[i]];
}

// layout_probe: the per-thread element map of the cooperative destination attn_flash2 uses (a 64x64 float tile from
// bfloat 64x256 by 256x64 over 8 simdgroups, operand types as there) and of the simdgroup 8x8 matrices gemv8 fills by
// thread_elements(). out: [256 threads][17] (row << 16 | col per element, ~0 when not valid, then the capacity), then
// [32 lanes][4] (the values a lane holds of a half and of a float 8x8 loaded from m[i][j] = 8i + j). One threadgroup of 256.
kernel void layout_probe(device bfloat* qg [[buffer(0)]], device uint* out [[buffer(1)]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256, BR = 64, BC = 64, NSG = 8;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qg, dextents<int32_t, 2>(D, BR), array<int32_t, 2>{1, int(D)});
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qg, dextents<int32_t, 2>(D, BC), array<int32_t, 2>{1, int(D)});
  constexpr auto d1 = matmul2d_descriptor(BR, BC, D, false, true, false);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  auto mQ = tQ.slice(0, 0);
  auto mK0 = tK.slice(0, 0);
  auto cS = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
  for (uint16_t i = 0; i < 16; ++i) {
    uint v = ~0u;
    if (i < cS.get_capacity() && cS.is_valid_element(i)) {
      const auto ix = cS.get_multidimensional_index(i);
      v = (uint(ix[1]) << 16) | uint(ix[0]);
    }
    out[tid * 17 + i] = v;
  }
  out[tid * 17 + 16] = uint(cS.get_capacity());
  threadgroup half mh[64];
  threadgroup float mf[64];
  if (tid < 64) {
    mh[tid] = half(tid);
    mf[tid] = float(tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    simdgroup_half8x8 A;
    simdgroup_float8x8 F;
    simdgroup_load(A, mh, 8);
    simdgroup_load(F, mf, 8);
    device uint* p = out + 256 * 17 + lane * 4;
    p[0] = uint(float(A.thread_elements()[0]));
    p[1] = uint(float(A.thread_elements()[1]));
    p[2] = uint(F.thread_elements()[0]);
    p[3] = uint(F.thread_elements()[1]);
  }
}

// layout_probe_w: the same map for attn_flash2w's 64x128 QK^T (bfloat 64x256 by 256x128, 8 simdgroups). out: [256][33]
// (32 elements, then the capacity).
kernel void layout_probe_w(device bfloat* qg [[buffer(0)]], device uint* out [[buffer(1)]],
                           uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint D = 256, BR = 64, W2 = 128, NSG = 8;
  auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qg, dextents<int32_t, 2>(D, BR), array<int32_t, 2>{1, int(D)});
  auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qg, dextents<int32_t, 2>(D, W2), array<int32_t, 2>{1, int(D)});
  constexpr auto d1 = matmul2d_descriptor(BR, W2, D, false, true, false);
  matmul2d<d1, execution_simdgroups<NSG>> op1;
  auto mQ = tQ.slice(0, 0);
  auto mK0 = tK.slice(0, 0);
  auto cS = op1.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
  for (uint16_t i = 0; i < 32; ++i) {
    uint v = ~0u;
    if (i < cS.get_capacity() && cS.is_valid_element(i)) {
      const auto ix = cS.get_multidimensional_index(i);
      v = (uint(ix[1]) << 16) | uint(ix[0]);
    }
    out[tid * 33 + i] = v;
  }
  out[tid * 33 + 32] = uint(cS.get_capacity());
}

// Neural Engine slice: the post-norm rows [T][H] float -> half [H][S] channel-major (zero from row T); one thread per value.
kernel void ane_in(device const float* x [[buffer(0)]], device half* out [[buffer(1)]], constant uint3& a [[buffer(2)]],
                   uint2 i [[thread_position_in_grid]]) {  // a = {H, T, S}; i = (t, c)
  if (i.x >= a.z || i.y >= a.x) return;
  out[(ulong)i.y * a.z + i.x] = i.x < a.y ? half(clamp(x[(ulong)i.x * a.x + i.y], -65504.0f, 65504.0f)) : half(0);
}

// The slice's output half [H][S] added into the residual rows h [T][H] float.
kernel void ane_add(device const half* y [[buffer(0)]], device float* h [[buffer(1)]], constant uint3& a [[buffer(2)]],
                    uint2 i [[thread_position_in_grid]]) {  // a = {H, T, S}; i = (t, c)
  if (i.x >= a.y || i.y >= a.x) return;
  h[(ulong)i.x * a.x + i.y] += float(y[(ulong)i.y * a.z + i.x]);
}

// ---- Qwen3.8-Flash-Next's DeltaNet block (flash_next.mm): four residual streams a token ------------------------------

// A float's magnitude bits as m * 2^(l - 149), m below 2^24; subnormals have l = 0 too.
static inline uint4 f32_m(uint4 a) { return (a & 0x7FFFFFu) | (uint4(a > 0x7FFFFFu) << 23); }
static inline uint4 f32_l(uint4 a) { return max(a >> 23, 1u) - 1u; }

// Rounds activations to the format of an MXFP8 projection's weights: 32 values share the smallest power of two 2^k that
// keeps them within E4M3's 448; ties go to even. On the bits, because the GPU has no float for 2^k or a step below
// 2^-126, while the values themselves are floats: 32 times 2^-110 have k = -118 and come back as they are.
kernel void mxfp8_round(device const uint4* x [[buffer(0)]], device uint4* y [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  uint4 top = 0;
  for (uint j = 0; j < 8; ++j) top = max(top, x[(ulong)i * 8 + j] & 0x7FFFFFFFu);
  top = max(max(top.x, top.y), max(top.z, top.w));
  // Exponents count from 2^-149, the smallest float. A mantissa above 1.75 carries: k = ceil(log2(top / 448)).
  const uint m0 = f32_m(top).x, z0 = clz(m0);
  const int k = int(f32_l(top).x + 31 - z0) - 8 + int(m0 << z0 > 0xE0000000u);
  for (uint j = 0; j < 8; ++j) {
    const uint4 v = x[(ulong)i * 8 + j], a = v & 0x7FFFFFFFu, m = f32_m(a), l = f32_l(a);
    // Three mantissa bits below the value's own exponent, which stops at E4M3's smallest, k - 6: d bits of m go.
    const uint4 d = uint4(clamp(max(int4(l + 31 - clz(m)), k - 6) - 3 - int4(l), 0, 25));
    const uint4 q = m >> d, rest = m - (q << d);
    const uint4 r = (q + uint4(2 * rest + (q & 1) > (uint4(1) << d))) << d;  // 0, or 2^23 and more when l > 0
    y[(ulong)i * 8 + j] = (v & 0x80000000u) | select((l << 23) + r, uint4(0), r == 0);
  }
}

// MXFP8 [N][K] E4M3 bytes, 32 values of a row times 2^(their scale byte - 127); x is rounded already (mxfp8_round).
// Weights and scales at a 4-byte boundary. One simdgroup a row, 32 values a lane and step.
// The scale goes on the weights, in two factors: the GPU reads a float below 2^-126 as zero, and 2^(byte - 127) is one
// at byte 0, the smallest weights below byte 10. So blocks under byte 64 are summed 2^16 larger, those from 192 on 2^16
// smaller. Exact where the products w x and every sum of them, a lane's too, are 0 or normal floats: for the scales a stage
// may hold and the activations named there (stage_ranges.hpp). The scale 255 and the codes 0x7F and 0xFF are not numbers,
// and neither is a row's product with one: a look at the codes at load would page in 0.98 GB a stage.
kernel void gemv_mxfp8(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
                       device const uchar* sc [[buffer(2)]], device float* y [[buffer(3)]],
                       constant GemvArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8 + sg;
  if (n >= a.N) return;
  const uint rows = min(kRows, a.rows - tg.y * 8);
  x += (ulong)tg.y * 8 * a.ldx;
  y += (ulong)tg.y * 8 * a.ldy;
  device const packed_uint4* wp = (device const packed_uint4*)(w + (ulong)n * a.K);
  device const uchar* sr = sc + (ulong)n * (a.K / 32);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint s = lane; s < a.K / 32; s += 32) {
    const uint4 q[2] = {uint4(wp[2 * s]), uint4(wp[2 * s + 1])};
    const int byte = sr[s], more = byte < 64 ? 16 : byte < 192 ? 0 : -16;
    const float up = as_type<float>(uint(byte + 8 + more) << 23);  // fp8x2's 2^8 with it
    // Seven set bits and one more carry into the eighth.
    const uint4 nan = (((q[0] & 0x7F7F7F7Fu) + 0x01010101u) | ((q[1] & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
    const float back = byte == 255 || any(nan != 0) ? NAN : as_type<float>(uint(127 - more) << 23);
    float2 v[16];
    for (uint i = 0; i < 8; ++i) {
      const uint word = q[i / 4][i % 4];
      v[2 * i] = fp8x2(word) * up;
      v[2 * i + 1] = fp8x2(word >> 16) * up;
    }
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = (device const float4*)(x + (ulong)m * a.ldx + s * 32);
      float b = 0;
      for (uint i = 0; i < 8; ++i) {
        const float4 xa = xr[i];
        b += dot(v[2 * i], xa.xy) + dot(v[2 * i + 1], xa.zw);
      }
      acc[m] += back * b;
    }
  }
  gemv_store(y, a, rows, n, acc, 1.0f, lane);
}

// y *= sigmoid(z). Its own pass: as one more mode of rmsnorm_rows it made the other modes up to 5.5 % slower.
kernel void sigmoid_mul(device float* y [[buffer(0)]], device const float* z [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  y[i] *= 1.0f / (1.0f + exp(-z[i]));
}

kernel void silu_rows(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  const float v = x[i];
  x[i] = v / (1.0f + exp(-v));
}

// The block's input [T][D]: the mean over a token's streams of sigmoid(g) times the normed stream; both [T][S][D].
kernel void stream_mean(device const float* g [[buffer(0)]], device const float* n [[buffer(1)]],
                        device float* out [[buffer(2)]], constant uint2& a [[buffer(3)]],  // a = {D, S}
                        uint2 i [[thread_position_in_grid]]) {
  float sum = 0;
  for (uint s = 0; s < a.y; ++s) {
    const ulong at = ((ulong)i.y * a.y + s) * a.x + i.x;
    sum += n[at] / (1.0f + exp(-g[at]));
  }
  out[(ulong)i.y * a.x + i.x] = sum / float(a.y);
}

// h [T][S][D] += the block's output y [T][D] times 2 sigmoid(g [T][S]).
kernel void stream_inject(device const float* g [[buffer(0)]], device const float* y [[buffer(1)]],
                          device float* h [[buffer(2)]], constant uint2& a [[buffer(3)]],
                          uint3 i [[thread_position_in_grid]]) {
  const uint row = i.z * a.y + i.y;
  h[(ulong)row * a.x + i.x] += y[(ulong)i.z * a.x + i.x] * (2.0f / (1.0f + exp(-g[row])));
}

// gdn_gates for decays that reach exp(A_log) = 158: log(1 + e) alone would be off by up to 6e-8, times 158 at every token.
kernel void gdn_gates_log1p(device float* av [[buffer(0)]], device float* bv [[buffer(1)]],
                            device const float* A_log [[buffer(2)]], device const float* dt_bias [[buffer(3)]],
                            constant uint& H [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const float x = av[i] + dt_bias[i % H], e = exp(x), u = 1.0f + e;
  const float sp = x > 20.0f ? x : u == 1.0f ? e : log(u) * (e / (u - 1.0f));
  av[i] = exp(-exp(A_log[i % H]) * sp);
  bv[i] = 1.0f / (1.0f + exp(-bv[i]));
}

// Packed NVFP4 rows (gathered from the n-gram table) to f32, the global scale included. One thread per 32 values.
kernel void nvfp4_rows(device const uint4* w [[buffer(0)]], device const ushort* sc [[buffer(1)]],
                       device float2* out [[buffer(2)]], constant float& scale [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  const uint4 q = w[i];
  const uint sv = sc[i];
  const float s0 = e4m3(sv & 0xFFu) * kFp4Unscale, s1 = e4m3(sv >> 8) * kFp4Unscale;
  for (uint k = 0; k < 4; ++k)
    for (uint j = 0; j < 4; ++j) out[(ulong)i * 16 + k * 4 + j] = fp4x2(q[k] >> (8 * j)) * (k < 2 ? s0 : s1) * scale;
}

// ---- Qwen3.8-Flash-Next's mixture of experts (flash_next_moe.mm) ----------------------------------------------------
// A token takes the ten experts of its largest router values. A (token, place) pair is one row of an expert's three
// products; the pairs of one expert run together, up to 8 rows a threadgroup, so its weights are read once for them.
constant constexpr uint kPicks = 10;

// Each token's kPicks largest router values, the lower expert first among equals, and their softmax over the kPicks.
kernel void moe_route(device const float* x [[buffer(0)]], device uint* expert [[buffer(1)]],
                      device float* weight [[buffer(2)]], constant uint& E [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
  x += (ulong)t * E;
  uint id[kPicks];
  float v[kPicks];
  for (uint e = 0; e < E; ++e) {
    if (e >= kPicks && !(x[e] > v[kPicks - 1])) continue;
    uint at = min(e, kPicks - 1);
    for (; at > 0 && x[e] > v[at - 1]; --at) v[at] = v[at - 1], id[at] = id[at - 1];
    v[at] = x[e], id[at] = e;
  }
  float sum = 0;
  for (uint i = 0; i < kPicks; ++i) sum += exp(v[i] - v[0]);
  for (uint i = 0; i < kPicks; ++i) {
    expert[(ulong)t * kPicks + i] = id[i];
    weight[(ulong)t * kPicks + i] = exp(v[i] - v[0]) / sum;
  }
}

struct MoeBatch {
  uint expert, first, rows;  // rows of the sorted pairs from `first` on
};
struct MoeArgs {
  uint D, M, E, pairs, batch;  // batch: the rows a threadgroup takes, kRows
};

// Sorts the pairs by expert and cuts them into batches; writes the threadgroup counts of the two expert products.
// One thread: a counting sort of 5,120 pairs for a 512-token pass.
kernel void moe_plan(device const uint* expert [[buffer(0)]], device uint* order [[buffer(1)]],
                     device MoeBatch* batches [[buffer(2)]], device uint* groups [[buffer(3)]],
                     device uint* start [[buffer(4)]], constant MoeArgs& a [[buffer(5)]]) {
  for (uint e = 0; e <= a.E; ++e) start[e] = 0;
  for (uint p = 0; p < a.pairs; ++p) ++start[expert[p] + 1];
  uint n = 0;
  for (uint e = 0; e < a.E; ++e) {
    const uint rows = start[e + 1];
    for (uint at = 0; at < rows; at += a.batch) batches[n++] = {e, start[e] + at, min(a.batch, rows - at)};
    start[e + 1] += start[e];
  }
  for (uint p = 0; p < a.pairs; ++p) order[start[expert[p]]++] = p;
  groups[0] = (a.M + 7) / 8, groups[1] = n, groups[2] = 1;
  groups[3] = (a.D + 7) / 8, groups[4] = n, groups[5] = 1;
}

// 16 values at NVFP4 precision: an E4M3 multiple of `scale` near a sixth of their largest, times 0, 0.5, 1, 1.5, 2, 3,
// 4 or 6. Halves go to even, as in the format's definition.
inline void nvfp4_block(device const float4* x, device float4* y, float scale) {
  float4 v[4];
  float top = 0;
  for (uint i = 0; i < 4; ++i) {
    v[i] = x[i];
    const float4 m = fabs(v[i]);
    top = max(top, max(max(m.x, m.y), max(m.z, m.w)));
  }
  const float r = min(top / 6.0f / scale, 448.0f);
  const int e = max(int(as_type<uint>(r) >> 23) - 127, -6) - 3;  // three mantissa bits, exponents from -6 on
  const float s = rint(r * as_type<float>((127 - e) << 23)) * as_type<float>((127 + e) << 23) * scale;
  for (uint i = 0; i < 4; ++i) {
    const float4 a = s > 0 ? fabs(v[i]) / s : float4(0);
    const float4 q = select(select(rint(a * 0.5f) * 2.0f, rint(a), a < 4.0f), rint(a * 2.0f) * 0.5f, a < 2.0f);
    y[i] = copysign(min(q, 6.0f) * s, v[i]);
  }
}
// One thread per 16 values.
kernel void nvfp4_round(device const float4* x [[buffer(0)]], device float4* y [[buffer(1)]],
                        constant float& scale [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  nvfp4_block(x + (ulong)i * 4, y + (ulong)i * 4, scale);
}

struct Expert {
  device const uchar* w[3];  // gate, up, down
  device const uchar* sc[3];
  float scale[3];  // the matrices' global scales
  float down_in;   // the down product's input scale
};

// The down products' inputs at NVFP4 precision, in place: each expert has an input scale of its own.
kernel void moe_round(device float4* z [[buffer(0)]], device const uint* expert [[buffer(1)]],
                      device const Expert* experts [[buffer(2)]], constant MoeArgs& a [[buffer(3)]],
                      uint2 i [[thread_position_in_grid]]) {
  device float4* p = z + ((ulong)i.y * (a.M / 16) + i.x) * 4;
  nvfp4_block(p, p, experts[expert[i.y]].down_in);
}

// Adds a lane's share of matrix row n's products with kRows rows x[m] to acc, unscaled (gemv_nvfp4's steps).
inline void expert_row(device const uchar* w, device const uchar* sc, uint n, uint K, uint lane, uint rows,
                       device const float4* thread* x, thread float* acc) {
  device const packed_uint4* wp = (device const packed_uint4*)(w + (ulong)n * (K / 2));
  device const ushort* sr = (device const ushort*)(sc + (ulong)n * (K / 16));
  for (uint s = lane; s < K / 32; s += 32) {
    const uint4 q = uint4(wp[s]);
    const uint sv = sr[s];
    const float s0 = e4m3(sv & 0xFFu), s1 = e4m3(sv >> 8);
    float2 v[16];
    for (uint i = 0; i < 4; ++i)
      for (uint j = 0; j < 4; ++j) v[i * 4 + j] = fp4x2(q[i] >> (8 * j));
    for (uint m = 0; m < kRows; ++m) {
      if (m >= rows) break;
      device const float4* xr = x[m] + s * 8;
      float b0 = 0, b1 = 0;
      for (uint i = 0; i < 4; ++i) {
        const float4 xa = xr[i], xb = xr[i + 4];
        b0 += dot(v[2 * i], xa.xy) + dot(v[2 * i + 1], xa.zw);
        b1 += dot(v[8 + 2 * i], xb.xy) + dot(v[8 + 2 * i + 1], xb.zw);
      }
      acc[m] += s0 * b0 + s1 * b1;
    }
  }
}

// z [pair][M] = silu(gate x) * up x for a batch's pairs; x [T][D] is rounded already.
kernel void moe_gate_up(device const float* x [[buffer(0)]], device const uint* order [[buffer(1)]],
                        device const MoeBatch* batches [[buffer(2)]], device const Expert* experts [[buffer(3)]],
                        device float* z [[buffer(4)]], constant MoeArgs& a [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8 + sg;
  if (n >= a.M) return;
  const MoeBatch b = batches[tg.y];
  device const Expert& e = experts[b.expert];
  device const float4* in[8];
  for (uint m = 0; m < b.rows; ++m) in[m] = (device const float4*)(x + (ulong)(order[b.first + m] / kPicks) * a.D);
  float g[8] = {0, 0, 0, 0, 0, 0, 0, 0}, u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  expert_row(e.w[0], e.sc[0], n, a.D, lane, b.rows, in, g);
  expert_row(e.w[1], e.sc[1], n, a.D, lane, b.rows, in, u);
  for (uint m = 0; m < b.rows; ++m) {
    const float v = simd_sum(g[m]) * kFp4Unscale * e.scale[0], y = simd_sum(u[m]) * kFp4Unscale * e.scale[1];
    if (lane == 0) z[(ulong)order[b.first + m] * a.M + n] = v / (1.0f + exp(-v)) * y;
  }
}

// y [pair][D] = down z.
kernel void moe_down(device const float* z [[buffer(0)]], device const uint* order [[buffer(1)]],
                     device const MoeBatch* batches [[buffer(2)]], device const Expert* experts [[buffer(3)]],
                     device float* y [[buffer(4)]], constant MoeArgs& a [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8 + sg;
  if (n >= a.D) return;
  const MoeBatch b = batches[tg.y];
  device const Expert& e = experts[b.expert];
  device const float4* in[8];
  for (uint m = 0; m < b.rows; ++m) in[m] = (device const float4*)(z + (ulong)order[b.first + m] * a.M);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  expert_row(e.w[2], e.sc[2], n, a.M, lane, b.rows, in, acc);
  for (uint m = 0; m < b.rows; ++m) {
    const float v = simd_sum(acc[m]) * kFp4Unscale * e.scale[2];
    if (lane == 0) y[(ulong)order[b.first + m] * a.D + n] = v;
  }
}

// out [T][D]: the experts' outputs by their weights, and the shared expert's by the sigmoid of its gate.
kernel void moe_sum(device const float* y [[buffer(0)]], device const float* weight [[buffer(1)]],
                    device const float* shared [[buffer(2)]], device const float* gate [[buffer(3)]],
                    device float* out [[buffer(4)]], constant uint& D [[buffer(5)]], uint2 i [[thread_position_in_grid]]) {
  float sum = 0;
  for (uint k = 0; k < kPicks; ++k) {
    const ulong pair = (ulong)i.y * kPicks + k;
    sum += weight[pair] * y[pair * D + i.x];
  }
  const ulong at = (ulong)i.y * D + i.x;
  out[at] = sum + shared[at] * (1.0f / (1.0f + exp(-gate[i.y])));
}

// ---- its n-gram table's injection (flash_next_table.mm) --------------------------------------------------------------
// How far each stream opens for the token's table value: key and stream agree, by a signed square root. A threadgroup a
// stream and token.
kernel void table_open(device const float* key [[buffer(0)]], device const float* h [[buffer(1)]],
                       device float* open [[buffer(2)]], constant uint& D [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  float s = 0;
  for (uint d = tid; d < D; d += 256) s += key[(ulong)row * D + d] * h[(ulong)row * D + d];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid) return;
  s = 0;
  for (uint i = 0; i < 8; ++i) s += part[i];
  s *= rsqrt(float(D));
  open[row] = 1.0f / (1.0f + exp(-sign(s) * sqrt(max(fabs(s), 1e-6f))));
}

// gated [T][S][D]: the token's value in each stream, by how far the stream opens.
kernel void table_gate(device const float* value [[buffer(0)]], device const float* open [[buffer(1)]],
                       device float* gated [[buffer(2)]], constant uint2& a [[buffer(3)]],  // a = {D, S}
                       uint3 i [[thread_position_in_grid]]) {
  const uint row = i.z * a.y + i.y;
  gated[(ulong)row * a.x + i.x] = value[(ulong)i.z * a.x + i.x] * open[row];
}

// Column i of the t-th row of the history and the pass after it.
inline float taps_row(device const float* history, device const float* normed, uint t, uint W, uint i) {
  return t < 9 ? history[(ulong)t * W + i] : normed[(ulong)(t - 9) * W + i];
}
// Adds to h the gated value and silu of four taps, three tokens apart, over its normed rows. history [9][W]: the rows
// before the pass, oldest first; it moves on by T. One thread a column.
kernel void table_taps(device const float* gated [[buffer(0)]], device const float* normed [[buffer(1)]],
                       device float* history [[buffer(2)]], device const float4* w [[buffer(3)]],
                       device float* h [[buffer(4)]], constant uint2& a [[buffer(5)]],  // a = {W, T}
                       uint i [[thread_position_in_grid]]) {
  const uint W = a.x, T = a.y;
  const float4 tap = w[i];
  for (uint t = 0; t < T; ++t) {
    const float o = tap.x * taps_row(history, normed, t, W, i) + tap.y * taps_row(history, normed, t + 3, W, i) +
                    tap.z * taps_row(history, normed, t + 6, W, i) + tap.w * taps_row(history, normed, t + 9, W, i);
    const ulong at = (ulong)t * W + i;
    h[at] += gated[at] + o / (1.0f + exp(-o));
  }
  for (uint t = 0; t < 9; ++t) history[(ulong)t * W + i] = taps_row(history, normed, T + t, W, i);
}

// ---- its sparse attention (flash_next_sparse.mm) --------------------------------------------------------------------
// Four consecutive tokens are a group with one index key. A token reads the groups of the largest scores, all while the
// budget has room, and the tokens after the last whole group.
constant constexpr uint kIndexDim = 128, kGroupTokens = 4, kHead = 256;
struct SparseArgs {
  uint H, KV, IH;      // query heads, key heads, index query heads
  uint budget;         // groups a token may read
  uint pos, T;         // the pass: tokens pos .. pos + T - 1
  uint first;          // the row of the pass that this dispatch starts at
};

// The index key of group pos / 4 + i, which this pass completes: the mean of its tokens' raw keys, normed, turned to
// its first token's position. tail [4][128]: the raw keys of the unfinished group before the pass. One thread a group.
kernel void sparse_group_keys(device const float* raw [[buffer(0)]], device const float* tail [[buffer(1)]],
                              device const float* w [[buffer(2)]], device const float* cs [[buffer(3)]],
                              device const float* sn [[buffer(4)]], device float* index [[buffer(5)]],
                              constant SparseArgs& a [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  const uint token = (a.pos / kGroupTokens + i) * kGroupTokens, ld = (a.IH + 1) * kIndexDim;
  device float* out = index + (ulong)(token / kGroupTokens) * kIndexDim;
  float v[kIndexDim], ss = 0;
  for (uint d = 0; d < kIndexDim; ++d) {
    float sum = 0;
    for (uint j = 0; j < kGroupTokens; ++j)
      sum += token + j < a.pos ? tail[j * kIndexDim + d] : raw[(ulong)(token + j - a.pos) * ld + a.IH * kIndexDim + d];
    v[d] = sum * 0.25f;
    ss += v[d] * v[d];
  }
  const float r = rsqrt(ss / float(kIndexDim) + 1e-6f);
  for (uint d = 0; d < kIndexDim; ++d) v[d] *= r * (1.0f + w[d]);
  for (uint d = 0; d < 32; ++d) {
    const float c = cs[(ulong)token * 32 + d], s = sn[(ulong)token * 32 + d];
    out[d] = v[d] * c - v[d + 32] * s;
    out[d + 32] = v[d + 32] * c + v[d] * s;
  }
  for (uint d = 64; d < kIndexDim; ++d) out[d] = v[d];
}
// The raw keys of the pass's tokens of the group it leaves unfinished; grid {128, tokens}.
kernel void sparse_tail(device const float* raw [[buffer(0)]], device float* tail [[buffer(1)]],
                        constant SparseArgs& a [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
  const uint token = a.pos + a.first + i.y;
  tail[token % kGroupTokens * kIndexDim + i.x] = raw[(ulong)(a.first + i.y) * (a.IH + 1) * kIndexDim + a.IH * kIndexDim + i.x];
}

// score [T][groups]: the sum over the index heads of what is positive of query * key. Grid {groups, T}.
kernel void sparse_score(device const float* q [[buffer(0)]], device const float4* index [[buffer(1)]],
                         device float* score [[buffer(2)]], constant SparseArgs& a [[buffer(3)]],
                         uint2 i [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const uint row = a.first + i.y;
  if (i.x >= (a.pos + row + 1) / kGroupTokens) return;
  device const float4* qr = (device const float4*)(q + (ulong)row * (a.IH + 1) * kIndexDim);
  device const float4* k = index + (ulong)i.x * (kIndexDim / 4);
  float sum = 0;
  for (uint h = 0; h < a.IH; ++h) {
    float d = 0;
    for (uint j = 0; j < kIndexDim / 4; ++j) d += dot(qr[h * (kIndexDim / 4) + j], k[j]);
    sum += max(d, 0.0f);
  }
  score[(ulong)i.y * grid.x + i.x] = sum;
}

// chosen [T][budget]: the groups a token reads, ascending. Scores are never negative, so their bits order as they do: the
// budget-th largest is found bit by bit, everything above it is in, and of its equals the lowest groups.
kernel void sparse_choose(device const uint* score [[buffer(0)]], device uint* chosen [[buffer(1)]],
                          constant SparseArgs& a [[buffer(2)]], constant uint& ld [[buffer(3)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint part[8], above[256], equal[256];
  const uint G = (a.pos + a.first + t + 1) / kGroupTokens;
  chosen += (ulong)(a.first + t) * a.budget;
  score += (ulong)t * ld;
  if (G <= a.budget) {
    for (uint g = tid; g < G; g += 256) chosen[g] = g;
    return;
  }
  uint least = 0;  // the largest value that `budget` scores reach
  for (uint bit = 1u << 30; bit; bit >>= 1) {
    uint n = 0;
    for (uint g = tid; g < G; g += 256) n += score[g] >= (least | bit);
    n = simd_sum(n);
    if (lane == 0) part[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = 0;
    for (uint i = 0; i < 8; ++i) n += part[i];
    if (n >= a.budget) least |= bit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint each = (G + 255) / 256, from = min(tid * each, G), to = min(from + each, G);
  uint up = 0, eq = 0;
  for (uint g = from; g < to; ++g) up += score[g] > least, eq += score[g] == least;
  above[tid] = up, equal[tid] = eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint all = 0;
  up = 0, eq = 0;
  for (uint i = 0; i < 256; ++i) {
    all += above[i];
    if (i < tid) up += above[i], eq += equal[i];
  }
  const uint room = a.budget - all;
  for (uint g = from; g < to; ++g) {
    if (score[g] > least) chosen[up++ + min(eq, room)] = g;
    else if (score[g] == least && eq++ < room) chosen[up + eq - 1] = g;
  }
}

// The j-th token that the token before `n` reads; `whole` tokens of chosen groups come first.
inline uint sparse_token(device const uint* chosen, uint j, uint whole, uint n) {
  return j < whole ? chosen[j / kGroupTokens] * kGroupTokens + j % kGroupTokens : n / kGroupTokens * kGroupTokens + j - whole;
}
// p [T][H][ld]: each query head's product with the j-th token's key. Grid {tokens, KV, T}: the heads that share a key
// head read each key once.
kernel void sparse_match(device const float* q [[buffer(0)]], device const float4* keys [[buffer(1)]],
                         device const uint* chosen [[buffer(2)]], device float* p [[buffer(3)]],
                         constant SparseArgs& a [[buffer(4)]], uint3 i [[thread_position_in_grid]],
                         uint3 grid [[threads_per_grid]]) {
  const uint row = a.first + i.z, n = a.pos + row + 1, whole = min(n / kGroupTokens, a.budget) * kGroupTokens;
  if (i.x >= whole + n % kGroupTokens) return;
  const uint token = sparse_token(chosen + (ulong)row * a.budget, i.x, whole, n), per = a.H / a.KV;
  device const float4* k = keys + ((ulong)token * a.KV + i.y) * (kHead / 4);
  for (uint h = i.y * per; h < (i.y + 1) * per; ++h) {
    device const float4* qr = (device const float4*)(q + ((ulong)row * a.H + h) * 2 * kHead);
    float d = 0;
    for (uint j = 0; j < kHead / 4; ++j) d += dot(qr[j], k[j]);
    p[((ulong)i.z * a.H + h) * grid.x + i.x] = d * 0.0625f;
  }
}
// out [T][H][256]: the softmax of p over the tokens' values, times the sigmoid of the query's gate. A simdgroup a key head
// and token; a lane takes 8 of the 256 values, for all the query heads of the key head.
kernel void sparse_read(device float* p [[buffer(0)]], device const float4* values [[buffer(1)]],
                        device const uint* chosen [[buffer(2)]], device const float* q [[buffer(3)]],
                        device float* out [[buffer(4)]], constant SparseArgs& a [[buffer(5)]],
                        constant uint& ld [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kMost = 16;  // query heads a key head
  const uint row = a.first + tg.y, n = a.pos + row + 1, whole = min(n / kGroupTokens, a.budget) * kGroupTokens;
  const uint tokens = whole + n % kGroupTokens, per = a.H / a.KV;
  p += ((ulong)tg.y * a.H + tg.x * per) * ld;
  float total[kMost];
  for (uint h = 0; h < per; ++h) {
    float top = -INFINITY, sum = 0;
    for (uint j = lane; j < tokens; j += 32) top = max(top, p[(ulong)h * ld + j]);
    top = simd_max(top);
    for (uint j = lane; j < tokens; j += 32) {
      const float e = exp(p[(ulong)h * ld + j] - top);
      p[(ulong)h * ld + j] = e;
      sum += e;
    }
    total[h] = simd_sum(sum);
  }
  threadgroup_barrier(mem_flags::mem_device);
  float4 y[kMost][2];
  for (uint h = 0; h < per; ++h) y[h][0] = y[h][1] = float4(0);
  for (uint j = 0; j < tokens; ++j) {
    const uint token = sparse_token(chosen + (ulong)row * a.budget, j, whole, n);
    device const float4* v = values + ((ulong)token * a.KV + tg.x) * (kHead / 4) + lane * 2;
    const float4 v0 = v[0], v1 = v[1];
    for (uint h = 0; h < per; ++h) {
      const float e = p[(ulong)h * ld + j];
      y[h][0] += e * v0, y[h][1] += e * v1;
    }
  }
  for (uint h = 0; h < per; ++h) {
    const ulong at = (ulong)row * a.H + tg.x * per + h;
    device const float4* gate = (device const float4*)(q + at * 2 * kHead + kHead) + lane * 2;
    device float4* o = (device float4*)(out + at * kHead) + lane * 2;
    for (uint i = 0; i < 2; ++i) o[i] = y[h][i] / total[h] * (1.0f / (1.0f + exp(-gate[i])));
  }
}
