// ragon-metal-kernel-tests: the Metal kernels whose correctness depends on the GPU generation, on synthetic inputs
// (no model). layout: probe_layouts finds the attn_flash2 variant for this GPU's tensor-op tile layout and the
// simdgroup 8x8 map gemv8 assumes. flash2: prefill attention (64-row tiles) and the verify rows (keys split in
// chunks, T 2..10) against a CPU reference, twice, bit for bit equal. topk16: the drafter's per-row top 16 against a
// CPU selection over a vocabulary-sized row with ties, at the threadgroup size the engine dispatches.
// --lay N forces attn_flash2 variant N and --topk-threads N a topk16 threadgroup size: on an M2 Ultra, --lay 0 (the
// kernel before the pair variant) and --topk-threads 1024 (the size dispatched before) fail. Exits 0 when all pass.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backend/metal/device.hpp"

using namespace ragon::metal;

namespace {

struct PrefAttnArgs {
  uint32_t T, Tp, H, D, ldq, qh, pos0, kvp;
  float scale;
};

uint16_t bf16(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
float unbf16(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

// One kv head group (G = 6 query heads), D = 256: q [KV][Tp * G][D] (scaled), k and v [kvp][KV * D] bfloat.
struct Case {
  uint32_t KV = 2, G = 6, D = 256, T, pos0, Tp, kvp;
  std::vector<uint16_t> q, k, v;
  Case(uint32_t T_, uint32_t pos0_, uint32_t Tp_, uint32_t seed) : T(T_), pos0(pos0_), Tp(Tp_) {
    kvp = (pos0 + T + 63) / 64 * 64;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    q.assign(size_t(KV) * Tp * G * D, 0);
    k.assign(size_t(kvp) * KV * D, 0);
    v.assign(size_t(kvp) * KV * D, 0);
    const float sc = 1.0f / std::sqrt(float(D));
    for (uint32_t h = 0; h < KV; ++h)
      for (uint32_t r = 0; r < T * G; ++r)
        for (uint32_t d = 0; d < D; ++d) q[(size_t(h) * Tp * G + r) * D + d] = bf16(2.0f * nd(rng) * sc);
    for (uint32_t j = 0; j < pos0 + T; ++j)
      for (uint32_t x = 0; x < KV * D; ++x) {
        k[size_t(j) * KV * D + x] = bf16(nd(rng));
        v[size_t(j) * KV * D + x] = bf16(nd(rng));
      }
  }
  // o [T][KV * G][D]: causal softmax over keys j <= pos0 + t
  std::vector<float> reference() const {
    std::vector<float> o(size_t(T) * KV * G * D, 0.0f);
    std::vector<double> s(pos0 + T);
    for (uint32_t h = 0; h < KV; ++h)
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t g = 0; g < G; ++g) {
          const uint16_t* qr = &q[(size_t(h) * Tp * G + t * G + g) * D];
          const uint32_t n = pos0 + t + 1;
          double mx = -1e300, l = 0.0;
          for (uint32_t j = 0; j < n; ++j) {
            double a = 0.0;
            for (uint32_t d = 0; d < D; ++d) a += double(unbf16(qr[d])) * unbf16(k[size_t(j) * KV * D + h * D + d]);
            s[j] = a;
            mx = std::max(mx, a);
          }
          for (uint32_t j = 0; j < n; ++j) l += (s[j] = std::exp(s[j] - mx));
          float* orow = &o[(size_t(t) * KV * G + h * G + g) * D];
          for (uint32_t d = 0; d < D; ++d) {
            double a = 0.0;
            for (uint32_t j = 0; j < n; ++j) a += s[j] * unbf16(v[size_t(j) * KV * D + h * D + d]);
            orow[d] = float(a / l);
          }
        }
    return o;
  }
};

View upload(Queue& q, const std::vector<uint16_t>& h) {
  View b = q.alloc(h.size() * 2);
  std::memcpy(b.host<uint16_t>(), h.data(), h.size() * 2);
  return b;
}

// max |x - ref| over the max |ref|; the kernel rounds P to bfloat, so about 1e-2 is the expected error
double rel_err(const std::vector<float>& x, const std::vector<float>& r) {
  double e = 0.0, m = 0.0;
  for (size_t i = 0; i < r.size(); ++i) {
    e = std::max(e, std::isfinite(x[i]) ? std::fabs(double(x[i]) - r[i]) : 1e30);
    m = std::max(m, std::fabs(double(r[i])));
  }
  return e / m;
}

// ---- mmt (the batched verify's tensor-op GEMM) --------------------------------------------------------------
struct GemvArgs {
  uint32_t N, K, ldx, ldy, rows;
  float scale;
  uint32_t add;
  float eps;
  uint32_t npart;
};

float e4m3f(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, int(e) - 7) : std::ldexp(m / 8.0f, -6);
  return b & 0x80u ? -v : v;
}
float e2m1f(uint32_t c) {
  const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return c & 8u ? -t[c & 7u] : t[c & 7u];
}

// Random weights [N][K] in format F (0 NVFP4, 1 Q4, 2 FP8) and their values as the kernels decode them (half).
struct Wts {
  uint32_t F, N, K;
  std::vector<uint8_t> w, sc;
  std::vector<float> val;  // [N][K], already rounded as the kernel's half tile holds them
  Wts(uint32_t F_, uint32_t N_, uint32_t K_, uint32_t seed, bool values = true) : F(F_), N(N_), K(K_) {
    std::mt19937 rng(seed);
    w.resize(F == 2 ? size_t(N) * K : size_t(N) * K / 2);
    for (auto& b : w) {
      b = uint8_t(rng());
      if (F == 2 && (b & 0x7Fu) >= 0x70u) b &= 0xBFu;  // no e4m3 NaN, values up to about 2^7
    }
    if (F == 0) {
      sc.resize(size_t(N) * K / 16);
      for (auto& b : sc) b = uint8_t(0x28 + rng() % 24);  // positive scales 2^-2 .. 2^1
    } else if (F == 1) {
      sc.resize(size_t(N) * K / 64 * 4);
      _Float16* h = reinterpret_cast<_Float16*>(sc.data());
      for (size_t g = 0; g < size_t(N) * K / 64; ++g) {
        h[2 * g] = _Float16(0.01f + 0.04f * float(rng() % 1000) / 1000.0f);
        h[2 * g + 1] = _Float16(-0.3f * float(rng() % 1000) / 1000.0f);
      }
    }
    if (!values) return;
    val.resize(size_t(N) * K);
    for (size_t n = 0; n < N; ++n)
      for (size_t k = 0; k < K; ++k) {
        const size_t i = n * K + k;
        float v;
        if (F == 2) v = e4m3f(w[i]);
        else if (F == 0) v = e2m1f(w[i / 2] >> (4 * (i % 2)) & 15u) * e4m3f(sc[i / 16]);
        else {
          // a 32-bit word holds 8 values: value 2j in nibble j, value 2j + 1 in nibble j + 4
          const uint32_t word = reinterpret_cast<const uint32_t*>(w.data())[i / 8], e = i % 8;
          const uint32_t c = word >> (4 * (e % 2 ? e / 2 + 4 : e / 2)) & 15u;
          const _Float16* h = reinterpret_cast<const _Float16*>(sc.data()) + 2 * (i / 64);
          v = float(_Float16(float(c) * float(h[0]) + float(h[1])));
        }
        val[i] = v;
      }
  }
  View up(Queue& q, const std::vector<uint8_t>& b) const {
    View v = q.alloc(std::max<size_t>(b.size(), 16));
    if (!b.empty()) std::memcpy(v.host<uint8_t>(), b.data(), b.size());
    return v;
  }
};

const char* kFmt[3] = {"nvfp4", "q4", "fp8"};

// mmt at MR rows (16, 32, 64 or 128) split S ways over K: straight into y when S is 1, else partials in part and
// mmt_sum.
void run_mmt(Queue& q, uint32_t F, uint32_t MR, uint32_t S, View xh, View w, View sc, View y, View part, uint32_t N,
             uint32_t K, uint32_t T, float scale) {
  const std::string fn = "mmt" + std::to_string(MR) + "_" + kFmt[F];
  GemvArgs a{N, K, K, N, T, S == 1 ? scale : 1.0f, 0, 0, 0};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn.c_str())];
  bind(e, {xh, w, F == 2 ? w : sc, S == 1 ? y : part});
  bind_args(e, 4, a);
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(N / 64, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  if (S == 1) return;
  const uint32_t sa[4] = {N, T, N, S};
  const float f[2] = {scale, 0};
  [e setComputePipelineState:q.pipe("mmt_sum")];
  bind(e, {part, y});
  [e setBytes:sa length:16 atIndex:2];
  [e setBytes:f length:8 atIndex:3];
  [q.pre(e) dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Against a CPU reference (x and the weights in half, sums in double); row independence: the rows of one lane (8
// rows at 8..15 of a 32-row batch) give the same bits alone at rows 0..7 with the other rows zero, at 32 and at 16
// rows a pass, split 1 and 4 ways; and whether the 16- and 32-row passes agree bit for bit (printed, not required).
void test_mmt(Queue& q) {
  const uint32_t N = 256, K = 1024, T = 64;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<_Float16> x(size_t(T) * K);
  for (auto& v : x) v = _Float16(nd(rng));
  for (uint32_t F = 0; F < 3; ++F) {
    Wts wt(F, N, K, 11 + F);
    View w = wt.up(q, wt.w), sc = wt.up(q, wt.sc), xh = q.alloc(x.size() * 4), xa = q.alloc(x.size() * 4);
    View part = q.alloc(size_t(4) * 2 * T * N * 4);  // x and the partials sized for 128 rows (mmt128), rows >= T zero
    std::memcpy(xh.host<_Float16>(), x.data(), x.size() * 2);
    std::memcpy(xa.host<_Float16>(), x.data() + size_t(8) * K, size_t(8) * K * 2);
    std::vector<float> ref(size_t(T) * N);
    for (uint32_t m = 0; m < T; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        double s = 0;
        for (uint32_t k = 0; k < K; ++k) s += double(float(x[size_t(m) * K + k])) * wt.val[size_t(n) * K + k];
        ref[size_t(m) * N + n] = float(s);
      }
    std::vector<float> alone[2];
    for (uint32_t MR : {32u, 16u, 64u, 128u}) {
      for (uint32_t S : {1u, 4u}) {
        const std::string fn = "mmt" + std::to_string(MR) + "_" + kFmt[F] + " split " + std::to_string(S);
        const uint32_t TT = std::min(T, MR);
        View y = q.alloc(size_t(2) * T * N * 4), ya = q.alloc(size_t(2) * T * N * 4);
        run_mmt(q, F, MR, S, xh, w, sc, y, part, N, K, TT, 1.0f);
        q.sync();
        std::vector<float> got(y.host<float>(), y.host<float>() + size_t(TT) * N);
        const double err = rel_err(got, std::vector<float>(ref.begin(), ref.begin() + size_t(TT) * N));
        check(err < 1e-4, fn + ": max error " + std::to_string(err) + " of max |ref| vs the CPU reference");
        run_mmt(q, F, MR, S, xa, w, sc, ya, part, N, K, 8, 1.0f);
        q.sync();
        check(!std::memcmp(ya.host<float>(), y.host<float>() + size_t(8) * N, size_t(8) * N * 4),
              fn + ": rows 8..15 equal the same rows alone, bit for bit");
        if (S == 1 && MR <= 32) alone[MR == 16].assign(ya.host<float>(), ya.host<float>() + size_t(8) * N);
      }
    }
    std::printf("info mmt16_%s and mmt32_%s on the same 8 rows: %s\n", kFmt[F], kFmt[F],
                alone[0] == alone[1] ? "identical bits" : "different bits");
  }
}

// --gemm-bench: GPU time of one GEMM on the model's shapes: the MLP's NVFP4 up (N 17408 K 5120) and down (N 5120,
// K 17408), and the projections' qkv (N 10240 K 5120) and out (N 5120 K 6144) as Q4 and FP8. Today's solo verify
// (gemv8 at 8 rows; the FP8 rows through the row GEMV) against mmt at 8, 16 and 32 rows, split 1, 2, 4 and 8 ways
// over K. Weights cycle through copies that together exceed the system cache, so every call reads memory.
void gemm_bench(Queue& q) {
  struct Shape { const char* name; uint32_t F, N, K; } shapes[] = {
      {"up", 0, 17408, 5120}, {"down", 0, 5120, 17408}, {"qkv", 1, 10240, 5120}, {"out", 1, 5120, 6144},
      {"qkv", 2, 10240, 5120}, {"out", 2, 5120, 6144}};
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (const Shape& s : shapes) {
    const double vb = s.F == 2 ? 1.0 : s.F == 0 ? 0.5 + 1.0 / 16 : 0.5 + 4.0 / 64;  // bytes a value
    const uint32_t NC = uint32_t(std::max(2.0, std::ceil(300e6 / (double(s.N) * s.K * vb)))), R = 24;
    std::vector<View> ws, ss;
    for (uint32_t c = 0; c < NC; ++c) {
      Wts wt(s.F, s.N, s.K, 100 + c, false);
      ws.push_back(wt.up(q, wt.w));
      ss.push_back(wt.up(q, wt.sc));
    }
    View xh = q.alloc(size_t(128) * s.K * 2), y = q.alloc(size_t(128) * s.N * 4), part = q.alloc(size_t(8) * 128 * s.N * 4);
    View xp = q.alloc(size_t(s.K) * 16 * 4), xf = q.alloc(size_t(32) * s.K * 4);
    for (uint32_t i = 0; i < 32 * s.K; ++i) {
      xf.host<float>()[i] = nd(rng);
      xh.host<_Float16>()[i] = _Float16(xf.host<float>()[i]);
    }
    for (uint32_t i = 32 * s.K; i < 128 * s.K; ++i) xh.host<_Float16>()[i] = _Float16(nd(rng));
    auto timed = [&](const std::string& label, uint32_t T, auto&& enc) {
      double best = 1e30;
      for (int rep = 0; rep < 4; ++rep) {
        for (uint32_t r = 0; r < R; ++r) enc(r % NC);
        const double t = q.sync() / R;
        if (rep) best = std::min(best, t);
      }
      std::printf("  %-4s %-5s %-16s T %2u: %8.1f us  %6.0f GB/s  %5.1f TFLOPS\n", s.name, kFmt[s.F], label.c_str(), T,
                  best * 1e6, double(s.N) * s.K * vb / best / 1e9, 2.0 * s.N * s.K * T / best / 1e12);
    };
    if (s.F != 2) {  // gemv8 at 8 rows: x packed once
      const uint32_t pa[4] = {s.K, 8, s.K, 0};
      id<MTLComputeCommandEncoder> e = q.encoder();
      [e setComputePipelineState:q.pipe("x_pack8")];
      bind(e, {xf, xp});
      [e setBytes:pa length:16 atIndex:2];
      [q.pre(e) dispatchThreads:MTLSizeMake(s.K, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      q.sync();
      timed("gemv8", 8, [&](uint32_t c) {
        GemvArgs a{s.N, s.K, s.K, s.N, 8, 1.0f, 0, 0, 0};
        id<MTLComputeCommandEncoder> e2 = q.encoder();
        [e2 setComputePipelineState:q.pipe(s.F ? "gemv8_q4" : "gemv8_nvfp4")];
        bind(e2, {xp, ws[c], ss[c], y});
        bind_args(e2, 4, a);
        [q.pre(e2) dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
    } else {  // the row GEMV, 8 rows a pass
      timed("gemv_fp8 rows", 8, [&](uint32_t c) {
        GemvArgs a{s.N, s.K, s.K, s.N, 8, 1.0f, 0, 0, 0};
        id<MTLComputeCommandEncoder> e2 = q.encoder();
        [e2 setComputePipelineState:q.pipe("gemv_fp8", 8, 0)];
        bind(e2, {xf, ws[c], y});
        bind_args(e2, 3, a);
        [q.pre(e2) dispatchThreadgroups:MTLSizeMake((s.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
    }
    // verify rows on mmt16/32; a short prompt's or a new turn's rows on mmt64 (48, 64) and mmt128 (128, unsplit)
    for (uint32_t MR : {16u, 32u, 64u, 128u})
      for (uint32_t S : {1u, 2u, 4u, 8u})
        for (uint32_t T : {8u, 16u, 32u, 48u, 64u, 128u}) {
          if (T > MR || T * 2 < MR || (MR == 32 && T < 16) || (MR == 128 && S > 1)) continue;
          timed("mmt" + std::to_string(MR) + " split " + std::to_string(S), T,
                [&](uint32_t c) { run_mmt(q, s.F, MR, S, xh, ws[c], ss[c], y, part, s.N, s.K, T, 1.0f); });
        }
  }
}

std::vector<float> run_prefill(Queue& q, const Case& c, const char* fn) {
  View qb = upload(q, c.q), kb = upload(q, c.k), vb = upload(q, c.v), ob = q.alloc(size_t(c.T) * c.KV * c.G * c.D * 4);
  PrefAttnArgs a{c.T, c.Tp, c.KV * c.G, c.D, 0, 0, c.pos0, c.kvp, 0.0f};
  const uint32_t dbg = 0, sp[2] = {0, 0};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn)];
  bind(e, {qb, kb, vb, ob});
  bind_args(e, 4, a);
  [e setBytes:&dbg length:4 atIndex:5];
  [e setBytes:sp length:8 atIndex:6];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(c.Tp * c.G / 64, c.KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  const float* o = ob.host<float>();
  return std::vector<float>(o, o + size_t(c.T) * c.KV * c.G * c.D);
}

// the verify kernel: keys in chunks of `chunk` over grid x, partials [T][H][nch][2 + D] combined here as attn_combine
std::vector<float> run_split(Queue& q, const Case& c, const char* fn, uint32_t chunk) {
  const uint32_t H = c.KV * c.G, nch = (c.pos0 + c.T + chunk - 1) / chunk, P = 2 + c.D;
  View qb = upload(q, c.q), kb = upload(q, c.k), vb = upload(q, c.v), pb = q.alloc(size_t(c.T) * H * nch * P * 4);
  PrefAttnArgs a{c.T, c.Tp, H, c.D, 0, 0, c.pos0, c.kvp, 0.0f};
  const uint32_t dbg = 0, sp[2] = {chunk, nch};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn)];
  bind(e, {qb, kb, vb, pb});
  bind_args(e, 4, a);
  [e setBytes:&dbg length:4 atIndex:5];
  [e setBytes:sp length:8 atIndex:6];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(nch, c.KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  const float* p = pb.host<float>();
  std::vector<float> o(size_t(c.T) * H * c.D, 0.0f);
  for (uint32_t t = 0; t < c.T; ++t)
    for (uint32_t h = 0; h < H; ++h) {
      const float* pr = p + (size_t(t) * H + h) * nch * P;
      double M = -INFINITY, l = 0.0;
      for (uint32_t k = 0; k < nch; ++k) M = std::max(M, double(pr[k * P]));
      std::vector<double> acc(c.D, 0.0);
      for (uint32_t k = 0; k < nch; ++k) {
        if (pr[k * P] == -INFINITY) continue;
        const double w = std::exp(double(pr[k * P]) - M);
        l += w * pr[k * P + 1];
        for (uint32_t d = 0; d < c.D; ++d) acc[d] += w * pr[k * P + 2 + d];
      }
      for (uint32_t d = 0; d < c.D; ++d) o[(size_t(t) * H + h) * c.D + d] = float(acc[d] / l);
    }
  return o;
}

void test_flash2(Queue& q, int lay) {
  const char* pre = lay == 1 ? "attn_flash2_6p" : "attn_flash2_6";
  const char* ver = lay == 1 ? "attn_flash2_6sp" : "attn_flash2_6s";
  struct P {
    uint32_t T, pos0;
  };
  for (P p : {P{64, 0}, P{100, 37}, P{130, 1000}}) {
    Case c(p.T, p.pos0, (p.T + 63) / 64 * 64, 7 + p.T);
    const std::vector<float> r = c.reference(), x1 = run_prefill(q, c, pre), x2 = run_prefill(q, c, pre);
    const double e = rel_err(x1, r);
    char b[160];
    std::snprintf(b, sizeof b, "flash2 prefill %s T %u pos0 %u: rel err %.2e, rerun %s", pre, p.T, p.pos0, e,
                  x1 == x2 ? "identical" : "DIFFERENT");
    check(e < 2e-2 && x1 == x2, b);
  }
  for (uint32_t T : {2u, 5u, 8u, 9u, 10u})
    for (uint32_t pos0 : {20u, 700u}) {
      Case c(T, pos0, 16, 100 + T + pos0);
      const std::vector<float> r = c.reference(), x1 = run_split(q, c, ver, 256), x2 = run_split(q, c, ver, 256);
      const double e = rel_err(x1, r);
      char b[160];
      std::snprintf(b, sizeof b, "flash2 verify %s T %u pos0 %u: rel err %.2e, rerun %s", ver, T, pos0, e,
                    x1 == x2 ? "identical" : "DIFFERENT");
      check(e < 2e-2 && x1 == x2, b);
    }
}

void test_topk16(Queue& q, uint32_t threads) {
  const uint32_t E = 8, n = 151936;  // the vocabulary of the drafter's full head
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> ud(0, 4000);  // coarse values: many ties, broken by the lower id
  std::vector<float> x(size_t(E) * n);
  for (float& f : x) f = float(ud(rng)) * 0.25f;
  x[5 * n + 12345] = std::nanf("");  // a NaN never wins
  View xb = q.alloc(x.size() * 4), vb = q.alloc(E * 16 * 4), ib = q.alloc(E * 16 * 4);
  std::memcpy(xb.host<float>(), x.data(), x.size() * 4);
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe("topk16_rows")];
  bind(e, {xb, vb, ib});
  [e setBytes:&n length:4 atIndex:3];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  q.sync();
  bool ok = true;
  for (uint32_t r = 0; r < E && ok; ++r) {
    std::vector<uint32_t> idx(n);
    for (uint32_t i = 0; i < n; ++i) idx[i] = i;
    const float* row = &x[size_t(r) * n];
    std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](uint32_t a, uint32_t b) {
      const float va = std::isnan(row[a]) ? -INFINITY : row[a], vb2 = std::isnan(row[b]) ? -INFINITY : row[b];
      return va > vb2 || (va == vb2 && a < b);
    });
    for (uint32_t k = 0; k < 16; ++k)
      if (ib.host<uint32_t>()[r * 16 + k] != idx[k] || vb.host<float>()[r * 16 + k] != row[idx[k]]) ok = false;
  }
  char b[120];
  std::snprintf(b, sizeof b, "topk16_rows at %u threads (pipeline limit %lu): top 16 of %u x %u", threads,
                (unsigned long)[q.pipe("topk16_rows") maxTotalThreadsPerThreadgroup], E, n);
  check(ok, b);
}

}  // namespace

int main(int argc, char** argv) {
  int force_lay = -2;
  uint32_t topk_threads = 0;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--gemm-bench")) bench = true;
    else if (!std::strcmp(argv[i], "--lay") && i + 1 < argc) force_lay = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--topk-threads") && i + 1 < argc) topk_threads = uint32_t(std::atoi(argv[++i]));
    else {
      std::fprintf(stderr, "usage: %s [--lay 0|1] [--topk-threads N] [--gemm-bench]\n", argv[0]);
      return 2;
    }
  }
  Queue q;
  q.open();
  std::printf("device %s\n", [[q.dev name] UTF8String]);
  bool g8 = false;
  const int lay = probe_layouts(q, &g8);
  check(lay >= 0, "probe_layouts: tensor-op tile layout " + std::to_string(lay) + " (0 Apple 9/10, 1 M2 pair, -1 unknown)");
  check(g8, "probe_layouts: simdgroup 8x8 map is the one gemv8 assumes");
  const int use = force_lay >= -1 ? force_lay : lay;
  if (use >= 0) test_flash2(q, use);
  test_topk16(q, topk_threads ? topk_threads : q.threads("topk16_rows", 1024, true));
  test_mmt(q);
  if (bench) gemm_bench(q);
  std::printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
