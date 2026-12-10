// ragon-metal-kernel-tests: the Metal kernels whose correctness depends on the GPU generation, on synthetic inputs
// (no model). layout: probe_layouts finds the attn_flash2 variant for this GPU's tensor-op tile layout and the
// simdgroup 8x8 map gemv8 assumes. flash2: prefill attention (64-row tiles) and the verify rows (keys split in
// chunks, T 2..10) against a CPU reference, twice, bit for bit equal. topk16: the drafter's per-row top 16 against a
// CPU selection over a vocabulary-sized row with ties, at the threadgroup size the engine dispatches. gdn split: the
// GDN conv and recurrence over a turn's rows in two pieces equal one pass bit for bit (the in-forward snapshot).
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

#include "backend/metal/args.hpp"
#include "backend/metal/device.hpp"
#include "backend/metal/model.hpp"
#include "backend/metal/tiles.hpp"

using namespace ragon::metal;

namespace {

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
  // spike: a key 8x larger than the others, so a later key block moves rows' maxima past the lazy-rescale threshold
  Case(uint32_t T_, uint32_t pos0_, uint32_t Tp_, uint32_t seed, uint32_t spike = ~0u) : T(T_), pos0(pos0_), Tp(Tp_) {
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
        k[size_t(j) * KV * D + x] = bf16((j == spike ? 8.0f : 1.0f) * nd(rng));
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
  // the weights as the kernels read them: NVFP4 and FP8 in plane tiles (tiles.hpp), Q4 row-major
  std::vector<uint8_t> tw, tsc;
  void tile() {
    if (F == 1) {
      tw = w;
      tsc = sc;
      return;
    }
    tw.assign(F == 2 ? tiles::fp8_bytes(N, K) : tiles::fp4_bytes(N, K), 0);
    tsc.assign(F == 0 ? tiles::fp4_scale_bytes(N, K) : 0, 0);
    for (size_t t = 0; t < tiles::rows64(N) / 64; ++t) {
      if (F == 2) tiles::pack_fp8_tile(w.data(), N, K, t, tw.data());
      else tiles::pack_fp4_tile(w.data(), sc.data(), N, K, t, tw.data(), tsc.data());
    }
  }
  View dw(Queue& q) {
    if (tw.empty()) tile();
    return up(q, tw);
  }
  View dsc(Queue& q) {
    if (tw.empty()) tile();
    return up(q, tsc);
  }
};

const char* kFmt[3] = {"nvfp4", "q4", "fp8"};

// mmt at MR rows (16, 32, 64 or 128) split S ways over K: straight into y when S is 1, else partials in part and
// mmt_sum.
void run_mmt(Queue& q, uint32_t F, uint32_t MR, uint32_t S, View xh, View w, View sc, View y, View part, uint32_t N,
             uint32_t K, uint32_t T, float scale, const char* sfx = "") {
  const std::string fn = "mmt" + std::to_string(MR) + "_" + kFmt[F] + sfx;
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
    View w = wt.dw(q), sc = wt.dsc(q), xh = q.alloc(x.size() * 4), xa = q.alloc(x.size() * 4);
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
    std::vector<View> ws, ss, wr, sr;  // the weights as the kernels read them (NVFP4/FP8 tiles); row-major (_rm)
    for (uint32_t c = 0; c < NC; ++c) {
      Wts wt(s.F, s.N, s.K, 100 + c, false);
      ws.push_back(wt.dw(q));
      ss.push_back(wt.dsc(q));
      wr.push_back(wt.up(q, wt.w));
      sr.push_back(wt.up(q, wt.sc));
    }
    View xh = q.alloc(size_t(128) * s.K * 2), y = q.alloc(size_t(128) * s.N * 4), part = q.alloc(size_t(8) * 128 * s.N * 4);
    View xp32 = q.alloc(size_t(s.K) * 32 * 2), xf = q.alloc(size_t(32) * s.K * 4), wd = q.alloc(size_t(s.N) * s.K * 2);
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
    const std::string f = kFmt[s.F];
    for (uint32_t T : {8u, 16u, 32u}) {  // the verify GEMV on the matrix units: x as 16/32 half rows, k permuted
      const uint32_t pa[4] = {s.K, T, s.K, 0};
      id<MTLComputeCommandEncoder> e = q.encoder();
      [e setComputePipelineState:q.pipe(s.F == 1 ? "x_half_t_q4" : "x_half_t_nvfp4")];
      bind(e, {xf, xp32});
      [e setBytes:pa length:16 atIndex:2];
      [q.pre(e) dispatchThreads:MTLSizeMake(s.K, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      q.sync();
      for (int rm = 0; rm < 2; ++rm) {  // rm 1: the row-major kernel (16 columns a simdgroup) on row-major weights
        if (s.F == 1 && rm) continue;
        const std::string k = s.F == 1 || rm ? std::string(T > 16 ? "gemv_tc32_" : "gemv_tc_") + f + (rm ? "_rm" : "")
                                              : std::string(T > 16 ? "gemv_tpmc32_" : "gemv_tpc_") + f;
        const uint32_t C = s.F == 1 || rm ? 16 : 32;
        timed(k, T, [&](uint32_t c) {
          GemvArgs a{s.N, s.K, s.K, s.N, T, 1.0f, 0, 0, 0};
          id<MTLComputeCommandEncoder> e2 = q.encoder();
          [e2 setComputePipelineState:q.pipe(k.c_str())];
          bind(e2, {xp32, rm ? wr[c] : ws[c], s.F == 2 ? (rm ? wr[c] : ws[c]) : rm ? sr[c] : ss[c], y});
          bind_args(e2, 4, a);
          [q.pre(e2) dispatchThreadgroups:MTLSizeMake((s.N + C - 1) / C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
      }
    }
    for (uint32_t T : {1u, 8u})  // the row GEMV: decode (1 row) and 8 rows a pass
      for (int rm = 0; rm < 2; ++rm) {
        if (s.F == 1 && rm) continue;
        const std::string k = "gemv_" + f + (rm ? "_rm" : "");
        timed(k + " rows", T, [&](uint32_t c) {
          GemvArgs a{s.N, s.K, s.K, s.N, T, 1.0f, 0, 0, 0};
          id<MTLComputeCommandEncoder> e2 = q.encoder();
          [e2 setComputePipelineState:q.pipe(k.c_str(), T == 1 ? 1 : 8, 0)];
          if (s.F == 2) {
            bind(e2, {xf, rm ? wr[c] : ws[c], y});
            bind_args(e2, 3, a);
          } else {
            bind(e2, {xf, rm ? wr[c] : ws[c], rm ? sr[c] : ss[c], y});
            bind_args(e2, 4, a);
          }
          [q.pre(e2) dispatchThreadgroups:MTLSizeMake((s.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
      }
    for (int rm = 0; rm < 2; ++rm) {  // the prefill's weight expansion
      if (s.F == 1 && rm) continue;
      const std::string k = (s.F == 1 ? std::string("dq_q4") : "dq_" + f) + (rm ? "_rm" : "");
      timed(k, 0, [&](uint32_t c) {
        id<MTLComputeCommandEncoder> e2 = q.encoder();
        const uint32_t per = s.F == 2 ? 16 : 32, nk[2] = {s.N * (s.K / per), s.K};
        [e2 setComputePipelineState:q.pipe(k.c_str())];
        if (s.F == 2) {
          bind(e2, {rm ? wr[c] : ws[c], wd});
          [e2 setBytes:nk length:8 atIndex:2];
        } else {
          bind(e2, {rm ? wr[c] : ws[c], rm ? sr[c] : ss[c], wd});
          if (s.F == 1) [e2 setBytes:nk length:4 atIndex:3];
          else [e2 setBytes:nk length:8 atIndex:3];
        }
        [q.pre(e2) dispatchThreads:MTLSizeMake(nk[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
    }
    // verify rows on mmt16/32; a short prompt's or a new turn's rows on mmt64 (48, 64) and mmt128 (128, unsplit)
    for (uint32_t MR : {16u, 32u, 64u, 128u})
      for (uint32_t S : {1u, 2u, 4u, 8u})
        for (uint32_t T : {8u, 16u, 32u, 48u, 64u, 128u}) {
          if (T > MR || T * 2 < MR || (MR == 32 && T < 16) || (MR == 128 && S > 1)) continue;
          timed("mmt" + std::to_string(MR) + " split " + std::to_string(S), T,
                [&](uint32_t c) { run_mmt(q, s.F, MR, S, xh, ws[c], ss[c], y, part, s.N, s.K, T, 1.0f); });
          if (s.F != 1)
            timed("mmt" + std::to_string(MR) + "_rm split " + std::to_string(S), T,
                  [&](uint32_t c) { run_mmt(q, s.F, MR, S, xh, wr[c], sr[c], y, part, s.N, s.K, T, 1.0f, "_rm"); });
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
  [e setBuffer:qb.buf offset:qb.off atIndex:7];  // unused by the chain kernel
  [e setBytes:sp length:8 atIndex:8];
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
  [e setBuffer:qb.buf offset:qb.off atIndex:7];  // unused by the chain kernel
  [e setBytes:sp length:8 atIndex:8];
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
    uint32_t T, pos0, spike;
  };
  for (P p : {P{64, 0, ~0u}, P{100, 37, ~0u}, P{130, 1000, ~0u}, P{64, 300, 200}}) {
    Case c(p.T, p.pos0, (p.T + 63) / 64 * 64, 7 + p.T, p.spike);
    const std::vector<float> r = c.reference(), x1 = run_prefill(q, c, pre), x2 = run_prefill(q, c, pre);
    const double e = rel_err(x1, r);
    char b[160];
    std::snprintf(b, sizeof b, "flash2 prefill %s T %u pos0 %u%s: rel err %.2e, rerun %s", pre, p.T, p.pos0,
                  p.spike != ~0u ? " late spike" : "", e, x1 == x2 ? "identical" : "DIFFERENT");
    check(e < 2e-2 && x1 == x2, b);
  }
  if (lay == 0) {  // attn_flash2w: attn_flash2's output bit for bit, an odd number of 64-key blocks included; the spike
                   // at key 100 moves the maxima in block B right after block A moved them (first iteration)
    check(probe_w128(q), "probe_w128: attn_flash2w's 64x128 map holds");
    for (P p : {P{64, 0, ~0u}, P{100, 37, ~0u}, P{130, 1000, ~0u}, P{64, 300, 200}, P{64, 300, 100}, P{200, 2900, 2950}, P{128, 4000, ~0u}}) {
      Case c(p.T, p.pos0, (p.T + 63) / 64 * 64, 7 + p.T, p.spike);
      const std::vector<float> x = run_prefill(q, c, pre), w = run_prefill(q, c, "attn_flash2_6w");
      size_t nd = 0;
      for (size_t i = 0; i < x.size(); ++i) nd += std::memcmp(&x[i], &w[i], 4) != 0;
      char b[160];
      std::snprintf(b, sizeof b, "flash2w prefill T %u pos0 %u%s: %zu of %zu values differ from %s", p.T, p.pos0,
                    p.spike != ~0u ? " late spike" : "", nd, x.size(), pre);
      check(nd == 0, b);
    }
  }
  for (uint32_t T : {2u, 5u, 8u, 9u, 10u})
    for (uint32_t pos0 : {20u, 700u}) {
      Case c(T, pos0, 16, 100 + T + pos0, pos0 == 700 && T == 9 ? 600u : ~0u);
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


// gdn split: a turn's snapshot at its last header is taken inside one forward by running the GDN conv and recurrence
// over rows [0, cut) and [cut, T) apart (Model::snap_within). Both pieces must leave every output and the final
// state bit for bit as one pass over T rows does, and the state at cut must equal a pass over the first cut rows.
// T = 19, cut = 16: the whole pass and the first piece take gdn_recurrent4, the 3-row piece gdn_recurrent.
struct GdnArgsT {
  uint32_t T, Hk, Hv, Dk, Dv, ldc, keep;
};
void test_gdn_split(Queue& q) {
  const uint32_t Hk = 2, Hv = 4, D = 128, C = 2 * Hk * D + Hv * D, T = 19, cut = 16;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(0.05f, 0.95f);
  std::vector<float> x(size_t(T) * C), cw(size_t(C) * 4), cs(size_t(3) * C), S0(size_t(Hv) * D * D), g(T * Hv), b(T * Hv);
  for (float& f : x) f = nd(rng);
  for (float& f : cw) f = 0.5f * nd(rng);
  for (float& f : cs) f = nd(rng);
  for (float& f : S0) f = 0.1f * nd(rng);
  for (float& f : g) f = ud(rng);
  for (float& f : b) f = ud(rng);
  auto up = [&](const std::vector<float>& v) {
    View w = q.alloc(v.size() * 4);
    std::memcpy(w.host<float>(), v.data(), v.size() * 4);
    return w;
  };
  const View wv = up(cw), gv = up(g), bv = up(b);
  struct Run {
    View x, cs, S, y;
  };
  auto fresh = [&]() { return Run{up(x), up(cs), up(S0), q.alloc(size_t(T) * Hv * D * 4)}; };
  auto conv = [&](Run& r, uint32_t r0, uint32_t n) {
    id<MTLComputeCommandEncoder> e = q.encoder();
    [e setComputePipelineState:q.pipe("gdn_conv")];
    bind(e, {r.x.at(size_t(r0) * C * 4), r.cs, wv});
    const uint32_t ca[4] = {C, n, 0, 0};
    [e setBytes:ca length:16 atIndex:3];
    [q.pre(e) dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto rec = [&](Run& r, uint32_t r0, uint32_t n) {
    const bool four = n >= 16;
    id<MTLComputeCommandEncoder> e = q.encoder();
    [e setComputePipelineState:q.pipe(four ? "gdn_recurrent4" : "gdn_recurrent")];
    bind(e, {r.x.at(size_t(r0) * C * 4), gv.at(size_t(r0) * Hv * 4), bv.at(size_t(r0) * Hv * 4), r.S,
             r.y.at(size_t(r0) * Hv * D * 4)});
    const GdnArgsT a{n, Hk, Hv, D, D, C, 0};
    [e setBytes:&a length:sizeof a atIndex:5];
    [q.pre(e) dispatchThreadgroups:MTLSizeMake(Hv * D / (four ? 32 : 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto same = [](View a, View b, size_t n) { return std::memcmp(a.host<float>(), b.host<float>(), n * 4) == 0; };
  Run whole = fresh(), split = fresh(), head = fresh();
  conv(whole, 0, T);
  rec(whole, 0, T);
  conv(head, 0, cut);
  rec(head, 0, cut);
  conv(split, 0, cut);
  View cs_cut = q.alloc(size_t(3) * C * 4), S_cut = q.alloc(S0.size() * 4);
  q.copy(split.cs, cs_cut, size_t(3) * C * 4);
  conv(split, cut, T - cut);
  rec(split, 0, cut);
  q.copy(split.S, S_cut, S0.size() * 4);
  rec(split, cut, T - cut);
  q.sync();
  check(same(whole.x, split.x, size_t(T) * C) && same(whole.cs, split.cs, size_t(3) * C),
        "gdn_conv over 19 rows = rows [0,16) then [16,19): outputs and state bit for bit");
  check(same(whole.y, split.y, size_t(T) * Hv * D) && same(whole.S, split.S, S0.size()),
        "gdn recurrence over 19 rows = rows [0,16) then [16,19): outputs and state bit for bit");
  check(same(cs_cut, head.cs, size_t(3) * C) && same(S_cut, head.S, S0.size()),
        "gdn state copied at row 16 = the state after a 16-row pass");
}
}  // namespace

namespace verify {
using namespace ragon;


int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

std::mt19937 rng(7);

std::vector<float> randv(size_t n, float lo = -1.f, float hi = 1.f) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(rng);
  return v;
}

uint16_t bf16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return uint16_t((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

View upload(Queue& q, const void* p, size_t bytes, size_t cap = 0) {
  View v = q.alloc(std::max(bytes, cap));
  std::memcpy(v.host<uint8_t>(), p, bytes);
  return v;
}

template <class T>
View upload(Queue& q, const std::vector<T>& v, size_t cap = 0) {
  return upload(q, v.data(), v.size() * sizeof(T), cap);
}

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

float maxdiff(const float* a, const float* b, size_t n) {
  float m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

// The test tree: the chain 0..7 (the anchor and 7 drafts) and 7 side nodes, 15 rows in two attention groups.
DraftTree test_tree() {
  DraftTree t;
  t.E = 7;
  const int parents[15] = {-1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 0, 5, 9, 3, 10};
  for (int r = 0; r < 15; ++r) {
    const int p = parents[r];
    t.parent.push_back(p);
    t.depth.push_back(p < 0 ? 0 : t.depth[size_t(p)] + 1);
    t.token.push_back(100 + r);
    t.pick.push_back(r < 8 ? 0 : 1);
    t.children.emplace_back();
    if (p >= 0) t.children[size_t(p)].push_back(r);
  }
  return t;
}

std::vector<int> path_of(const DraftTree& t, int r) {
  std::vector<int> p;
  for (int a = r; a >= 0; a = t.parent[size_t(a)]) p.insert(p.begin(), a);
  return p;
}

float half_bits(uint16_t h) {
  __fp16 f;
  std::memcpy(&f, &h, 2);
  return float(f);
}

// gemv_tc (the verify GEMV on the matrix units) against a double-precision reference that decodes the weights as
// the kernel does: within 1e-3 of the largest output. Also: a row's output does not depend on the other rows (the
// tree and chain verify of a token agree), and the sparse head's gathered columns equal the full GEMV's bit for bit.
void test_gemv_tc(Queue& q) {
  for (const uint32_t K : {512u, 5120u})
    for (int fmt = 0; fmt < 3; ++fmt) {  // NVFP4, Q4, FP8
      const uint32_t N = 200;  // not a multiple of the 16-column tile
      std::uniform_int_distribution<int> byte(0, 255), sbyte(0x30, 0x38);
      std::vector<uint8_t> w(fmt == 2 ? size_t(N) * K : size_t(N) * K / 2),
          sc(fmt == 0 ? size_t(N) * K / 16 : fmt == 1 ? size_t(N) * (K / 64) * 4 : 16);
      for (uint8_t& b : w) b = uint8_t(byte(rng));
      if (fmt == 2)
        for (uint8_t& b : w) b = (b & 0x7Fu) == 0x7Fu ? uint8_t(b ^ 1u) : b;  // e4m3 has no 0x7F (NaN)
      if (fmt == 0) {
        for (uint8_t& b : sc) b = uint8_t(sbyte(rng));
      } else if (fmt == 1) {  // Q4: a half2 (scale, bias) per 64 values
        const std::vector<float> f = randv(sc.size() / 2, 0.01f, 0.1f);
        for (size_t i = 0; i < f.size(); ++i) {
          const __fp16 h = __fp16(f[i]);
          std::memcpy(&sc[i * 2], &h, 2);
        }
      }
      auto weight = [&](uint32_t n, uint32_t k) -> double {
        if (fmt == 2) {
          const uint32_t b = w[size_t(n) * K + k];
          return double(half_bits(uint16_t(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)))) * 256.0;
        }
        if (fmt == 0) {
          const uint32_t nib = (w[(size_t(n) * K + k) / 2] >> (4 * (k & 1))) & 15u, sb = sc[(size_t(n) * K + k) / 16];
          const float v = half_bits(uint16_t(((nib & 7u) << 9) | ((nib & 8u) << 12))) * 16384.0f;
          return double(v) * half_bits(uint16_t(((sb & 0x7Fu) << 7) | ((sb & 0x80u) << 8))) * 256.0;
        }
        uint32_t word;
        std::memcpy(&word, &w[size_t(n) * K / 2 + (k / 8) * 4], 4);
        const uint32_t j = (k % 8) / 2, q4 = (word >> ((k & 1) ? 16 + 4 * j : 4 * j)) & 15u;
        uint16_t sh[2];
        std::memcpy(sh, &sc[(size_t(n) * (K / 64) + k / 64) * 4], 4);
        return double(__fp16(float(q4) * half_bits(sh[0]) + half_bits(sh[1])));
      };
      std::vector<uint8_t> tw = w, ts = sc;  // NVFP4 and FP8 as the kernels read them: plane tiles
      if (fmt != 1) {
        tw.assign(fmt == 2 ? tiles::fp8_bytes(N, K) : tiles::fp4_bytes(N, K), 0);
        ts.assign(fmt == 0 ? tiles::fp4_scale_bytes(N, K) : 16, 0);
        for (size_t t = 0; t < tiles::rows64(N) / 64; ++t) {
          if (fmt == 2) tiles::pack_fp8_tile(w.data(), N, K, t, tw.data());
          else tiles::pack_fp4_tile(w.data(), sc.data(), N, K, t, tw.data(), ts.data());
        }
      }
      const View wv = upload(q, tw), sv = upload(q, ts), xt = q.alloc(size_t(32) * K * 2);
      auto run = [&](const std::vector<float>& x, int T, uint32_t ncols, const View* gather) {
        const View xv = upload(q, x), y = q.alloc(size_t(T) * ncols * 4);
        id<MTLComputeCommandEncoder> e = q.encoder();
        const uint32_t pa[4] = {K, uint32_t(T), K, 0};
        [e setComputePipelineState:q.pipe(fmt == 1 ? "x_half_t_q4" : "x_half_t_nvfp4")];
        bind(e, {xv, xt});
        [e setBytes:pa length:16 atIndex:2];
        [q.pre(e) dispatchThreads:MTLSizeMake(K, T > 16 ? 32 : 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        const GemvArgs a{ncols, K, K, ncols, uint32_t(T), 1.0f, 0, 0, 0};
        const std::string f = fmt == 0 ? "nvfp4" : fmt == 1 ? "q4" : "fp8";
        const bool tp = fmt != 1 && !gather;  // NVFP4/FP8: 32 columns a simdgroup (the sparse head's gather: 16)
        const std::string k = (gather ? "gemv_tcg_" : tp ? (T > 16 ? "gemv_tpmc32_" : "gemv_tpc_") : T > 16 ? "gemv_tc32_" : "gemv_tc_") + f;
        [e setComputePipelineState:q.pipe(k.c_str())];
        bind(e, {xt, wv, sv, y});
        bind_args(e, 4, a);
        if (gather) {
          [e setBuffer:gather[0].buf offset:gather[0].off atIndex:5];
          [e setBuffer:gather[1].buf offset:gather[1].off atIndex:6];
        }
        [q.pre(e) dispatchThreadgroups:MTLSizeMake((ncols + (tp ? 31 : 15)) / (tp ? 32 : 16), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q.sync();
        return std::vector<float>(y.host<float>(), y.host<float>() + size_t(T) * ncols);
      };
      const std::string tag = std::string(fmt == 0 ? "nvfp4" : fmt == 1 ? "q4" : "fp8") + " K=" + std::to_string(K);
      const std::vector<float> x16 = randv(size_t(16) * K);
      std::vector<float> y16;
      for (int T : {2, 9, 16}) {
        const std::vector<float> x(x16.begin(), x16.begin() + size_t(T) * K), y = run(x, T, N, nullptr);
        double d = 0, mx = 0;
        for (int r = 0; r < T; ++r)
          for (uint32_t n = 0; n < N; ++n) {
            double ref = 0;
            for (uint32_t k = 0; k < K; ++k) ref += weight(n, k) * double(__fp16(x[size_t(r) * K + k]));
            d = std::max(d, std::fabs(ref - double(y[size_t(r) * N + n])));
            mx = std::max(mx, std::fabs(ref));
          }
        std::printf("     gemv_tc %s T=%d: largest difference %.3g of %.3g\n", tag.c_str(), T, d, mx);
        expect(d <= 1e-3 * mx, "gemv_tc == reference within 1e-3 of the largest output, " + tag + " T=" + std::to_string(T));
        if (T == 16) y16 = y;
      }
      std::vector<float> x2(x16.begin() + size_t(13) * K, x16.begin() + size_t(14) * K);  // rows 13, 0 of the 16
      x2.insert(x2.end(), x16.begin(), x16.begin() + K);
      const std::vector<float> y2 = run(x2, 2, N, nullptr);
      expect(same(y2.data(), y16.data() + size_t(13) * N, N) && same(y2.data() + N, y16.data(), N),
             "gemv_tc rows do not depend on the other rows, " + tag);
      const auto x32 = randv(size_t(32) * K);
      const auto y32 = run(x32, 32, N, nullptr);
      for (int first = 0; first < 32; first += 8) {
        const std::vector<float> lane(x32.begin() + size_t(first) * K, x32.begin() + size_t(first + 8) * K);
        const auto solo = run(lane, 8, N, nullptr);
        expect(same(solo.data(), y32.data() + size_t(first) * N, size_t(8) * N),
               "32-row GEMV equals solo lane " + std::to_string(first / 8) + ", " + tag);
      }
      if (fmt == 2) continue;  // the sparse head's gathered GEMV has no FP8 weights
      const uint32_t cap = 64, nr = 50;  // the sparse head: 50 of 64 columns selected
      std::vector<uint32_t> gr(cap, 0), gn{nr};
      for (uint32_t j = 0; j < nr; ++j) gr[j] = N - 1 - 3 * j;
      const View gv[2] = {upload(q, gr), upload(q, gn)};
      const std::vector<float> yg = run(x16, 16, cap, gv);
      bool ok = true;
      for (int r = 0; r < 16; ++r)
        for (uint32_t j = 0; j < cap; ++j) {
          const float v = yg[size_t(r) * cap + j];
          ok = ok && (j < nr ? std::memcmp(&v, &y16[size_t(r) * N + gr[j]], 4) == 0 : v == -INFINITY);
        }
      expect(ok, "gemv_tcg columns == gemv_tc columns bit for bit, -inf past the selection, " + tag);
    }
}

// Every reader of the plane tiles (tiles.hpp) against its row-major predecessor (_rm), bit for bit: same values, same
// arithmetic, same order; only the weight addresses differ. NVFP4 and FP8, N 200 (a padded last tile) and 256, K 512,
// 5120 and 17408: the row GEMV (1, 5 and 8 rows, with and without the norm folds), the matrix-unit GEMV (3..32 rows,
// and the sparse head's gather), mmt16..128 split 1 and 4, the prefill's dequant and the Q4 conversion from FP8.
void test_tiles(Queue& q) {
  for (const uint32_t K : {512u, 5120u, 17408u})
    for (const uint32_t N : {200u, 256u})
      for (uint32_t F : {0u, 2u}) {
        if (K == 17408 && N == 256) continue;
        Wts wt(F, N, K, 31 + K + N + F, false);
        const View wr = upload(q, wt.w), sr = upload(q, wt.sc.empty() ? std::vector<uint8_t>(16) : wt.sc),
                   wp = wt.dw(q), sp = F == 0 ? wt.dsc(q) : wr;
        const std::string f = kFmt[F], tag = f + " N=" + std::to_string(N) + " K=" + std::to_string(K);
        auto pair = [&](auto&& enc, size_t n_out, const std::string& what) {  // enc(rm, y) for rm 1 then 0
          std::vector<float> out[2];
          for (int rm = 1; rm >= 0; --rm) {
            const View y = q.alloc(n_out * 4);
            enc(rm, y);
            q.sync();
            out[rm].assign(y.host<float>(), y.host<float>() + n_out);
          }
          expect(same(out[0].data(), out[1].data(), n_out), what + " tiles == row-major bit for bit, " + tag);
        };
        // the row GEMV (decode 1 row; 5 and 8 rows a pass), flags: 1 norm fold in, 2 fold out
        for (uint32_t T : {1u, 5u, 8u})
          for (uint32_t flags : {0u, 1u, 2u, 3u}) {
            if (T > 1 && flags) continue;
            const View x = upload(q, randv(size_t(T) * K)), fp = upload(q, randv(K / 8, 0.5f, 1.0f)),
                       nw = upload(q, randv(N)), fxw = q.alloc(size_t(N) * 4), fpo = q.alloc(size_t(N) * 4);
            const GemvArgs a{N, K, K, N, T, 0.75f, 0, 1e-6f, K / 8};
            pair([&](int rm, View y) {
              id<MTLComputeCommandEncoder> e = q.encoder();
              [e setComputePipelineState:q.pipe(("gemv_" + f + (rm ? "_rm" : "")).c_str(), T == 1 ? 1 : 8, flags)];
              if (F == 2) {
                bind(e, {x, rm ? wr : wp, y});
                bind_args(e, 3, a);
              } else {
                bind(e, {x, rm ? wr : wp, rm ? sr : sp, y});
                bind_args(e, 4, a);
              }
              [e setBuffer:fp.buf offset:0 atIndex:6];
              [e setBuffer:nw.buf offset:0 atIndex:7];
              [e setBuffer:fxw.buf offset:0 atIndex:8];
              [e setBuffer:fpo.buf offset:0 atIndex:9];
              [q.pre(e) dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (T + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }, size_t(T) * N, "gemv_" + f + " T=" + std::to_string(T) + " fold " + std::to_string(flags));
          }
        // the matrix-unit GEMV: gemv_tc (16 columns) on rows vs gemv_tpc / gemv_tpmc32 (32 columns) on tiles
        const View xt = q.alloc(size_t(32) * K * 2);
        for (uint32_t T : {3u, 9u, 16u, 17u, 32u}) {
          const View xv = upload(q, randv(size_t(T) * K));
          pair([&](int rm, View y) {
            const uint32_t pa[4] = {K, T, K, 0};
            id<MTLComputeCommandEncoder> e = q.encoder();
            [e setComputePipelineState:q.pipe("x_half_t_nvfp4")];
            bind(e, {xv, xt});
            [e setBytes:pa length:16 atIndex:2];
            [q.pre(e) dispatchThreads:MTLSizeMake(K, T > 16 ? 32 : 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const GemvArgs a{N, K, K, N, T, 1.0f, 0, 0, 0};
            const std::string k = rm ? std::string(T > 16 ? "gemv_tc32_" : "gemv_tc_") + f + "_rm"
                                     : std::string(T > 16 ? "gemv_tpmc32_" : "gemv_tpc_") + f;
            [e setComputePipelineState:q.pipe(k.c_str())];
            bind(e, {xt, rm ? wr : wp, F == 2 ? (rm ? wr : wp) : rm ? sr : sp, y});
            bind_args(e, 4, a);
            [q.pre(e) dispatchThreadgroups:MTLSizeMake((N + (rm ? 15 : 31)) / (rm ? 16 : 32), 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }, size_t(T) * N, "gemv_tc T=" + std::to_string(T));
        }
        if (F == 0) {  // the sparse head's gathered GEMV: 50 of 64 columns
          const uint32_t cap = 64, nr = 50;
          std::vector<uint32_t> gr(cap, 0), gn{nr};
          for (uint32_t j = 0; j < nr; ++j) gr[j] = N - 1 - 3 * j;
          const View g0 = upload(q, gr), g1 = upload(q, gn), xv = upload(q, randv(size_t(16) * K));
          pair([&](int rm, View y) {
            const uint32_t pa[4] = {K, 16, K, 0};
            id<MTLComputeCommandEncoder> e = q.encoder();
            [e setComputePipelineState:q.pipe("x_half_t_nvfp4")];
            bind(e, {xv, xt});
            [e setBytes:pa length:16 atIndex:2];
            [q.pre(e) dispatchThreads:MTLSizeMake(K, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const GemvArgs a{cap, K, K, cap, 16, 1.0f, 0, 0, 0};
            [e setComputePipelineState:q.pipe(rm ? "gemv_tcg_nvfp4_rm" : "gemv_tcg_nvfp4")];
            bind(e, {xt, rm ? wr : wp, rm ? sr : sp, y});
            bind_args(e, 4, a);
            [e setBuffer:g0.buf offset:0 atIndex:5];
            [e setBuffer:g1.buf offset:0 atIndex:6];
            [q.pre(e) dispatchThreadgroups:MTLSizeMake(cap / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }, size_t(16) * cap, "gemv_tcg");
        }
        // mmt (several sessions' verify rows, short prompts): 16..128 rows, K split 1 and 4 ways
        const uint32_t Np = N / 64 * 64;  // mmt runs whole 64-column tiles (the model sends N a multiple of 64)
        if (Np == N) {
          const std::vector<float> xr = randv(size_t(128) * K);
          std::vector<_Float16> xv(xr.begin(), xr.end());
          const View xh = upload(q, xv.data(), xv.size() * 2), part = q.alloc(size_t(4) * 128 * N * 4);
          for (uint32_t MR : {16u, 32u, 64u, 128u})
            for (uint32_t S : {1u, 4u}) {
              if (MR == 128 && S > 1) continue;
              pair([&](int rm, View y) { run_mmt(q, F, MR, S, xh, rm ? wr : wp, rm ? sr : sp, y, part, N, K, MR - 3, 1.0f, rm ? "_rm" : ""); },
                   size_t(MR - 3) * N, "mmt" + std::to_string(MR) + " split " + std::to_string(S));
            }
        }
        {  // dequant (the prefill's half weights), compared as bits
          const uint32_t per = F == 2 ? 16 : 32, nk[2] = {N * (K / per), K};
          pair([&](int rm, View y) {
            id<MTLComputeCommandEncoder> e = q.encoder();
            [e setComputePipelineState:q.pipe(("dq_" + f + (rm ? "_rm" : "")).c_str())];
            if (F == 2) {
              bind(e, {rm ? wr : wp, y});
              [e setBytes:nk length:8 atIndex:2];
            } else {
              bind(e, {rm ? wr : wp, rm ? sr : sp, y});
              [e setBytes:nk length:8 atIndex:3];
            }
            [q.pre(e) dispatchThreads:MTLSizeMake(nk[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }, size_t(N) * K / 2, "dq_" + f);
        }
        if (F == 2) {  // the Q4 option's conversion reads the FP8 tiles
          const uint32_t gk[2] = {N * (K / 64), K};
          for (int part = 0; part < 2; ++part)
            pair([&](int rm, View y) {
              const View w4 = q.alloc(size_t(N) * K / 2), sb = q.alloc(size_t(gk[0]) * 4);
              id<MTLComputeCommandEncoder> e = q.encoder();
              [e setComputePipelineState:q.pipe(rm ? "q4_quant_rm" : "q4_quant")];
              bind(e, {rm ? wr : wp, w4, sb});
              [e setBytes:gk length:8 atIndex:3];
              [q.pre(e) dispatchThreads:MTLSizeMake(gk[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
              q.sync();
              const View& src = part ? sb : w4;
              std::memcpy(y.host<uint8_t>(), src.host<uint8_t>(), part ? size_t(gk[0]) * 4 : size_t(N) * K / 2);
            }, part ? size_t(gk[0]) : size_t(N) * K / 8, part ? "q4_quant scales" : "q4_quant codes");
        }
      }
}

void test_rope(Queue& q, const DraftTree& t, const View& tdv) {
  const uint32_t heads = 2, half = 4, ldh = 8, ldt = heads * ldh, pos0 = 5, T = uint32_t(t.rows());
  const std::vector<float> cs = randv(64 * half), sn = randv(64 * half), x = randv(size_t(T) * ldt);
  const View cv = upload(q, cs), sv = upload(q, sn);
  auto run = [&](const std::vector<float>& in, uint32_t rows, bool tree) {
    const View xv = upload(q, in);
    id<MTLComputeCommandEncoder> e = q.encoder();
    const RopeArgs a{heads, ldt, ldh, half, pos0};
    [e setComputePipelineState:q.pipe(tree ? "rope_rows_tree" : "rope_rows")];
    bind(e, {xv, cv, sv});
    bind_args(e, 3, a);
    [e setBuffer:tdv.buf offset:tdv.off atIndex:4];
    [q.pre(e) dispatchThreads:MTLSizeMake(half, rows * heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    q.sync();
    return std::vector<float>(xv.host<float>(), xv.host<float>() + in.size());
  };
  const std::vector<float> tr = run(x, T, true);
  bool ok = true;
  for (int r = 0; r < t.rows(); ++r) {
    const std::vector<int> p = path_of(t, r);
    std::vector<float> chain;
    for (int a : p) chain.insert(chain.end(), x.begin() + size_t(a) * ldt, x.begin() + size_t(a + 1) * ldt);
    const std::vector<float> ref = run(chain, uint32_t(p.size()), false);
    ok = ok && same(tr.data() + size_t(r) * ldt, ref.data() + (p.size() - 1) * ldt, ldt);
  }
  expect(ok, "rope_rows_tree == rope_rows on each row's path");
}

void test_gdn(Queue& q, const DraftTree& t, const View& tdv) {
  const uint32_t T = uint32_t(t.rows());
  {  // the conv: taps along the ancestors, then the state
    const uint32_t C = 64;
    const std::vector<float> raw = randv(size_t(T) * C), st = randv(3 * C), w = randv(4 * C);
    const View stv = upload(q, st), wv = upload(q, w), rawv = upload(q, raw);
    auto run = [&](const std::vector<float>& in, uint32_t rows, bool tree) {
      const View xv = upload(q, in);
      id<MTLComputeCommandEncoder> e = q.encoder();
      const uint32_t ca[4] = {C, rows, 1, 0};
      [e setComputePipelineState:q.pipe(tree ? "gdn_conv_tree" : "gdn_conv")];
      bind(e, {xv, stv, wv});
      [e setBytes:ca length:16 atIndex:3];
      if (tree) {
        [e setBuffer:rawv.buf offset:rawv.off atIndex:4];
        [e setBuffer:tdv.buf offset:tdv.off atIndex:5];
      }
      [q.pre(e) dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      q.sync();
      return std::vector<float>(xv.host<float>(), xv.host<float>() + in.size());
    };
    const std::vector<float> tr = run(raw, T, true);
    bool ok = true;
    for (int r = 0; r < t.rows(); ++r) {
      const std::vector<int> p = path_of(t, r);
      std::vector<float> chain;
      for (int a : p) chain.insert(chain.end(), raw.begin() + size_t(a) * C, raw.begin() + size_t(a + 1) * C);
      const std::vector<float> ref = run(chain, uint32_t(p.size()), false);
      ok = ok && same(tr.data() + size_t(r) * C, ref.data() + (p.size() - 1) * C, C);
    }
    expect(ok && same(stv.host<float>(), st.data(), st.size()), "gdn_conv_tree == gdn_conv on each row's path");
  }
  {  // the recurrence: the walk's paths from the step's state, leaves from their parent's
    const uint32_t Hk = 1, Hv = 2, Dk = 128, Dv = 8, ldc = 2 * Hk * Dk + Hv * Dv;
    const std::vector<float> conv = randv(size_t(T) * ldc), g = randv(size_t(T) * Hv, 0.5f, 1.f),
                             beta = randv(size_t(T) * Hv, 0.f, 1.f), S = randv(size_t(Hv) * Dv * Dk);
    const View Sv = upload(q, S);
    auto run = [&](const std::vector<float>& c, const std::vector<float>& gg, const std::vector<float>& bb,
                   uint32_t rows, bool tree) {
      const View cv = upload(q, c), gv = upload(q, gg), bv = upload(q, bb), y = q.alloc(size_t(rows) * Hv * Dv * 4);
      id<MTLComputeCommandEncoder> e = q.encoder();
      [e setComputePipelineState:q.pipe(tree ? "gdn_recurrent_tree" : "gdn_recurrent")];
      bind(e, {cv, gv, bv, Sv, y});
      const GdnArgs a{rows, Hk, Hv, Dk, Dv, ldc, 1};
      bind_args(e, 5, a);
      [e setBuffer:tdv.buf offset:tdv.off atIndex:6];
      [q.pre(e) dispatchThreadgroups:MTLSizeMake(Hv * Dv / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      q.sync();
      return std::vector<float>(y.host<float>(), y.host<float>() + size_t(rows) * Hv * Dv);
    };
    const std::vector<float> tr = run(conv, g, beta, T, true);
    bool ok = true;
    for (int r = 0; r < t.rows(); ++r) {
      const std::vector<int> p = path_of(t, r);
      std::vector<float> c, gg, bb;
      for (int a : p) {
        c.insert(c.end(), conv.begin() + size_t(a) * ldc, conv.begin() + size_t(a + 1) * ldc);
        gg.insert(gg.end(), g.begin() + size_t(a) * Hv, g.begin() + size_t(a + 1) * Hv);
        bb.insert(bb.end(), beta.begin() + size_t(a) * Hv, beta.begin() + size_t(a + 1) * Hv);
      }
      const std::vector<float> ref = run(c, gg, bb, uint32_t(p.size()), false);
      ok = ok && same(tr.data() + size_t(r) * Hv * Dv, ref.data() + (p.size() - 1) * Hv * Dv, Hv * Dv);
    }
    expect(ok && same(Sv.host<float>(), S.data(), S.size()), "gdn_recurrent_tree == gdn_recurrent on each row's path");
  }
}

// The verify attention as the model runs it (rows in groups of 8, each group chunked as if it started the step).
std::vector<float> verify_attention(Queue& q, const View& qg, const View& kc, const View& vc, const View& tdv, int T,
                                    uint32_t pos0, bool tree, int lay) {
  const uint32_t H = 6, KV = 1, D = 256, G = 6, qw = H * 2 * D, Tp = 16;
  const View qb = q.alloc(size_t(H) * Tp * D * 2), part = q.alloc(size_t(8) * H * 32 * (2 + D) * 4),
             ob = q.alloc(size_t(T) * H * D * 4);
  id<MTLComputeCommandEncoder> e = q.encoder();
  for (int g0 = 0; g0 < T; g0 += 8) {
    const uint32_t Tg = uint32_t(std::min(8, T - g0)), p0 = pos0 + uint32_t(g0), kvlen = p0 + Tg;
    const PrefAttnArgs pa{Tg, Tp, H, D, qw, 2 * D, p0, (kvlen + 63) / 64 * 64, 1.0f / std::sqrt(float(D))};
    [e setComputePipelineState:q.pipe("q_bf16g")];
    bind(e, {qg.at(size_t(g0) * qw * 4), qb});
    bind_args(e, 2, pa);
    [e setBytes:&G length:4 atIndex:3];
    [q.pre(e) dispatchThreads:MTLSizeMake(D, Tp, H) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const uint32_t chunk = std::max(64u, ((kvlen + 31) / 32 + 63) / 64 * 64), nch = (kvlen + chunk - 1) / chunk;
    const uint32_t sp[2] = {chunk, nch}, tb[2] = {pos0, uint32_t(g0)}, dbg = 0;
    [e setComputePipelineState:q.pipe(tree ? (lay == 1 ? "attn_flash2_6spt" : "attn_flash2_6st") : (lay == 1 ? "attn_flash2_6sp" : "attn_flash2_6s"))];
    bind(e, {qb, kc, vc, part});
    bind_args(e, 4, pa);
    [e setBytes:&dbg length:4 atIndex:5];
    [e setBytes:sp length:8 atIndex:6];
    [e setBuffer:tdv.buf offset:tdv.off atIndex:7];
    [e setBytes:tb length:8 atIndex:8];
    [q.pre(e) dispatchThreadgroups:MTLSizeMake(nch, KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const AttnArgs a{H, KV, D, qw, 2 * D, p0, chunk, nch, 1.0f / std::sqrt(float(D))};
    [e setComputePipelineState:q.pipe("attn_combine")];
    bind(e, {part, ob.at(size_t(g0) * H * D * 4)});
    bind_args(e, 2, a);
    [q.pre(e) dispatchThreadgroups:MTLSizeMake(H, Tg, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  q.sync();
  return std::vector<float>(ob.host<float>(), ob.host<float>() + size_t(T) * H * D);
}

void test_attention(Queue& q, const DraftTree& t, const View& tdv, int lay) {
  const uint32_t H = 6, D = 256, qw = H * 2 * D, pos0 = 200, slots = 512;
  const int T = t.rows();
  const std::vector<float> qs = randv(size_t(T) * qw), ks = randv(size_t(pos0 + T) * D), vs = randv(size_t(pos0 + T) * D);
  auto cache = [&](const std::vector<float>& f, const std::vector<int>& rows) {  // past keys, then the step's rows
    std::vector<uint16_t> c(size_t(slots) * D, 0);
    for (size_t i = 0; i < size_t(pos0) * D; ++i) c[i] = bf16(f[i]);
    for (size_t m = 0; m < rows.size(); ++m)
      for (uint32_t d = 0; d < D; ++d) c[(pos0 + m) * D + d] = bf16(f[(pos0 + size_t(rows[m])) * D + d]);
    return upload(q, c);
  };
  std::vector<int> all(static_cast<size_t>(T));
  for (int r = 0; r < T; ++r) all[size_t(r)] = r;
  const std::vector<float> tr = verify_attention(q, upload(q, qs), cache(ks, all), cache(vs, all), tdv, T, pos0, true, lay);
  // the chain rows against today's 8-row chain verify: bit-identical
  const std::vector<int> chain = path_of(t, 7);
  const std::vector<float> c8 =
      verify_attention(q, upload(q, qs), cache(ks, chain), cache(vs, chain), tdv, 8, pos0, false, lay);
  expect(same(tr.data(), c8.data(), size_t(8) * H * D), "tree attention, chain rows == the 8-row chain verify");
  float worst = 0;
  for (int r = 8; r < T; ++r) {
    const std::vector<int> p = path_of(t, r);
    std::vector<float> qp;
    for (int a : p) qp.insert(qp.end(), qs.begin() + size_t(a) * qw, qs.begin() + size_t(a + 1) * qw);
    const std::vector<float> ref =
        verify_attention(q, upload(q, qp), cache(ks, p), cache(vs, p), tdv, int(p.size()), pos0, false, lay);
    worst = std::max(worst, maxdiff(tr.data() + size_t(r) * H * D, ref.data() + (p.size() - 1) * H * D, H * D));
  }
  std::printf("     side rows: largest difference to the path chain %.3g\n", worst);
  expect(worst < 1e-4f, "tree attention, side rows == the chain of their path (within 1e-4)");
}

void test_gather(Queue& q) {
  const uint32_t cols = 40, n = 5;
  const std::vector<float> x = randv(size_t(16) * cols);
  const View xv = upload(q, x);
  const uint32_t path[16] = {0, 3, 9, 10, 14};
  id<MTLComputeCommandEncoder> e = q.encoder();
  const uint32_t a[4] = {cols, n, cols, 0};
  [e setComputePipelineState:q.pipe("gather_rows_f32")];
  [e setBuffer:xv.buf offset:xv.off atIndex:0];
  [e setBytes:a length:16 atIndex:1];
  [e setBytes:path length:sizeof path atIndex:2];
  [q.pre(e) dispatchThreads:MTLSizeMake(cols, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  bool ok = true;
  for (uint32_t d = 0; d < n; ++d) ok = ok && same(xv.host<float>() + d * cols, x.data() + path[d] * cols, cols);
  expect(ok, "gather_rows moves the path's rows to their depths");
}

void test_lookup() {
  std::vector<uint32_t> h;
  for (uint32_t i = 1; i <= 16; ++i) h.push_back(i);
  std::vector<uint32_t> h8 = h, h7 = h;
  for (uint32_t i = 3; i <= 9; ++i) h8.push_back(i);  // with the anchor 10: an 8-token run seen before
  for (uint32_t i = 4; i <= 9; ++i) h7.push_back(i);  // a 7-token run: too short
  const std::vector<uint32_t> p8 = Model::lookup(h8, 10), p7 = Model::lookup(h7, 10);
  expect(!p8.empty() && p8[0] == 11 && int(p8.size()) <= Model::kLookupMax, "lookup proposes after an 8-token match");
  expect(p7.empty(), "lookup proposes nothing after a 7-token match");
}


int run(Queue& q, int lay) {
  const DraftTree t = test_tree();
  const View tdv = q.alloc(sizeof(TreeDesc));
  expect(tree_desc(t, *tdv.host<TreeDesc>()), "the test tree fits the descriptor");
  test_gemv_tc(q);
  test_tiles(q);
  test_rope(q, t, tdv);
  test_gdn(q, t, tdv);
  test_attention(q, t, tdv, lay);
  test_gather(q);
  test_lookup();
  return failures;
}
}  // namespace verify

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
  test_gdn_split(q);
  if (use >= 0) fails += verify::run(q, use);
  test_mmt(q);
  if (bench) gemm_bench(q);
  std::printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
