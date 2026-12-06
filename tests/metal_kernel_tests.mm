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

int main(int argc, char** argv) {
  int force_lay = -2;
  uint32_t topk_threads = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--lay") && i + 1 < argc) force_lay = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--topk-threads") && i + 1 < argc) topk_threads = uint32_t(std::atoi(argv[++i]));
    else {
      std::fprintf(stderr, "usage: %s [--lay 0|1] [--topk-threads N]\n", argv[0]);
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
  {  // every buffer is locked (device.hpp: unlocked, macOS hands untouched pages to other processes)
    const size_t before = Queue::wired_bytes, n = size_t(64) << 20;
    const View b = q.alloc(n);
    check(Queue::wired_bytes - before == [b.buf length] && Queue::wire_refused_bytes == 0, "alloc locks its 64 MiB");
  }
  std::printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
