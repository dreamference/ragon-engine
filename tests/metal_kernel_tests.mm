// ragon-metal-kernel-tests: the Metal kernels whose correctness depends on the GPU generation, on synthetic inputs
// (no model). layout: probe_layouts finds the attn_flash2 variant for this GPU's tensor-op tile layout and the
// simdgroup 8x8 map gemv8 assumes. flash2: prefill attention (64-row tiles) and the verify rows (keys split in
// chunks, T 2..10) against a CPU reference, twice, bit for bit equal. topk16: the drafter's per-row top 16 against a
// CPU selection over a vocabulary-sized row with ties, at the threadgroup size the engine dispatches.
// --lay N forces attn_flash2 variant N and --topk-threads N a topk16 threadgroup size: on an M2 Ultra, --lay 0 (the
// kernel before the pair variant) and --topk-threads 1024 (the size dispatched before) fail. paged: kv_write,
// attn_gqa6, flash2 prefill and verify with a page table (identity and shuffled pool pages, every row the keys do not
// reach filled with other data, as a recycled page is) give the flat kernels' output bit for bit, at positions that
// fill a page, one past a page, a masked tail in the last page and verify chunks that start inside a page.
// Exits 0 when all pass.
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
struct AttnArgs {
  uint32_t H, KV, D, ldq, qh, pos0, chunk, nchunks;
  float scale;
};
constexpr uint32_t kPage = 128;  // kernels.metal kKvPage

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

// A paged copy of a case's K and V: a pool of 128-row pages (page 0 reserved and zero, as in the engine) and a table
// mapping page index i (positions [128 i, 128 i + 128)) to a pool page: identity (i + 1) or a random permutation.
// Every pool row that holds no key of the case is filled with other values, as a page that held another sequence:
// the kernels must never let a row past a query's last key change its output.
struct Paged {
  View k, v, pt;
  std::vector<uint32_t> table;
  uint32_t pages = 0;  // pool pages, page 0 included
  Paged(Queue& q, const Case& c, bool shuffled, uint32_t seed) {
    const uint32_t n = c.pos0 + c.T, mapped = (n + kPage - 1) / kPage, W = c.KV * c.D;
    pages = mapped + 4;  // spare pages that hold other data
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids;
    for (uint32_t i = 1; i < pages; ++i) ids.push_back(i);
    if (shuffled) std::shuffle(ids.begin(), ids.end(), rng);
    table.assign(mapped + 8, 0);  // unmapped entries read page 0
    for (uint32_t i = 0; i < mapped; ++i) table[i] = ids[i];
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<uint16_t> pk(size_t(pages) * kPage * W), pv(pk.size());
    for (size_t x = size_t(kPage) * W; x < pk.size(); ++x) pk[x] = bf16(nd(rng)), pv[x] = bf16(nd(rng));
    for (size_t x = 0; x < size_t(kPage) * W; ++x) pk[x] = pv[x] = 0;
    for (uint32_t j = 0; j < n; ++j)
      for (uint32_t x = 0; x < W; ++x) {
        const size_t dst = (size_t(table[j / kPage]) * kPage + j % kPage) * W + x;
        pk[dst] = c.k[size_t(j) * W + x];
        pv[dst] = c.v[size_t(j) * W + x];
      }
    k = upload(q, pk);
    v = upload(q, pv);
    pt = q.alloc(table.size() * 4);
    std::memcpy(pt.host<uint32_t>(), table.data(), table.size() * 4);
  }
};

std::vector<float> run_prefill(Queue& q, const Case& c, const char* fn, const Paged* pg = nullptr) {
  View qb = upload(q, c.q), kb = pg ? pg->k : upload(q, c.k), vb = pg ? pg->v : upload(q, c.v),
       ob = q.alloc(size_t(c.T) * c.KV * c.G * c.D * 4);
  PrefAttnArgs a{c.T, c.Tp, c.KV * c.G, c.D, 0, 0, c.pos0, c.kvp, 0.0f};
  const uint32_t dbg = 0, sp[2] = {0, 0};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn)];
  bind(e, {qb, kb, vb, ob});
  bind_args(e, 4, a);
  [e setBytes:&dbg length:4 atIndex:5];
  [e setBytes:sp length:8 atIndex:6];
  if (pg) [e setBuffer:pg->pt.buf offset:0 atIndex:7];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(c.Tp * c.G / 64, c.KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  const float* o = ob.host<float>();
  return std::vector<float>(o, o + size_t(c.T) * c.KV * c.G * c.D);
}

// attn_combine on the host: partials [T][H][nch][2 + D] (m in natural log units, row sum, unnormalized O)
std::vector<float> combine(const float* p, uint32_t T, uint32_t H, uint32_t nch, uint32_t D) {
  const uint32_t P = 2 + D;
  std::vector<float> o(size_t(T) * H * D, 0.0f);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < H; ++h) {
      const float* pr = p + (size_t(t) * H + h) * nch * P;
      double M = -INFINITY, l = 0.0;
      for (uint32_t k = 0; k < nch; ++k) M = std::max(M, double(pr[k * P]));
      std::vector<double> acc(D, 0.0);
      for (uint32_t k = 0; k < nch; ++k) {
        if (pr[k * P] == -INFINITY) continue;
        const double w = std::exp(double(pr[k * P]) - M);
        l += w * pr[k * P + 1];
        for (uint32_t d = 0; d < D; ++d) acc[d] += w * pr[k * P + 2 + d];
      }
      for (uint32_t d = 0; d < D; ++d) o[(size_t(t) * H + h) * D + d] = float(acc[d] / l);
    }
  return o;
}

// The raw partials of the verify kernel: keys in chunks of `chunk` over grid x, [T][H][nch][2 + D].
std::vector<float> split_parts(Queue& q, const Case& c, const char* fn, uint32_t chunk, const Paged* pg = nullptr) {
  const uint32_t H = c.KV * c.G, nch = (c.pos0 + c.T + chunk - 1) / chunk, P = 2 + c.D;
  View qb = upload(q, c.q), kb = pg ? pg->k : upload(q, c.k), vb = pg ? pg->v : upload(q, c.v),
       pb = q.alloc(size_t(c.T) * H * nch * P * 4);
  PrefAttnArgs a{c.T, c.Tp, H, c.D, 0, 0, c.pos0, c.kvp, 0.0f};
  const uint32_t dbg = 0, sp[2] = {chunk, nch};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn)];
  bind(e, {qb, kb, vb, pb});
  bind_args(e, 4, a);
  [e setBytes:&dbg length:4 atIndex:5];
  [e setBytes:sp length:8 atIndex:6];
  if (pg) [e setBuffer:pg->pt.buf offset:0 atIndex:7];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(nch, c.KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  const float* p = pb.host<float>();
  return std::vector<float>(p, p + size_t(c.T) * H * nch * P);
}
std::vector<float> run_split(Queue& q, const Case& c, const char* fn, uint32_t chunk) {
  const std::vector<float> p = split_parts(q, c, fn, chunk);
  return combine(p.data(), c.T, c.KV * c.G, (c.pos0 + c.T + chunk - 1) / chunk, c.D);
}

// The decode kernel attn_gqa6 (T rows at pos0.., keys in chunks of `chunk`, a multiple of 4 as the engine keeps it):
// raw partials. q is float [T][H][D].
std::vector<float> gqa_parts(Queue& q, const Case& c, const char* fn, uint32_t chunk, const Paged* pg = nullptr) {
  const uint32_t H = c.KV * c.G, nch = (c.pos0 + c.T + chunk - 1) / chunk, P = 2 + c.D;
  std::vector<float> qf(size_t(c.T) * H * c.D);
  for (uint32_t h = 0; h < c.KV; ++h)
    for (uint32_t r = 0; r < c.T * c.G; ++r)
      for (uint32_t d = 0; d < c.D; ++d)
        qf[(size_t(r / c.G) * H + h * c.G + r % c.G) * c.D + d] = unbf16(c.q[(size_t(h) * c.Tp * c.G + r) * c.D + d]);
  View qb = q.alloc(qf.size() * 4), kb = pg ? pg->k : upload(q, c.k), vb = pg ? pg->v : upload(q, c.v),
       pb = q.alloc(size_t(c.T) * H * nch * P * 4);
  std::memcpy(qb.host<float>(), qf.data(), qf.size() * 4);
  AttnArgs a{H, c.KV, c.D, H * c.D, c.D, c.pos0, chunk, nch, 1.0f};
  id<MTLComputeCommandEncoder> e = q.encoder();
  [e setComputePipelineState:q.pipe(fn)];
  bind(e, {qb, kb, vb, pb});
  bind_args(e, 4, a);
  [e setBuffer:kb.buf offset:0 atIndex:5];  // int8 scales: unused by the bfloat kernels
  [e setBuffer:vb.buf offset:0 atIndex:6];
  if (pg) [e setBuffer:pg->pt.buf offset:0 atIndex:7];
  [q.pre(e) dispatchThreadgroups:MTLSizeMake(nch, c.KV, c.T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  q.sync();
  const float* p = pb.host<float>();
  return std::vector<float>(p, p + size_t(c.T) * H * nch * P);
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

// The paged kernels against the flat ones, bit for bit, with an identity and a shuffled page table.
void test_paged(Queue& q, int lay) {
  const std::string pre = lay == 1 ? "attn_flash2_6p" : "attn_flash2_6", ver = lay == 1 ? "attn_flash2_6sp" : "attn_flash2_6s";
  const std::string pre_pg = pre + "_pg", ver_pg = ver + "_pg";
  char b[200];
  // kv_write: the rows of positions pos0 .. pos0 + T - 1 land in their pages, nothing else in the pool changes
  for (auto [T, pos0] : {std::pair<uint32_t, uint32_t>{1, 0}, {1, 127}, {1, 128}, {130, 60}, {300, 200}})
    for (bool sh : {false, true}) {
      Case c(T, pos0, (T + 63) / 64 * 64, 3 + T + pos0);
      Paged pg(q, c, sh, 11 + T);
      const uint32_t W = c.KV * c.D;
      std::vector<float> kf(size_t(T) * W), vf(kf.size());
      std::mt19937 rng(T + pos0);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (size_t i = 0; i < kf.size(); ++i) kf[i] = nd(rng), vf[i] = nd(rng);
      View kb = q.alloc(kf.size() * 4), vb = q.alloc(vf.size() * 4), fk = q.alloc(size_t(c.kvp) * W * 2),
           fv = q.alloc(size_t(c.kvp) * W * 2);
      std::memcpy(kb.host<float>(), kf.data(), kf.size() * 4);
      std::memcpy(vb.host<float>(), vf.data(), vf.size() * 4);
      const size_t pool = size_t(pg.pages) * kPage * W;
      const std::vector<uint16_t> before_k(pg.k.host<uint16_t>(), pg.k.host<uint16_t>() + pool);
      const uint32_t kva[2] = {W, pos0};
      for (int paged = 0; paged < 2; ++paged) {
        id<MTLComputeCommandEncoder> e = q.encoder();
        [e setComputePipelineState:q.pipe(paged ? "kv_write_pg" : "kv_write")];
        if (paged) bind(e, {kb, vb, pg.k, pg.v});
        else bind(e, {kb, vb, fk, fv});
        [e setBytes:kva length:8 atIndex:4];
        if (paged) [e setBuffer:pg.pt.buf offset:0 atIndex:7];
        [q.pre(e) dispatchThreads:MTLSizeMake(W, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q.sync();
      }
      bool ok = true;
      std::vector<bool> written(pool / W, false);
      for (uint32_t j = pos0; j < pos0 + T; ++j) {
        const size_t row = size_t(pg.table[j / kPage]) * kPage + j % kPage;
        written[row] = true;
        ok &= !std::memcmp(pg.k.host<uint16_t>() + row * W, fk.host<uint16_t>() + size_t(j) * W, W * 2);
        ok &= !std::memcmp(pg.v.host<uint16_t>() + row * W, fv.host<uint16_t>() + size_t(j) * W, W * 2);
      }
      for (size_t row = 0; row < written.size(); ++row)
        if (!written[row]) ok &= !std::memcmp(pg.k.host<uint16_t>() + row * W, before_k.data() + row * W, W * 2);
      std::snprintf(b, sizeof b, "paged kv_write_pg (%s table) T %u pos0 %u: rows in their pages, rest unchanged",
                    sh ? "shuffled" : "identity", T, pos0);
      check(ok, b);
    }
  // prefill: a page filled exactly, one past it, masked tails, a chunk crossing pages
  for (auto [T, pos0] : {std::pair<uint32_t, uint32_t>{128, 0}, {129, 0}, {64, 0}, {100, 37}, {130, 1000}, {200, 120},
                         {257, 383}})
    for (bool sh : {false, true}) {
      Case c(T, pos0, (T + 63) / 64 * 64, 7 + T + pos0);
      Paged pg(q, c, sh, 5 + T);
      const std::vector<float> f = run_prefill(q, c, pre.c_str()), x = run_prefill(q, c, pre_pg.c_str(), &pg);
      std::snprintf(b, sizeof b, "paged %s (%s table) T %u pos0 %u: %s the flat kernel", pre_pg.c_str(),
                    sh ? "shuffled" : "identity", T, pos0, f == x ? "equals" : "DIFFERS FROM");
      check(f == x, b);
    }
  // verify rows: chunks of 64 and 192 start inside a page (at 64 mod 128), 256 at page starts
  for (uint32_t T : {2u, 5u, 9u, 10u})
    for (uint32_t pos0 : {126u, 127u, 700u, 1000u})
      for (uint32_t chunk : {64u, 192u, 256u})
        for (bool sh : {false, true}) {
          Case c(T, pos0, 16, 100 + T + pos0);
          Paged pg(q, c, sh, 9 + T + chunk);
          const bool eq = split_parts(q, c, ver.c_str(), chunk) == split_parts(q, c, ver_pg.c_str(), chunk, &pg);
          std::snprintf(b, sizeof b, "paged %s (%s table) T %u pos0 %u chunk %u: %s the flat kernel", ver_pg.c_str(),
                        sh ? "shuffled" : "identity", T, pos0, chunk, eq ? "equals" : "DIFFERS FROM");
          check(eq, b);
        }
  // decode: one or three rows, the last key at the end of a page, on its first row, inside it
  for (uint32_t T : {1u, 3u})
    for (uint32_t pos0 : {0u, 126u, 127u, 128u, 1000u})
      for (uint32_t chunk : {64u, 100u})
        for (bool sh : {false, true}) {
          Case c(T, pos0, 16, 200 + T + pos0);
          Paged pg(q, c, sh, 13 + T + chunk);
          const bool eq = gqa_parts(q, c, "attn_gqa6", chunk) == gqa_parts(q, c, "attn_gqa6_pg", chunk, &pg);
          std::snprintf(b, sizeof b, "paged attn_gqa6_pg (%s table) T %u pos0 %u chunk %u: %s the flat kernel",
                        sh ? "shuffled" : "identity", T, pos0, chunk, eq ? "equals" : "DIFFERS FROM");
          check(eq, b);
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
  if (use >= 0) test_paged(q, use);
  test_topk16(q, topk_threads ? topk_threads : q.threads("topk16_rows", 1024, true));
  std::printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
