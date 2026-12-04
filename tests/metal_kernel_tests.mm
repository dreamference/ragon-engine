// The quick check of the Metal verify kernels, without model weights (random inputs, a few seconds): the matrix-unit
// GEMV against a reference, and each tree kernel against the chain kernel run on every row's root-to-row path, which is the rule a tree
// verify stands on (a row's result is the chain's for its path, so the accepted path is the target's greedy text).
// Bit-identical except the attention of rows off the chain, whose key chunks differ from the path chain's.
// Exit status 0 when every check passes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backend/metal/args.hpp"
#include "backend/metal/device.hpp"
#include "backend/metal/model.hpp"

using namespace ragon;
using namespace ragon::metal;

namespace {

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
    for (int fmt = 0; fmt < 2; ++fmt) {
      const uint32_t N = 200;  // not a multiple of the 16-column tile
      std::uniform_int_distribution<int> byte(0, 255), sbyte(0x30, 0x38);
      std::vector<uint8_t> w(size_t(N) * K / 2), sc(fmt == 0 ? size_t(N) * K / 16 : size_t(N) * (K / 64) * 4);
      for (uint8_t& b : w) b = uint8_t(byte(rng));
      if (fmt == 0) {
        for (uint8_t& b : sc) b = uint8_t(sbyte(rng));
      } else {  // Q4: a half2 (scale, bias) per 64 values
        const std::vector<float> f = randv(sc.size() / 2, 0.01f, 0.1f);
        for (size_t i = 0; i < f.size(); ++i) {
          const __fp16 h = __fp16(f[i]);
          std::memcpy(&sc[i * 2], &h, 2);
        }
      }
      auto weight = [&](uint32_t n, uint32_t k) -> double {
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
      const View wv = upload(q, w), sv = upload(q, sc), xt = q.alloc(size_t(16) * K * 2);
      auto run = [&](const std::vector<float>& x, int T, uint32_t ncols, const View* gather) {
        const View xv = upload(q, x), y = q.alloc(size_t(T) * ncols * 4);
        id<MTLComputeCommandEncoder> e = q.encoder();
        const uint32_t pa[4] = {K, uint32_t(T), K, 0};
        [e setComputePipelineState:q.pipe(fmt == 0 ? "x_half_t_nvfp4" : "x_half_t_q4")];
        bind(e, {xv, xt});
        [e setBytes:pa length:16 atIndex:2];
        [q.pre(e) dispatchThreads:MTLSizeMake(K, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        const GemvArgs a{ncols, K, K, ncols, uint32_t(T), 1.0f, 0, 0, 0};
        const char* k = gather ? (fmt == 0 ? "gemv_tcg_nvfp4" : "gemv_tcg_q4") : (fmt == 0 ? "gemv_tc_nvfp4" : "gemv_tc_q4");
        [e setComputePipelineState:q.pipe(k)];
        bind(e, {xt, wv, sv, y});
        bind_args(e, 4, a);
        if (gather) {
          [e setBuffer:gather[0].buf offset:gather[0].off atIndex:5];
          [e setBuffer:gather[1].buf offset:gather[1].off atIndex:6];
        }
        [q.pre(e) dispatchThreadgroups:MTLSizeMake((ncols + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q.sync();
        return std::vector<float>(y.host<float>(), y.host<float>() + size_t(T) * ncols);
      };
      const std::string tag = std::string(fmt == 0 ? "nvfp4" : "q4") + " K=" + std::to_string(K);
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
                                    uint32_t pos0, bool tree) {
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
    [e setComputePipelineState:q.pipe(tree ? "attn_flash2_6st" : "attn_flash2_6s")];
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

void test_attention(Queue& q, const DraftTree& t, const View& tdv) {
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
  const std::vector<float> tr = verify_attention(q, upload(q, qs), cache(ks, all), cache(vs, all), tdv, T, pos0, true);
  // the chain rows against today's 8-row chain verify: bit-identical
  const std::vector<int> chain = path_of(t, 7);
  const std::vector<float> c8 =
      verify_attention(q, upload(q, qs), cache(ks, chain), cache(vs, chain), tdv, 8, pos0, false);
  expect(same(tr.data(), c8.data(), size_t(8) * H * D), "tree attention, chain rows == the 8-row chain verify");
  float worst = 0;
  for (int r = 8; r < T; ++r) {
    const std::vector<int> p = path_of(t, r);
    std::vector<float> qp;
    for (int a : p) qp.insert(qp.end(), qs.begin() + size_t(a) * qw, qs.begin() + size_t(a + 1) * qw);
    const std::vector<float> ref =
        verify_attention(q, upload(q, qp), cache(ks, p), cache(vs, p), tdv, int(p.size()), pos0, false);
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

}  // namespace

int main() {
  @autoreleasepool {
    Queue q;
    q.open();
    const DraftTree t = test_tree();
    const View tdv = q.alloc(sizeof(TreeDesc));
    expect(tree_desc(t, *tdv.host<TreeDesc>()), "the test tree fits the descriptor");
    test_gemv_tc(q);
    test_rope(q, t, tdv);
    test_gdn(q, t, tdv);
    test_attention(q, t, tdv);
    test_gather(q);
    test_lookup();
    std::printf("%s: %d failed\n", failures ? "FAILED" : "passed", failures);
    return failures ? 1 : 0;
  }
}
