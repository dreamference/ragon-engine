// The 8-bit stored weights (glm53/w8.cuh) on synthetic rows, no checkpoint: the device pack equals the host rule bit
// for bit; every element comes back within half its row's scale; q stays in [-127, 127]; a row's peak packs to
// +-127; a zero row packs to s = 1, q = 0; ties round to even; a tiny row keeps a nonzero scale; two matrices
// packed into consecutive rows equal the pack of their concatenation. Then every kernel that reads an 8-bit matrix,
// on a LOSSLESS matrix (row n = 2^e_n * q, |q| <= 127, one |q| = 127, e_n different per row: the pack is exact) gives
// the BF16 kernel's bits: linear (and F32 out), embed, mHC fn, the DSA indexer's ape, MLA absorb and expand on kv_b;
// a wrong row, column or scale index moves them. The 8-bit linear on random rows is within F32 summation error of a
// double reference on the stored values, and row-invariant. The pack and the embedding are also judged against an
// independent packer's (fix_w8.py), and both packs refuse a NaN and an infinity. The two arms of a comparison never
// share a buffer a kernel writes, and theirs start with different bytes: a kernel that does not run is a FAIL (the
// glm53_w8_skip_* tests). Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/glm53/dsa.cuh"
#include "core/glm53/linear.cuh"
#include "core/glm53/mhc.cuh"
#include "core/glm53/w8.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

uint16_t bf(float v) {  // round to nearest even BF16
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float fb(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}
bool report(const char* what, bool ok) {
  std::printf("%-40s %s\n", what, ok ? "ok" : "FAIL");
  return ok;
}

// A lossless matrix [N][K]: row n = 2^e_n * q with integers |q| <= 127 (exact in BF16), q = +-127 at one column.
std::vector<uint16_t> lossless(int N, int K, std::mt19937& rng) {
  std::uniform_int_distribution<int> qd(-127, 127);
  std::vector<uint16_t> w(size_t(N) * K);
  for (int n = 0; n < N; ++n) {
    const float sc = std::ldexp(1.f, (n * 5) % 13 - 12);
    for (int k = 0; k < K; ++k) w[size_t(n) * K + k] = bf(sc * qd(rng));
    w[size_t(n) * K + (n * 7) % K] = bf(sc * (n % 2 ? -127.f : 127.f));
  }
  return w;
}
std::vector<uint16_t> randbf(size_t n, float spread, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, spread);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = bf(nd(rng));
  return v;
}
const gpu::bf16* dev(const std::vector<uint16_t>& h) { return reinterpret_cast<const gpu::bf16*>(upload(h)); }
// A buffer a kernel writes, its bytes set first: one value per arm.
constexpr int kBf16Fill = 0x11, kW8Fill = 0x5a;
template <typename T>
T* filled(size_t n, int byte) {
  T* p = alloc<T>(n);
  fill(p, byte, n * sizeof(T));
  return p;
}
// The matrix packed on the device.
g::W8 pack(const std::vector<uint16_t>& h, int N, int K) {
  auto* q = filled<int8_t>(size_t(N) * K, kW8Fill);
  auto* s = filled<float>(N, kW8Fill);
  g::w8_pack(dev(h), N, K, q, s, nullptr);
  return g::W8{q, s};
}
template <typename T>
bool same(const T* a, const T* b, size_t n) {
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
  const auto x = download(a, n), y = download(b, n);
  return std::memcmp(x.data(), y.data(), n * sizeof(T)) == 0;
}

bool lossless_kernels() {
  std::mt19937 rng(203);
  bool ok = true;
  {  // linear: M = 5 crosses the 4-row group; N not a multiple of the 8 warps
    constexpr int M = 5, N = 37, K = 264;
    const auto w = lossless(N, K, rng);
    const gpu::bf16* x = dev(randbf(size_t(M) * K, 1.f, rng));
    const g::W8 w8 = pack(w, N, K);
    auto* a = filled<gpu::bf16>(size_t(M) * N, kBf16Fill);
    auto* b = filled<gpu::bf16>(size_t(M) * N, kW8Fill);
    g::linear_bf16(x, M, dev(w), N, K, a, nullptr);
    g::linear_bf16(x, M, w8, N, K, b, nullptr);
    ok &= report("w8 lossless: linear == BF16 bits", same(a, b, size_t(M) * N));
    auto* fa = filled<float>(size_t(M) * N, kBf16Fill);
    auto* fb32 = filled<float>(size_t(M) * N, kW8Fill);
    g::linear_bf16_f32out(x, M, dev(w), N, K, fa, nullptr);
    g::linear_bf16_f32out(x, M, w8, N, K, fb32, nullptr);
    ok &= report("w8 lossless: linear F32 out == BF16 bits", same(fa, fb32, size_t(M) * N));
  }
  {  // embed: rows are tokens
    constexpr int V = 11, D = 300, M = 4;
    const auto e = lossless(V, D, rng);
    const int* tok = upload(std::vector<int>{7, 0, 10, 7});
    auto* a = filled<gpu::bf16>(size_t(M) * 4 * D, kBf16Fill);
    auto* b = filled<gpu::bf16>(size_t(M) * 4 * D, kW8Fill);
    g::embed_streams(tok, M, dev(e), D, a, nullptr);
    g::embed_streams(tok, M, pack(e, V, D), D, b, nullptr);
    ok &= report("w8 lossless: embed == BF16 bits", same(a, b, size_t(M) * 4 * D));
  }
  {  // mHC pre-mix: fn [24][4D]
    constexpr int M = 3, D = 256, W = g::kStreams * D;
    const auto fn = lossless(g::kHcWeights, W, rng);
    const gpu::bf16* x = dev(randbf(size_t(M) * W, 1.f, rng));
    std::vector<float> base(g::kHcWeights), scale{0.05f, 0.04f, 0.03f};
    for (int j = 0; j < g::kHcWeights; ++j) base[j] = 0.01f * (j % 5);
    const float *db = upload(base), *dsc = upload(scale);
    struct Arm {
      float *parts, *post, *mix;
      gpu::bf16* x;
    };
    auto arm = [&](int byte) {
      return Arm{filled<float>(size_t(M) * g::kHcParts, byte), filled<float>(M * 4, byte), filled<float>(M * 16, byte),
                 filled<gpu::bf16>(size_t(M) * D, byte)};
    };
    const Arm a = arm(kBf16Fill), b = arm(kW8Fill);
    g::mhc_pre(x, dev(fn), db, dsc, M, D, 1e-6f, a.parts, a.post, a.mix, a.x, nullptr);
    g::mhc_pre(x, pack(fn, g::kHcWeights, W), db, dsc, M, D, 1e-6f, b.parts, b.post, b.mix, b.x, nullptr);
    ok &= report("w8 lossless: mhc_pre == BF16 bits",
                 same(a.post, b.post, M * 4) && same(a.mix, b.mix, M * 16) && same(a.x, b.x, size_t(M) * D));
  }
  {  // DSA: the indexer's ape [4][128] (append, two complete groups), kv_b [H * 512][512] (absorb rows d with their
     // own scales inside the sum; expand rows h*512 + 256 + e)
    constexpr int M = 8, H = 2, L = g::kMlaLatent, I = g::kIndexKeyDim, HD = g::kMlaHeadDim;
    const auto ape = lossless(g::kIndexPool, I, rng);
    const auto kvb = lossless(H * 2 * HD, L, rng);
    const gpu::bf16 *kv = dev(randbf(size_t(M) * L, 1.f, rng)), *nw = dev(randbf(L, 1.f, rng));
    const gpu::bf16 *ik = dev(randbf(size_t(M) * I, 1.f, rng)), *gate = dev(randbf(size_t(M) * I, 1.f, rng));
    const gpu::bf16 *knw = dev(randbf(I, 1.f, rng)), *knb = dev(randbf(I, 0.1f, rng));
    auto cache = [&](int byte) {
      g::DsaCache c;
      c.latent = filled<gpu::bf16>(size_t(M) * L, byte);
      c.pooled = filled<gpu::bf16>(size_t(M / g::kIndexPool + 1) * I, byte);  // the groups compared are all written
      c.tail = alloc<gpu::bf16>(size_t(2) * g::kIndexPool * I);
      zero(c.tail, size_t(2) * g::kIndexPool * I * 2);
      return c;
    };
    const g::DsaCache ca = cache(kBf16Fill), cb = cache(kW8Fill);
    g::dsa_append(ca, 0, M - 1, kv, nw, ik, knw, knb, gate, dev(ape), nullptr);  // 7 tokens: one group open
    g::dsa_append(ca, M - 1, 1, kv + size_t(M - 1) * L, nw, ik + size_t(M - 1) * I, knw, knb,
                  gate + size_t(M - 1) * I, dev(ape), nullptr);
    const g::W8 ape8 = pack(ape, g::kIndexPool, I);
    g::dsa_append(cb, 0, M - 1, kv, nw, ik, knw, knb, gate, ape8, nullptr);
    g::dsa_append(cb, M - 1, 1, kv + size_t(M - 1) * L, nw, ik + size_t(M - 1) * I, knw, knb,
                  gate + size_t(M - 1) * I, ape8, nullptr);
    ok &= report("w8 lossless: dsa_append ape == BF16 bits",
                 same(ca.pooled, cb.pooled, size_t(M / g::kIndexPool) * I) &&
                     same(ca.latent, cb.latent, size_t(M) * L));
    std::vector<int> sel(size_t(M) * g::kDsaMaxAttend, -1);
    for (int m = 0; m < M; ++m)
      for (int j = 0; j <= m; ++j) sel[size_t(m) * g::kDsaMaxAttend + j] = j;
    const int* dsel = upload(sel);
    const gpu::bf16* q = dev(randbf(size_t(M) * H * HD, 1.f, rng));
    void *sa = filled<uint8_t>(g::dsa_scratch_bytes(M, H), kBf16Fill);
    void *sb = filled<uint8_t>(g::dsa_scratch_bytes(M, H), kW8Fill);
    auto* oa = filled<gpu::bf16>(size_t(M) * H * HD, kBf16Fill);
    auto* ob = filled<gpu::bf16>(size_t(M) * H * HD, kW8Fill);
    g::dsa_attend(q, ca, dsel, dev(kvb), M, H, sa, oa, nullptr);
    g::dsa_attend(q, ca, dsel, pack(kvb, H * 2 * HD, L), M, H, sb, ob, nullptr);
    ok &= report("w8 lossless: dsa_attend kv_b == BF16 bits", same(oa, ob, size_t(M) * H * HD));
  }
  return ok;
}

// The 8-bit linear on random rows: within F32 summation error of the double sum over the STORED values s * q, and a
// row's bits do not depend on M.
bool linear_random() {
  std::mt19937 rng(54);
  constexpr int M = 6, N = 45, K = 512;
  std::vector<uint16_t> w(size_t(N) * K);
  for (int n = 0; n < N; ++n) {
    const auto r = randbf(K, std::ldexp(1.f, n % 9 - 6), rng);
    std::copy(r.begin(), r.end(), w.begin() + size_t(n) * K);
  }
  const auto xh = randbf(size_t(M) * K, 1.f, rng);
  const gpu::bf16* x = dev(xh);
  const g::W8 w8 = pack(w, N, K);
  auto* y = alloc<float>(size_t(M) * N);
  g::linear_bf16_f32out(x, M, w8, N, K, y, nullptr);
  auto* y1 = alloc<float>(N);
  g::linear_bf16_f32out(x + size_t(4) * K, 1, w8, N, K, y1, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
  const auto got = download(y, size_t(M) * N), one = download(y1, N);
  const auto q = download(w8.q, size_t(N) * K);
  const auto s = download(w8.s, N);
  bool close = true;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double ref = 0.0, mag = 0.0;
      for (int k = 0; k < K; ++k) {
        const double t = double(fb(xh[size_t(m) * K + k])) * (double(s[n]) * q[size_t(n) * K + k]);
        ref += t;
        mag += std::fabs(t);
      }
      close &= std::fabs(got[size_t(m) * N + n] - ref) <= 2e-6 * mag + 1e-30;
    }
  bool inv = std::memcmp(one.data(), got.data() + size_t(4) * N, N * 4) == 0;
  return report("w8 linear random: double ref, |err| <= 2e-6 sum|xw|", close) &
         report("w8 linear: row-invariant (M = 1 == row 4 of M = 6)", inv);
}

// Two matrices packed into consecutive rows of one buffer (the shared expert's gate rows, then its up rows) equal the
// host pack of their concatenation.
bool stacked() {
  std::mt19937 rng(55);
  constexpr int A = 3, B = 4, K = 72;
  const auto wa = randbf(size_t(A) * K, 1.f, rng), wb = randbf(size_t(B) * K, 3.f, rng);
  std::vector<uint16_t> cat(wa);
  cat.insert(cat.end(), wb.begin(), wb.end());
  std::vector<int8_t> hq(cat.size());
  std::vector<float> hs(A + B);
  g::w8_pack_host(cat.data(), A + B, K, hq.data(), hs.data(), "stacked");
  auto* q = alloc<int8_t>(cat.size());
  auto* sc = alloc<float>(A + B);
  g::w8_pack(dev(wa), A, K, q, sc, nullptr);
  g::w8_pack(dev(wb), B, K, q + size_t(A) * K, sc + A, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
  const auto dq = download(q, cat.size());
  const auto ds = download(sc, A + B);
  return report("w8 stacked pack == pack of the concatenation",
                std::memcmp(dq.data(), hq.data(), dq.size()) == 0 &&
                    std::memcmp(ds.data(), hs.data(), ds.size() * 4) == 0);
}

// Both packs and the embedding against tests/glm53/w8_pack.py's, bit for bit.
bool reference(const std::string& dir) {
  const G53 f = read_g53(dir + "/w8_embed.g53");
  const G53Array &e = f.at("embed"), &q = f.at("q"), &s = f.at("scale"), &want = f.at("streams");
  const int V = int(e.dims[0]), D = int(e.dims[1]), M = int(f.at("tokens").count());
  std::vector<uint16_t> w(e.count());
  std::memcpy(w.data(), e.raw.data(), e.raw.size());
  std::vector<int8_t> hq(w.size());
  std::vector<float> hs(V);
  g::w8_pack_host(w.data(), V, D, hq.data(), hs.data(), "embed");
  const g::W8 d = pack(w, V, D);
  auto* out = filled<gpu::bf16>(want.count(), kW8Fill);
  g::embed_streams(upload(f.at("tokens").i32()), M, d, D, out, nullptr);
  if (const char* err = sync_error()) { std::printf("CUDA error: %s\n", err); return false; }
  const auto dq = download(d.q, w.size());
  const auto ds = download(d.s, V);
  const auto got = download(out, want.count());
  auto equal = [](const auto& a, const G53Array& b) {
    return a.size() * sizeof(a[0]) == b.raw.size() && std::memcmp(a.data(), b.raw.data(), b.raw.size()) == 0;
  };
  return report("w8 reference: host pack", equal(hq, q) && equal(hs, s)) &
         report("w8 reference: device pack", equal(dq, q) && equal(ds, s)) &
         report("w8 reference: embed", equal(got, want));
}

// One bad element among finite ones, not its row's largest finite magnitude: both packs refuse the matrix and name it.
bool nonfinite() {
  std::mt19937 rng(56);
  constexpr int N = 4, K = 600;
  bool ok = true;
  for (const auto& [what, bits] : {std::pair{"NaN", 0x7fc1}, {"-NaN", 0xffc0}, {"signalling NaN", 0x7f81},
                                   {"+Inf", 0x7f80}, {"-Inf", 0xff80}}) {
    auto w = randbf(size_t(N) * K, 1.f, rng);
    w[size_t(2) * K + 1] = bf(1e30f);
    w[size_t(2) * K + 577] = uint16_t(bits);
    auto refused = [](auto&& pack_it) {
      try {
        pack_it();
      } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("some.matrix row 2 ") != std::string::npos;
      }
      return false;
    };
    std::vector<int8_t> q(w.size());
    std::vector<float> s(N);
    ok &= report((std::string("w8 host pack refuses ") + what).c_str(),
                 refused([&] { g::w8_pack_host(w.data(), N, K, q.data(), s.data(), "some.matrix"); }));
    const g::W8 d = pack(w, N, K);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
    ok &= report((std::string("w8 device pack refuses ") + what).c_str(),
                 refused([&] { g::w8_refuse_nonfinite(download(d.s, N).data(), N, "some.matrix"); }));
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  constexpr int N = 9, K = 1000;  // K not a multiple of 8 or of the block: the pack takes any K
  std::vector<uint16_t> w(size_t(N) * K);
  std::mt19937 rng(53);
  std::normal_distribution<float> nd(0.f, 1.f);
  const float spread[N] = {1e-3f, 1.f, 50.f, 0.f, 1.f, 1.f, 1e-38f, 1.f, 3.f};
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) w[size_t(n) * K + k] = bf(spread[n] * nd(rng));
  w[size_t(4) * K + 17] = bf(-90.f);  // row 4: one outlier carries the scale
  for (int k = 0; k < K; ++k) w[size_t(5) * K + k] = bf(-1.f);  // row 5: every element is the (negative) peak
  // row 7: peak 127 gives s = 1 exactly, so these are ties: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> 0, -1.5 -> -2.
  const float ties[5] = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f};
  const int8_t even[5] = {0, 2, 2, 0, -2};
  for (int k = 0; k < K; ++k) w[size_t(7) * K + k] = bf(k == 0 ? 127.f : (k <= 5 ? ties[k - 1] : 0.25f));

  std::vector<int8_t> hq(w.size());
  std::vector<float> hs(N);
  g::w8_pack_host(w.data(), N, K, hq.data(), hs.data(), "rows");

  auto* dw = upload(w);
  auto* dq = alloc<int8_t>(w.size());
  auto* ds = alloc<float>(N);
  g::w8_pack(reinterpret_cast<const gpu::bf16*>(dw), N, K, dq, ds, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  const auto q = download(dq, w.size());
  const auto s = download(ds, N);

  bool ok = true;
  ok &= report("w8 device pack == host rule (q)", std::memcmp(q.data(), hq.data(), q.size()) == 0);
  ok &= report("w8 device pack == host rule (s)", std::memcmp(s.data(), hs.data(), N * 4) == 0);
  bool range = true, bound = true, peak = true;
  for (int n = 0; n < N; ++n) {
    double pk = 0.0;
    int at = 0;
    for (int k = 0; k < K; ++k) {
      const size_t i = size_t(n) * K + k;
      range &= q[i] >= -127 && q[i] <= 127;
      const double err = std::fabs(double(fb(w[i])) - double(s[n]) * q[i]);
      bound &= err <= 0.5 * double(s[n]) * (1.0 + 1e-6);
      if (std::fabs(double(fb(w[i]))) > pk) pk = std::fabs(double(fb(w[i]))), at = k;
    }
    if (pk > 0) peak &= std::abs(q[size_t(n) * K + at]) == 127;
  }
  ok &= report("w8 q in [-127, 127]", range);
  ok &= report("w8 |w - s q| <= s / 2", bound);
  ok &= report("w8 a row's peak packs to +-127", peak);
  bool zero = s[3] == 1.f;
  for (int k = 0; k < K; ++k) zero &= q[size_t(3) * K + k] == 0;
  ok &= report("w8 zero row: s = 1, q = 0", zero);
  bool tie = s[7] == 1.f;
  for (int k = 0; k < 5; ++k) tie &= q[size_t(7) * K + 1 + k] == even[k];
  ok &= report("w8 ties round half to even", tie);
  ok &= report("w8 negative peak row: q = -127", q[size_t(5) * K] == -127 && s[5] == float(1.0 / 127.0));
  ok &= report("w8 tiny row keeps a nonzero scale", s[6] > 0.f && std::isfinite(s[6]));
  ok &= stacked();
  ok &= reference(argv[1]);
  ok &= nonfinite();
  ok &= lossless_kernels();
  ok &= linear_random();
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
