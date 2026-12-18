// The dense MLA layer against tests/glm53/fix_mla.py: a 30-token prompt, then 7 single-token steps over the cache.
// Pass rules (revised after the first runs, see the report): the cached latents by check.hpp's chain rule; the
// attention core on the reference's own q and kv: every element within one ulp plus the reach of one-ulp flips of
// the BF16 probabilities (sum_j 2^-7 p_j |v_j|, from the fixture) and >= 95 % within one ulp; the layer's output
// relative L2 error <= 1e-2 (the core's flips pass through o_proj); the stepped run gives the bits of one call over all 37 tokens. Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/glm53/mla.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {
std::vector<uint16_t> u16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  d2h(h.data(), d, n * 2);
  return h;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  const G53 f = read_g53(std::string(argv[1]) + "/mla_dense.g53");
  auto bfp = [&](const char* n) { return static_cast<const gpu::bf16*>(upload_raw(need(f, n))); };
  g::MlaWeights w;
  w.q_a = bfp("w_q_a"), w.q_a_norm = bfp("w_q_a_norm"), w.q_b = bfp("w_q_b");
  w.kv_a = bfp("w_kv_a"), w.kv_a_norm = bfp("w_kv_a_norm"), w.kv_b = bfp("w_kv_b"), w.o = bfp("w_o_proj");
  const int T = need(f, "x").dims[0], D = need(f, "x").dims[1], T0 = need(f, "prompt").i32()[0];
  w.D = D, w.Rq = need(f, "w_q_a").dims[0], w.R = need(f, "w_kv_a").dims[0], w.dn = 256, w.dv = 256;
  w.H = need(f, "w_q_b").dims[0] / w.dn, w.eps = 1e-5f;
  const auto* x = bfp("x");
  const auto t = g::MlaScratch::carve(alloc<uint8_t>(g::MlaScratch::bytes(T, T, w)), T, T, w);
  auto* lat = alloc<gpu::bf16>(size_t(T) * w.R);
  auto* lat1 = alloc<gpu::bf16>(size_t(T) * w.R);
  auto* y = alloc<gpu::bf16>(size_t(T) * D);
  auto* y1 = alloc<gpu::bf16>(size_t(T) * D);
  g::mla_dense_layer(x, T0, 0, w, lat, t, y, nullptr);
  for (int p = T0; p < T; ++p) g::mla_dense_layer(x + size_t(p) * D, 1, p, w, lat, t, y + size_t(p) * D, nullptr);
  g::mla_dense_layer(x, T, 0, w, lat1, t, y1, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  bool ok = true;
  ok &= check_bf16_chain("mla latent", u16(lat, size_t(T) * w.R), need(f, "latent").f32());
  {
    const auto got = u16(y, size_t(T) * D);
    const auto want = need(f, "out").f32();
    double e2 = 0, w2 = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const double d = double(bf16_to_f(got[i])) - want[i];
      e2 += d * d, w2 += double(want[i]) * want[i];
    }
    const double rel = std::sqrt(e2 / w2);
    std::printf("%-28s relative L2 %.2e (max 1e-2) %s\n", "mla out (prompt + steps)", rel, rel <= 1e-2 ? "ok" : "FAIL");
    ok &= rel <= 1e-2;
  }
  {
    const auto* q = bfp("q");
    const auto* kv = bfp("kv");
    auto* core = alloc<gpu::bf16>(size_t(T) * w.H * w.dv);
    g::mla_dense_attention(q, kv, T, 0, w.H, w.dn, w.dv, core, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    const auto got = u16(core, size_t(T) * w.H * w.dv);
    const auto want = need(f, "core").f32(), reach = need(f, "core_reach").f32();
    size_t one = 0, out_of_reach = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const float gv = bf16_to_f(got[i]), wv = want[i];
      const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(wv), 1e-30f)) - 7);
      const float d = std::fabs(gv - wv);
      one += d <= ulp;
      out_of_reach += d > ulp + reach[i];
    }
    const bool cok = out_of_reach == 0 && one >= 0.95 * want.size();
    std::printf("%-28s within 1 ulp %.4f (min 0.95), beyond the P-flip reach %zu %s\n", "mla attention core",
                double(one) / want.size(), out_of_reach, cok ? "ok" : "FAIL");
    ok &= cok;
  }
  const auto a = u16(y, size_t(T) * D), b = u16(y1, size_t(T) * D);
  const bool same = a == b;
  std::printf("%-28s %s\n", "mla one call == steps", same ? "ok" : "FAIL");
  ok &= same;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
