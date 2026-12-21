// The 8-bit stored weights (glm53/w8.cuh) on synthetic rows, no checkpoint: the device pack equals the host rule bit
// for bit; every element comes back within half its row's scale; q stays in [-127, 127]; a row's peak packs to
// +-127; a zero row packs to s = 1, q = 0; ties round to even; a tiny row keeps a nonzero scale. Usage: [FIXTURE_DIR]
// (ignored: the kinds share one command line).
#include "glm53/check.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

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

}  // namespace

int main() {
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
  g::w8_pack_host(w.data(), N, K, hq.data(), hs.data());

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
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
