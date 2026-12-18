// Pass rules shared by the GLM-5.3-Flash kernel tests (one rule per output kind, written before any run):
// - F32 outputs: max |got - want| <= tol, tol stated by the test next to the output.
// - BF16 outputs: every element within one BF16 ulp of the reference, and at least `min_exact` of them bit-exact
//   (a one-ulp flip comes only from a different F32 summation order).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_test.hpp"
#include "glm53/g53bin.hpp"

namespace ragon::test {

// The array's BF16 bit patterns uploaded as-is (dtype 3), or an F32 array uploaded as floats.
inline void* upload_raw(const G53Array& a) {
  void* d = alloc_bytes(a.raw.size());
  h2d(d, a.raw.data(), a.raw.size());
  return d;
}

inline float bf16_to_f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline bool check_f32(const char* what, const std::vector<float>& got, const std::vector<float>& want, double tol) {
  double worst = 0;
  for (size_t i = 0; i < want.size(); ++i) worst = std::fmax(worst, std::fabs(double(got[i]) - want[i]));
  const bool ok = got.size() == want.size() && worst <= tol;
  std::printf("%-28s max abs err %.3e (tol %.1e) %s\n", what, worst, tol, ok ? "ok" : "FAIL");
  return ok;
}

inline bool check_bf16(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want,
                       double min_exact = 0.99) {
  size_t exact = 0, beyond = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    if (g == w) { ++exact; continue; }
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
    if (!(std::fabs(g - w) <= ulp)) ++beyond;
  }
  const double frac = want.empty() ? 1.0 : double(exact) / want.size();
  const bool ok = got.size() == want.size() && beyond == 0 && frac >= min_exact;
  std::printf("%-28s exact %.4f (min %.2f), beyond 1 ulp %zu %s\n", what, frac, min_exact, beyond, ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace ragon::test
