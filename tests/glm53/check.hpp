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

// BF16 rule: every element within one BF16 ulp of the reference and at least `min_exact` bit-exact. With `mag`
// (the sum of the magnitudes of the terms each element sums, as the fixture computes it), an element more than one
// ulp off still passes when within one ulp plus 2^-20 of its magnitude, the reach of an F32 sum where it cancels;
// at most 0.1 % of the elements may need that. Every element beyond one ulp is printed (the first 5).
inline bool check_bf16(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want,
                       double min_exact = 0.99, const std::vector<float>* mag = nullptr) {
  size_t exact = 0, beyond = 0, cancel = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    if (g == w) { ++exact; continue; }
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
    if (std::fabs(g - w) <= ulp) continue;
    const bool in_reach = mag && std::fabs(g - w) <= ulp + std::ldexp((*mag)[i], -20);
    if (beyond + cancel < 5)
      std::printf("  %s [%zu]: got %g want %g%s\n", what, i, g, w,
                  mag ? (std::string(" terms ") + std::to_string((*mag)[i])).c_str() : "");
    (in_reach ? cancel : beyond) += 1;
  }
  const double frac = want.empty() ? 1.0 : double(exact) / want.size();
  const bool ok = got.size() == want.size() && beyond == 0 && cancel * 1000 <= want.size() && frac >= min_exact;
  std::printf("%-28s exact %.4f (min %.2f), beyond 1 ulp %zu", what, frac, min_exact, beyond);
  if (mag) std::printf(", cancelling %zu", cancel);
  std::printf(" %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// The rule for a tap after a chain of BF16 roundings (a one-ulp flip of an intermediate moves a later sum by that
// intermediate's ulp times its weight, several ulps of a small output): at least 99 % bit-exact, at most 0.1 % of
// the elements beyond one ulp, none beyond four.
inline bool check_bf16_chain(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want) {
  size_t exact = 0, beyond = 0, far = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    if (g == w) { ++exact; continue; }
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
    if (std::fabs(g - w) <= ulp) continue;
    if (beyond < 5) std::printf("  %s [%zu]: got %g want %g (%.1f ulp)\n", what, i, g, w, std::fabs(g - w) / ulp);
    ++beyond;
    far += std::fabs(g - w) > 4 * ulp;
  }
  const double frac = want.empty() ? 1.0 : double(exact) / want.size();
  const bool ok = got.size() == want.size() && frac >= 0.99 && beyond * 1000 <= want.size() && far == 0;
  std::printf("%-28s exact %.4f, beyond 1 ulp %zu (max 0.1 %%), beyond 4 ulp %zu %s\n", what, frac, beyond, far,
              ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace ragon::test
