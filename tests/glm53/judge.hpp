// The rules of ragon-glm53-stage-check (their numbers: tests/glm53_stage_check.cu), host only: glm53_judge tests them.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "glm53/g53bin.hpp"

namespace ragon::test {

// kAudited: a DSA mixer (docs/glm53-advisor-seq.md section 7, change 3): relative L2 and cosine judged here; below
// 99 % within 1 ulp the layer goes to audit_dsa.py, which must explain every such element for rung c to pass.
// kExact: every element's bits.
enum class Rule { kExact, kTight, kBlock, kCosine, kAudited, kReport };

// One tap against the reference, which must have the tap's shape and as many elements under every rule: a shorter or
// an empty one would leave elements unjudged. kExact compares the stored BF16 bytes, so -0 is not 0. The ulp is the
// reference element's, floored at 1e-3 of the tap's RMS so values that cancel to near zero do not print 1e30 ulp. Prints one line (and the worst element); returns pass.
inline bool judge(const std::string& what, const std::vector<uint16_t>& got, const G53Array& ref,
                  const std::vector<uint32_t>& shape, Rule rule, double* within_one = nullptr) {
  const std::vector<float> want = ref.f32();
  if (within_one) *within_one = 0;
  if (ref.dims != shape || want.empty() || got.size() != want.size() || (rule == Rule::kExact && ref.dtype != 3)) {
    std::string dims;
    for (uint32_t d : ref.dims) dims += (dims.empty() ? "" : ", ") + std::to_string(d);
    std::printf("  %-22s the reference is dtype %d [%s], the tap holds %zu elements of another shape or type  FAIL\n",
                what.c_str(), ref.dtype, dims.c_str(), got.size());
    return false;
  }
  double w2 = 0;
  for (float w : want) w2 += double(w) * w;
  const double n = double(want.size()), floor = 1e-3 * std::sqrt(w2 / std::max(n, 1.0));
  size_t exact = 0, one = 0, worst = 0;
  double maxu = 0, e2 = 0, gw = 0, g2 = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    const double ulp = std::ldexp(1.0, std::ilogb(std::fmax(std::fabs(w), std::fmax(floor, 1e-30))) - 7);
    const double u = std::fabs(double(g) - w) / ulp;
    exact += g == w;
    one += u <= 1.0;
    if (u > maxu) maxu = u, worst = i;
    e2 += (double(g) - w) * (double(g) - w);
    gw += double(g) * w;
    g2 += double(g) * g;
  }
  const double cosine = gw / std::sqrt(std::max(g2 * w2, 1e-300));
  const double rel = std::sqrt(e2 / std::max(w2, 1e-300));
  const bool ok = rule == Rule::kExact   ? std::memcmp(got.data(), ref.raw.data(), ref.raw.size()) == 0
                  : rule == Rule::kTight  ? maxu <= 2.0 && exact >= 0.95 * n
                  : rule == Rule::kBlock  ? rel <= 5e-3 && one >= 0.99 * n
                  : rule == Rule::kCosine ? cosine >= 0.9999
                  : rule == Rule::kAudited ? rel <= 5e-3 && cosine >= 0.9999
                                         : true;
  std::printf("  %-22s exact %.4f  <=1ulp %.4f  max %.1f ulp  relL2 %.2e  cos %.7f  %s", what.c_str(), exact / n,
              one / n, maxu, rel, cosine, rule == Rule::kReport ? "(reported)" : ok ? "ok" : "FAIL");
  if (maxu > 1.0) std::printf("  worst [%zu] %.6g vs %.6g", worst, bf16_to_f(got[worst]), want[worst]);
  std::printf("\n");
  if (within_one) *within_one = one / n;
  return ok;
}

}  // namespace ragon::test
