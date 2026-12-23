// The 2-bit copy of the GLM-5.3-Flash output head that a draft step ranks the vocabulary with (w2.cuh has the step).
// Rule: per 32 columns of a row, 32 levels out of -3 -1 1 3 and one scale. The scale is the least-squares one over the
// 33 splits of the group into large and small magnitudes, rounded to E4M3 (nearest, halves to the even code, zero
// included) against one F32 factor that puts the head's largest scale at 448; the levels are chosen again for the
// rounded scale. 154,880 x 4,096 weights take 178.4 MB, the BF16 head 1,268.8 MB.
// The arithmetic is F32 in the order NumPy takes in bench/glm53/draft_head_k.py, the script that counted how often the
// copy's first 16 hold the head's best token (5,697 of 5,697 recorded draft rows), so its count speaks for this copy:
// the tests hold the two bit for bit. Host and device run the same functions. Compile without a*b+c contraction.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RAGON_W2_FN __host__ __device__ inline
#else
#define RAGON_W2_FN inline
#endif

namespace ragon::kernels::glm53 {

constexpr int kW2Group = 32;
constexpr int kDraftKeep = 16;  // the places of the 2-bit order whose rows the full head scores (the worst seen: 10)

struct W2Word {  // 32 levels: bit i is column i, magnitude 3 (else 1) and minus sign
  uint32_t big, neg;
};

struct W2 {
  const W2Word* q = nullptr;   // [N][K / 32]
  const uint8_t* s = nullptr;  // [N][K / 32] E4M3
  float factor = 0.f;
};

RAGON_W2_FN float w2_float(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
RAGON_W2_FN uint32_t w2_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

// The group's scale before rounding, m = its magnitudes in descending order.
RAGON_W2_FN float w2_fit(const float* m) {
  float r[8];
  for (int i = 0; i < 8; ++i) r[i] = m[i];
  for (int i = 8; i < kW2Group; ++i) r[i % 8] += m[i];
  const float total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  float big = 0.f, best = -1.f, scale = 0.f;
  for (int j = 0; j <= kW2Group; ++j) {  // the j largest take level 3
    if (j) big = big + m[j - 1];
    const float num = total + 2.f * big, den = float(kW2Group + 8 * j);
    const float sq = num * num;
    const float score = sq / den;
    if (score > best || j == 0) {
      best = score;
      scale = num / den;
    }
  }
  return scale;
}

// v >= 0 to an E4M3 code (0 .. 126; 126 = 448).
RAGON_W2_FN uint8_t w2_encode(float v) {
  if (v >= 448.f) return 126;
  if (v >= 0.015625f)  // 2^-6, the smallest normal
    return uint8_t(((w2_bits(v) + 0x7ffffu + ((w2_bits(v) >> 20) & 1u)) >> 20) - (120u << 3));
  const float eighths = v * 512.f;  // multiples of 2^-9, halves to even
  int c = int(eighths);
  const float rest = eighths - float(c);
  c += rest > 0.5f || (rest == 0.5f && (c & 1));
  return uint8_t(c);
}
RAGON_W2_FN float w2_scale(uint8_t code, float factor) {
  // The code's bits as an F32's, 120 exponents too low: exact for the subnormal codes too.
  return (w2_float(uint32_t(code) << 20) * w2_float(247u << 23)) * factor;
}

// The factor for a head whose largest group scale has these bits. As bits, NaN > infinity > every finite scale, so a
// maximum keeps them and the head is refused here.
inline float w2_factor(uint32_t top_bits, const std::string& name) {
  const float top = w2_float(top_bits);
  if (!std::isfinite(top)) throw std::runtime_error("glm53: " + name + " holds a NaN or an infinity");
  return top > 0.f ? float(double(top) / 448.0) : 1.f;
}

inline float w2_bf16(uint16_t b) { return w2_float(uint32_t(b) << 16); }

// The pack on the host, BF16 given as its 16 bits; q and s hold N * K / 32 elements. Returns the factor.
inline float w2_pack_host(const uint16_t* w, int64_t N, int64_t K, W2Word* q, uint8_t* s, const std::string& name) {
  if (N <= 0 || K <= 0 || K % kW2Group) throw std::invalid_argument("glm53 w2_pack_host: N > 0, K a multiple of 32");
  const int64_t groups = N * K / kW2Group;
  std::vector<float> fit(groups);
  uint32_t top = 0;
  for (int64_t g = 0; g < groups; ++g) {
    uint16_t m[kW2Group];  // magnitudes order as their bits do, a NaN first
    float f[kW2Group];
    for (int i = 0; i < kW2Group; ++i) m[i] = w[g * kW2Group + i] & 0x7fff;
    std::sort(m, m + kW2Group, [](uint16_t a, uint16_t b) { return a > b; });
    for (int i = 0; i < kW2Group; ++i) f[i] = w2_bf16(m[i]);
    fit[g] = w2_fit(f);
    top = std::max(top, w2_bits(fit[g]) & 0x7fffffffu);
  }
  const float factor = w2_factor(top, name);
  for (int64_t g = 0; g < groups; ++g) {
    s[g] = w2_encode(fit[g] / factor);
    const float twice = 2.f * w2_scale(s[g], factor);
    q[g] = {0, 0};
    for (int i = 0; i < kW2Group; ++i) {
      const uint16_t b = w[g * kW2Group + i];
      q[g].big |= uint32_t(w2_bf16(b & 0x7fff) > twice) << i;
      q[g].neg |= uint32_t(b >> 15) << i;
    }
  }
  return factor;
}

// One row's score on the host, in the kernel's order: lane l sums groups l, l + 32, ...; then the butterfly.
inline float w2_score_host(const uint16_t* x, const W2Word* q, const uint8_t* s, float factor, int K) {
  float lane[32] = {};
  for (int g = 0; g < K / kW2Group; ++g) {
    float sum = 0.f;
    for (int i = 0; i < kW2Group; ++i) {
      const float level = ((q[g].big >> i) & 1u) ? 3.f : 1.f;
      sum = std::fma(((q[g].neg >> i) & 1u) ? -level : level, w2_bf16(x[g * kW2Group + i]), sum);
    }
    lane[g % 32] = std::fma(w2_scale(s[g], factor), sum, lane[g % 32]);
  }
  for (int o = 16; o; o >>= 1) {
    float next[32];
    for (int l = 0; l < 32; ++l) next[l] = lane[l] + lane[l ^ o];
    std::copy(next, next + 32, lane);
  }
  return lane[0];
}

// What a draft step brings to the host: the kept tokens, in the 2-bit copy's order, and the full head's score of each.
struct DraftKept {
  int id[kDraftKeep];
  float score[kDraftKeep];
};

// The draft: the largest score, the lower token on a tie (the rule of the target's own pick). A score that is not
// finite is refused as the target's pick refuses it; an empty place (fewer than 16 scores were numbers) carries a NaN.
inline uint32_t draft_choice(const DraftKept& k) {
  int best = 0;
  for (int i = 0; i < kDraftKeep; ++i) {
    if (!std::isfinite(k.score[i]))
      throw std::domain_error("draft logit " + std::to_string(k.id[i]) + " is " + std::to_string(k.score[i]) +
                              ": no greedy pick");
    if (k.score[i] > k.score[best] || (k.score[i] == k.score[best] && k.id[i] < k.id[best])) best = i;
  }
  return uint32_t(k.id[best]);
}

}  // namespace ragon::kernels::glm53
