#pragma once
#include "advisor/packed_expert_ops.hpp"
#include "advisor/packed_sparse_ops.hpp"

namespace ragon::advisor::packed {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CASE_HD __host__ __device__
#else
#define CASE_HD
#endif

constexpr const char* kCases[]{"linear", "mHC", "KDA", "activation rounding", "routing",
                                "experts", "sparse selection", "pooled keys", "wide sums", "whole rows"};
struct OperatorCase {
  int* errors;
  CASE_HD void operator()(int kind) const {
    bool ok = false;
    if (kind == 0) {
      // A lookup, GEMV and F32 head on separate I8 rows; nibble order and both scales on NVFP4.
      Bf x[16]{}, y[4]{};
      uint8_t bytes[32]{}, blocks[2]{56, 64};
      float scales[2]{2, .5f}, logits[2]{};
      bytes[0] = 255;
      bytes[16] = 3;
      x[0] = bf(4.f);
      Matrix m{bytes, nullptr, scales, 16, false};
      Linear{m, x, y, nullptr}(0);
      Linear{m, x, nullptr, logits}(1);
      Bf embed[64]{};
      Lookup{m, 1, embed, 4}(0);
      ok = real(y[0]) == -8 && logits[1] == 6 && real(embed[48]) == 1.5f;
      bytes[0] = 0xa7;
      x[1] = bf(1.f);
      Linear{{bytes, blocks, scales, 16, false}, x, y, nullptr}(0);
      ok = ok && real(y[0]) == 46;
    } else if (kind == 1) {
      // A nonzero projected HC gate, uniform doubly stochastic combination and four different streams.
      Bf x[4]{bf(1), bf(2), bf(3), bf(4)}, collapsed{}, y = bf(2);
      uint8_t weights[96]{};
      float scales[24]{}, gates[24]{}, base[24]{}, coeff[3]{1, 1, 1};
      float inv = 1, pre[4]{}, post[4]{}, comb[16]{};
      weights[0] = 2;
      scales[0] = .5f;
      Matrix m{weights, nullptr, scales, 4, false};
      for (int i = 0; i < 24; ++i) HcProject{m, x, &inv, gates}(i);
      HcMix{gates, coeff, base, pre, post, comb}(0);
      Collapse{x, pre, &collapsed, 1}(0);
      HcPost{x, &y, post, comb, 1}(0);
      ok =
          gates[0] == 1 && real(collapsed) == rounded(5.231068f) && fabsf(comb[9] - .25f) < 2e-6f && real(x[2]) == 4.5f;
    } else if (kind == 2) {
      // Two successive tokens share a width-four conv history and the delta-rule matrix.
      float history[3]{0, 0, 1}, conv[4]{0, 0, 1, 1};
      Bf v = bf(1);
      Conv{&v, history, conv, 1, 1}(0);
      ok = real(v) == rounded(2 * sigmoid(2)) && history[1] == 1 && history[2] == 1;
      Bf q = bf(1), k = bf(1), f = 0, b = 0, o = 0, gate = 0, norm = bf(1);
      float dt = 0, alog = 0, qn = 0, kn = 0, state = 1.f;
      KdaNorm{&q, &k, &qn, &kn, 1}(0);
      auto update = KdaUpdate{&q, &k, &v, &f, &b, &dt, &alog, &qn, &kn, &state, &o, 1, 1, 1};
      float expected = 1.f;
      for (int t = 0; t < 2; ++t) {
        expected = expected * expf(-2.5f);
        expected += kn * (real(v) - expected * kn) * .5f;
        update(0);
        ok = ok && fabsf(state - expected) < 1e-5f && o == bf(expected * qn);
      }
      KdaGate{&o, &gate, &norm, 1}(0);
      ok = ok && real(o) == .5f;
    } else if (kind == 3) {
      // The W4A4 scale is selected per block. A sub-halfway activation rounds to zero. The second input scale is not a
      // power of two: dividing by block * input would give the value 1.0078125 code 3.
      Bf x[16]{bf(6), bf(.24f), bf(1.5f)}, near[16]{bf(3.453125f), bf(1.0078125f)};
      uint8_t a[9]{}, b[9]{};
      Quantize{x, 2.f, a}(0);
      Quantize{near, 0x1.d7c58p-2f, b}(0);
      ok = a[0] == 7 && a[8] == 48 && b[0] == 0x47 && b[8] == 58;
      Bf gate = bf(17.25f), up = bf(2.f);
      SwiGlu{&gate, &up}(0);
      ok = ok && real(gate) == 20.f;
    } else if (kind == 4) {
      // Four experts, two chosen. The bias decides, equal scores go to the lower expert, and the weights leave the
      // bias out. The score of 1 is right to the last bits of F64.
      const double logits[8]{0, 0, 0, 0, 0, 1, 0, 1};
      const float bias[4]{0, 0, .1f, 0};
      int picks[4]{};
      float weights[4]{};
      double scores[8]{};
      Route route{logits, bias, 4, 2, picks, weights, scores};
      route(0), route(1);
      ok = picks[0] == 0 && picks[1] == 2 && picks[2] == 1 && picks[3] == 3 && weights[0] == 1.25f &&
           weights[1] == 1.25f && scores[2] == .5 && fabs(scores[5] - 0x1.764d4f5d5a2bdp-1) < 0x1p-50;
      // The gate is rounded to F32, the sum is not: beside 2^24, F32 would drop the 1.
      const Bf x[3]{bf(16777216.f), bf(1), bf(-16777216.f)};
      const uint8_t gate[6]{0, 3, 0, 1, 1, 1};
      const float scale[2]{0x1.555556p-2f, 1};
      double sums[2]{};
      RouterLogits router{{gate, nullptr, scale, 3, false}, x, sums, 2};
      router(0), router(1);
      ok = ok && sums[0] == 1 && sums[1] == 1;
      int order[4]{};
      for (int p = 0; p < 4; ++p) GroupPairs{picks, 4, order}(p);
      ok = ok && order[0] == 0 && order[1] == 2 && order[2] == 1 && order[3] == 3;
    } else if (kind == 5) {
      // Two experts with their own tiles and scales, one token, and rows added in expert order.
      uint8_t first[9]{0x02, 0, 0, 0, 0, 0, 0, 0, 56}, second[9]{0x20, 0, 0, 0, 0, 0, 0, 0, 64};
      const uint64_t blocks[2]{reinterpret_cast<uint64_t>(first), reinterpret_cast<uint64_t>(second)};
      const float scales[6]{1, 1, 1, 3, 1, 1};
      const int picks[2]{0, 1}, order[2]{0, 1};
      const uint8_t x[9]{0x42, 0, 0, 0, 0, 0, 0, 0, 56};
      Bf y[2]{};
      ExpertProject op{blocks, scales, picks, order, x, y, 0, .5f, 0, 2, 1, 16, 2};
      op(0), op(16);
      ok = real(y[0]) == .5f && real(y[1]) == 6.f;
      const float weights[2]{2, 1};
      Bf shared = bf(.25f), out = 0;
      Combine{y, weights, &shared, &out, 1, 2}(0);
      ok = ok && real(out) == 7.25f;
    } else if (kind == 6) {
      // Six complete groups and an open one, three groups wanted: the two best, then the lower of two equal ones. The
      // open group's tokens are always taken.
      const float scores[7]{1, 0, 3, 1, -2, 2, 99};
      int tokens[15]{}, count = 0;
      SelectTokens{scores, 25, 7, 3, tokens, &count}(0);
      const int want[14]{0, 1, 2, 3, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25};
      ok = count == 14;
      for (int i = 0; i < 14; ++i) ok = ok && tokens[i] == want[i];
      SelectTokens{scores, 6, 7, 3, tokens, &count}(0);
      ok = ok && count == 7;
      for (int i = 0; i < 7; ++i) ok = ok && tokens[i] == i;
    } else if (kind == 7) {
      // A group split over two chunks: positions 0-1 come from the tail, 2-3 from the chunk, whose last token opens
      // the next group.
      Bf tail[8]{}, pooled[2]{};
      const Bf old_keys[2]{bf(1), bf(2)}, old_gates[2]{0, 0}, keys[3]{bf(4), bf(5), bf(7)}, gates[3]{0, 0, bf(5)};
      for (int i = 0; i < 2; ++i) KeepTail{old_keys, old_gates, tail, 0, 2, 1}(i);
      const uint8_t zero[4]{};
      const float unit[4]{1, 1, 1, 1};
      PoolKeys{keys, gates, {zero, nullptr, unit, 1, false}, {nullptr, pooled, tail}, 2, 1}(0);
      // A position term far above the others leaves that position's key alone.
      const uint8_t third[4]{0, 0, 100, 0};
      PoolKeys{keys, gates, {third, nullptr, unit, 1, false}, {nullptr, pooled + 1, tail}, 2, 1}(0);
      KeepTail{keys, gates, tail, 2, 3, 1}(0);
      ok = real(pooled[0]) == 3.f && real(pooled[1]) == 4.f && real(tail[0]) == 7.f && real(tail[4]) == 5.f && real(tail[1]) == 2.f;
      // Group 0 is complete for the query at position 3; group 1 is not.
      const Bf query = bf(2), weight = bf(1);
      float score[2]{-1, -1};
      for (int g = 0; g < 2; ++g) GroupScore{&query, &weight, pooled, score, 3, 2, 1, 1}(g);
      ok = ok && score[0] == 6.f && score[1] == -1.f;
    } else if (kind == 9) {
      // Sixteen weights in one read against one at a time: every code, each way to store them, sums bit for bit.
      const float magnitude[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
      ok = true;
      for (unsigned b = 0; b < 127; ++b)
        ok = ok && fp8(b) == (b < 8 ? ldexpf(float(b), -9) : ldexpf(1.f + float(b & 7) / 8.f, int(b >> 3) - 7));
      for (unsigned c = 0; c < 16; ++c)
        ok = ok && fp4(c) == (c & 8 ? -1.f : 1.f) * magnitude[c & 7] && (1.f / fp4(c) < 0) == (c > 7);
      uint8_t bytes[129], blocks[4]{57, 3, 66, 49}, tiles[37], active[18];
      for (int i = 0; i < 129; ++i) bytes[i] = uint8_t(i * 151 + 29);
      for (int i = 0; i < 37; ++i) tiles[i] = i % 9 == 0 && i ? uint8_t(40 + i) : uint8_t(i * 89 + 7);
      for (int i = 0; i < 18; ++i) active[i] = i % 9 == 8 ? uint8_t(50 + i) : uint8_t(i * 57 + 3);
      Bf x[32];
      for (int k = 0; k < 32; ++k) x[k] = bf(float(k * 37 % 23 - 11) * .3f);
      float scales[4]{.5f, .3f, 1.5f, 1}, got[4]{};
      // The rows of the second and third start at an odd address, as in a file. Twenty columns take the slow way.
      const Matrix kinds[]{{bytes, nullptr, scales, 32, false},
                           {bytes + 1, blocks, scales, 32, false},
                           {tiles + 1, nullptr, scales, 32, true},
                           {bytes, nullptr, scales, 20, false}};
      for (const Matrix& m : kinds)
        for (int r = 0; r < 2; ++r) {
          float sum = 0;
          for (int k = 0; k < m.columns; ++k) sum += real(x[k]) * m.unit(r, k);
          Linear{m, x, nullptr, got}(r);
          ok = ok && sum != 0 && got[r] == sum * m.scale_at(r);
        }
      uint8_t expert[16 * 18];
      for (int i = 0; i < 16 * 18; ++i) expert[i] = i % 9 == 8 ? uint8_t(45 + i % 20) : uint8_t(i * 73 + 11);
      const uint64_t address = reinterpret_cast<uint64_t>(expert);
      const int zero = 0;
      Bf y[16]{};
      for (int r = 0; r < 16; ++r) {
        const Matrix w{expert, nullptr, scales, 32, true}, v{active, nullptr, nullptr, 32, true};
        float sum = 0;
        for (int k = 0; k < 32; ++k) sum += w.unit(r, k) * v.unit(0, k);
        ExpertProject{&address, scales, &zero, &zero, active, y, 0, .7f, 0, 1, 16, 32, 1}(r);
        ok = ok && sum != 0 && y[r] == bf(sum * (.7f * w.scale_at(r)));
      }
    } else {
      // Beside a term of 2^24, F32 drops each following 1. The norm and the gate sums must keep all of them.
      Bf x[80]{};
      for (int i = 1; i < 79; ++i) x[i] = bf(1);
      x[0] = bf(4096);
      float inverse = 0;
      Norm{x, nullptr, nullptr, 80, &inverse}(0);
      ok = inverse == 1.f / sqrtf(16777294.f / 80 + 1e-5f) && inverse != 1.f / sqrtf(16777216.f / 80 + 1e-5f);
      x[0] = bf(16777216.f), x[79] = bf(-16777216.f);
      uint8_t ones[80]{};
      for (auto& w : ones) w = 1;
      const float unit = 1;
      float gate = 0;
      HcProject{{ones, nullptr, &unit, 80, false}, x, &unit, &gate}(0);
      ok = ok && gate == 78.f;
    }
    errors[kind] = !ok;
  }
};
#undef CASE_HD
}  // namespace ragon::advisor::packed
