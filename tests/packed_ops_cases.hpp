#pragma once
#include "advisor/packed_ops.hpp"

namespace ragon::advisor::packed {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CASE_HD __host__ __device__
#else
#define CASE_HD
#endif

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
      Conv{&v, history, conv, 1}(0);
      ok = real(v) == rounded(2 * sigmoid(2)) && history[1] == 1 && history[2] == 1;
      Bf q = bf(1), k = bf(1), f = 0, b = 0, o = 0, gate = 0, norm = bf(1);
      float dt = 0, alog = 0, qn = 0, kn = 0, state = 1.f;
      KdaNorm{&q, &k, &qn, &kn, 1}(0);
      auto update = KdaUpdate{&q, &k, &v, &f, &b, &dt, &alog, &qn, &kn, &state, &o, 1};
      float expected = 1.f;
      for (int t = 0; t < 2; ++t) {
        expected = expected * expf(-2.5f);
        expected += kn * (real(v) - expected * kn) * .5f;
        update(0);
        ok = ok && fabsf(state - expected) < 1e-5f && o == bf(expected * qn);
      }
      KdaGate{&o, &gate, &norm, 1}(0);
      ok = ok && real(o) == .5f;
    } else {
      // The W4A4 scale is selected per block. A sub-halfway activation rounds to zero.
      Bf x[16]{bf(6), bf(.24f), bf(1.5f)};
      uint8_t a[9]{}, w[9]{};
      Quantize{x, 2.f, a}(0);
      w[0] = 0x27;
      w[1] = 0x0a;
      w[8] = 56;
      float scale = .5f;
      Bf out = 0, up = bf(2.f);
      DenseProject{{w, nullptr, &scale, 16, true}, a, 2.f, &out}(0);
      ok = a[0] == 7 && a[8] == 48 && real(out) == 17.25f;
      SwiGlu{&out, &up}(0);
      ok = ok && real(out) == 20.f;
    }
    errors[kind] = !ok;
  }
};
#undef CASE_HD
}  // namespace ragon::advisor::packed
