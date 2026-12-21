// The KDA core against tests/glm53/fix_kda.py (two heads at 128, a 40-token prompt then 3 decode tokens through
// the carried state and conv window). Also: the 43 tokens in one call give the same bits as prompt + steps.
// Usage: ragon-glm53-kda-tests FIXTURE_DIR. Pass rules: the state F32 within 1e-4, the window exact; the output is
// rounded to BF16 twice (the recurrence's output, then the gated norm's), so where the F32 recurrence and the
// float64 reference fall on two sides of the first rounding the output may move 2 ulp: every element beyond one
// ulp must be such a case (the reference's unrounded value within 2e-6 relative of a BF16 midpoint, the output
// within 3 ulp) and there may
// be at most 0.1 % of them; the rest is check.hpp's BF16 rule.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>

#include "backend/runtime.hpp"
#include "core/glm53/kda.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  const G53 f = read_g53(std::string(argv[1]) + "/kda.g53");
  const int T = need(f, "q").dims[0], C = need(f, "q").dims[1], H = need(f, "b").dims[1];
  const int P = need(f, "prompt").i32()[0];
  auto in = [&](const char* n) { return static_cast<const gpu::bf16*>(upload_raw(need(f, n))); };
  const gpu::bf16 *q = in("q"), *k = in("k"), *v = in("v"), *fg = in("f"), *b = in("b"), *gate = in("gate");
  const gpu::bf16* on = in("o_norm");
  const float *qc = upload(need(f, "q_conv").f32()), *kc = upload(need(f, "k_conv").f32());
  const float *vc = upload(need(f, "v_conv").f32()), *dt = upload(need(f, "dt_bias").f32());
  const float* al = upload(need(f, "A_log").f32());
  const size_t sn = size_t(H) * 128 * 128, wn = size_t(9) * C;
  float *S = alloc<float>(sn), *W = alloc<float>(wn), *S1 = alloc<float>(sn), *W1 = alloc<float>(wn);
  zero(S, sn * 4), zero(W, wn * 4), zero(S1, sn * 4), zero(W1, wn * 4);
  auto* out = alloc<gpu::bf16>(size_t(T) * C);
  auto* out1 = alloc<gpu::bf16>(size_t(T) * C);
  auto run = [&](int t0, int m, float* s, float* w, gpu::bf16* o) {
    const size_t r = size_t(t0) * C;
    g::kda_core(q + r, k + r, v + r, fg + r, b + size_t(t0) * H, gate + r, qc, kc, vc, dt, al, on, s, w, m, H,
                o + r, nullptr);
  };
  run(0, P, S, W, out);  // the prompt, then one token at a time
  for (int t = P; t < T; ++t) run(t, 1, S, W, out);
  run(0, T, S1, W1, out1);  // everything in one call
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  auto u16 = [](const void* d, size_t n) {
    std::vector<uint16_t> h(n);
    d2h(h.data(), d, n * 2);
    return h;
  };
  bool ok = true;
  {
    const auto got = u16(out, size_t(T) * C);
    const auto want = need(f, "out").f32(), raw = need(f, "o_raw").f32();
    std::vector<uint16_t> kept(got);
    std::vector<float> want_kept(want);
    size_t moved = 0, unexplained = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const float g = bf16_to_f(got[i]), w = want[i];
      const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
      if (std::fabs(g - w) <= ulp) continue;
      ++moved;
      const float r = raw[i], step = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(r), 1e-30f)) - 7);
      const float mid = std::floor(r / step) * step + 0.5f * step;  // the BF16 midpoint next to the raw value
      if (!(std::fabs(r - mid) <= 2e-6f * std::fabs(r)) || std::fabs(g - w) > 3 * ulp) ++unexplained;
      want_kept[i] = g;  // judged here; check_bf16 judges the rest
    }
    const bool rule = unexplained == 0 && moved * 1000 <= want.size();
    std::printf("%-28s %zu beyond 1 ulp, %zu not at a rounding midpoint %s\n", "kda out double rounding", moved,
                unexplained, rule ? "ok" : "FAIL");
    ok &= rule;
    ok &= check_bf16("kda out (prompt + steps)", kept, want_kept);
  }
  ok &= check_f32("kda state", download(S, sn), need(f, "state").f32(), 1e-4);
  ok &= check_f32("kda conv window", download(W, wn), need(f, "window").f32(), 0.0);
  const auto a = u16(out, size_t(T) * C), c = u16(out1, size_t(T) * C);
  const bool same = a == c && download(S, sn) == download(S1, sn);
  std::printf("%-28s %s\n", "kda one call == steps", same ? "ok" : "FAIL");
  ok &= same;
  {
    // A drafted batch: the first T - 4 tokens, then 4 tokens in one call keeping the state after each of the first
    // 3; dropping the batch's last rows is copying step j back, and the tokens after it then give the bits of a run
    // that never had the dropped rows (state, window and output), for every cut.
    const int B = 4, Q = T - B;
    const size_t step = g::kda_step_floats(H);
    float* steps = alloc<float>(size_t(B - 1) * step);
    auto* o2 = alloc<gpu::bf16>(size_t(T) * C);
    bool cuts = true;
    for (int keep = 1; keep < B; ++keep) {
      float *S2 = alloc<float>(sn), *W2 = alloc<float>(wn);
      zero(S2, sn * 4), zero(W2, wn * 4);
      run(0, Q, S2, W2, o2);
      const size_t r = size_t(Q) * C;
      g::kda_core(q + r, k + r, v + r, fg + r, b + size_t(Q) * H, gate + r, qc, kc, vc, dt, al, on, S2, W2, B, H,
                  o2 + r, nullptr, nullptr, steps, B - 1);
      gpu::memcpy_sync(S2, steps + size_t(keep - 1) * step, sn * 4, gpu::kD2D);
      gpu::memcpy_sync(W2, steps + size_t(keep - 1) * step + sn, wn * 4, gpu::kD2D);
      for (int t = Q + keep; t < T; ++t) run(t, 1, S2, W2, o2);  // the same tokens as the straight run
      if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
      const bool same_cut = u16(o2, size_t(T) * C) == a && download(S2, sn) == download(S, sn) &&
                            download(W2, wn) == download(W, wn);
      std::printf("kda batch of %d, keep %d, rest one by one == straight run %s\n", B, keep, same_cut ? "ok" : "FAIL");
      cuts &= same_cut;
    }
    ok &= cuts;
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
