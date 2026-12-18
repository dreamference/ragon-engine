// The NVFP4 MLP against tests/glm53/fix_mlp.py's fixtures. Pass rules, fixed before the first run:
// - the activation quantizer: codes and block scales equal nvfp4.quant_act's bit for bit, on rows built to hit its
//   edges (E2M1 ties, zero and negative-zero blocks, a scale that underflows, one that saturates);
// - the MLP, stage by stage on each stage's own inputs, by check.hpp's BF16 rule (all within one ulp, 99 % exact):
//   the gate and up products [2][M][I] against the reference (an element more than one ulp off passes only
//   when within one ulp plus 2^-20 of the sum of its terms' magnitudes, the F32 accumulation's reach where the
//   sum cancels; at most 0.1 % of them), the clamped SwiGLU h against a host recomputation
//   from the kernel's own gate and up, the output against the reference (its input h is quantized, so a one-ulp
//   move in h may move a code; the output rule holds regardless, measured);
// - row invariance: row 3 alone gives the bits of row 3 in the 7-row call (decode follows the prompt's chunk).
// Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>

#include "core/glm53/mlp.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {
std::vector<uint8_t> bytes(const void* d, size_t n) {
  std::vector<uint8_t> h(n);
  d2h(h.data(), d, n);
  return h;
}
uint16_t f2bf(float v) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
std::vector<uint16_t> u16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  d2h(h.data(), d, n * 2);
  return h;
}
bool same(const char* what, const std::vector<uint8_t>& got, const G53Array& want) {
  size_t bad = 0, first = got.size();
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != want.raw[i]) bad += 1, first = std::min(first, i);
  std::printf("%-28s %zu of %zu bytes differ %s", what, bad, got.size(), bad ? "FAIL" : "ok");
  if (bad) std::printf(" (first at %zu: got %02x want %02x)", first, got[first], want.raw[first]);
  std::printf("\n");
  return bad == 0;
}
g::Nvfp4Linear linear(const G53& f, const std::string& p) {
  const auto& w = need(f, p + "_w");
  const int N = w.dims[0], K = w.dims[1] * 2;
  auto* raw = static_cast<uint8_t*>(upload_raw(w));
  auto* sc = static_cast<uint8_t*>(upload_raw(need(f, p + "_scale")));
  auto* tiled = alloc<uint8_t>(g::nvfp4_tiled_bytes(N, K));
  g::nvfp4_retile(raw, sc, tiled, N, K, nullptr);
  return {tiled, need(f, p + "_input_scale").f32()[0], need(f, p + "_scale2").f32()[0], N, K};
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  bool ok = true;
  {
    const G53 f = read_g53(dir + "/nvfp4_act.g53");
    const int M = need(f, "x").dims[0], K = need(f, "x").dims[1];
    auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
    const auto scales = need(f, "input_scale").f32();
    float* tmp = alloc<float>(K);
    auto* q = alloc<uint8_t>(size_t(M) * K / 2);
    auto* sf = alloc<uint8_t>(size_t(M) * K / 16);
    for (int r = 0; r < M; ++r)
      g::quant_act_bf16(x + size_t(r) * K, 1, K, scales[r], tmp, q + size_t(r) * K / 2, sf + size_t(r) * K / 16,
                        nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    ok &= same("nvfp4 act codes", bytes(q, size_t(M) * K / 2), need(f, "q"));
    ok &= same("nvfp4 act scales", bytes(sf, size_t(M) * K / 16), need(f, "sf"));
  }
  {
    const G53 f = read_g53(dir + "/mlp_nvfp4.g53");
    const int M = need(f, "x").dims[0], H = need(f, "x").dims[1];
    const auto gate = linear(f, "gate"), up = linear(f, "up"), down = linear(f, "down");
    const int I = gate.N;
    auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
    const auto t = g::MlpScratch::carve(alloc<uint8_t>(g::MlpScratch::bytes(M, H, I)), M, H, I);
    auto* out = alloc<gpu::bf16>(size_t(M) * H);
    auto* out1 = alloc<gpu::bf16>(H);
    g::mlp_nvfp4(x, M, gate, up, down, t, out, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    const auto gu = u16(t.gu, size_t(2) * M * I);
    {
      const auto want = need(f, "gu").f32(), mag = need(f, "gu_abs").f32();
      std::vector<float> kept(want);
      size_t moved = 0, outside = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        const float w = want[i], gv = bf16_to_f(gu[i]);
        const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
        if (std::fabs(gv - w) <= ulp) continue;
        ++moved;
        if (std::fabs(gv - w) > ulp + std::ldexp(mag[i], -20)) ++outside;
        std::printf("  gate/up %zu: got %g want %g terms %g\n", i, gv, w, mag[i]);
        kept[i] = gv;
      }
      const bool rule = outside == 0 && moved * 1000 <= want.size();
      std::printf("%-28s %zu beyond 1 ulp, %zu beyond the cancellation bound %s\n", "mlp gate, up cancellation", moved,
                  outside, rule ? "ok" : "FAIL");
      ok &= rule;
      std::vector<uint16_t> g16(gu);
      ok &= check_bf16("mlp gate, up", g16, kept);
    }
    std::vector<float> h_want(size_t(M) * I);
    for (size_t i = 0; i < h_want.size(); ++i) {
      const float gg = std::min(bf16_to_f(gu[i]), 10.f), uu = std::clamp(bf16_to_f(gu[h_want.size() + i]), -10.f, 10.f);
      const double sl = double(gg) / (1.0 + std::exp(-double(gg)));
      h_want[i] = bf16_to_f(f2bf(bf16_to_f(f2bf(float(sl))) * uu));
    }
    ok &= check_bf16("mlp swiglu (own g, u)", u16(t.h, size_t(M) * I), h_want);
    ok &= check_bf16("mlp out", u16(out, size_t(M) * H), need(f, "out").f32());
    g::mlp_nvfp4(x + size_t(3) * H, 1, gate, up, down, t, out1, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    const auto all = u16(out, size_t(M) * H), one = u16(out1, H);
    const bool inv = std::equal(one.begin(), one.end(), all.begin() + size_t(3) * H);
    std::printf("%-28s %s\n", "mlp row-invariant", inv ? "ok" : "FAIL");
    ok &= inv;
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
