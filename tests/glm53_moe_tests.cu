// The MoE (router, NVFP4 experts, BF16 shared expert, combine) against tests/glm53/fix_moe.py. Pass rules, fixed
// before the first run: the router's choices equal the reference's (as sets per token; the fixture's smallest gap
// between the 4th and 5th choice is printed), its weights within 1e-6 absolute; the shared expert and the output
// (each a chain of BF16 roundings) by check.hpp's chain rule; one token alone gives the bits it gets in the 9-token
// call. Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>
#include <set>

#include "core/glm53/moe.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {
std::vector<uint16_t> u16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  d2h(h.data(), d, n * 2);
  return h;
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
  const G53 f = read_g53(std::string(argv[1]) + "/moe_nvfp4.g53");
  const int M = need(f, "x").dims[0], H = need(f, "x").dims[1], E = need(f, "router").dims[0];
  const int k = need(f, "idx").dims[1];
  std::vector<g::Nvfp4Linear> gate, up, down;
  for (int e = 0; e < E; ++e) {
    gate.push_back(linear(f, "e" + std::to_string(e) + "_gate"));
    up.push_back(linear(f, "e" + std::to_string(e) + "_up"));
    down.push_back(linear(f, "e" + std::to_string(e) + "_down"));
  }
  g::MoeWeights w;
  w.router = static_cast<gpu::bf16*>(upload_raw(need(f, "router")));
  w.bias = static_cast<float*>(upload_raw(need(f, "bias")));
  w.gate = gate.data(), w.up = up.data(), w.down = down.data();
  w.shared_gate = static_cast<gpu::bf16*>(upload_raw(need(f, "shared_gate")));
  w.shared_up = static_cast<gpu::bf16*>(upload_raw(need(f, "shared_up")));
  w.shared_down = static_cast<gpu::bf16*>(upload_raw(need(f, "shared_down")));
  w.E = E, w.H = H, w.I = gate[0].N, w.Is = need(f, "shared_gate").dims[0], w.topk = k, w.scale = 2.5f, w.limit = 10.f;
  auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
  const auto t = g::MoeScratch::carve(alloc<uint8_t>(g::MoeScratch::bytes(M, w)), M, w);
  auto* out = alloc<gpu::bf16>(size_t(M) * H);
  auto* out1 = alloc<gpu::bf16>(H);
  std::vector<int> idx;
  std::vector<float> wt;
  g::moe_nvfp4(x, M, w, t, out, nullptr, &idx, &wt);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  bool ok = true;
  const auto ridx = need(f, "idx").i32();
  const auto rw = need(f, "w").f32();
  const auto gap = need(f, "gap").f32();
  size_t sets = 0;
  double werr = 0;
  for (int i = 0; i < M; ++i) {
    std::set<int> a(idx.begin() + i * k, idx.begin() + (i + 1) * k), b(ridx.begin() + i * k, ridx.begin() + (i + 1) * k);
    sets += a == b;
    for (int j = 0; j < k; ++j)  // weights matched by expert
      for (int jj = 0; jj < k; ++jj)
        if (idx[i * k + j] == ridx[i * k + jj]) werr = std::max(werr, double(std::fabs(wt[i * k + j] - rw[i * k + jj])));
  }
  const bool rok = sets == size_t(M) && werr <= 1e-6;
  std::printf("%-28s %zu/%d sets equal, weights max err %.2e, smallest gap %.2e %s\n", "moe router", sets, M, werr,
              *std::min_element(gap.begin(), gap.end()), rok ? "ok" : "FAIL");
  ok &= rok;
  const auto shared_abs = need(f, "shared_abs").f32(), out_abs = need(f, "out_abs").f32();
  (void)shared_abs, (void)out_abs;  // the chain rule covers the cancelling sums too
  ok &= check_bf16_chain("moe shared expert", u16(t.sy, size_t(M) * H), need(f, "shared").f32());
  ok &= check_bf16_chain("moe out", u16(out, size_t(M) * H), need(f, "out").f32());
  g::moe_nvfp4(x + size_t(5) * H, 1, w, t, out1, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  const auto all = u16(out, size_t(M) * H), one = u16(out1, H);
  const bool inv = std::equal(one.begin(), one.end(), all.begin() + size_t(5) * H);
  std::printf("%-28s %s\n", "moe row-invariant", inv ? "ok" : "FAIL");
  ok &= inv;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
