// The MoE kernels against tests/glm53/fix_moe.py. Usage: ragon-glm53-moe-tests FIXTURE_DIR [--bench].
// Each stage runs from the reference's inputs, so a stage is judged alone; then the whole layer end to end; then the
// same tokens alone (M = 1), together (M = 8) and inside a 140-row chunk next to other tokens, which must give the
// same bits. Pass rules (written before the first run):
// - activation quantizer (this file's and the engine's quant_act_nvfp4 on the same BF16 values): bit-exact.
// - router: chosen experts exact (an exact tie goes to the lower index), weights within 2e-6.
// - gate/up stage (down input codes and scales): moe_exact and dense, built so every partial sum is exact in F32:
//   bit-exact. moe_rand: >= 97 % of 16-blocks bit-exact and every value of the others within one E2M1 step of
//   the larger of the two block scales (the summation order moves a BF16 gate/up value by an ulp, which can move a
//   code or a scale).
// - down stage, shared expert gate/up (moe_rand) and down: check.hpp's BF16 rule, where an element beyond one ulp
//   counts as within it when F32 accumulation explains it: |got - want| <= ulp + 2^-20 * sum_k |x_k w_k| (the
//   result is small next to its terms; 2^-20 is 16x the worst F32 error of a 4,096-term sum, 4,096 * 2^-24);
//   shared gate/up (moe_exact, exact sums), the shared SwiGLU and the combine: bit-exact.
// - end to end, moe_exact: >= 97 % bit-exact and every value within one ulp of the largest term it sums (a weighted
//   expert row, the shared row or the result), since a one-ulp move of a summand passes through the BF16 adds;
//   moe_rand: >= 50 % bit-exact (a gross-error bound; its stages above carry the precise checks); dense (its
//   down input is exact): check.hpp's BF16 rule.
// - M = 1, M = 8 and the 140-row chunk: identical bits.
#include "glm53/check.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/glm53/linear.cuh"
#include "core/glm53/moe.cuh"
#include "core/kernels.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

float e4m3(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = e == 0 ? m / 8.f * std::ldexp(1.f, -6) : (1 + m / 8.f) * std::ldexp(1.f, e - 7);
  if (e == 15 && m == 7) v = NAN;
  return b & 0x80 ? -v : v;
}
float e2m1(int c) {
  static const float t[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  return c & 8 ? -t[c & 7] : t[c & 7];
}

std::vector<uint8_t> bytes(const void* d, size_t n) { return download(static_cast<const uint8_t*>(d), n); }
std::vector<uint16_t> u16(const void* d, size_t n) { return download(static_cast<const uint16_t*>(d), n); }

bool check_bytes(const char* what, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
  size_t bad = 0;
  for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
  const bool ok = got.size() == want.size() && bad == 0;
  std::printf("%-34s %zu of %zu bytes differ %s\n", what, bad, want.size(), ok ? "ok" : "FAIL");
  return ok;
}

// NVFP4 rows of width W: codes [rows][W/2], scales [rows][W/16]. exact: every block bit-exact; else min_exact of the
// blocks bit-exact and every value of the others within one E2M1 step (2 x scale) of the larger block scale.
bool check_fp4(const char* what, const std::vector<uint8_t>& gq, const std::vector<uint8_t>& gs,
               const std::vector<uint8_t>& wq, const std::vector<uint8_t>& ws, double min_exact) {
  const size_t blocks = ws.size();
  size_t same = 0, far = 0;
  for (size_t b = 0; b < blocks; ++b) {
    bool eq = gs[b] == ws[b];
    for (int i = 0; i < 8; ++i) eq &= gq[b * 8 + i] == wq[b * 8 + i];
    if (eq) { ++same; continue; }
    const float sg = e4m3(gs[b]), sw = e4m3(ws[b]), step = 2 * std::fmax(sg, sw);
    for (int i = 0; i < 16; ++i) {
      const int cg = gq[b * 8 + i / 2] >> (4 * (i & 1)) & 15, cw = wq[b * 8 + i / 2] >> (4 * (i & 1)) & 15;
      if (!(std::fabs(e2m1(cg) * sg - e2m1(cw) * sw) <= step)) ++far;
    }
  }
  const double frac = double(same) / blocks;
  const bool ok = gq.size() == wq.size() && frac >= min_exact && far == 0;
  std::printf("%-34s blocks exact %.4f (min %.2f), values beyond one step %zu %s\n", what, frac, min_exact, far,
              ok ? "ok" : "FAIL");
  return ok;
}

// End to end: within one ulp of the largest term each sum carries; min_exact bit-exact.
bool check_terms(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want,
                 const std::vector<float>& term, double min_exact, bool ulp_rule) {
  size_t exact = 0, beyond = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float gv = bf16_to_f(got[i]), w = want[i];
    if (gv == w) { ++exact; continue; }
    const float big = std::fmax(std::fabs(w), term[i]);
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(big, 1e-30f)) - 7);
    if (!(std::fabs(gv - w) <= ulp)) ++beyond;
  }
  const double frac = double(exact) / want.size();
  const bool ok = frac >= min_exact && (!ulp_rule || beyond == 0);
  std::printf("%-34s exact %.4f (min %.2f), beyond 1 term ulp %zu%s %s\n", what, frac, min_exact, beyond,
              ulp_rule ? "" : " (not judged)", ok ? "ok" : "FAIL");
  return ok;
}

// check.hpp's BF16 rule; an element beyond one ulp is judged against ulp + 2^-20 * absdot(i) instead (cancellation).
template <typename AbsDot>
bool check_dot(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want, AbsDot absdot,
               double min_exact = 0.99) {
  std::vector<uint16_t> kept(got);
  size_t moved = 0, unexplained = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float gv = bf16_to_f(got[i]), w = want[i];
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
    if (std::fabs(gv - w) <= ulp) continue;
    ++moved;
    const double ad = absdot(i);
    if (!(std::fabs(gv - w) <= ulp + std::ldexp(ad, -20))) ++unexplained;
    if (moved <= 5) std::printf("  %s [%zu]: got %.6g want %.6g sum|terms| %.6g\n", what, i, gv, w, ad);
    kept[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(w) >> 16);  // judged here; check_bf16 judges the rest
  }
  const bool rule = unexplained == 0;
  std::printf("%-34s %zu beyond 1 ulp, %zu not explained by F32 accumulation %s\n", what, moved, unexplained,
              rule ? "ok" : "FAIL");
  return rule & check_bf16(what, kept, want, min_exact);
}

// sum_k |a_k b_k| of two BF16 rows (host copies as F32).
double absdot_bf16(const float* a, const float* b, int K) {
  double s = 0;
  for (int k = 0; k < K; ++k) s += std::fabs(double(a[k]) * b[k]);
  return s;
}
// The same for NVFP4 rows (codes K/2 bytes, scales K/16 codes), times alpha.
double absdot_fp4(const uint8_t* qa, const uint8_t* sa, const uint8_t* qb, const uint8_t* sb, int K, double alpha) {
  double s = 0;
  for (int k = 0; k < K; ++k) {
    const double a = e2m1(qa[k / 2] >> (4 * (k & 1)) & 15) * e4m3(sa[k / 16]);
    const double b = e2m1(qb[k / 2] >> (4 * (k & 1)) & 15) * e4m3(sb[k / 16]);
    s += std::fabs(a * b);
  }
  return s * alpha;
}

bool test_quant(const std::string& dir) {
  const G53 f = read_g53(dir + "/moe_quant.g53");
  bool ok = true;
  for (const char* n : {"a", "b"}) {
    const std::string s(n);
    const G53Array& x = need(f, "x_" + s);
    const int R = x.dims[0], K = x.dims[1];
    const float scale = need(f, "scale_" + s).f32()[0];
    auto* xb = static_cast<gpu::bf16*>(upload_raw(x));
    float* xf = upload(x.f32());
    uint8_t *q = alloc<uint8_t>(size_t(R) * K / 2), *sf = alloc<uint8_t>(size_t(R) * K / 16);
    uint8_t *q2 = alloc<uint8_t>(size_t(R) * K / 2), *sf2 = alloc<uint8_t>(size_t(R) * K / 16);
    g::quant_rows_nvfp4(xb, R, K, scale, q, sf, nullptr);
    ragon::kernels::quant_act_nvfp4(xf, R, K, scale, q2, sf2, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
    const auto wq = need(f, "q_" + s).raw, ws = need(f, "sf_" + s).raw;
    ok &= check_bytes(("quant_rows codes " + s).c_str(), bytes(q, wq.size()), wq);
    ok &= check_bytes(("quant_rows scales " + s).c_str(), bytes(sf, ws.size()), ws);
    ok &= check_bytes(("engine quant_act_nvfp4 codes " + s).c_str(), bytes(q2, wq.size()), wq);
    ok &= check_bytes(("engine quant_act_nvfp4 scales " + s).c_str(), bytes(sf2, ws.size()), ws);
  }
  return ok;
}

bool check_router(const char* what, const int* idx, const float* w, int M, const G53& f) {
  const auto gi = download(idx, size_t(M) * 8), wi = need(f, "idx").i32();
  size_t bad = 0;
  for (size_t i = 0; i < wi.size(); ++i) bad += gi[i] != wi[i];
  std::printf("%-34s %zu of %zu differ %s\n", what, bad, wi.size(), bad ? "FAIL" : "ok");
  return (bad == 0) & check_f32("router weights", download(w, size_t(M) * 8), need(f, "w").f32(), 2e-6);
}

bool test_router(const std::string& dir) {
  const G53 f = read_g53(dir + "/moe_router.g53");
  const int M = need(f, "x").dims[0];
  auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
  auto* r = static_cast<gpu::bf16*>(upload_raw(need(f, "router")));
  float* bias = upload(need(f, "bias").f32());
  float* logits = alloc<float>(size_t(M) * g::kExperts);
  int *idx = alloc<int>(size_t(M) * 8), *plan = alloc<int>(g::kPlanRows + M * 8);
  float* w = alloc<float>(size_t(M) * 8);
  g::linear_bf16_f32out(x, M, r, g::kExperts, g::kMoeHidden, logits, nullptr);
  g::router_select(logits, bias, M, idx, w, plan, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return false; }
  const auto t0 = download(idx, 8);
  const bool tie = std::count(t0.begin(), t0.end(), 50) == 1 && std::count(t0.begin(), t0.end(), 200) == 0;
  std::printf("%-34s %s\n", "router tie 50/200 -> 50", tie ? "ok" : "FAIL");
  return tie & check_router("router experts", idx, w, M, f);
}

struct Layer {
  std::vector<uint8_t*> blocks;
  const uint8_t** table = nullptr;
  float* scale2 = nullptr;
};

// Upload each fixture expert in the checkpoint's format and build its store block with retile_expert_nvfp4.
Layer build_store(const G53& f, const std::vector<int32_t>& ids, int n_table, int width) {
  Layer L;
  std::vector<const uint8_t*> table(n_table, nullptr);
  std::vector<float> s2(size_t(n_table) * 3, 0.f);
  const auto fs2 = need(f, "s2").f32();
  const size_t pb = g::expert_tiled_bytes(width, g::kMoeHidden);
  for (size_t k = 0; k < ids.size(); ++k) {
    auto* blk = alloc<uint8_t>(3 * pb);
    const std::string n = std::to_string(k);
    const char* names[3][2] = {{"g", "gs"}, {"u", "us"}, {"d", "ds"}};
    for (int p = 0; p < 3; ++p) {
      auto* wv = static_cast<uint8_t*>(upload_raw(need(f, names[p][0] + n)));
      auto* ws = static_cast<uint8_t*>(upload_raw(need(f, names[p][1] + n)));
      const int N = p < 2 ? width : g::kMoeHidden, K = p < 2 ? g::kMoeHidden : width;
      g::retile_expert_nvfp4(wv, ws, blk + p * pb, N, K, nullptr);
      sync_error();
      free_bytes(wv), free_bytes(ws);
    }
    L.blocks.push_back(blk);
    table[ids[k]] = blk;
    for (int p = 0; p < 3; ++p) s2[size_t(ids[k]) * 3 + p] = fs2[k * 3 + p];
  }
  L.table = upload(table);
  L.scale2 = upload(s2);
  return L;
}

void free_store(Layer& L) {
  for (auto* b : L.blocks) free_bytes(b);
  free_bytes(L.table), free_bytes(L.scale2);
}

double bench_moe(const g::MoeWeights& W, const g::MoeScratch& S, const gpu::bf16* xf, int n_tok, gpu::bf16* out);

bool test_moe(const std::string& dir, const char* name, bool exact, bool bench) {
  std::printf("-- %s\n", name);
  const G53 f = read_g53(dir + "/" + name + ".g53");
  const int T = need(f, "x").dims[0], FILL = need(f, "xf").dims[0], P = T * 8;
  const auto ids = need(f, "ids").i32();
  Layer L = build_store(f, ids, g::kExperts, g::kExpertWidth);
  g::MoeWeights W{};
  W.experts = g::ExpertSet{L.table, L.scale2, need(f, "a13").f32()[0], need(f, "a2").f32()[0], g::kExpertWidth};
  W.router = static_cast<gpu::bf16*>(upload_raw(need(f, "router")));
  W.bias = upload(need(f, "bias").f32());
  W.shared_gu = static_cast<gpu::bf16*>(upload_raw(need(f, "shared_gu")));
  W.shared_down = static_cast<gpu::bf16*>(upload_raw(need(f, "shared_down")));
  const int maxm = T + FILL;
  void* sbase = alloc_bytes(g::moe_scratch_bytes(maxm));
  const g::MoeScratch S = g::moe_scratch(sbase, maxm);
  auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
  auto* xf = static_cast<gpu::bf16*>(upload_raw(need(f, "xf")));
  auto* out = alloc<gpu::bf16>(size_t(maxm) * g::kMoeHidden);
  bool ok = true;
  // Router and plan.
  g::linear_bf16_f32out(x, T, W.router, g::kExperts, g::kMoeHidden, S.logits, nullptr);
  g::router_select(S.logits, W.bias, T, S.idx, S.w, S.plan, nullptr);
  ok &= check_router("router experts", S.idx, S.w, T, f);
  // Activation quantization.
  g::quant_rows_nvfp4(x, T, g::kMoeHidden, W.experts.a13, S.xq, S.xs, nullptr);
  sync_error();
  ok &= check_bytes("x codes", bytes(S.xq, size_t(T) * 2048), need(f, "xq").raw);
  ok &= check_bytes("x scales", bytes(S.xs, size_t(T) * 256), need(f, "xs").raw);
  // Gate/up from the reference's quantized input.
  h2d(S.xq, need(f, "xq").raw.data(), need(f, "xq").raw.size());
  h2d(S.xs, need(f, "xs").raw.data(), need(f, "xs").raw.size());
  const int groups = std::min(g::kExperts, T * 8);
  g::expert_gate_up(W.experts, S.plan, groups, 8, S.xq, S.xs, S.q2, S.sf2, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return false; }
  ok &= check_fp4("gate/up -> down input", bytes(S.q2, size_t(P) * 1024), bytes(S.sf2, size_t(P) * 128),
                  need(f, "q2").raw, need(f, "sf2").raw, exact ? 1.0 : 0.97);
  // Down from the reference's down input.
  h2d(S.q2, need(f, "q2").raw.data(), need(f, "q2").raw.size());
  h2d(S.sf2, need(f, "sf2").raw.data(), need(f, "sf2").raw.size());
  g::expert_down(W.experts, S.plan, groups, S.q2, S.sf2, S.y, nullptr);
  sync_error();
  {
    const auto& q2 = need(f, "q2").raw;
    const auto& sf2 = need(f, "sf2").raw;
    const auto idx = need(f, "idx").i32();
    const auto s2 = need(f, "s2").f32();
    ok &= check_dot("down rows", u16(S.y, size_t(P) * 4096), need(f, "y").f32(), [&](size_t i) {
      const size_t pr = i / 4096, d = i % 4096;
      const int k = int(std::find(ids.begin(), ids.end(), idx[pr]) - ids.begin());
      const auto& wd = need(f, "d" + std::to_string(k)).raw;
      const auto& wds = need(f, "ds" + std::to_string(k)).raw;
      return absdot_fp4(&q2[pr * 1024], &sf2[pr * 128], &wd[d * 1024], &wds[d * 128], 2048,
                        double(W.experts.a2) * s2[k * 3 + 2]);
    });
  }
  // Shared expert, each step from the reference's input.
  g::linear_bf16(x, T, W.shared_gu, 4096, 4096, S.sh_gu, nullptr);
  sync_error();
  const auto xh = need(f, "x").f32(), sgu = need(f, "shared_gu").f32(), sdn = need(f, "shared_down").f32();
  const auto shh = need(f, "sh_h").f32();
  ok &= check_dot("shared gate|up", u16(S.sh_gu, size_t(T) * 4096), need(f, "sh_gu").f32(), [&](size_t i) {
    return absdot_bf16(&xh[i / 4096 * 4096], &sgu[i % 4096 * 4096], 4096);
  }, exact ? 1.0 : 0.99);
  h2d(S.sh_gu, need(f, "sh_gu").raw.data(), need(f, "sh_gu").raw.size());
  g::swiglu_bf16(S.sh_gu, T, 2048, S.sh_h, nullptr);
  sync_error();
  ok &= check_bf16("shared swiglu", u16(S.sh_h, size_t(T) * 2048), need(f, "sh_h").f32(), 1.0);
  h2d(S.sh_h, need(f, "sh_h").raw.data(), need(f, "sh_h").raw.size());
  g::linear_bf16(S.sh_h, T, W.shared_down, 4096, 2048, S.sh, nullptr);
  sync_error();
  ok &= check_dot("shared down", u16(S.sh, size_t(T) * 4096), need(f, "sh").f32(), [&](size_t i) {
    return absdot_bf16(&shh[i / 4096 * 2048], &sdn[i % 4096 * 2048], 2048);
  });
  // Combine from the reference's rows, weights and shared row.
  h2d(S.y, need(f, "y").raw.data(), need(f, "y").raw.size());
  float* wref = upload(need(f, "w").f32());
  h2d(S.sh, need(f, "sh").raw.data(), need(f, "sh").raw.size());
  g::moe_combine(S.y, wref, S.sh, T, out, nullptr);
  sync_error();
  ok &= check_bf16("combine", u16(out, size_t(T) * 4096), need(f, "out").f32(), 1.0);
  // End to end, M = 8.
  g::moe_forward(x, T, W, S, out, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return false; }
  const auto out8 = u16(out, size_t(T) * 4096);
  {
    const auto y = need(f, "y").f32(), w = need(f, "w").f32(), sh = need(f, "sh").f32();
    std::vector<float> term(size_t(T) * 4096, 0.f);
    for (int t = 0; t < T; ++t)
      for (int d = 0; d < 4096; ++d) {
        float m = std::fabs(sh[size_t(t) * 4096 + d]);
        for (int j = 0; j < 8; ++j) m = std::fmax(m, std::fabs(y[(size_t(t) * 8 + j) * 4096 + d] * w[t * 8 + j]));
        term[size_t(t) * 4096 + d] = m;
      }
    ok &= check_terms("end to end", out8, need(f, "out").f32(), term, exact ? 0.97 : 0.5, exact);
  }
  // The same tokens alone and inside a 140-row chunk (reference tokens at rows 0, 5, 64, 127, 128, 131, 137, 139).
  {
    const int at[8] = {0, 5, 64, 127, 128, 131, 137, 139};
    auto* big = alloc<gpu::bf16>(size_t(maxm) * 4096);
    for (int r = 0, fi = 0, k = 0; r < maxm; ++r) {
      if (k < T && r == at[k]) d2d(big + size_t(r) * 4096, x + size_t(k++) * 4096, 8192);
      else d2d(big + size_t(r) * 4096, xf + size_t(fi++) * 4096, 8192);
    }
    bool same = true;
    for (int t = 0; t < T; ++t) {
      g::moe_forward(x + size_t(t) * 4096, 1, W, S, out, nullptr);
      same &= u16(out, 4096) == std::vector<uint16_t>(out8.begin() + size_t(t) * 4096, out8.begin() + size_t(t + 1) * 4096);
    }
    g::moe_forward(big, maxm, W, S, out, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return false; }
    const auto ob = u16(out, size_t(maxm) * 4096);
    for (int t = 0; t < T; ++t)
      same &= std::equal(ob.begin() + size_t(at[t]) * 4096, ob.begin() + size_t(at[t] + 1) * 4096, out8.begin() + size_t(t) * 4096);
    std::printf("%-34s %s\n", "M = 1 == M = 8 == row in 140", same ? "ok" : "FAIL");
    ok &= same;
    if (bench) bench_moe(W, S, big, maxm, out);
    // The largest chunk: its rows are the 140 above in another order, and each keeps the bits it had there.
    {
      constexpr int M = g::kMoeMaxRows;
      const auto from = [&](int r) { return (r * 9 + r / maxm) % maxm; };
      auto *x_all = alloc<gpu::bf16>(size_t(M) * 4096), *out_all = alloc<gpu::bf16>(size_t(M) * 4096);
      void* base = alloc_bytes(g::moe_scratch_bytes(M));
      for (int r = 0; r < M; ++r) d2d(x_all + size_t(r) * 4096, big + size_t(from(r)) * 4096, 8192);
      g::moe_forward(x_all, M, W, g::moe_scratch(base, M), out_all, nullptr);
      if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return false; }
      const auto all = u16(out_all, size_t(M) * 4096);
      int other = 0;
      for (int r = 0; r < M; ++r)
        other += !std::equal(all.begin() + size_t(r) * 4096, all.begin() + size_t(r + 1) * 4096,
                             ob.begin() + size_t(from(r)) * 4096);
      std::printf("%d rows in one call: %d with other bits than in 140 %s\n", M, other, other ? "FAIL" : "ok");
      ok &= other == 0;
      free_bytes(x_all), free_bytes(out_all), free_bytes(base);
    }
    free_bytes(big);
  }
  free_store(L);
  free_bytes(sbase);
  return ok;
}

bool test_dense(const std::string& dir) {
  std::printf("-- moe_dense\n");
  const G53 f = read_g53(dir + "/moe_dense.g53");
  const int T = need(f, "x").dims[0];
  Layer L = build_store(f, {0}, 1, g::kDenseWidth);
  const g::ExpertSet set{L.table, L.scale2, need(f, "a13").f32()[0], need(f, "a2").f32()[0], g::kDenseWidth};
  void* sbase = alloc_bytes(g::moe_scratch_bytes(T));
  const g::MoeScratch S = g::moe_scratch(sbase, T);
  auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
  auto* out = alloc<gpu::bf16>(size_t(T) * 4096);
  bool ok = true;
  g::plan_dense(T, S.plan, nullptr);
  g::quant_rows_nvfp4(x, T, 4096, set.a13, S.xq, S.xs, nullptr);
  g::expert_gate_up(set, S.plan, 1, 1, S.xq, S.xs, S.q2, S.sf2, nullptr);
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return false; }
  ok &= check_bytes("x codes", bytes(S.xq, size_t(T) * 2048), need(f, "xq").raw);
  ok &= check_fp4("gate/up -> down input", bytes(S.q2, size_t(T) * 6144), bytes(S.sf2, size_t(T) * 768),
                  need(f, "q2").raw, need(f, "sf2").raw, 1.0);
  h2d(S.q2, need(f, "q2").raw.data(), need(f, "q2").raw.size());
  h2d(S.sf2, need(f, "sf2").raw.data(), need(f, "sf2").raw.size());
  g::expert_down(set, S.plan, 1, S.q2, S.sf2, out, nullptr);
  sync_error();
  {
    const auto& q2 = need(f, "q2").raw;
    const auto& sf2 = need(f, "sf2").raw;
    const auto& wd = need(f, "d0").raw;
    const auto& wds = need(f, "ds0").raw;
    const double ad = double(set.a2) * need(f, "s2").f32()[2];
    ok &= check_dot("down", u16(out, size_t(T) * 4096), need(f, "out").f32(), [&](size_t i) {
      const size_t t = i / 4096, d = i % 4096;
      return absdot_fp4(&q2[t * 6144], &sf2[t * 768], &wd[d * 6144], &wds[d * 768], 12288, ad);
    });
  }
  g::dense_mlp_forward(x, T, set, S, out, nullptr);
  sync_error();
  const auto all = u16(out, size_t(T) * 4096);
  ok &= check_bf16("end to end", all, need(f, "out").f32());
  bool same = true;
  for (int t = 0; t < T; ++t) {
    g::dense_mlp_forward(x + size_t(t) * 4096, 1, set, S, out, nullptr);
    same &= u16(out, 4096) == std::vector<uint16_t>(all.begin() + size_t(t) * 4096, all.begin() + size_t(t + 1) * 4096);
  }
  std::printf("%-34s %s\n", "M = 1 == M = 4", same ? "ok" : "FAIL");
  free_store(L);
  free_bytes(sbase);
  return ok & same;
}

// Decode-step timing: moe_forward on one token at a time, cycling through n_tok tokens (different experts each
// time), and its stages alone. Bytes: 8 experts x 3 projections x 4,718,592 (values + scales) routed, 3 x
// 16,777,216 shared, 2,359,296 router.
double bench_moe(const g::MoeWeights& W, const g::MoeScratch& S, const gpu::bf16* xf, int n_tok, gpu::bf16* out) {
  const int reps = 400;
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  auto run = [&](auto&& body) {
    for (int i = 0; i < 20; ++i) body(i);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) body(i);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return 1000.0 * ms / reps;
  };
  const double full = run([&](int i) { g::moe_forward(xf + size_t(i % n_tok) * 4096, 1, W, S, out, nullptr); });
  // Stages: the plan of each token is rebuilt first (router), outside the timed part for the expert kernels.
  double gu = 0, dn = 0;
  for (int i = 0; i < reps; ++i) {
    const gpu::bf16* x = xf + size_t(i % n_tok) * 4096;
    g::linear_bf16_f32out(x, 1, W.router, g::kExperts, 4096, S.logits, nullptr);
    g::router_select(S.logits, W.bias, 1, S.idx, S.w, S.plan, nullptr);
    g::quant_rows_nvfp4(x, 1, 4096, W.experts.a13, S.xq, S.xs, nullptr);
    float ms = 0;
    cudaEventRecord(a);
    g::expert_gate_up(W.experts, S.plan, 8, 8, S.xq, S.xs, S.q2, S.sf2, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    gu += ms;
    cudaEventRecord(a);
    g::expert_down(W.experts, S.plan, 8, S.q2, S.sf2, S.y, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    dn += ms;
  }
  gu = 1000.0 * gu / reps, dn = 1000.0 * dn / reps;
  const double shared = run([&](int i) {
    const gpu::bf16* x = xf + size_t(i % n_tok) * 4096;
    g::linear_bf16(x, 1, W.shared_gu, 4096, 4096, S.sh_gu, nullptr);
    g::swiglu_bf16(S.sh_gu, 1, 2048, S.sh_h, nullptr);
    g::linear_bf16(S.sh_h, 1, W.shared_down, 4096, 2048, S.sh, nullptr);
  });
  const double proj = 4718592.0, routed = 8 * 3 * proj, shb = 3 * 16777216.0, rb = 2359296.0;
  std::printf("bench decode M=1, %d reps, %d tokens cycled:\n", reps, n_tok);
  std::printf("  moe_forward       %8.1f us  (%.1f GB/s over %.1f MB)\n", full, (routed + shb + rb) / full / 1e3,
              (routed + shb + rb) / 1e6);
  std::printf("  expert gate/up    %8.1f us  (%.1f GB/s over %.1f MB)\n", gu, 16 * proj / gu / 1e3, 16 * proj / 1e6);
  std::printf("  expert down       %8.1f us  (%.1f GB/s over %.1f MB)\n", dn, 8 * proj / dn / 1e3, 8 * proj / 1e6);
  std::printf("  shared (BF16)     %8.1f us  (%.1f GB/s over %.1f MB)\n", shared, shb / shared / 1e3, shb / 1e6);
  return full;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR [--bench]\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  const bool bench = argc > 2 && std::strcmp(argv[2], "--bench") == 0;
  bool ok = test_quant(dir);
  ok &= test_router(dir);
  ok &= test_moe(dir, "moe_exact", true, bench);
  ok &= test_moe(dir, "moe_rand", false, false);
  ok &= test_dense(dir);
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
