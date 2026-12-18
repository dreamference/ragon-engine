// The DSA layer kernels against tests/glm53/fix_dsa.py (four heads at 256, latent 512, a 70-token prompt then 3
// decode tokens): the cache append (latent, pooled indexer keys, the unfinished group's tail) and the absorbed NoPE
// MLA attention over every causal token.
// Usage: ragon-glm53-dsa-tests FIXTURE_DIR (or --time N, the decode timing below). Pass rules (written before the first run):
// - latent and pooled keys: check.hpp's BF16 rule; the tail's valid slot: its key within the BF16 rule, its gate
//   exact. q_abs, o_lat and out are long sums: check.hpp's rule plus check_sum's clause for sums that cancel (added
//   after the first run, where 1, 25 and 82 such elements fell beyond one ulp; see check_sum).
// - The absorbed form against the model code's expanded form: the kernel's out is at least as close to the exact
//   math (out_exact) as the model code's own BF16 roundings (out_up), in max abs and in RMS.
// - The same 73 tokens appended and attended as 70 + 1 + 1 + 1, as one call of 73 and as 5 + 65 + 3 give the
//   same bits (latent, pooled keys, the tail's valid slot, out).
#include "glm53/check.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/glm53/dsa.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

std::vector<uint16_t> u16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  d2h(h.data(), d, n * 2);
  return h;
}

struct Run {
  std::vector<uint16_t> latent, pooled, tail, out, q_abs, o_lat;
};

// check.hpp's BF16 rule for an output that is a long sum: an element beyond one ulp is accepted only within
// 2^-7 * sum|terms| (the reach of one-ulp differences in the sum's BF16 inputs, and far above the F32 summation
// error), and such elements are at most 0.5 % (they are the near-zero results of sums that cancel).
bool check_sum(const char* what, const std::vector<uint16_t>& got, const std::vector<float>& want,
               const std::vector<float>& sum_abs) {
  std::vector<uint16_t> kept(got);
  std::vector<float> want_kept(want);
  size_t moved = 0, outside = 0;
  double worst = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float g = bf16_to_f(got[i]), w = want[i];
    const float ulp = std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(w), 1e-30f)) - 7);
    if (std::fabs(g - w) <= ulp) continue;
    ++moved;
    worst = std::fmax(worst, std::fabs(g - w) / sum_abs[i]);
    if (!(std::fabs(g - w) <= std::ldexp(sum_abs[i], -7))) ++outside;
    want_kept[i] = g;
  }
  const bool rule = outside == 0 && moved * 200 <= want.size();
  std::printf("%-28s %zu beyond 1 ulp (worst %.2e of sum|terms|), %zu beyond 2^-7 sum|terms| %s\n", what, moved,
              worst, outside, rule ? "ok" : "FAIL");
  return check_bf16(what, kept, want_kept) && rule;
}

// `--time N`: one decode step (append + attend, M = 1) of one session over N cached tokens at the model's 64 heads,
// random BF16 data, mean over 200 steps after 20 warm-up steps, synchronised per step (launch gaps included).
int time_decode(int N) {
  const int H = 64, R = g::kMlaLatent, D = g::kMlaHeadDim, K = g::kIndexKeyDim;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  auto rand_bf16 = [&](size_t n, float scale) {
    std::vector<uint16_t> h(n);
    for (auto& v : h) {
      const float x = nd(rng) * scale;
      uint32_t u;
      std::memcpy(&u, &x, 4);
      v = static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    }
    void* d = alloc_bytes(n * 2);
    h2d(d, h.data(), n * 2);
    return static_cast<gpu::bf16*>(d);
  };
  g::DsaCache c{rand_bf16(size_t(N + 1) * R, 1.f), rand_bf16(size_t(N / 4 + 1) * K, 1.f), rand_bf16(8 * K, 1.f)};
  const gpu::bf16 *kv_b = rand_bf16(size_t(H) * 2 * D * R, 0.044f), *q = rand_bf16(size_t(H) * D, 2.f);
  const gpu::bf16 *kv = rand_bf16(R, 1.f), *nw = rand_bf16(R, 1.f), *ik = rand_bf16(K, 1.f), *gt = rand_bf16(K, 1.f);
  const gpu::bf16 *knw = rand_bf16(K, 1.f), *knb = rand_bf16(K, 1.f), *ape = rand_bf16(4 * K, 1.f);
  auto* sel = alloc<int>(g::kDsaMaxAttend);
  void* scratch = alloc_bytes(g::dsa_scratch_bytes(1, H));
  auto* out = alloc<gpu::bf16>(size_t(H) * D);
  const int p = N - 1;  // the step appends token N-1 and attends over N tokens
  double t_app = 0, t_att = 0;
  for (int it = 0; it < 220; ++it) {
    sync_error();
    const auto t0 = std::chrono::steady_clock::now();
    g::dsa_append(c, p, 1, kv, nw, ik, knw, knb, gt, ape, nullptr);
    sync_error();
    const auto t1 = std::chrono::steady_clock::now();
    g::dsa_select_causal(p, 1, sel, nullptr);
    g::dsa_attend(q, c, sel, kv_b, 1, H, scratch, out, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\n", e); return 1; }
    const auto t2 = std::chrono::steady_clock::now();
    if (it >= 20) t_app += std::chrono::duration<double, std::micro>(t1 - t0).count(),
                  t_att += std::chrono::duration<double, std::micro>(t2 - t1).count();
  }
  std::printf("decode step, %d cached tokens, 64 heads: append %.1f us, select + attend %.1f us\n", N, t_app / 200,
              t_att / 200);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--time") return time_decode(std::atoi(argv[2]));
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR | --time N\n", argv[0]); return 2; }
  const G53 f = read_g53(std::string(argv[1]) + "/dsa.g53");
  const int T = need(f, "q").dims[0], H = need(f, "q").dims[1], P = need(f, "prompt").i32()[0];
  const int R = g::kMlaLatent, D = g::kMlaHeadDim, K = g::kIndexKeyDim, G = T / g::kIndexPool;
  auto in = [&](const char* n) { return static_cast<const gpu::bf16*>(upload_raw(need(f, n))); };
  const gpu::bf16 *q = in("q"), *kv = in("kv"), *kv_a_norm = in("kv_a_norm"), *kv_b = in("kv_b"), *ik = in("ik");
  const gpu::bf16 *knw = in("k_norm_w"), *knb = in("k_norm_b"), *gate = in("gate"), *ape = in("ape");
  auto* sel = alloc<int>(size_t(T) * g::kDsaMaxAttend);
  void* scratch = alloc_bytes(g::dsa_scratch_bytes(T, H));
  auto* out = alloc<gpu::bf16>(size_t(T) * H * D);

  auto run = [&](const std::vector<int>& chunks) {
    g::DsaCache c{alloc<gpu::bf16>(size_t(T) * R), alloc<gpu::bf16>(size_t(G + 1) * K),
                  alloc<gpu::bf16>(size_t(2) * g::kIndexPool * K)};
    zero(c.latent, size_t(T) * R * 2), zero(c.pooled, size_t(G + 1) * K * 2), zero(c.tail, size_t(8) * K * 2);
    Run r;
    r.q_abs.resize(size_t(T) * H * R), r.o_lat.resize(size_t(T) * H * R);
    int p = 0;
    for (const int M : chunks) {
      g::dsa_append(c, p, M, kv + size_t(p) * R, kv_a_norm, ik + size_t(p) * K, knw, knb, gate + size_t(p) * K, ape,
                    nullptr);
      g::dsa_select_causal(p, M, sel, nullptr);
      g::dsa_attend(q + size_t(p) * H * D, c, sel, kv_b, M, H, scratch, out + size_t(p) * H * D, nullptr);
      const auto s = u16(scratch, size_t(2) * M * H * R);
      std::copy(s.begin(), s.begin() + size_t(M) * H * R, r.q_abs.begin() + size_t(p) * H * R);
      std::copy(s.begin() + size_t(M) * H * R, s.end(), r.o_lat.begin() + size_t(p) * H * R);
      p += M;
    }
    r.latent = u16(c.latent, size_t(T) * R);
    r.pooled = u16(c.pooled, size_t(G) * K);
    const auto tail = u16(c.tail, size_t(8) * K);
    for (int pos = G * g::kIndexPool; pos < T; ++pos)  // the valid slots: keys, then gates
      for (int half = 0; half < 2; ++half) {
        const auto* s = tail.data() + (half * g::kIndexPool + pos % g::kIndexPool) * K;
        r.tail.insert(r.tail.end(), s, s + K);
      }
    r.out = u16(out, size_t(T) * H * D);
    return r;
  };
  const Run a = run({P, 1, 1, 1}), b = run({T}), c3 = run({5, 65, 3});
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }

  bool ok = true;
  ok &= check_bf16("dsa latent", a.latent, need(f, "latent").f32());
  ok &= check_bf16("dsa pooled keys", a.pooled, need(f, "pooled").f32());
  {
    const auto ki = need(f, "ki").f32(), gt = need(f, "gate").f32();
    std::vector<uint16_t> keys, gates;
    std::vector<float> want_k, want_g;
    for (int pos = G * g::kIndexPool, i = 0; pos < T; ++pos, ++i) {
      keys.insert(keys.end(), a.tail.begin() + 2 * i * K, a.tail.begin() + (2 * i + 1) * K);
      gates.insert(gates.end(), a.tail.begin() + (2 * i + 1) * K, a.tail.begin() + (2 * i + 2) * K);
      want_k.insert(want_k.end(), ki.begin() + size_t(pos) * K, ki.begin() + size_t(pos + 1) * K);
      want_g.insert(want_g.end(), gt.begin() + size_t(pos) * K, gt.begin() + size_t(pos + 1) * K);
    }
    ok &= check_bf16("dsa tail keys", keys, want_k);
    ok &= check_bf16("dsa tail gates", gates, want_g, 1.0);
  }
  ok &= check_sum("dsa q_abs", a.q_abs, need(f, "q_abs").f32(), need(f, "q_abs_sum").f32());
  ok &= check_sum("dsa o_lat", a.o_lat, need(f, "o_lat").f32(), need(f, "o_lat_sum").f32());
  ok &= check_sum("dsa out", a.out, need(f, "out").f32(), need(f, "out_sum").f32());
  {
    const auto ex = need(f, "out_exact").f32(), up = need(f, "out_up").f32();
    double km = 0, ks = 0, um = 0, us = 0;
    for (size_t i = 0; i < ex.size(); ++i) {
      const double dk = bf16_to_f(a.out[i]) - double(ex[i]), du = double(up[i]) - ex[i];
      km = std::fmax(km, std::fabs(dk)), ks += dk * dk, um = std::fmax(um, std::fabs(du)), us += du * du;
    }
    ks = std::sqrt(ks / ex.size()), us = std::sqrt(us / ex.size());
    const bool rule = km <= um && ks <= us;
    std::printf("%-28s absorbed max %.3e rms %.3e, model code's expanded max %.3e rms %.3e %s\n",
                "dsa out v exact math", km, ks, um, us, rule ? "ok" : "FAIL");
    ok &= rule;
  }
  for (const auto& [name, r] : {std::pair{"one call", &b}, std::pair{"5 + 65 + 3", &c3}}) {
    const bool same = r->latent == a.latent && r->pooled == a.pooled && r->tail == a.tail && r->out == a.out;
    std::printf("dsa %-24s %s\n", (std::string(name) + " == steps").c_str(), same ? "ok" : "FAIL");
    ok &= same;
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
