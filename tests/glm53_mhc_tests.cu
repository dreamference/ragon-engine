// The mHC, block-norm and stream-mean kernels against the fixture tests/glm53/fix_mhc.py writes (real width 4 x
// 4096, five tokens). Usage: ragon-glm53-mhc-tests FIXTURE_DIR. Pass rules: tests/glm53/check.hpp.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include "core/glm53/mhc.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  const G53 f = read_g53(std::string(argv[1]) + "/mhc.g53");
  const int M = static_cast<int>(need(f, "x").dims[0]), D = static_cast<int>(need(f, "x").dims[2]);
  auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
  auto* fn = static_cast<gpu::bf16*>(upload_raw(need(f, "fn")));
  auto* y = static_cast<gpu::bf16*>(upload_raw(need(f, "y")));
  auto* w = static_cast<gpu::bf16*>(upload_raw(need(f, "norm_w")));
  float* base = upload(need(f, "base").f32());
  float* scale = upload(need(f, "scale").f32());
  float* post = alloc<float>(M * 4);
  float* comb = alloc<float>(M * 16);
  // mhc_pre's scratch: kHcParts floats a row for the largest call below (the fixture's M, then 64 and 65 rows), and
  // one guard row of 0xff bytes after them: a call that writes past its rows changes the guard and fails the test.
  constexpr int kMany[] = {64, 65};
  const size_t rows = size_t(std::max(M, kMany[1]));
  float* parts = alloc<float>((rows + 1) * g::kHcParts);
  fill(parts + rows * g::kHcParts, 0xff, g::kHcParts * sizeof(float));
  auto* col = alloc<gpu::bf16>(size_t(M) * D);
  auto* normed = alloc<gpu::bf16>(size_t(M) * D);
  auto* mean = alloc<gpu::bf16>(size_t(M) * D);
  g::stream_mean(x, M, D, mean, nullptr);  // before mhc_post rewrites x in place
  g::mhc_pre(x, fn, base, scale, M, D, 1e-5f, parts, post, comb, col, nullptr);
  // The norm reads the reference's collapsed row, so a one-ulp flip in mhc_pre is not counted twice.
  auto* col_ref = static_cast<gpu::bf16*>(upload_raw(need(f, "collapsed")));
  g::rmsnorm(col_ref, w, M, D, 1e-5f, normed, nullptr);
  g::mhc_post(y, post, comb, x, x, M, D, nullptr);  // in place, as the layer loop runs it
  if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
  auto u16 = [&](const gpu::bf16* d, size_t n) {
    std::vector<uint16_t> h(n);
    d2h(h.data(), d, n * 2);
    return h;
  };
  bool ok = true;
  ok &= check_f32("mhc_pre post", download(post, M * 4), need(f, "post").f32(), 2e-5);
  ok &= check_f32("mhc_pre comb", download(comb, M * 16), need(f, "comb").f32(), 2e-5);
  ok &= check_bf16("mhc_pre collapsed", u16(col, size_t(M) * D), need(f, "collapsed").f32());
  ok &= check_bf16("rmsnorm", u16(normed, size_t(M) * D), need(f, "normed").f32());
  ok &= check_bf16("mhc_post (in place)", u16(x, size_t(M) * 4 * D), need(f, "streams").f32());
  // A row's mhc_pre does not depend on the rows beside it: the fixture's rows repeated to 64 and to 65 (one block
  // per row) give the same bits as the 5 alone (24 blocks per row) and as each row on its own (decode).
  {
    const size_t W = size_t(4) * D;
    auto* x_in = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
    std::vector<uint16_t> fix_rows(W * M), many(W * kMany[1]);
    d2h(fix_rows.data(), x_in, W * M * 2);
    for (int r = 0; r < kMany[1]; ++r)
      std::copy(fix_rows.begin() + (r % M) * W, fix_rows.begin() + (r % M + 1) * W, many.begin() + r * W);
    auto* x64 = alloc<gpu::bf16>(W * kMany[1]);
    h2d(x64, many.data(), W * kMany[1] * 2);
    float* post64 = alloc<float>(kMany[1] * 4);
    float* comb64 = alloc<float>(kMany[1] * 16);
    auto* col64 = alloc<gpu::bf16>(size_t(kMany[1]) * D);
    const auto p5 = download(post, M * 4), c5 = download(comb, M * 16);
    const auto k5 = u16(col, size_t(M) * D);
    bool same = true;
    for (const int n : kMany) {
      g::mhc_pre(x64, fn, base, scale, n, D, 1e-5f, parts, post64, comb64, col64, nullptr);
      const auto p64 = download(post64, n * 4), c64 = download(comb64, n * 16);
      const auto k64 = u16(col64, size_t(n) * D);
      for (int r = 0; r < n; ++r) {
        const int q = r % M;
        same &= std::memcmp(&p64[r * 4], &p5[q * 4], 16) == 0 && std::memcmp(&c64[r * 16], &c5[q * 16], 64) == 0 &&
                std::equal(k64.begin() + size_t(r) * D, k64.begin() + size_t(r + 1) * D, k5.begin() + size_t(q) * D);
      }
    }
    for (int q = 0; q < M; ++q) {
      g::mhc_pre(x_in + q * W, fn, base, scale, 1, D, 1e-5f, parts, post64, comb64, col64, nullptr);
      const auto p1 = download(post64, 4), c1 = download(comb64, 16);
      const auto k1 = u16(col64, D);
      same &= std::memcmp(p1.data(), &p5[q * 4], 16) == 0 && std::memcmp(c1.data(), &c5[q * 16], 64) == 0 &&
              std::equal(k1.begin(), k1.end(), k5.begin() + size_t(q) * D);
    }
    std::printf("mhc_pre row invariance (5 rows v 64 v 65 v 1 at a time): %s\n", same ? "same bits" : "DIFFERENT");
    ok &= same;
    const auto guard = u16(reinterpret_cast<const gpu::bf16*>(parts + rows * g::kHcParts), 2 * g::kHcParts);
    const bool kept = std::all_of(guard.begin(), guard.end(), [](uint16_t v) { return v == 0xffff; });
    std::printf("mhc_pre scratch guard after %zu rows: %s\n", rows, kept ? "untouched" : "OVERWRITTEN");
    ok &= kept;
  }
  ok &= check_bf16("stream_mean", u16(mean, size_t(M) * D), need(f, "head_mean").f32());
  // A standalone call with more rows than grid.y holds (65,536 at D = 256; serving runs at most 2,048 rows a call):
  // every row gives the bits of the same row run alone. Seven random rows repeat down the batch.
  {
    constexpr int kRows = 65536, kD = 256, kW = 4 * kD, kDistinct = 7;
    std::vector<uint16_t> hx(size_t(kRows) * kW), hfn(size_t(g::kHcWeights) * kW);
    uint32_t seed = 2026122001u;
    auto rnd = [&](float amp) {  // uniform in [-amp, amp), truncated to BF16
      seed = seed * 1664525u + 1013904223u;
      const float v = amp * (static_cast<float>(seed >> 8) / 8388608.f - 1.f);
      uint32_t b;
      std::memcpy(&b, &v, 4);
      return static_cast<uint16_t>(b >> 16);
    };
    const size_t pool = size_t(kDistinct) * kW;
    for (size_t i = 0; i < pool; ++i) hx[i] = rnd(2.f);
    for (size_t i = pool; i < hx.size(); ++i) hx[i] = hx[i % pool];
    for (auto& v : hfn) v = rnd(0.05f);
    auto* bx = alloc<gpu::bf16>(hx.size());
    auto* bfn = alloc<gpu::bf16>(hfn.size());
    h2d(bx, hx.data(), hx.size() * 2);
    h2d(bfn, hfn.data(), hfn.size() * 2);
    float* bparts = alloc<float>(size_t(kRows) * g::kHcParts);
    float* bpost = alloc<float>(size_t(kRows) * 4);
    float* bcomb = alloc<float>(size_t(kRows) * 16);
    auto* bcol = alloc<gpu::bf16>(size_t(kRows) * kD);
    std::string failed;
    try {
      g::mhc_pre(bx, bfn, base, scale, kRows, kD, 1e-5f, bparts, bpost, bcomb, bcol, nullptr);
    } catch (const std::exception& e) {
      failed = e.what();
    }
    if (const char* e = sync_error(); failed.empty() && e) failed = e;
    bool same = failed.empty();
    if (same) {
      const auto P = download(bpost, size_t(kRows) * 4), C = download(bcomb, size_t(kRows) * 16);
      const auto K = u16(bcol, size_t(kRows) * kD);
      for (int q = 0; q < kDistinct; ++q) {
        g::mhc_pre(bx + size_t(q) * kW, bfn, base, scale, 1, kD, 1e-5f, bparts, bpost, bcomb, bcol, nullptr);
        const auto p1 = download(bpost, 4), c1 = download(bcomb, 16);
        const auto k1 = u16(bcol, kD);
        for (int r = q; r < kRows; r += kDistinct)
          same &= std::memcmp(&P[size_t(r) * 4], p1.data(), 16) == 0 &&
                  std::memcmp(&C[size_t(r) * 16], c1.data(), 64) == 0 &&
                  std::equal(k1.begin(), k1.end(), K.begin() + size_t(r) * kD);
      }
    }
    std::printf("mhc_pre %d rows at D = %d v each row alone: %s\n", kRows, kD,
                !failed.empty() ? ("launch failed: " + failed).c_str() : same ? "same bits" : "DIFFERENT");
    ok &= same;
  }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
