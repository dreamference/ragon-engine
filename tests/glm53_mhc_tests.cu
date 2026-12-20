// The mHC, block-norm and stream-mean kernels against the fixture tests/glm53/fix_mhc.py writes (real width 4 x
// 4096, five tokens). Usage: ragon-glm53-mhc-tests FIXTURE_DIR. Pass rules: tests/glm53/check.hpp.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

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
  float* parts = alloc<float>(size_t(64) * g::kHcParts);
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
  // A row's mhc_pre does not depend on the rows beside it: the fixture's rows repeated to 64 (one block per row)
  // give the same bits as the 5 alone (24 blocks per row) and as each row on its own (decode).
  {
    const size_t W = size_t(4) * D;
    auto* x_in = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
    std::vector<uint16_t> rows(W * M), many(W * 64);
    d2h(rows.data(), x_in, W * M * 2);
    for (int r = 0; r < 64; ++r)
      std::copy(rows.begin() + (r % M) * W, rows.begin() + (r % M + 1) * W, many.begin() + r * W);
    auto* x64 = alloc<gpu::bf16>(W * 64);
    h2d(x64, many.data(), W * 64 * 2);
    float* post64 = alloc<float>(64 * 4);
    float* comb64 = alloc<float>(64 * 16);
    auto* col64 = alloc<gpu::bf16>(size_t(64) * D);
    g::mhc_pre(x64, fn, base, scale, 64, D, 1e-5f, parts, post64, comb64, col64, nullptr);
    const auto p5 = download(post, M * 4), c5 = download(comb, M * 16), p64 = download(post64, 64 * 4),
               c64 = download(comb64, 64 * 16);
    const auto k5 = u16(col, size_t(M) * D), k64 = u16(col64, size_t(64) * D);
    bool same = true;
    for (int r = 0; r < 64; ++r) {
      const int q = r % M;
      same &= std::memcmp(&p64[r * 4], &p5[q * 4], 16) == 0 && std::memcmp(&c64[r * 16], &c5[q * 16], 64) == 0 &&
              std::equal(k64.begin() + size_t(r) * D, k64.begin() + size_t(r + 1) * D, k5.begin() + size_t(q) * D);
    }
    for (int q = 0; q < M; ++q) {
      g::mhc_pre(x_in + q * W, fn, base, scale, 1, D, 1e-5f, parts, post64, comb64, col64, nullptr);
      const auto p1 = download(post64, 4), c1 = download(comb64, 16);
      const auto k1 = u16(col64, D);
      same &= std::memcmp(p1.data(), &p5[q * 4], 16) == 0 && std::memcmp(c1.data(), &c5[q * 16], 64) == 0 &&
              std::equal(k1.begin(), k1.end(), k5.begin() + size_t(q) * D);
    }
    std::printf("mhc_pre row invariance (5 rows v 64 v 1 at a time): %s\n", same ? "same bits" : "DIFFERENT");
    ok &= same;
  }
  ok &= check_bf16("stream_mean", u16(mean, size_t(M) * D), need(f, "head_mean").f32());
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
