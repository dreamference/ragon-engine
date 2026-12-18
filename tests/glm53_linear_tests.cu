// The BF16 projections and the embedding against tests/glm53/fix_linear.py's fixtures; also checks row
// invariance (row 2 computed alone equals row 2 of the 5-row call, bit for bit). Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>

#include "core/glm53/linear.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  bool ok = true;
  auto u16 = [](const void* d, size_t n) {
    std::vector<uint16_t> h(n);
    d2h(h.data(), d, n * 2);
    return h;
  };
  for (const char* name : {"f_b", "kv_b", "q_b", "q_proj"}) {
    const G53 f = read_g53(dir + "/linear_" + name + ".g53");
    const int M = need(f, "x").dims[0], K = need(f, "x").dims[1], N = need(f, "w").dims[0];
    auto* x = static_cast<gpu::bf16*>(upload_raw(need(f, "x")));
    auto* w = static_cast<gpu::bf16*>(upload_raw(need(f, "w")));
    auto* y = alloc<gpu::bf16>(size_t(M) * N);
    auto* y1 = alloc<gpu::bf16>(N);
    float* yf = alloc<float>(size_t(M) * N);
    g::linear_bf16(x, M, w, N, K, y, nullptr);
    g::linear_bf16(x + size_t(2) * K, 1, w, N, K, y1, nullptr);
    g::linear_bf16_f32out(x, M, w, N, K, yf, nullptr);
    if (const char* e = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", e); return 1; }
    const std::string tag = std::string("linear ") + name;
    ok &= check_bf16(tag.c_str(), u16(y, size_t(M) * N), need(f, "y").f32());
    ok &= check_f32((tag + " f32").c_str(), download(yf, size_t(M) * N), need(f, "y_f32").f32(), 1e-4);
    const auto all = u16(y, size_t(M) * N), one = u16(y1, N);
    const bool inv = std::equal(one.begin(), one.end(), all.begin() + size_t(2) * N);
    std::printf("%-28s %s\n", (tag + " row-invariant").c_str(), inv ? "ok" : "FAIL");
    ok &= inv;
  }
  const G53 e = read_g53(dir + "/embed.g53");
  const int M = need(e, "tokens").dims[0], D = need(e, "embed").dims[1];
  auto* emb = static_cast<gpu::bf16*>(upload_raw(need(e, "embed")));
  int* tok = upload(need(e, "tokens").i32());
  auto* st = alloc<gpu::bf16>(size_t(M) * 4 * D);
  g::embed_streams(tok, M, emb, D, st, nullptr);
  if (const char* er = sync_error()) { std::printf("CUDA error: %s\nFAIL\n", er); return 1; }
  ok &= check_bf16("embed_streams", u16(st, size_t(M) * 4 * D), need(e, "streams").f32(), 1.0);
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
