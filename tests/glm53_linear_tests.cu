// The BF16 projections and the embedding against tests/glm53/fix_linear.py's fixtures; also checks row
// invariance (row 2 computed alone equals row 2 of the 5-row call, bit for bit). Then project(), which picks the
// blocked kernel or the row kernel: the pick, and equal bits on either side of every edge. Usage: FIXTURE_DIR.
#include "glm53/check.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>

#include "core/glm53/linear.cuh"
#include "core/glm53/linear_blocked.cuh"
#include "core/glm53/linear_blocked.hpp"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

constexpr size_t kTail = 64;  // guard elements behind an output

// BF16 bits that show a changed order: exponents 2^-12..2^12 with both signs, and in every third row a value followed
// by its negative (weights of such a pair are equal), zeros of both signs, and halves of a last place.
std::vector<uint16_t> hard_bf16(size_t rows, size_t K, bool weights, std::mt19937& rng) {
  std::vector<uint16_t> v(rows * K);
  for (size_t r = 0; r < rows; ++r)
    for (size_t k = 0; k < K; ++k) {
      uint16_t b = static_cast<uint16_t>((rng() & 0x807f) | ((115 + rng() % 25) << 7));
      if (weights ? k % 2 : (r % 3 == 1 && k % 2)) b = static_cast<uint16_t>(v[r * K + k - 1] ^ (weights ? 0 : 0x8000));
      if (r % 3 == 2 && k % 5 == 0) b = static_cast<uint16_t>(rng() & 0x8000);
      v[r * K + k] = b;
    }
  return v;
}

template <typename Out, typename Fn>
std::vector<char> run_guarded(int M, int N, Fn&& call, bool* tail_ok) {
  const size_t n = size_t(M) * N;
  auto* y = alloc<Out>(n + kTail);
  std::vector<char> h((n + kTail) * sizeof(Out), 0x5a);
  if (gpu::memcpy_sync(y, h.data(), h.size(), gpu::kH2D) != gpu::kSuccess) throw std::runtime_error("upload");
  call(y);
  if (const char* e = sync_error()) throw std::runtime_error(e);
  d2h(h.data(), y, h.size());
  gpu::device_free(y);
  *tail_ok = std::all_of(h.begin() + n * sizeof(Out), h.end(), [](char c) { return c == 0x5a; });
  h.resize(n * sizeof(Out));
  return h;
}

// Both outputs of one call: project() with the blocked kernel allowed and not, the blocked kernel by name, and row by
// row, against the row kernel by name. M rows of K inputs are exactly the buffers' sizes.
bool check_project(int M, int N, int K, std::mt19937& rng) {
  const auto hx = hard_bf16(M, K, false, rng), hw = hard_bf16(N, K, true, rng);
  auto* x = alloc<gpu::bf16>(hx.size());
  auto* w = alloc<gpu::bf16>(hw.size());
  if (gpu::memcpy_sync(x, hx.data(), hx.size() * 2, gpu::kH2D) != gpu::kSuccess ||
      gpu::memcpy_sync(w, hw.data(), hw.size() * 2, gpu::kH2D) != gpu::kSuccess)
    throw std::runtime_error("upload");
  bool ok = true;
  const auto both = [&]<typename Out>(Out, auto reference, auto candidate, auto choose) {
    bool tail = true;
    const auto want = run_guarded<Out>(M, N, [&](Out* y) { reference(x, M, w, N, K, y, nullptr); }, &tail);
    ok &= tail;
    const auto same = [&](auto&& call) {
      ok &= run_guarded<Out>(M, N, call, &tail) == want;
      ok &= tail;
    };
    same([&](Out* y) { candidate(x, M, w, N, K, y, nullptr); });
    g::allow_blocked_projection(false);
    same([&](Out* y) { ok &= choose(x, M, w, N, K, y, nullptr) == g::Projection::kReference; });
    g::allow_blocked_projection(true);
    const auto pick = M >= g::blocked::kMinRows ? g::Projection::kBlocked : g::Projection::kReference;
    same([&](Out* y) { ok &= choose(x, M, w, N, K, y, nullptr) == pick; });
    same([&](Out* y) {
      for (int m = 0; m < M; ++m) choose(x + size_t(m) * K, 1, w, N, K, y + size_t(m) * N, nullptr);
    });
    g::allow_blocked_projection(false);
  };
  both(gpu::bf16{}, g::linear_bf16, g::blocked::linear_bf16, g::project);
  both(float{}, g::linear_bf16_f32out, g::blocked::linear_bf16_f32out, g::project_f32out);
  gpu::device_free(x);
  gpu::device_free(w);
  if (!ok) std::printf("project M %d N %d K %d: FAIL\n", M, N, K);
  return ok;
}

bool refuses(int M, int N, int K) {
  gpu::bf16 none{};
  int refused = 0;
  const auto choose = +[](const gpu::bf16* x, int m, const gpu::bf16* w, int n, int k, gpu::bf16* y, gpu::Stream s) {
    g::project(x, m, w, n, k, y, s);
  };
  for (auto* f : {g::blocked::linear_bf16, choose}) {
    try {
      f(&none, M, &none, N, K, &none, nullptr);
    } catch (const std::invalid_argument&) { ++refused; }
  }
  if (refused != 2) std::printf("project M %d N %d K %d: not refused\n", M, N, K);
  return refused == 2;
}

bool check_projections() {
  std::mt19937 rng(534);
  bool ok = true;
  constexpr int c = g::blocked::kMinRows;
  int cases = 0;
  // Rows around the cutoff, a thread block (32 rows) and a prompt's last chunk (41,236 = 80 x 512 + 276).
  for (int M : {1, 4, c - 1, c, c + 1, 31, 32, 33, 276})
    for (int N : {7, 8, 9})
      for (int K : {8, 248, 256, 264}) ++cases, ok &= check_project(M, N, K, rng);
  for (const auto [N, K] : {std::pair{4096, 8192}, {4096, 16384}, {8192, 128}, {288, 4096}})
    ++cases, ok &= check_project(33, N, K, rng);
  std::printf("project: %d cases %s\n", cases, ok ? "ok" : "FAIL");
  for (const auto& d : {std::array{0, 8, 8}, {8, 0, 8}, {8, 8, 0}, {-8, 8, 8}, {8, 8, 12}, {8, 8, INT_MAX - 7},
                        {INT_MAX, 8, 8}, {8, INT_MAX, 8}})
    ok &= refuses(d[0], d[1], d[2]);
  // The launch limit: 524,280 columns run and match; one more is refused by the blocked kernel and stays on the row
  // kernel in project().
  constexpr int wide = g::blocked::kMaxCols;
  const auto hx = hard_bf16(8, 8, false, rng), hw = hard_bf16(wide + 1, 8, true, rng);
  auto* x = alloc<gpu::bf16>(hx.size());
  auto* w = alloc<gpu::bf16>(hw.size());
  if (gpu::memcpy_sync(x, hx.data(), hx.size() * 2, gpu::kH2D) != gpu::kSuccess ||
      gpu::memcpy_sync(w, hw.data(), hw.size() * 2, gpu::kH2D) != gpu::kSuccess)
    throw std::runtime_error("upload");
  bool tail = true;
  const auto at = [&](int N, auto f) {
    return run_guarded<gpu::bf16>(8, N, [&](gpu::bf16* y) { f(x, 8, w, N, 8, y, nullptr); }, &tail);
  };
  bool limit = at(wide, g::linear_bf16) == at(wide, g::blocked::linear_bf16) && tail;
  bool thrown = false;
  try {
    at(wide + 1, g::blocked::linear_bf16);
  } catch (const std::invalid_argument&) { thrown = true; }
  g::allow_blocked_projection(true);
  g::Projection pick{};
  const auto past = at(wide + 1, [&](auto... a) { pick = g::project(a...); });
  g::allow_blocked_projection(false);
  limit &= thrown && pick == g::Projection::kReference && past == at(wide + 1, g::linear_bf16);
  std::printf("project at the launch limit: %s\n", limit ? "ok" : "FAIL");
  gpu::device_free(x);
  gpu::device_free(w);
  return ok && limit;
}

}  // namespace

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
  ok &= check_projections();
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
