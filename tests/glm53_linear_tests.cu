// The BF16 projections and the embedding against tests/glm53/fix_linear.py's fixtures; also checks row
// invariance (row 2 computed alone equals row 2 of the 5-row call, bit for bit). Then the blocked kernel against the row
// kernel, and project(), which picks among the matrix units and those two: whose bits it gives, and which it launched.
// Usage: FIXTURE_DIR, or --skipped blocked|row under RAGON_PROBE_SKIP="glm53_blocked_*" or "glm53_linear_*".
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
#include "core/glm53/linear_matrix.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

constexpr size_t kTail = 64;  // guard elements behind an output
// What an output holds before the call. The two sides of a comparison start different, and the host copy starts as
// neither, so a value nobody wrote or read back never compares equal.
constexpr int kWantFill = 0x11, kGotFill = 0x22, kHostFill = 0x33;

void need_ok(gpu::Error e, const char* what) {
  if (e != gpu::kSuccess) throw std::runtime_error(std::string(what) + ": " + gpu::error_string(e));
}

template <typename T>
T* device(size_t count) {
  T* p = nullptr;
  need_ok(gpu::device_alloc(&p, count * sizeof(T)), "allocate");
  return p;
}

gpu::bf16* on_device(const std::vector<uint16_t>& h) {
  auto* p = device<gpu::bf16>(h.size());
  need_ok(gpu::memcpy_sync(p, h.data(), h.size() * 2, gpu::kH2D), "upload");
  return p;
}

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

// The [M][N] output of call(y), y filled with `fill` before it. Throws when anything fails, the read back included, or
// when the call wrote behind the output.
template <typename Out, typename Fn, typename Read>
std::vector<char> output(int M, int N, int fill, Fn&& call, Read&& read) {
  const size_t n = size_t(M) * N * sizeof(Out), all = n + kTail * sizeof(Out);
  auto* y = device<Out>(size_t(M) * N + kTail);
  need_ok(gpu::memset_sync(y, fill, all), "fill");
  call(y);
  if (const char* e = sync_error()) throw std::runtime_error(e);
  std::vector<char> h(all, char(kHostFill));
  need_ok(read(h.data(), y, all, gpu::kD2H), "read back");
  need_ok(gpu::device_free(y), "free");
  if (!std::all_of(h.begin() + n, h.end(), [&](char c) { return c == char(fill); }))
    throw std::runtime_error("wrote behind the output");
  h.resize(n);
  return h;
}
template <typename Out, typename Fn>
std::vector<char> output(int M, int N, int fill, Fn&& call) {
  return output<Out>(M, N, fill, call, gpu::memcpy_sync);
}

// The kernels by name and the choice between them, for one output type.
template <typename Out>
struct Kernels;
template <>
struct Kernels<gpu::bf16> {
  static void row(auto... a) { g::linear_bf16(a...); }
  static void blocked(auto... a) { g::blocked::linear_bf16(a...); }
  static void project(auto... a) { g::project(a...); }
  static void matrix(auto... a) { g::matrix::linear_bf16(a...); }
};
template <>
struct Kernels<float> {
  static void row(auto... a) { g::linear_bf16_f32out(a...); }
  static void blocked(auto... a) { g::blocked::linear_bf16_f32out(a...); }
  static void project(auto... a) { g::project_f32out(a...); }
  static void matrix(auto... a) { g::matrix::linear_bf16_f32out(a...); }
};

// A weight matrix [N][K] on the device in one of its two stored forms, from the same BF16 values.
template <typename WT>
struct Stored;
template <>
struct Stored<const gpu::bf16*> {
  static constexpr const char* name = "bf16";
  gpu::bf16* w;
  Stored(const std::vector<uint16_t>& h, int, int) : w(on_device(h)) {}
  const gpu::bf16* view() const { return w; }
  void free() { need_ok(gpu::device_free(w), "free"); }
};
template <>
struct Stored<g::W8> {
  static constexpr const char* name = "w8";
  int8_t* q;
  float* s;
  Stored(const std::vector<uint16_t>& h, int N, int K) : q(device<int8_t>(size_t(N) * K)), s(device<float>(N)) {
    auto* w = on_device(h);
    g::w8_pack(w, N, K, q, s, nullptr);
    if (const char* e = sync_error()) throw std::runtime_error(e);
    need_ok(gpu::device_free(w), "free");
  }
  g::W8 view() const { return {q, s}; }
  void free() { need_ok(gpu::device_free(q), "free"), need_ok(gpu::device_free(s), "free"); }
};

template <typename Fn>
bool both_outputs(Fn&& f) {
  const bool bf16 = f.template operator()<gpu::bf16>(), f32 = f.template operator()<float>();
  return bf16 && f32;
}

template <typename Fn>
bool throws_invalid(Fn&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) { return true; }
  return false;
}

// Both outputs of one call: the blocked kernel by name against the row kernel by name; and project(), at once and row by
// row, against the matrix units by name where they take the shape, else against the row kernel. M rows of K inputs are
// exactly the buffers' sizes. Past kMaxCols columns the blocked kernel must refuse.
template <typename WT>
bool check_project(int M, int N, int K, std::mt19937& rng) {
  auto* x = on_device(hard_bf16(M, K, false, rng));
  Stored<WT> store(hard_bf16(N, K, true, rng), N, K);
  const WT w = store.view();
  const bool ok = both_outputs([&]<typename Out>() {
    using F = Kernels<Out>;
    const auto want = output<Out>(M, N, kWantFill, [&](Out* y) { F::row(x, M, w, N, K, y, nullptr); });
    const auto same = [&](auto&& call) { return output<Out>(M, N, kGotFill, call) == want; };
    bool good = N > 1048560 ? throws_invalid([&] { F::blocked(x, M, w, N, K, static_cast<Out*>(nullptr), nullptr); })
                           : same([&](Out* y) { F::blocked(x, M, w, N, K, y, nullptr); });
    const auto chosen = !g::matrix::takes(N, K) ? want : output<Out>(M, N, kWantFill, [&](Out* y) {
      F::matrix(x, M, w, N, K, y, nullptr);
    });
    const auto as_chosen = [&](auto&& call) { return output<Out>(M, N, kGotFill, call) == chosen; };
    good &= as_chosen([&](Out* y) { F::project(x, M, w, N, K, y, nullptr); });
    return good & as_chosen([&](Out* y) {
      for (int m = 0; m < M; ++m) F::project(x + size_t(m) * K, 1, w, N, K, y + size_t(m) * N, nullptr);
    });
  });
  need_ok(gpu::device_free(x), "free"), store.free();
  if (!ok) std::printf("project %s M %d N %d K %d: FAIL\n", Stored<WT>::name, M, N, K);
  return ok;
}

// A block of 16 rows of more than 524,288 inputs does not fit a launch: refused before anything is read.
template <typename WT>
bool check_widest(const WT& w) {
  gpu::bf16 none{};
  const bool ok = both_outputs([&]<typename Out>() {
    Out y{};
    return throws_invalid([&] { Kernels<Out>::blocked(&none, 16, w, 8, 524296, &y, nullptr); });
  });
  if (!ok) std::printf("blocked K 524296: not refused\n");
  return ok;
}

template <typename WT>
bool refuses(int M, int N, int K, const WT& w) {
  gpu::bf16 none{};
  const bool ok = both_outputs([&]<typename Out>() {
    Out y{};
    return throws_invalid([&] { Kernels<Out>::blocked(&none, M, w, N, K, &y, nullptr); }) &&
           throws_invalid([&] { Kernels<Out>::project(&none, M, w, N, K, &y, nullptr); });
  });
  if (!ok) std::printf("project M %d N %d K %d: not refused\n", M, N, K);
  return ok;
}

// Every projection of the model, N x K: the KDA and DSA mixers, the router (F32), the shared expert.
constexpr std::pair<int, int> kModelShapes[] = {
    {8192, 4096}, {4096, 8192}, {128, 4096},  {8192, 128},  {64, 4096},   {1536, 4096}, {16384, 1536},
    {512, 4096},  {4096, 1536}, {32, 4096},   {4096, 16384}, {288, 4096}, {4096, 4096}, {4096, 2048}};

// A device that refuses the read back must fail the comparison, not leave both sides as they were.
bool check_refused_read() {
  const auto refuse = [](void*, const void* y, size_t n, gpu::CopyKind k) {
    return gpu::memcpy_sync(nullptr, y, n, k);
  };
  bool thrown = false;
  try {
    output<float>(16, 8, kGotFill, [](float*) {}, refuse);
  } catch (const std::runtime_error& e) { thrown = std::string(e.what()).rfind("read back: ", 0) == 0; }
  (void)last_error();
  std::printf("a refused read back fails the test: %s\n", thrown ? "ok" : "FAIL");
  return thrown;
}

template <typename WT>
bool check_projections(const WT& none) {
  std::mt19937 rng(534);
  bool ok = check_refused_read();
  int cases = 0;
  // Rows around the cutoff (16), a thread block (16 rows) and a prompt's last chunk (41,236 = 80 x 512 + 276).
  for (int M : {1, 4, 15, 16, 17, 31, 32, 33, 276})
    for (int N : {7, 8, 9, 16, 17})
      for (int K : {8, 248, 256, 264}) ++cases, ok &= check_project<WT>(M, N, K, rng);
  for (const auto [N, K] : kModelShapes) ++cases, ok &= check_project<WT>(16, N, K, rng);
  for (const auto [N, K] : {std::pair{4096, 8192}, {4096, 16384}, {8192, 128}, {288, 4096}})
    ++cases, ok &= check_project<WT>(33, N, K, rng);
  // Several launches in one call: 1,024 + 17 rows at K 8192, 2 x 512 + 1 at K 16384.
  ++cases, ok &= check_project<WT>(1041, 17, 8192, rng);
  ++cases, ok &= check_project<WT>(1025, 17, 16384, rng);
  // One past each width limit, and the launch grid's limit, at a row count the blocked kernel takes.
  for (const auto [N, K] : {std::pair{16384, 8}, {16385, 8}, {8, 16384}, {8, 16392}, {1048560, 8}, {1048561, 8}})
    ++cases, ok &= check_project<WT>(16, N, K, rng);
  ok &= check_widest<WT>(none);
  std::printf("project %s: %d cases %s\n", Stored<WT>::name, cases, ok ? "ok" : "FAIL");
  for (const auto& d : {std::array{0, 8, 8}, {8, 0, 8}, {8, 8, 0}, {-8, 8, 8}, {8, 8, 12}, {8, 8, INT_MAX - 7},
                        {INT_MAX, 8, 8}, {8, INT_MAX, 8}})
    ok &= refuses(d[0], d[1], d[2], none);
  return ok;
}

// Which kernel a call launches. The row and the blocked kernel give the same bits, so the run is started with one of them
// replaced by an empty kernel (RAGON_PROBE_SKIP, core/launch.cuh): the output then keeps its fill exactly when that one
// was launched. A shape of the matrix units is launched with either of them missing.
// `blocked_skipped` says which one the environment names; both are called by name first to prove it.
template <typename WT>
bool check_launches(bool blocked_skipped) {
  struct Call {
    int M, N, K;
    bool blocked;
  };
  std::vector<Call> calls = {{16, 16384, 8, true},   {16, 16385, 8, false},  {16, 8, 16384, true},  {16, 8, 16392, false},
                             {16, 1048560, 8, false}, {16, 1048561, 8, false}, {276, 288, 4096, true},
                             {512, 32, 4096, true}};
  for (const auto [N, K] : kModelShapes)
    for (int M : {1, 4, 15, 16}) calls.push_back({M, N, K, M >= 16});
  std::mt19937 rng(535);
  const auto hx = hard_bf16(1, 512 * 4096, false, rng), hw = hard_bf16(1, size_t(4096) * 16384, true, rng);
  auto* x = on_device(hx);
  // As many rows as the widest call has columns, for the 8-bit form's scales.
  Stored<WT> store(hw, 1048576, 64);
  const WT w = store.view();
  bool ok = true;
  for (const Call& c : calls) {
    const bool good = both_outputs([&]<typename Out>() {
      using F = Kernels<Out>;
      const auto ran = [&](auto&& call) {
        const auto h = output<Out>(c.M, c.N, kGotFill, call);
        return !std::all_of(h.begin(), h.end(), [](char b) { return b == char(kGotFill); });
      };
      bool right = ran([&](Out* y) { F::row(x, c.M, w, c.N, c.K, y, nullptr); }) == blocked_skipped;
      if (c.N <= 1048560)
        right &= ran([&](Out* y) { F::blocked(x, c.M, w, c.N, c.K, y, nullptr); }) == !blocked_skipped;
      const bool runs = g::matrix::takes(c.N, c.K) || c.blocked != blocked_skipped;
      return right & (ran([&](Out* y) { F::project(x, c.M, w, c.N, c.K, y, nullptr); }) == runs);
    });
    if (!good) std::printf("launch M %d N %d K %d: not the kernel it should be\n", c.M, c.N, c.K);
    ok &= good;
  }
  std::printf("launches %s: %zu calls %s\n", Stored<WT>::name, calls.size(), ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--skipped") {
    const std::string kernel = argv[2];
    if (kernel == "blocked" || kernel == "row") {
      try {
        const bool bf16 = check_launches<const gpu::bf16*>(kernel == "blocked");
        const bool ok = check_launches<g::W8>(kernel == "blocked") && bf16;
        std::printf("%s\n", ok ? "ok" : "FAIL");
        return ok ? 0 : 1;
      } catch (const std::exception& e) { std::printf("%s\nFAIL\n", e.what()); return 1; }
    }
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s FIXTURE_DIR | --skipped blocked|row (with RAGON_PROBE_SKIP naming it)\n", argv[0]);
    return 2;
  }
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
  try {
    static gpu::bf16 none{};
    ok &= check_projections<const gpu::bf16*>(&none);
    ok &= check_projections(g::W8{});
  } catch (const std::exception& err) { std::printf("%s\nFAIL\n", err.what()); return 1; }
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
