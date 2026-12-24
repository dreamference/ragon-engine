// The head step of a draft on one GB10, old and new, with the real output head and recorded draft rows.
//   glm53-draft-head-bench HEAD CAPTURE [--reps N] [--dump FILE]
// HEAD: lm_head.weight's BF16 bytes [154880][4096]; CAPTURE: a .g53r file (bench/glm53/draft_head_k.py). Old: the full
// head, 605 KiB of logits to the host, the CPU's pick. New: glm53/w2.cuh's step, its pick (8 bytes) to the host. Every
// recorded row runs both ways in both weight forms: the BF16 pick must be the recorded token, the new one the old one.
// Then the two are timed in turn on N rows (default 200) and the medians printed, each part's too. --dump writes the
// pack (levels, scales, factor) for a comparison with the script's.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "advisor/pair.hpp"
#include "core/glm53/linear.cuh"
#include "core/glm53/w2.cuh"

namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

constexpr int N = 154880, K = 4096;
constexpr size_t kRecord = 16 + size_t(K) * 2;

void ok(gpu::Error e, const char* what) {
  if (e != gpu::kSuccess) throw std::runtime_error(std::string(what) + ": " + gpu::error_string(e));
}
template <typename T>
T* device(size_t n) {
  T* p = nullptr;
  ok(gpu::device_alloc(&p, n * sizeof(T)), "allocate");
  return p;
}
std::vector<uint8_t> file(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  std::fseek(f, 0, SEEK_END);
  std::vector<uint8_t> b(size_t(std::ftell(f)));
  std::rewind(f);
  const bool whole = std::fread(b.data(), 1, b.size(), f) == b.size();
  std::fclose(f);
  if (!whole) throw std::runtime_error("short read of " + path);
  return b;
}
double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Bench {
  const gpu::bf16* full = nullptr;
  g::W8 full8;
  g::W2 low;
  gpu::bf16* x = device<gpu::bf16>(K);
  float *logits = device<float>(N), *work = device<float>(g::draft_work_floats());
  std::vector<float> host = std::vector<float>(N);

  uint32_t old_step(bool w8) {
    w8 ? g::linear_bf16_f32out(x, 1, full8, N, K, logits, nullptr) : g::linear_bf16_f32out(x, 1, full, N, K, logits, nullptr);
    ok(gpu::memcpy_sync(host.data(), logits, size_t(N) * 4, gpu::kD2H), "logits");
    return ragon::advisor::pick_of(host.data(), N).token;
  }
  uint32_t new_step(bool w8) {
    const g::DraftStep* d = w8 ? g::draft_step(x, low, full8, N, K, logits, work, nullptr)
                               : g::draft_step(x, low, full, N, K, logits, work, nullptr);
    g::DraftPick p;
    ok(gpu::memcpy_sync(&p, &d->pick, sizeof p, gpu::kD2H), "pick");
    if (!std::isfinite(p.score)) throw std::domain_error("a draft logit is no number");
    return uint32_t(p.token);
  }
};

int run(int argc, char** argv) {
  int reps = 200;
  std::string dump;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--reps")) reps = std::stoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
    else throw std::invalid_argument(argv[i]);
  }
  if (reps < 1) throw std::invalid_argument("--reps takes 1 or more, not " + std::to_string(reps));
  const auto head = file(argv[1]), cap = file(argv[2]);
  if (head.size() != size_t(N) * K * 2) throw std::runtime_error("HEAD is not 154880 x 4096 BF16");
  if (cap.size() < 32 + kRecord || (cap.size() - 32) % kRecord || std::memcmp(cap.data(), "G53DRAFT", 8))
    throw std::runtime_error("CAPTURE is not a .g53r file");
  const size_t rows = (cap.size() - 32) / kRecord;
  Bench b;
  auto* w = device<gpu::bf16>(size_t(N) * K);
  ok(gpu::memcpy_sync(w, head.data(), head.size(), gpu::kH2D), "head");
  b.full = w;
  auto* q8 = device<int8_t>(size_t(N) * K);
  auto* s8 = device<float>(N);
  g::w8_pack(w, N, K, q8, s8, nullptr);
  b.full8 = {q8, s8};
  auto* q = device<g::W2Word>(g::w2_words(N, K));
  auto* s = device<uint8_t>(g::w2_words(N, K));
  auto* top = device<uint32_t>(1);
  ok(gpu::device_sync(), "8-bit pack");
  const double t0 = now();
  g::w2_top(w, N, K, top, nullptr);
  uint32_t bits = 0;
  ok(gpu::memcpy_sync(&bits, top, 4, gpu::kD2H), "top");
  b.low = {q, s, g::w2_factor(bits, "head")};
  g::w2_pack(w, N, K, b.low.factor, q, s, nullptr);
  ok(gpu::device_sync(), "2-bit pack");
  std::printf("pack: %.1f ms, %zu bytes, factor %.9g\n", now() - t0, g::w2_bytes(N, K), double(b.low.factor));
  if (!dump.empty()) {
    std::vector<uint8_t> h(g::w2_bytes(N, K) + 4);
    const size_t words = g::w2_words(N, K);
    ok(gpu::memcpy_sync(h.data(), q, words * 8, gpu::kD2H), "levels");
    ok(gpu::memcpy_sync(h.data() + words * 8, s, words, gpu::kD2H), "scales");
    std::memcpy(h.data() + words * 9, &b.low.factor, 4);
    FILE* f = std::fopen(dump.c_str(), "wb");
    if (!f || std::fwrite(h.data(), 1, h.size(), f) != h.size() || std::fclose(f)) throw std::runtime_error("dump");
  }
  auto load = [&](size_t r) {
    const uint8_t* rec = cap.data() + 32 + r * kRecord;
    ok(gpu::memcpy_sync(b.x, rec + 16, size_t(K) * 2, gpu::kH2D), "row");
    uint32_t t = 0;
    std::memcpy(&t, rec + 8, 4);
    return t;
  };
  size_t recorded = 0, same16 = 0, same8 = 0;
  for (size_t r = 0; r < rows; ++r) {
    const uint32_t token = load(r), o16 = b.old_step(false), o8 = b.old_step(true);
    recorded += o16 == token, same16 += b.new_step(false) == o16, same8 += b.new_step(true) == o8;
  }
  std::printf("rows %zu: full head == recorded token %zu; new == old bf16 %zu, w8 %zu\n", rows, recorded, same16, same8);
  std::vector<double> t[4], part[6];
  for (int i = 0; i < reps; ++i) {
    load(size_t(i) * 7919 % rows);
    for (int f = 0; f < 4; ++f) {
      const double a = now();
      f % 2 ? b.new_step(f / 2) : b.old_step(f / 2);
      t[f].push_back(now() - a);
    }
    const auto timed = [&](int p, auto&& call) {
      const double a = now();
      call();
      ok(gpu::device_sync(), "part");
      part[p].push_back(now() - a);
    };
    timed(0, [&] { g::linear_bf16_f32out(b.x, 1, b.full, N, K, b.logits, nullptr); });
    timed(1, [&] { g::linear_bf16_f32out(b.x, 1, b.full8, N, K, b.logits, nullptr); });
    timed(2, [&] { ok(gpu::memcpy_sync(b.host.data(), b.logits, size_t(N) * 4, gpu::kD2H), "logits"); });
    timed(3, [&] { (void)ragon::advisor::pick_of(b.host.data(), N); });
    timed(4, [&] { g::w2_scores(b.x, b.low, N, K, b.logits, nullptr); });
  }
  std::printf("step ms, median of %d: bf16 old %.3f new %.3f | w8 old %.3f new %.3f\n", reps, median(t[0]), median(t[1]),
              median(t[2]), median(t[3]));
  std::printf("parts ms: bf16 head %.3f, w8 head %.3f, copy %.3f, cpu pick %.3f, 2-bit scores %.3f (%.0f GB/s)\n",
              median(part[0]), median(part[1]), median(part[2]), median(part[3]), median(part[4]),
              g::w2_bytes(N, K) / median(part[4]) / 1e6);
  return recorded == rows && same16 == rows && same8 == rows ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "glm53-draft-head-bench HEAD CAPTURE [--reps N] [--dump FILE]\n");
    return 2;
  }
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "glm53-draft-head-bench: %s\n", e.what());
    return 1;
  }
}
