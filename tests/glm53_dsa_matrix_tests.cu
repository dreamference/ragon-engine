// The matrix-unit attention (core/glm53/dsa_matrix.cuh's rule) without a checkpoint, against F64 on the host.
//
// Exact part, no tolerance: queries of zero weigh every selected token alike, so over small integers the output is their
// sum over their count, rounded as the kernel rounds; and queries that lift one token far above the others, whose latent
// must come back bit for bit. A wrong token, head, dimension or tile of the selection fails one of them.
//
// Bounded part, random values. With u = 2^-23: a score errs by at most e = (512 + 4) u sum|q c| / 16; so a weight over
// the sum of weights errs by a factor of at most 1 + 2 (2 e) (its score and the largest) + 2^-8 (its rounding to BF16) +
// (n + 250) u (exp, the scalings of 65 tiles, the sums); the output adds half a BF16 place where the sum lies:
//   |o - exact| <= b + half the spacing of BF16 at |exact| + b, b = (4.4 e + 2^-8 + (n + 250) u) 1.1 sum p|c|
// A row that selects nothing gives zeros, and the trace keeps what lay behind each row's last token.
//
// Row part: a row alone has the bits it has among 50, which are given out by 32 heads a block instead of 16.
// Fault part: a selection with one token off, two heads swapped and a lost last token must fail the exact part.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/glm53/dsa.cuh"
#include "core/glm53/dsa_matrix.cuh"
#include "glm53/check.hpp"

namespace gpu = ragon::gpu;
namespace g = ragon::kernels::glm53;

namespace {

int kHeads = 64;  // of the case under test
constexpr int kDim = g::kMlaLatent, kMost = g::kDsaMaxAttend, kCapacity = 4096;

float from_bf16(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
uint16_t to_bf16(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f), low = u & 0xffff;
  return uint16_t((u >> 16) + (low > 0x8000 || (low == 0x8000 && (u >> 16 & 1))));
}

struct Case {
  int M;
  std::vector<uint16_t> q, c;  // [M][64][512], [capacity][512]
  std::vector<int> sel, n;     // [M][kMost], [M]
};

template <typename T>
struct Device {
  T* p = nullptr;
  explicit Device(const std::vector<T>& h) {
    if (gpu::device_alloc(&p, h.size() * sizeof(T)) != gpu::kSuccess ||
        gpu::memcpy_sync(p, h.data(), h.size() * sizeof(T), gpu::kH2D) != gpu::kSuccess)
      throw std::runtime_error("upload");
  }
  ~Device() { (void)gpu::device_free(p); }
  Device(const Device&) = delete;
};

// o [M][64][512]; rows `at` .. `at + rows - 1` of the case.
std::vector<uint16_t> run(const Case& c, int at, int rows, std::vector<uint16_t>* trace = nullptr) {
  const size_t n = size_t(rows) * kHeads * kDim;
  const Device<uint16_t> q(c.q), l(c.c), o(std::vector<uint16_t>(n + 64, 0x5a5a));
  const size_t nt = trace ? size_t(rows) * kHeads * kMost + 64 : 1;
  const Device<uint16_t> t(std::vector<uint16_t>(nt, 0x5a5a));
  const Device<int> sel(c.sel);
  const auto bf = [](uint16_t* p) { return reinterpret_cast<gpu::bf16*>(p); };
  g::matrix::attend(bf(q.p) + size_t(at) * kHeads * kDim, bf(l.p), sel.p + size_t(at) * kMost, rows, kHeads, bf(o.p),
                    nullptr, trace ? bf(t.p) : nullptr);
  if (const char* e = ragon::test::sync_error()) throw std::runtime_error(e);
  std::vector<uint16_t> h(n + 64);
  if (gpu::memcpy_sync(h.data(), o.p, h.size() * 2, gpu::kD2H) != gpu::kSuccess) throw std::runtime_error("read back");
  if (!std::all_of(h.begin() + n, h.end(), [](uint16_t v) { return v == 0x5a5a; }))
    throw std::runtime_error("wrote behind the output");
  h.resize(n);
  if (trace) {
    trace->resize(nt);
    if (gpu::memcpy_sync(trace->data(), t.p, trace->size() * 2, gpu::kD2H) != gpu::kSuccess)
      throw std::runtime_error("read back");
    for (size_t i = 0; i < nt; ++i)
      if ((i >= nt - 64 || int(i % kMost) >= c.n[at + i / kMost / kHeads]) && (*trace)[i] != 0x5a5a)
        throw std::runtime_error("the trace wrote behind a row's last token");
  }
  return h;
}

Case empty_case(int M, std::mt19937& rng) {
  Case c{M, std::vector<uint16_t>(size_t(M) * kHeads * kDim), std::vector<uint16_t>(size_t(kCapacity) * kDim),
         std::vector<int>(size_t(M) * kMost, -1), std::vector<int>(M)};
  constexpr int kCounts[] = {2051, 1, 64, 0, 65, 2048, 63, 5, 1000, 129};
  std::vector<int> all(kCapacity);
  for (int i = 0; i < kCapacity; ++i) all[i] = i;
  for (int m = 0; m < M; ++m) {
    const int n = c.n[m] = kCounts[m % 10];
    std::shuffle(all.begin(), all.end(), rng);
    std::copy_n(all.begin(), n, c.sel.begin() + size_t(m) * kMost);
    std::sort(c.sel.begin() + size_t(m) * kMost, c.sel.begin() + size_t(m) * kMost + n);
  }
  return c;
}

// All weights alike. want = bf16(F32(sum of small integers) / n).
Case alike_case(int M, std::mt19937& rng, std::vector<uint16_t>& want) {
  Case c = empty_case(M, rng);
  for (auto& v : c.c) v = to_bf16(float(int(rng() % 17) - 8));
  want.resize(c.q.size());
  for (int m = 0; m < M; ++m) {
    std::vector<int> s(kDim);
    for (int j = 0; j < c.n[m]; ++j)
      for (int d = 0; d < kDim; ++d) s[d] += int(from_bf16(c.c[size_t(c.sel[size_t(m) * kMost + j]) * kDim + d]));
    for (int h = 0; h < kHeads; ++h)
      for (int d = 0; d < kDim; ++d)
        want[(size_t(m) * kHeads + h) * kDim + d] = to_bf16(float(s[d]) / float(std::max(c.n[m], 1)));
  }
  return c;
}

// Latents of +-1; a head's query is 8 times one of them, so its score is 256 and the others stay below 100.
Case chosen_case(int M, std::mt19937& rng, std::vector<uint16_t>& want) {
  Case c = empty_case(M, rng);
  for (auto& v : c.c) v = to_bf16(rng() & 1 ? 1.f : -1.f);
  want.resize(c.q.size());
  for (int m = 0; m < M; ++m)
    for (int h = 0; c.n[m] && h < kHeads; ++h) {
      const uint16_t* l = c.c.data() + size_t(c.sel[size_t(m) * kMost + rng() % c.n[m]]) * kDim;
      for (int d = 0; d < kDim; ++d) {
        const size_t i = (size_t(m) * kHeads + h) * kDim + d;
        c.q[i] = to_bf16(8 * from_bf16(l[d])), want[i] = l[d];
      }
    }
  return c;
}

Case random_case(int M, std::mt19937& rng) {
  Case c = empty_case(M, rng);
  std::normal_distribution<float> normal;
  for (auto& v : c.c) v = to_bf16(normal(rng));
  for (auto& v : c.q) v = to_bf16(1.5f * normal(rng));
  return c;
}

// Largest error of rows 0..rows-1 over the bound, and of the traced weights over (4.4 e + 2^-7 + (n + 250) u) p + 2^-100.
double judge(const Case& c, const std::vector<uint16_t>& got, const std::vector<uint16_t>& trace, int rows) {
  std::vector<double> worst(kHeads);
  std::vector<std::thread> pool;
  for (int h = 0; h < kHeads; ++h)
    pool.emplace_back([&, h] {
      const auto keep = [&](double r) { worst[h] = std::isfinite(r) ? std::max(worst[h], r) : INFINITY; };
      for (int m = 0; m < rows; ++m) {
        const int n = c.n[m];
        const uint16_t* q = c.q.data() + (size_t(m) * kHeads + h) * kDim;
        std::vector<double> s(n), o(kDim), a(kDim);
        double top = -INFINITY, largest = 0, all = 0;
        const auto latent = [&](int j) { return c.c.data() + size_t(c.sel[size_t(m) * kMost + j]) * kDim; };
        for (int j = 0; j < n; ++j) {
          double abs = 0;
          for (int d = 0; d < kDim; ++d) {
            const double p = double(from_bf16(q[d])) * from_bf16(latent(j)[d]) / 16;
            s[j] += p, abs += std::fabs(p);
          }
          top = std::max(top, s[j]), largest = std::max(largest, abs);
        }
        for (double& v : s) all += v = std::exp(v - top);
        const double u = std::ldexp(1.0, -23), e = (kDim + 4) * u * largest, sums = (n + 250) * u;
        for (int j = 0; j < n; ++j) {
          const double p = s[j] / all, t = from_bf16(trace[(size_t(m) * kHeads + h) * kMost + j]);
          keep(std::fabs(t - p) / ((4.4 * e + std::ldexp(1.0, -7) + sums) * 1.1 * p + 0x1p-100));
          for (int d = 0; d < kDim; ++d) o[d] += p * from_bf16(latent(j)[d]), a[d] += p * std::fabs(from_bf16(latent(j)[d]));
        }
        for (int d = 0; d < kDim; ++d) {
          const double v = from_bf16(got[(size_t(m) * kHeads + h) * kDim + d]);
          const double b = (4.4 * e + 0x1p-8 + sums) * 1.1 * a[d];
          keep(std::fabs(v - o[d]) / (b + std::ldexp(1.0, std::ilogb(std::max(std::fabs(o[d]) + b, 0x1p-126)) - 8)));
        }
      }
    });
  for (auto& t : pool) t.join();
  return *std::max_element(worst.begin(), worst.end());
}

bool say(const char* what, int M, bool ok) {
  std::printf("%-28s M %2d %s\n", what, M, ok ? "ok" : "FAIL");
  return ok;
}

bool refused(int q, int l, int o) {
  alignas(16) static unsigned char room[64];
  const auto at = [](int shift) { return reinterpret_cast<gpu::bf16*>(room + shift); };
  try {
    g::matrix::attend(at(q), at(l), nullptr, 1, 1, at(o), nullptr);
  } catch (const std::invalid_argument&) { return true; }
  return false;
}

bool check_all() {
  std::mt19937 rng(5113);
  bool ok = say("shifted buffers refused", 1, refused(2, 0, 0) && refused(0, 8, 0) && refused(0, 0, 2));
  for (const auto [M, heads] : {std::pair{1, 64}, {9, 64}, {50, 64}, {9, 3}, {50, 33}}) {
    kHeads = heads;
    std::printf("%d heads\n", heads);
    std::vector<uint16_t> want;
    const Case alike = alike_case(M, rng, want);
    ok &= say("equal weights", M, run(alike, 0, M) == want);
    const Case chosen = chosen_case(M, rng, want);
    ok &= say("one token above all", M, run(chosen, 0, M) == want);
    const Case random = random_case(M, rng);
    std::vector<uint16_t> trace;
    const auto got = run(random, 0, M);
    ok &= say("the trace changes nothing", M, run(random, 0, M, &trace) == got);
    const double w = judge(random, got, trace, std::min(M, 9));
    std::printf("random: largest error %.4f of the bound\n", w);
    ok &= say("random", M, w <= 1);
    auto bad = got, bad_trace = trace;
    bad[kDim / 2] = 0x7fff, bad_trace[1000] = 0x7fff;
    ok &= say("fault: no number", M, judge(random, bad, trace, 1) > 1 && judge(random, got, bad_trace, 1) > 1);
    bool alone = true;
    for (int m = 0; m < std::min(M, 9); ++m) {
      const auto one = run(random, m, 1);
      alone &= std::equal(one.begin(), one.end(), got.begin() + size_t(m) * kHeads * kDim);
    }
    ok &= say("rows alone", M, alone);
    if (M == 1) continue;
    // Faults, in rows 0 (2,051 tokens, given to both forms) and 1.
    Case off = alike_case(M, rng, want);
    off.sel[700] = off.sel[701];
    ok &= say("fault: one token off", M, run(off, 0, M) != want);
    Case lost = alike_case(M, rng, want);
    lost.sel[2050] = -1;
    ok &= say("fault: last token lost", M, run(lost, 0, M) != want);
    Case swapped = chosen_case(M, rng, want);
    std::swap_ranges(swapped.q.begin(), swapped.q.begin() + kDim, swapped.q.begin() + (kHeads - 1) * kDim);
    ok &= say("fault: two heads swapped", M, run(swapped, 0, M) != want);
  }
  return ok;
}

}  // namespace

int main() {
  try {
    const bool ok = check_all();
    std::printf("%s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("%s\nFAIL\n", e.what());
    return 1;
  }
}
