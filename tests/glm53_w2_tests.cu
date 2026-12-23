// The draft step over the 2-bit head (glm53/w2.cuh) on the device, no checkpoint. The pack and the scores equal the
// host rule bit for bit (glm53_w2_rule holds that rule to draft_head_k.py) and the script's own fixture; rows of the
// full head scored through a list have the full pass's bits in both weight forms, whatever the list; the step keeps the
// first 16 of the 2-bit order and its draft is the best of the full pass over them, so the full head's own token
// whenever it is among them; ties, a hidden row that is no number and a head that is none. A kernel that does not run is
// a FAIL (the glm53_w2_skip_* tests). Usage: FIXTURE_DIR.
#include "glm53/check.hpp"
#include "glm53/w2_check.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "core/glm53/linear.cuh"
#include "core/glm53/w2.cuh"

using namespace ragon::test;
namespace g = ragon::kernels::glm53;
namespace gpu = ragon::gpu;

namespace {

uint16_t bf(float v) {  // round to nearest even BF16
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
std::vector<uint16_t> randbf(size_t n, float spread, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, spread);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = bf(nd(rng));
  return v;
}
const gpu::bf16* dev(const std::vector<uint16_t>& h) { return reinterpret_cast<const gpu::bf16*>(upload(h)); }
template <typename T>
T* filled(size_t n) {
  T* p = alloc<T>(n);
  fill(p, 0x5a, n * sizeof(T));
  return p;
}
bool report(const char* what, bool ok) { return line((std::string("w2 ") + what).c_str(), ok); }

struct OnDevice {
  g::W2 w;
  Packed host;
};
OnDevice pack(const std::vector<uint16_t>& h, int N, int K) {
  const gpu::bf16* w = dev(h);
  auto* top = filled<uint32_t>(1);
  auto* q = filled<g::W2Word>(h.size() / 32);
  auto* s = filled<uint8_t>(h.size() / 32);
  g::w2_top(w, N, K, top, nullptr);
  OnDevice d;
  const float factor = g::w2_factor(download(top, 1)[0], "head");
  g::w2_pack(w, N, K, factor, q, s, nullptr);
  d.w = {q, s, factor};
  d.host = Packed{download(q, h.size() / 32), download(s, h.size() / 32), factor};
  return d;
}

std::vector<float> scores_host(const Packed& p, const uint16_t* x, int N, int K) {
  std::vector<float> y(N);
  for (int n = 0; n < N; ++n)
    y[n] = g::w2_score_host(x, p.q.data() + size_t(n) * K / 32, p.s.data() + size_t(n) * K / 32, p.factor, K);
  return y;
}
template <typename T>
bool bits_equal(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool fixture(const std::string& dir, const char* name) {
  const W2Case c = w2_case(dir, name);
  const OnDevice d = pack(c.w, c.N, c.K);
  std::vector<float> all;
  for (int m = 0; m < c.M; ++m) {
    auto* y = filled<float>(c.N);
    g::w2_scores(dev({c.h.begin() + size_t(m) * c.K, c.h.begin() + size_t(m + 1) * c.K}), d.w, c.N, c.K, y, nullptr);
    const auto v = download(y, c.N);
    all.insert(all.end(), v.begin(), v.end());
  }
  const bool ok = report((std::string(name) + ": pack == the script").c_str(), d.host == c.want);
  return ok & report((std::string(name) + ": scores near the script").c_str(), near_script(all, c));
}

// N not a multiple of the 8 warps, K the head's own and one of 35 groups.
bool against_host() {
  std::mt19937 rng(536);
  bool packs = true, scores = true;
  for (const auto [N, K] : {std::pair{4099, 4096}, {37, 1120}, {1, 32}}) {
    const auto w = randbf(size_t(N) * K, 0.03f, rng), x = randbf(K, 1.f, rng);
    const OnDevice d = pack(w, N, K);
    const Packed h = pack_host(w, N, K);
    packs &= d.host == h;
    auto* y = filled<float>(N + 64);
    g::w2_scores(dev(x), {upload(h.q), upload(h.s), h.factor}, N, K, y, nullptr);
    auto got = download(y, N + 64);
    const std::vector<float> tail(got.begin() + N, got.end());
    got.resize(N);
    scores &= bits_equal(got, scores_host(h, x.data(), N, K)) && bits_equal(tail, download(filled<float>(64), 64));
  }
  return report("pack == host", packs) & report("scores == host", scores);
}

g::W8 pack8(const gpu::bf16* w, int N, int K) {
  auto* q = filled<int8_t>(size_t(N) * K);
  auto* s = filled<float>(N);
  g::w8_pack(w, N, K, q, s, nullptr);
  return {q, s};
}

template <typename WT>
bool rows_of(const WT& w, const gpu::bf16* x, int N, int K, const char* what) {
  auto* full = filled<float>(N);
  g::linear_bf16_f32out(x, 1, w, N, K, full, nullptr);
  const auto want = download(full, N);
  const std::vector<int> ids{N - 1, 0, 5, 5, 0x7fffffff, 8, -1, N, 17, 1, 2};
  const int n = int(ids.size());
  auto* y = filled<float>(n + 8);
  g::linear_rows_f32out(x, w, N, K, upload(ids), n, y, nullptr);
  const auto got = download(y, n + 8);
  bool ok = true;
  for (int i = 0; i < n; ++i)
    ok &= ids[i] >= 0 && ids[i] < N ? std::memcmp(&got[i], &want[ids[i]], 4) == 0 : std::isnan(got[i]);
  for (int i = n; i < n + 8; ++i) ok &= std::memcmp(&got[i], "\x5a\x5a\x5a\x5a", 4) == 0;
  return report(what, ok);
}

template <typename WT>
g::DraftKept step(const gpu::bf16* x, const g::W2& low, const WT& w, int N, int K) {
  auto *scores = filled<float>(N), *work = filled<float>(g::draft_work_floats());
  return download(g::draft_step(x, low, w, N, K, scores, work, nullptr), 1)[0];
}

// The first 16 of the host's 2-bit order (larger, then lower token), their full scores, and the best of those.
bool one_step(const g::DraftKept& k, const std::vector<float>& low, const std::vector<float>& full, bool* kept,
              bool* token, int* hits) {
  std::vector<int> order(low.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return low[a] > low[b]; });
  *kept &= std::equal(k.id, k.id + g::kDraftKeep, order.begin());
  int want = order[0];
  for (int i = 0; i < g::kDraftKeep; ++i) {
    const int n = order[i];
    *kept &= std::memcmp(&k.score[i], &full[n], 4) == 0;
    if (full[n] > full[want] || (full[n] == full[want] && n < want)) want = n;
  }
  *token &= g::draft_choice(k) == uint32_t(want);
  const bool hit = want == int(std::max_element(full.begin(), full.end()) - full.begin());
  *hits += hit;
  return hit;
}

bool steps() {
  std::mt19937 rng(5362);
  constexpr int N = 3001, K = 256, kRuns = 40;
  const auto w = randbf(size_t(N) * K, 0.03f, rng);
  const gpu::bf16* dw = dev(w);
  const g::W8 w8 = pack8(dw, N, K);
  const OnDevice low = pack(w, N, K);
  bool kept = true, token = true;
  int hits = 0;
  for (int r = 0; r < kRuns; ++r) {
    // Eight live columns: too few for the copy's errors to average out, so some best tokens lie past place 16.
    std::vector<uint16_t> x(K, 0);
    for (uint16_t v : randbf(8, 1.f, rng)) x[rng() % K] = v;
    const gpu::bf16* dx = dev(x);
    const auto approx = scores_host(low.host, x.data(), N, K);
    for (int form = 0; form < 2; ++form) {
      auto* full = filled<float>(N);
      form ? g::linear_bf16_f32out(dx, 1, w8, N, K, full, nullptr) : g::linear_bf16_f32out(dx, 1, dw, N, K, full, nullptr);
      try {
        one_step(form ? step(dx, low.w, w8, N, K) : step(dx, low.w, dw, N, K), approx, download(full, N), &kept, &token,
                 &hits);
      } catch (const std::domain_error&) { token = false; }  // a skipped kernel leaves no scores
    }
  }
  std::printf("w2 steps: %d of %d drafts are the full head's\n", hits, 2 * kRuns);
  return report("step: kept == host order", kept) & report("step: draft == the best kept", token) &
         report("step: hits and misses both seen", hits > kRuns && hits < 2 * kRuns);
}

// Tokens 40 and 90 have equal full scores (they differ only where the hidden row is zero) and the higher one leads in
// the 2-bit copy: its zero-column weights raise the scale of a group it scores positive in. The lower token is drafted.
bool ties() {
  constexpr int N = 128, K = 64;
  std::vector<uint16_t> w(size_t(N) * K, bf(-0.5f)), x(K, bf(1.f));
  for (int k = 0; k < 8; ++k) x[k] = 0;
  for (int n : {40, 90})
    for (int k = 0; k < K; ++k) w[size_t(n) * K + k] = bf(n == 90 && k < 8 ? 6.f : 1.f);
  const OnDevice low = pack(w, N, K);
  const auto approx = scores_host(low.host, x.data(), N, K);
  const gpu::bf16 *dw = dev(w), *dx = dev(x);
  const g::DraftKept k = step(dx, low.w, dw, N, K);
  bool ok = approx[90] > approx[40] && k.id[0] == 90 && k.id[1] == 40 && k.score[0] == k.score[1];
  try {
    ok &= g::draft_choice(k) == 40;
  } catch (const std::domain_error&) { ok = false; }
  return report("tie: the lower token, though second in the copy", ok);
}

bool not_numbers() {
  std::mt19937 rng(7);
  constexpr int N = 64, K = 64;
  auto w = randbf(size_t(N) * K, 1.f, rng);
  auto x = randbf(K, 1.f, rng);
  const OnDevice low = pack(w, N, K);
  x[9] = 0x7fc0;
  bool ok = true;
  const g::DraftKept k = step(dev(x), low.w, dev(w), N, K);
  try {
    g::draft_choice(k);
    ok = false;
  } catch (const std::domain_error&) {}
  if (const char* e = sync_error()) { std::printf("device error: %s\n", e); ok = false; }
  for (uint16_t bad : {0x7fc0, 0xffc0, 0x7f80, 0xff80}) {
    auto b = w;
    b[size_t(N) * K - 1] = bad;
    try {
      pack(b, N, K);
      ok = false;
    } catch (const std::runtime_error&) {}
  }
  try {
    step(dev(x), low.w, dev(w), g::kDraftKeep - 1, K);
    ok = false;
  } catch (const std::invalid_argument&) {}
  return report("what is no number is refused, no row is misread", ok);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  bool ok = fixture(argv[1], "w2_random") & fixture(argv[1], "w2_rule");
  ok &= against_host();
  {
    std::mt19937 rng(41);
    constexpr int N = 43, K = 264;
    const auto w = randbf(size_t(N) * K, 0.1f, rng);
    const gpu::bf16 *dw = dev(w), *x = dev(randbf(K, 1.f, rng));
    ok &= rows_of(dw, x, N, K, "rows == full pass (bf16)");
    ok &= rows_of(pack8(dw, N, K), x, N, K, "rows == full pass (w8)");
  }
  ok &= steps();
  ok &= ties();
  ok &= not_numbers();
  if (const char* e = sync_error()) { std::printf("device error: %s\n", e); ok = false; }
  return ok ? 0 : 1;
}
