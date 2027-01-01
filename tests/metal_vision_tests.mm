// ragon-metal-vision-tests: the Mac's vision tower (backend/metal/vision.hpp) against the plain host reference of
// vision_reference.hpp, on made weights that both read from one file; needs a Metal device, no model.
//
// How near is near: both sides round to BF16 at the same places, and their FP32 and double sums differ by about 1e-7 of
// what is summed, so a value changes only where its sum lies that close to the middle of two BF16 values, about one in
// 10,000. Each stage runs on the reference's own input: at most 1 % of its values may differ (a rounding left out or put
// elsewhere changes far more), and those by |difference| <= 0.008 (|reference| + 0.01), one step of BF16. Where a stage ends
// with a sum of rounded values, which can be far smaller than they are, the step is theirs: 0.04 (|reference| + 1), a step
// of values up to 8.
#include <libproc.h>
#include <objc/runtime.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "backend/metal/vision.hpp"
#include "core/vision_positions.hpp"
#include "serve/host_memory.hpp"
#include "temp_dir.hpp"
#include "vision_reference.hpp"

using namespace ragon::metal;
namespace ref = vision_reference;
using ragon::VisionConfig;
using ref::Row;

namespace {

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) ++failures;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// got[0 .. want.size()) against the reference, as above; `sum`: the stage ends with a sum of rounded values.
void same(const uint16_t* got, const Row& want, const std::string& what, bool sum = false) {
  size_t other = 0;
  double worst = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    if (got[i] == want[i]) continue;
    ++other;
    const double g = ref::f32(got[i]), w = ref::f32(want[i]), d = std::fabs(g - w) / (std::fabs(w) + (sum ? 1 : 0.01));
    worst = std::isfinite(d) ? std::max(worst, d) : INFINITY;
  }
  char line[240];
  std::snprintf(line, sizeof line, "%s: %zu of %zu values differ (%.3f %%), the most by %.4f", what.c_str(), other, want.size(),
                100.0 * double(other) / double(want.size()), worst);
  check(double(other) <= 0.01 * double(want.size()) && worst <= (sum ? 0.04 : 0.008), line);
}

// The relative L2 distance of got[0 .. want.size()); what is not finite is infinitely far.
double distance(const uint16_t* got, const Row& want) {
  double e = 0, s = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double w = ref::f32(want[i]), d = ref::f32(got[i]) - w;
    e += d * d;
    s += w * w;
  }
  const double r = std::sqrt(e / s);
  return std::isfinite(r) ? r : INFINITY;
}

// A stage of several operations on the reference's input: 0.002, as if nothing but its last rounding, 2^-9 / sqrt(3) a side,
// were independent.
void near(const uint16_t* got, const Row& want, const std::string& what, double most = 0.002) {
  const double d = distance(got, want);
  char line[240];
  std::snprintf(line, sizeof line, "%s: relative L2 %.6f (at most %.3f)", what.c_str(), d, most);
  check(d <= most, line);
}

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return *e.what() ? e.what() : "(no text)";
  }
  return "";
}

View upload(Queue& q, const Row& h, size_t rows = 0, size_t cols = 0) {  // rows x cols: room for whole tiles
  const View v = q.alloc(std::max(h.size(), (rows + 63) / 64 * 64 * cols) * 2);
  std::memcpy(v.host<uint16_t>(), h.data(), h.size() * 2);
  return v;
}

// A small tower with the published one's head width, patch and position table. Its MLP ends 16 past a tile, as 4,304 does.
VisionConfig small() {
  VisionConfig c;
  c.depth = 3, c.heads = 2, c.hidden = 144, c.inter = 528, c.out = 320;
  return c;
}
// One block of the published width.
VisionConfig one_block() {
  VisionConfig c;
  c.depth = 1;
  return c;
}

Row pixels(size_t patches, uint32_t seed) { return ref::noise(patches * 1536, 0.6f, seed); }

long footprint_mb(bool most) {
  rusage_info_v4 r{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&r)) != 0) return -1;
  return long((most ? r.ri_lifetime_max_phys_footprint : r.ri_phys_footprint) >> 20);
}

// ---- step 4: the projection, the positions, the norm, and the weights' buffers ----

void test_projection(Queue& q) {
  struct Shape { uint32_t M, N, K; };
  for (const Shape s : {Shape{70, 1152, 1536}, {3, 4304, 1152}, {5, 1152, 4304}, {65, 144, 1536}, {1, 16, 8}}) {
    const Row x = ref::noise(size_t(s.M) * s.K, 1, 1), w = ref::noise(size_t(s.N) * s.K, 1 / std::sqrt(float(s.K)), 2), b = ref::noise(s.N, 0.1f, 3);
    const View out = q.alloc(size_t(s.M + 63) / 64 * 64 * s.N * 2);
    std::memset(out.host<void>(), 0x7f, [out.buf length]);
    vision_kernels::linear(q, upload(q, x, s.M, s.K), s.M, {upload(q, w), upload(q, b), s.N, s.K}, out);
    q.sync();
    const std::string name = "projection " + std::to_string(s.M) + " x " + std::to_string(s.K) + " -> " + std::to_string(s.N);
    same(out.host<uint16_t>(), ref::linear(x, w, b), name);
    bool zero = true;
    for (size_t i = size_t(s.M) * s.N; i < [out.buf length] / 2; ++i) zero = zero && out.host<uint16_t>()[i] == 0;
    check(zero, name + ": the last tile's other rows are 0");
  }
}

void test_norm(Queue& q) {
  const uint32_t rows = 37, cols = 1152;
  Row x = ref::noise(size_t(rows) * cols, 3, 4, 0.5f);
  const Row w = ref::noise(cols, 0.1f, 5, 1), b = ref::noise(cols, 0.1f, 6);
  for (uint32_t c = 0; c < cols; ++c) x[5 * cols + c] = ref::bf16(-1.75f), x[36 * cols + c] = ref::bf16(1e-3f);
  const View out = q.alloc(x.size() * 2);
  vision_kernels::norm(q, upload(q, x), upload(q, w), upload(q, b), out, rows, cols);
  q.sync();
  same(out.host<uint16_t>(), ref::norm(x, w, b), "norm of 37 rows");
  check(!std::memcmp(out.host<uint16_t>() + 5 * cols, b.data(), cols * 2), "norm of a constant row: the bias exactly");
}

// ---- step 5: the rotary embedding and the attention ----

void test_rotary(Queue& q) {
  const int gh = 10, gw = 228, n = gh * gw, heads = 2;
  const Row x = ref::noise(size_t(n) * 3 * heads * 72, 1, 11);
  std::vector<int> idx, rc;
  std::vector<float> wt;
  ragon::vision_positions(gh, gw, 2, 48, idx, wt, rc);
  const std::vector<float> turns = ragon::vision_turns(gw);
  const View qkv = upload(q, x), at = q.alloc(rc.size() * 4), t = q.alloc(turns.size() * 4);
  std::memcpy(at.host<int>(), rc.data(), rc.size() * 4);
  std::memcpy(t.host<float>(), turns.data(), turns.size() * 4);
  vision_kernels::rotary(q, qkv, at, t, n, heads);
  q.sync();
  same(qkv.host<uint16_t>(), ref::rotate(x, heads, gw), "rotary on a 10 x 228 grid");
  bool kept = true;
  for (size_t p = 0; p < size_t(n); ++p)
    kept &= !std::memcmp(qkv.host<uint16_t>() + (p * 3 + 2) * heads * 72, x.data() + (p * 3 + 2) * heads * 72, size_t(heads) * 72 * 2);
  check(kept, "and v keeps its bits");
}

void test_attention(Queue& q) {
  for (const uint32_t n : {1u, 63u, 64u, 65u, 200u, 257u, 1000u}) {
    const uint32_t heads = 2, H = heads * 72;
    Row x = ref::noise(size_t(n) * 3 * H, 1.5f, 20 + n);
    if (n == 257)  // a later key far above the others: what is summed before it must shrink
      for (uint32_t c = 0; c < H; ++c) x[size_t(130) * 3 * H + H + c] = ref::bf16(8 * ref::f32(x[size_t(130) * 3 * H + H + c]));
    const View in = upload(q, x, n, 3 * H), out = q.alloc(size_t(n + 63) / 64 * 64 * H * 2);
    std::memset(out.host<char>(), 0x7f, [out.buf length]);
    vision_kernels::attention(q, in, out, n, heads);
    q.sync();
    std::vector<double> exact, allowed;
    const Row want = ref::attend(x, heads, ref::all(n), &exact, &allowed);
    double worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const double e = std::fabs(ref::f32(out.host<uint16_t>()[i]) - exact[i]) / allowed[i];
      worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
    }
    const std::string name = "attention over " + std::to_string(n) + " patches";
    check(worst <= 1, name + ": error / allowance " + std::to_string(worst));
    near(out.host<uint16_t>(), want, name);
    bool zero = true;
    for (size_t i = want.size(); i < size_t(n + 63) / 64 * 64 * H; ++i) zero &= out.host<uint16_t>()[i] == 0;
    check(zero, name + ": the last tile's other rows are 0");
  }
  {  // equal scores: the mean
    Row x(2 * 3 * 72, 0);
    x[3 * 72 + 2 * 72 + 5] = ref::bf16(2);
    const View in = upload(q, x, 2, 3 * 72), out = q.alloc(64 * 72 * 2);
    vision_kernels::attention(q, in, out, 2, 1);
    q.sync();
    const uint16_t* o = out.host<uint16_t>();
    check(ref::f32(o[5]) == 1 && ref::f32(o[72 + 5]) == 1 && o[4] == 0, "scores of 0 and values 0 and 2: 1 for both patches");
  }
}

// ---- step 6: the activations, the residual sums, the blocks and the merger ----

using vision_kernels::Act;

void test_activations(Queue& q) {
  // Every finite BF16 value through an identity layer without a bias.
  Row x(65536), one(64 * 64, 0);
  for (size_t i = 0; i < x.size(); ++i) x[i] = (i & 0x7f80) == 0x7f80 ? 0 : uint16_t(i);
  for (size_t i = 0; i < 64; ++i) one[i * 65] = ref::bf16(1);
  const View in = upload(q, x), out = q.alloc(x.size() * 2);
  const vision_kernels::Linear l{upload(q, one), upload(q, Row(64, 0)), 64, 64};
  vision_kernels::linear(q, in, 1024, l, out);
  q.sync();
  size_t moved = 0;
  for (size_t i = 0; i < x.size(); ++i) moved += (x[i] & 0x7f80) && out.host<uint16_t>()[i] != x[i];
  check(!moved, "an identity layer without a bias keeps the bits of every normal value");
  for (const Act act : {Act::gelu_tanh, Act::gelu_erf}) {
    vision_kernels::linear(q, in, 1024, l, out, act);
    q.sync();
    const Row want = ref::gelu(x, act == Act::gelu_erf);
    double worst = 0, at = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      const double w = ref::f32(want[i]), e = std::fabs(ref::f32(out.host<uint16_t>()[i]) - w) / (std::fabs(w) + 1e-30);
      if (!(e <= worst)) worst = std::isfinite(e) ? e : INFINITY, at = ref::f32(x[i]);
    }
    char line[160];
    std::snprintf(line, sizeof line, "GELU by %s of every BF16 value: relative error %.5f at %g (at most 0.01)",
                  act == Act::gelu_erf ? "erf" : "tanh", worst, at);
    check(worst <= 0.01, line);
  }
  // What is not finite, as a bias over zeros: the class of value that the CUDA kernel's formula gives (core/vision.cu).
  const float odd[] = {-INFINITY, INFINITY, NAN};
  Row b(64, 0);
  for (size_t i = 0; i < 3; ++i) b[i] = ref::bf16(odd[i]);
  const vision_kernels::Linear biased{upload(q, Row(64 * 64, 0)), upload(q, b), 64, 64};
  const View zeros = q.alloc(64 * 64 * 2);
  for (const Act act : {Act::gelu_tanh, Act::gelu_erf}) {
    vision_kernels::linear(q, zeros, 1, biased, out, act);
    q.sync();
    for (size_t i = 0; i < 3; ++i) {
      const volatile float x = odd[i];  // computed here, not by the compiler
      const float want = 0.5f * x * (1 + (act == Act::gelu_erf ? std::erf(x * 0.7071067811865476f)
                                                               : std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))));
      const float got = float(ref::f32(out.host<uint16_t>()[i]));
      check(std::isnan(want) ? std::isnan(got) : got == want,
            std::string("GELU by ") + (act == Act::gelu_erf ? "erf" : "tanh") + " of " + std::to_string(odd[i]) + ": " +
                std::to_string(got) + ", CUDA's formula " + std::to_string(want));
    }
  }
}

void test_residual(Queue& q) {
  const uint32_t M = 70, N = 144, K = 528;
  const Row x = ref::noise(size_t(M) * K, 1, 51), w = ref::noise(size_t(N) * K, 1 / std::sqrt(float(K)), 52), b = ref::noise(N, 0.1f, 53),
            held = ref::noise(size_t(M) * N, 1, 54);
  const View in = upload(q, x, M, K), out = upload(q, held, M, N);
  vision_kernels::linear(q, in, M, {upload(q, Row(w.size(), 0)), upload(q, Row(N, 0)), N, K}, out, Act::none, true);
  q.sync();
  check(!std::memcmp(out.host<uint16_t>(), held.data(), held.size() * 2), "a layer of zeros added to the stream leaves its bits");
  vision_kernels::linear(q, in, M, {upload(q, w), upload(q, b), N, K}, out, Act::none, true);
  q.sync();
  same(out.host<uint16_t>(), ref::plus(held, ref::linear(x, w, b)), "a layer added to the stream", true);
}

const int kGrids[][2] = {{2, 2}, {2, 34}, {34, 2}, {10, 14}, {48, 48}, {62, 36}, {8, 250}};

void test_embed(const std::string& dir) {
  {  // on a grid of one window every patch sits on a corner of the table
    std::vector<int> idx, rc;
    std::vector<float> wt;
    ragon::vision_positions(2, 2, 2, 48, idx, wt, rc);
    check(std::vector<int>(idx.begin(), idx.begin() + 4) == std::vector<int>{0, 47, 2256, 2303}, "a 2 x 2 grid takes the table's corners");
  }
  VisionTower tower(dir, {.max_patches = 2304, .config = small()});
  const ref::Tower want(dir, small());
  for (const auto& [gh, gw] : kGrids) {
    const Row p = pixels(size_t(gh * gw), uint32_t(gh * 1000 + gw));
    same(tower.embed(p.data(), gh, gw).host<uint16_t>(), want.embed(p, gh, gw),
         "patch and position embeddings of " + std::to_string(gh) + " x " + std::to_string(gw), true);
  }
  const Row p = pixels(2304 + 4, 1);
  for (const auto& [gh, gw] : std::vector<std::pair<int, int>>{{1, 4}, {4, 1}, {3, 4}, {4, 7}, {0, 2}, {-2, -2}})
    check(refusal([&] { tower.embed(p.data(), gh, gw); }) == "vision: the grid must be even",
          "a grid of " + std::to_string(gh) + " x " + std::to_string(gw) + " is refused");
  check(refusal([&] { tower.embed(p.data(), 2, 1154); }) == "vision: 2308 patches, more than the 2304 the tower was sized for",
        "a picture larger than the tower's room is refused");
}

// Puts the reference's residual stream in the tower's place, so that the next stage starts from it.
void put(View stream, const Row& x) { std::memcpy(stream.host<uint16_t>(), x.data(), x.size() * 2); }

void test_attend(const std::string& dir) {
  VisionTower tower(dir, {.max_patches = 2304, .config = small()});
  const ref::Tower want(dir, small());
  const auto run = [&](VisionTower& t, const Row& p, int gh, int gw) {
    t.embed(p.data(), gh, gw);
    const uint16_t* o = t.attend(0).host<uint16_t>();
    return Row(o, o + size_t(gh * gw) * 144);
  };
  for (const auto& [gh, gw] : kGrids) {
    const Row p = pixels(size_t(gh * gw), uint32_t(gh * 1000 + gw)), x = want.embed(p, gh, gw);
    for (int i = 0; i < 2; ++i) {
      put(tower.embed(p.data(), gh, gw), x);
      near(tower.attend(i).host<uint16_t>(), want.attention(x, i, gw),
           "block " + std::to_string(i) + ", norm to attention, " + std::to_string(gh) + " x " + std::to_string(gw));
    }
  }
  // Two pictures do not see each other: one of infinities fills every buffer with what would spread if it were read.
  const Row a = pixels(140, 31), b = pixels(36, 32);
  VisionTower alone(dir, {.max_patches = 256, .config = small()});
  const Row wa = run(alone, a, 10, 14), wb = run(alone, b, 6, 6);
  run(tower, Row(size_t(2304) * 1536, 0x7f80), 48, 48);
  check(run(tower, a, 10, 14) == wa && run(tower, b, 6, 6) == wb && run(tower, a, 10, 14) == wa,
        "after a picture of infinities, two pictures in turn: the bits each has alone");
  check(wa != Row(wa.size(), 0), "and they are not 0");
}

void test_blocks(const std::string& dir) {
  VisionTower tower(dir, {.max_patches = 2304, .config = small()});
  const ref::Tower want(dir, small());
  Queue q;
  q.open();
  const View out = q.alloc(size_t(576 + 63) / 64 * 64 * 320 * 2);
  for (const auto& [gh, gw] : kGrids) {
    const std::string grid = ", " + std::to_string(gh) + " x " + std::to_string(gw);
    const Row p = pixels(size_t(gh * gw), uint32_t(gh * 1000 + gw));
    Row x = want.embed(p, gh, gw);
    tower.embed(p.data(), gh, gw);
    for (int i = 0; i < want.c.depth; ++i) {  // each from the reference's input
      const Row next = want.block(x, i, gw);
      put(tower.embed(p.data(), gh, gw), x);
      near(tower.block(i).host<uint16_t>(), next, "block " + std::to_string(i) + grid);
      x = next;
    }
    put(tower.embed(p.data(), gh, gw), x);
    tower.merge(out);
    const Row merged = want.merge(x);
    near(out.host<uint16_t>(), merged, "merger" + grid);
    tower.forward(p.data(), gh, gw, out);
    near(out.host<uint16_t>(), merged, "the whole tower" + grid, 0.008);
  }
  {  // each of a window's four patches reaches that window's row and no other
    const Row p = pixels(140, 41), x = want.embed(p, 10, 14);
    const auto merged = [&](const Row& stream) {
      put(tower.embed(p.data(), 10, 14), stream);
      tower.merge(out);
      return Row(out.host<uint16_t>(), out.host<uint16_t>() + 35 * 320);
    };
    const Row before = merged(x);
    for (size_t lane = 0; lane < 4; ++lane) {
      Row other = x;
      for (size_t c = 0; c < 144; c += 2) std::swap(other[(4 * 17 + lane) * 144 + c], other[(4 * 17 + lane) * 144 + c + 1]);
      const Row after = merged(other);
      bool right = true;
      for (size_t r = 0; r < 35; ++r)
        right &= std::equal(after.begin() + long(r * 320), after.begin() + long((r + 1) * 320), before.begin() + long(r * 320)) == (r != 17);
      check(right, "patch " + std::to_string(lane) + " of window 17 changes row 17 alone");
    }
  }
  // Two pictures through the whole tower, after one of infinities.
  const auto run = [&](VisionTower& t, const Row& p, int gh, int gw) {
    std::memset(out.host<char>(), 0x7f, 64 * 320 * 2);
    t.forward(p.data(), gh, gw, out);
    return Row(out.host<uint16_t>(), out.host<uint16_t>() + size_t(gh * gw / 4) * 320);
  };
  const Row a = pixels(140, 31), b = pixels(36, 32);
  VisionTower alone(dir, {.max_patches = 256, .config = small()});
  const Row wa = run(alone, a, 10, 14), wb = run(alone, b, 6, 6);
  tower.forward(Row(size_t(2304) * 1536, 0x7f80).data(), 48, 48, out);
  check(run(tower, a, 10, 14) == wa && run(tower, b, 6, 6) == wb && run(tower, a, 10, 14) == wa && distance(wa.data(), want.forward(a, 10, 14)) <= 0.008,
        "the whole tower after a picture of infinities, two pictures in turn: the bits each has alone, and the right ones");
}

// The weights' buffers: in place where they can be; else counted, charged to the plan, and only then copied.
void test_weights(const std::string& dir) {
  size_t asked = ~size_t(0);
  const auto options = [&](WrapPages wrap = wrap_pages) {
    VisionTower::Options o{.max_patches = 256, .config = small()};
    o.copies = [&](size_t n) { asked = n; };
    o.wrap = wrap;
    return o;
  };
  const Row p = pixels(140, 7);
  Row first;
  {
    VisionTower t(dir, options());
    check(asked == 0 && t.copied_bytes() == 0 && t.wrapped_bytes() > 0, "tensors on 16 bytes are read in place, none copied");
    const uint16_t* o = t.embed(p.data(), 10, 14).host<uint16_t>();
    first.assign(o, o + 140 * 144);
  }
  const WrapPages refuses = [](id<MTLDevice>, void*, size_t) -> id<MTLBuffer> { return nil; };
  {
    VisionTower t(dir, options(refuses));
    check(asked > 0 && t.copied_bytes() == asked && t.wrapped_bytes() == 0, "Metal wraps none: all are copied, as many bytes as charged: " + std::to_string(asked));
    check(!std::memcmp(t.embed(p.data(), 10, 14).host<uint16_t>(), first.data(), first.size() * 2), "the copied tower gives the same bits");
  }
  // The fit again with that number: a plan that just fits with what the headers tell (no copy) does not with the copies.
  ragon::serve::MemoryPlan plan;
  plan.weights = size_t(20) << 30, plan.per_session = size_t(8) << 30;
  ragon::serve::metal_plan_pictures(plan, 0, 131072, true);
  const long avail = ragon::serve::metal_need_mb(plan, 1, 16384);
  check(ragon::serve::metal_session_plan(plan, uint64_t{64} << 30, avail, 0, 16384).empty() && plan.session_count == 1, "the plan fits without copies");
  const long wired = long(Queue::wired_bytes);
  VisionTower::Options o = options(refuses);
  o.copies = [&](size_t n) {
    asked = n;
    ragon::serve::metal_plan_pictures(plan, n, 131072, true);
    const std::string why = ragon::serve::metal_session_plan(plan, uint64_t{64} << 30, avail, 0, 16384);
    if (!why.empty()) throw std::runtime_error(why);
  };
  const std::string why = refusal([&] { VisionTower t(dir, std::move(o)); });
  check(why.find("is available: short by ") != std::string::npos, "with the copies it does not, and the tower is refused: " + why.substr(0, 60));
  check(long(Queue::wired_bytes) == wired, "a refused tower leaves no memory locked");
  const std::string shifted = make_temp_dir("metal-vision-shifted");
  ref::write_tower(shifted, small(), 2);
  {
    VisionTower t(shifted, options());
    check(asked > 0 && t.copied_bytes() == asked && t.wrapped_bytes() == 0, "tensors off 16 bytes are copied");
    check(!std::memcmp(t.embed(p.data(), 10, 14).host<uint16_t>(), first.data(), first.size() * 2), "and give the same bits");
  }
  std::filesystem::remove_all(shifted);
}

// The largest picture on the published width, in the workspace the plan charges; and a small one after it.
void test_largest(const std::string& dir) {
  const int side = 256, n = side * side;
  const long before = footprint_mb(false);
  VisionTower t(dir, {.max_patches = n, .workspace = ragon::serve::kPictureTowerBytes, .config = one_block()});
  const size_t used = t.workspace_bytes();
  check(used > 0 && used <= ragon::serve::kPictureTowerBytes, "the tower's buffers take " + std::to_string(used) + " of the " +
        std::to_string(ragon::serve::kPictureTowerBytes) + " bytes the plan charges");
  Row p = pixels(4096, 9);  // the same 4,096 patches again and again, each time with another first value
  p.resize(size_t(n) * 1536);
  for (size_t i = 4096 * 1536; i < p.size(); ++i) p[i] = p[i - 4096 * 1536];
  for (int i = 0; i < n; ++i) p[size_t(i) * 1536] = ref::bf16(float(i % 251) / 64);
  const ref::Tower want(dir, one_block());
  const long pixels_mb = long(p.size() * 2 >> 20), rows_mb = 160;
  const View x = t.embed(p.data(), side, side);
  const uint16_t* got = x.host<uint16_t>();
  Queue out_queue;  // the rows' buffer is the caller's: 160 MiB, charged on their own
  out_queue.open();
  for (const int first : {0, 8188, 40000, n - 8}) {
    const Row some(p.begin() + long(first) * 1536, p.begin() + long(first + 8) * 1536);
    same(got + size_t(first) * 1152, want.embed(some, side, side, first), "256 x 256 patches, rows from " + std::to_string(first), true);
  }
  // A stream that repeats after 1,021 rows, a prime: no two tiles hold the same rows, and the reference projects only these.
  const size_t once = size_t(1021) * 1152;
  const Row stream(got, got + once);
  for (size_t i = once; i < size_t(n) * 1152; ++i) x.host<uint16_t>()[i] = stream[i % once];
  const auto start = std::chrono::steady_clock::now();
  const uint16_t* attended = t.attend(0).host<uint16_t>();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const View rows_out = out_queue.alloc(size_t(n) / 4 * 5120 * 2);
  Row after_block;
  {
    const std::vector<size_t> some{0, 8191, 8192, size_t(n) - 1};
    const uint16_t* y = t.block(0).host<uint16_t>();
    for (const size_t r : some) after_block.insert(after_block.end(), y + r * 1152, y + (r + 1) * 1152);
  }
  // Windows on both sides of the merger's chunks, and the last.
  Row windows, merged;
  t.merge(rows_out);
  for (const size_t w : {size_t(0), size_t(8191), size_t(8192), size_t(n) / 4 - 1}) {
    windows.insert(windows.end(), x.host<uint16_t>() + w * 4608, x.host<uint16_t>() + (w + 1) * 4608);
    merged.insert(merged.end(), rows_out.host<uint16_t>() + w * 5120, rows_out.host<uint16_t>() + (w + 1) * 5120);
  }
  const long most = footprint_mb(true);
  {  // four patches, each over all 65,536
    const std::vector<size_t> rows{0, 8191, 8192, size_t(n) - 1};
    Row some;
    for (const size_t r : rows) some.insert(some.end(), attended + r * 1152, attended + (r + 1) * 1152);
    near(some.data(), want.attention(stream, 0, side, rows, size_t(n)), "attention over 256 x 256 patches, in " + std::to_string(seconds) + " s");
    near(after_block.data(), want.block(stream, 0, side, rows, size_t(n)), "a block over 256 x 256 patches");
    near(merged.data(), want.merge(windows), "the merger over 256 x 256 patches");
  }
  // The wrapped weights are the file's pages; `p` and its first 12 MB are this test's, and 64 MB are for Metal and the rest.
  check(before >= 0 && most - before - pixels_mb - rows_mb <= long(ragon::serve::kPictureTowerBytes >> 20) + 64,
        "the process grew by " + std::to_string(most - before - pixels_mb - rows_mb) + " MB beside the pixels and the rows");
  const Row s = pixels(140, 10);
  const auto run = [&](VisionTower& tower) {
    tower.forward(s.data(), 10, 14, rows_out);
    return Row(rows_out.host<uint16_t>(), rows_out.host<uint16_t>() + 35 * 5120);
  };
  const Row after = run(t);
  VisionTower alone(dir, {.max_patches = 256, .config = one_block()});
  check(run(alone) == after, "a small picture after the largest: the bits it has alone");
  const std::string why = refusal([&] { VisionTower less(dir, {.max_patches = n, .workspace = used - 16384, .config = one_block()}); });
  check(why.find("of what was admitted") != std::string::npos, "a page less than it takes: refused, " + why);
}

// ---- what Metal refuses, and what fails after work was submitted ----

// Another implementation of an Objective-C method while it lives: Metal's own objects then refuse on demand.
class Swap {
 public:
  Swap(Class c, SEL name, id block) : method_(class_getInstanceMethod(c, name)), fake_(imp_implementationWithBlock(block)) {
    before = method_setImplementation(method_, fake_);
  }
  ~Swap() {
    method_setImplementation(method_, before);
    imp_removeBlock(fake_);
  }
  Swap(const Swap&) = delete;
  Swap& operator=(const Swap&) = delete;
  IMP before = nullptr;

 private:
  Method method_;
  IMP fake_;
};

enum class Fault { none, no_memory, no_buffer, no_encoder, failed, no_commit, no_wait };
struct FaultCase {
  Fault kind;
  const char* text;        // what the caller is told
  const char* where = "";  // tells two cases of one text apart
};

// Ends a wait that nothing else would end, for a buffer that Metal never took: hands it over 2 s after it was refused.
class Watchdog {
 public:
  void start(std::function<void()> hand_over) {
    stopped_ = late_ = false;
    thread_ = std::thread([this, hand_over = std::move(hand_over)] {
      std::unique_lock lock(mutex_);
      if (wake_.wait_for(lock, std::chrono::seconds(2), [this] { return stopped_; })) return;
      late_ = true;
      hand_over();
    });
  }
  // Whether it had to.
  bool stop() {
    if (!thread_.joinable()) return false;
    {
      const std::lock_guard lock(mutex_);
      stopped_ = true;
    }
    wake_.notify_one();
    thread_.join();
    return late_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable wake_;
  std::thread thread_;
  bool stopped_ = false, late_ = false;
};

// Fails a whole picture at its first command buffer, at its second, and so on to the last. The buffer before that one is
// held on the GPU for 50 ms, so that work nobody waited for is still unfinished when the error arrives.
void test_faults(const std::string& dir, const std::vector<FaultCase>& faults) {
  const int side = 184;  // attention in 2 parts, the MLP in 5 and the merger in 2
  const Row large = pixels(size_t(side) * side, 61), small_one = pixels(140, 62);
  Queue caller;
  caller.open();
  const View out = caller.alloc(size_t(side) * side / 4 * 320 * 2), rows = caller.alloc(64 * 320 * 2);
  VisionTower tower(dir, {.max_patches = side * side, .config = small()});
  const auto picture = [&] {
    std::memset(rows.host<char>(), 0x7f, 64 * 320 * 2);
    tower.forward(small_one.data(), 10, 14, rows);
    return Row(rows.host<uint16_t>(), rows.host<uint16_t>() + 35 * 320);
  };
  const Row alone = picture();

  __block Fault fault = Fault::none;
  __block int point = 0, made = 0, encoders = 0;
  __block std::vector<id<MTLCommandBuffer>> committed;
  __block std::vector<std::thread> releases;
  __block uint64_t held = 0;
  __block bool waits_raise = false;
  Watchdog watchdog;
  Watchdog* const dog = &watchdog;
  id<MTLSharedEvent> event = [caller.dev newSharedEvent];
  id<MTLCommandBuffer> any = [caller.q commandBuffer];
  const Class queue_class = object_getClass(caller.q), buffer_class = object_getClass(any);
  const SEL make = @selector(commandBuffer), encode = @selector(computeCommandEncoderWithDispatchType:), commit = @selector(commit),
            status = @selector(status), error = @selector(error), wait = @selector(waitUntilCompleted);
  __block IMP make_ = nullptr, encode_ = nullptr, commit_ = nullptr, status_ = nullptr, error_ = nullptr, wait_ = nullptr;
  const auto victim = ^bool(id b) {
    return fault == Fault::failed && committed.size() >= size_t(point) && committed[size_t(point) - 1] == b;
  };
  const Swap s1(queue_class, make, ^id(id self) {
    ++made;
    if (made == point && (fault == Fault::no_memory || fault == Fault::no_wait)) {
      waits_raise = fault == Fault::no_wait;  // from here on only the cleanup waits
      throw std::bad_alloc();
    }
    if (made == point && fault == Fault::no_buffer) return nil;
    return reinterpret_cast<id (*)(id, SEL)>(make_)(self, make);
  });
  make_ = s1.before;
  const Swap s2(buffer_class, encode, ^id(id self, MTLDispatchType type) {
    if (++encoders == point && fault == Fault::no_encoder) return nil;
    return reinterpret_cast<id (*)(id, SEL, MTLDispatchType)>(encode_)(self, encode, type);
  });
  encode_ = s2.before;
  const Swap s3(buffer_class, commit, ^void(id self) {
    if (fault == Fault::no_commit && committed.size() + 1 == size_t(point)) {
      const IMP real = commit_;
      dog->start([self, real] { reinterpret_cast<void (*)(id, SEL)>(real)(self, @selector(commit)); });
      throw std::bad_alloc();
    }
    committed.push_back(self);
    if (fault != Fault::none && committed.size() + 1 == size_t(point)) {
      const uint64_t value = ++held;
      [self encodeWaitForEvent:event value:value];
      releases.emplace_back([event, value] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        event.signaledValue = value;
      });
    }
    reinterpret_cast<void (*)(id, SEL)>(commit_)(self, commit);
  });
  commit_ = s3.before;
  const Swap s4(buffer_class, status, ^MTLCommandBufferStatus(id self) {
    if (victim(self)) return MTLCommandBufferStatusError;
    return reinterpret_cast<MTLCommandBufferStatus (*)(id, SEL)>(status_)(self, status);
  });
  status_ = s4.before;
  const Swap s5(buffer_class, error, ^NSError*(id self) {
    if (victim(self)) return [NSError errorWithDomain:@"test" code:1 userInfo:@{NSLocalizedDescriptionKey : @"made to fail"}];
    return reinterpret_cast<NSError* (*)(id, SEL)>(error_)(self, error);
  });
  error_ = s5.before;
  const Swap s6(buffer_class, wait, ^void(id self) {
    if (waits_raise) throw std::runtime_error("a wait of the cleanup raised");
    reinterpret_cast<void (*)(id, SEL)>(wait_)(self, wait);
  });
  wait_ = s6.before;

  tower.forward(large.data(), side, side, out);
  const int buffers = made;
  check(buffers == 1 + 3 * (2 + 5) + 2 && committed.size() == size_t(buffers) && encoders == buffers,
        "a picture of 184 x 184 takes " + std::to_string(buffers) + " command buffers of one encoder");
  for (const auto& [kind, text, where] : faults) {
    int reported = 0, finished = 0, right = 0;
    for (point = 1; point <= buffers; ++point) {
      @autoreleasepool {
        made = encoders = 0;
        committed.clear();
        fault = kind;
        const std::string why = refusal([&] { tower.forward(large.data(), side, side, out); });
        fault = Fault::none;
        waits_raise = false;
        reported += !dog->stop() && why.find(text) != std::string::npos;
        bool all = true;
        for (id<MTLCommandBuffer> b : committed) all &= [b status] == MTLCommandBufferStatusCompleted;
        finished += all;
        right += picture() == alone;
        for (std::thread& t : releases) t.join();
        releases.clear();
      }
    }
    const std::string name = std::string("a picture that ends with \"") + text + "\"" + where + " at any of its " + std::to_string(buffers) + " buffers: ";
    check(reported == buffers, name + "the caller gets the error, " + std::to_string(reported) + " times");
    check(finished == buffers, name + "all that was submitted has finished by then, " + std::to_string(finished) + " times");
    check(right == buffers, name + "the next picture has the right bits, " + std::to_string(right) + " times");
  }
}

void test_no_queue(const std::string& dir) {
  Queue q;
  q.open();
  const Swap none(object_getClass(q.dev), @selector(newCommandQueue), ^id(id) { return nil; });
  const std::string why = refusal([&] { VisionTower t(dir, {.max_patches = 256, .config = small()}); });
  check(why.find("no command queue") != std::string::npos, "Metal gives no command queue: no tower, " + why);
}

}  // namespace

int main() {
  const std::string dir = make_temp_dir("metal-vision"), wide = make_temp_dir("metal-vision-wide");
  ref::write_tower(dir, small());
  ref::write_tower(wide, one_block());
  {
    Queue q;
    vision_kernels::open(q);
    test_projection(q);
    test_norm(q);
    test_rotary(q);
    test_attention(q);
    test_activations(q);
    test_residual(q);
  }
  test_embed(dir);
  test_attend(dir);
  test_blocks(dir);
  test_weights(dir);
  test_largest(wide);
  test_no_queue(dir);
  test_faults(dir, {{Fault::no_memory, std::bad_alloc().what()}, {Fault::no_buffer, "no command buffer"}, {Fault::no_encoder, "no encoder"}});
  test_faults(dir, {{Fault::no_commit, std::bad_alloc().what(), " out of the commit"},
                    {Fault::no_wait, std::bad_alloc().what(), ", and whose cleanup's waits raise too,"}});
  test_faults(dir, {{Fault::failed, "command buffer: made to fail"}});
  std::filesystem::remove_all(dir);
  std::filesystem::remove_all(wide);
  std::printf("metal_vision: %d checks, %d failed\n", checks, failures);
  return failures ? 1 : 0;
}
