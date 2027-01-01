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
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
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
  const long pixels_mb = long(p.size() * 2 >> 20);
  const uint16_t* got = t.embed(p.data(), side, side).host<uint16_t>();
  const long most = footprint_mb(true);
  for (const int first : {0, 8188, 40000, n - 8}) {
    const Row some(p.begin() + long(first) * 1536, p.begin() + long(first + 8) * 1536);
    same(got + size_t(first) * 1152, want.embed(some, side, side, first), "256 x 256 patches, rows from " + std::to_string(first), true);
  }
  // The wrapped weights are the file's pages; `p` and its first 12 MB are this test's, and 64 MB are for Metal and the rest.
  check(before >= 0 && most - before - pixels_mb <= long(ragon::serve::kPictureTowerBytes >> 20) + 64,
        "the process grew by " + std::to_string(most - before - pixels_mb) + " MB beside the pixels");
  const Row s = pixels(140, 10);
  const Row after(t.embed(s.data(), 10, 14).host<uint16_t>(), t.embed(s.data(), 10, 14).host<uint16_t>() + 140 * 1152);
  VisionTower alone(dir, {.max_patches = 256, .config = one_block()});
  check(!std::memcmp(alone.embed(s.data(), 10, 14).host<uint16_t>(), after.data(), after.size() * 2), "a small picture after the largest: the bits it has alone");
  const std::string why = refusal([&] { VisionTower less(dir, {.max_patches = n, .workspace = used - 16384, .config = one_block()}); });
  check(why.find("of what was admitted") != std::string::npos, "a page less than it takes: refused, " + why);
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
  }
  test_embed(dir);
  test_weights(dir);
  test_largest(wide);
  std::filesystem::remove_all(dir);
  std::filesystem::remove_all(wide);
  std::printf("metal_vision: %d checks, %d failed\n", checks, failures);
  return failures ? 1 : 0;
}
