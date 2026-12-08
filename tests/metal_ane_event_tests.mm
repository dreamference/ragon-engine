// Quick check of the Neural Engine hand-off on one shared event: no model weights (random ones, 256 wide). As the
// prefill does (Model::ane_send/ane_recv), a command buffer that writes an input ends with the signal and is committed
// there, and the one that reads the output starts with the wait; every job is queued and every command buffer
// committed before the first runs, so a job that started before its signal would read the previous input and fail.
// Then the retire rule: a job that cannot run raises the event past every value, the GPU's waits pass, ok() is false.
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backend/metal/ane_ffn.hpp"

using namespace ragon::metal;

static int fails = 0;
#define CHECK(c)                                              \
  do {                                                        \
    if (!(c)) {                                               \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
      ++fails;                                                \
    }                                                         \
  } while (0)

static uint16_t h16(float f) {
  __fp16 h = __fp16(f);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
static float f16(uint16_t u) {
  __fp16 h;
  std::memcpy(&h, &u, 2);
  return float(h);
}

int main() {
  @autoreleasepool {
    const int H = 256, NE = 256, R = 64, ROUNDS = 3;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::printf("SKIP: no Metal device\n");
      return 0;
    }
    std::string why;
    auto f = ane::Ffn::open((__bridge void*)dev, H, R, false, &why);
    if (!f) {
      std::printf("SKIP: no Neural Engine split: %s\n", why.c_str());
      return 0;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> g(size_t(NE) * H), u(size_t(NE) * H), d(size_t(H) * NE);
    std::vector<float> gf(g.size()), uf(u.size()), df(d.size());
    const float sw = 1.0f / std::sqrt(float(H)), sd = 1.0f / std::sqrt(float(NE));
    for (size_t i = 0; i < g.size(); ++i) g[i] = h16(nd(rng) * sw), gf[i] = f16(g[i]);
    for (size_t i = 0; i < u.size(); ++i) u[i] = h16(nd(rng) * sw), uf[i] = f16(u[i]);
    for (size_t i = 0; i < d.size(); ++i) d[i] = h16(nd(rng) * sd), df[i] = f16(d[i]);
    CHECK(f->add_layer(0, NE, g.data(), u.data(), d.data(), 1.0f, 1.0f, 1.0f, &why));
    if (fails) {
      std::printf("FAIL: compile: %s\n", why.c_str());
      return 1;
    }
    CHECK(f->run(0) >= 0);  // the CPU-driven evaluation (calibration)

    const size_t sb = size_t(H) * R * 2;
    id<MTLBuffer> in = [dev newBufferWithBytesNoCopy:f->in() length:sb options:MTLResourceStorageModeShared deallocator:nil];
    id<MTLBuffer> out = [dev newBufferWithBytesNoCopy:const_cast<uint16_t*>(f->out()) length:sb options:MTLResourceStorageModeShared deallocator:nil];
    CHECK(in && out);
    id<MTLBuffer> src = [dev newBufferWithLength:sb * ROUNDS options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst = [dev newBufferWithLength:sb * ROUNDS options:MTLResourceStorageModeShared];
    std::vector<float> x(size_t(ROUNDS) * H * R);
    uint16_t* sp = static_cast<uint16_t*>([src contents]);
    for (size_t i = 0; i < x.size(); ++i) sp[i] = h16(nd(rng)), x[i] = f16(sp[i]);
    std::memset(f->in(), 0, sb);
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)f->event();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    for (int r = 0; r < ROUNDS; ++r) {
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b copyFromBuffer:src sourceOffset:sb * r toBuffer:in destinationOffset:0 size:sb];
      [b endEncoding];
      const uint64_t v = f->enqueue(0);
      [cb encodeSignalEvent:ev value:v];
      [cb commit];
      cb = [q commandBuffer];
      [cb encodeWaitForEvent:ev value:v + 1];
      b = [cb blitCommandEncoder];
      [b copyFromBuffer:out sourceOffset:0 toBuffer:dst destinationOffset:sb * r size:sb];
      [b endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);
    CHECK(f->ok(true));
    // CPU reference over the half weights (the slice runs int8 weights: 1/127 of the row max per weight)
    const uint16_t* dp = static_cast<const uint16_t*>([dst contents]);
    double err = 0, ref = 0;
    std::vector<float> a(NE);
    for (int r = 0; r < ROUNDS; ++r)
      for (int t = 0; t < R; ++t) {
        auto xi = [&](int c) { return x[(size_t(r) * H + c) * R + t]; };  // [H][R] channel-major
        for (int n = 0; n < NE; ++n) {
          float s1 = 0, s2 = 0;
          for (int c = 0; c < H; ++c) s1 += gf[size_t(n) * H + c] * xi(c), s2 += uf[size_t(n) * H + c] * xi(c);
          a[n] = s1 / (1.0f + std::exp(-s1)) * s2;
        }
        for (int c = 0; c < H; ++c) {
          float y = 0;
          for (int n = 0; n < NE; ++n) y += df[size_t(c) * NE + n] * a[n];
          const float o = f16(dp[(size_t(r) * H + c) * R + t]);
          err += double(o - y) * (o - y);
          ref += double(y) * y;
        }
      }
    const double rel = std::sqrt(err / std::max(ref, 1e-30));
    std::printf("event hand-off: %d rounds committed before the first ran, relative error %.4f\n", ROUNDS, rel);
    CHECK(rel < 0.03);  // int8 weights and fp16 activations: about 0.01

    // Timing (printed, not checked): one job driven from the CPU against the same job handed off by the GPU, 32 in a
    // row (each command buffer waits for the job before and signals the next, as the prefill's).
    {
      double cpu = 1e30;
      for (int r = 0; r < 5; ++r) cpu = std::min(cpu, f->run(0));
      const int N = 32;
      std::vector<id<MTLCommandBuffer>> cbs;
      uint64_t w = 0;
      for (int r = 0; r <= N; ++r) {
        id<MTLCommandBuffer> c = [q commandBuffer];
        if (w) [c encodeWaitForEvent:ev value:w];
        if (r < N) {
          const uint64_t v = f->enqueue(0);
          [c encodeSignalEvent:ev value:v];
          w = v + 1;
        }
        cbs.push_back(c);
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (id<MTLCommandBuffer> c : cbs) [c commit];
      [cbs.back() waitUntilCompleted];
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      CHECK(f->ok(true));
      std::printf("timing: CPU-driven job %.3f ms; GPU hand-off %.3f ms a job (%d chained command buffers)\n", cpu, ms / N, N);
    }

    // Retire: layer 9 has no slice, so its job cannot be queued; the event passes every value at once.
    id<MTLCommandBuffer> cb1 = [q commandBuffer], cb2 = [q commandBuffer];
    const uint64_t v = f->enqueue(9);
    [cb1 encodeSignalEvent:ev value:v];
    [cb2 encodeWaitForEvent:ev value:v + 1];
    const auto t0 = std::chrono::steady_clock::now();
    [cb1 commit];
    [cb2 commit];
    [cb2 waitUntilCompleted];
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK([cb2 status] == MTLCommandBufferStatusCompleted);
    CHECK(s < 2.5);
    CHECK(!f->ok());
    CHECK(!f->reason().empty());
    std::printf("retire: GPU wait passed in %.3f s: %s\n", s, f->reason().c_str());
  }
  std::printf(fails ? "metal_ane_event: %d failures\n" : "metal_ane_event: all passed\n", fails);
  return fails ? 1 : 0;
}
