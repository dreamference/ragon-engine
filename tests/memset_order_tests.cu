// gpu::memset_sync's contract (BACKEND §7): when it returns, the fill is done, so work queued afterwards on any stream,
// including the engine's non-blocking streams, sees the filled bytes and nothing the fill writes lands later. A bare
// cudaMemset / hipMemset on device memory returns before the fill ends and orders only the legacy null stream; a
// non-blocking stream does not wait for it. On a fresh multi-GB allocation (the KV pool on Windows HIP) the fill ran
// for seconds and zeroed KV the first prefill had already written.
// The test allocates a fresh buffer (argument 1: MB, default 1024), fills it with memset_sync, then at once writes
// marks across it on a non-blocking stream; every mark must survive. It also prints how long a device sync waited
// after memset_sync returned (0 ms when the contract holds).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "backend/runtime.hpp"

namespace gpu = ragon::gpu;

static bool ok(gpu::Error e, const char* what) {
  if (e == gpu::kSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", what, gpu::error_string(e));
  return false;
}

int main(int argc, char** argv) {
  const size_t mb = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 3;
  const size_t bytes = mb << 20;
  constexpr int kMarks = 64;
  constexpr size_t kMark = 4096;
  gpu::Stream s = nullptr;
  if (!ok(gpu::stream_create(&s, gpu::kStreamNonBlocking), "stream")) return 2;
  int bad_total = 0;
  for (int r = 0; r < rounds; ++r) {
    unsigned char* p = nullptr;
    if (!ok(gpu::device_alloc(&p, bytes), "alloc")) return 2;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ok(gpu::memset_sync(p, 0, bytes), "memset_sync")) return 2;
    const auto t1 = std::chrono::steady_clock::now();
    // The marks, last first: the fill reaches the end of the buffer last.
    for (int i = kMarks - 1; i >= 0; --i) {
      const size_t at = (bytes - kMark) / (kMarks - 1) * size_t(i);
      if (!ok(gpu::memset_async(p + at, 0x5A, kMark, s), "mark")) return 2;
    }
    if (!ok(gpu::stream_sync(s), "stream sync")) return 2;
    const auto t2 = std::chrono::steady_clock::now();
    if (!ok(gpu::device_sync(), "device sync")) return 2;
    const auto t3 = std::chrono::steady_clock::now();
    int bad = 0;
    std::vector<unsigned char> h(kMark);
    for (int i = 0; i < kMarks; ++i) {
      const size_t at = (bytes - kMark) / (kMarks - 1) * size_t(i);
      if (!ok(gpu::memcpy_sync(h.data(), p + at, kMark, gpu::kD2H), "read back")) return 2;
      for (unsigned char b : h)
        if (b != 0x5A) {
          ++bad;
          break;
        }
    }
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("round %d: %zu MB, memset_sync returned after %.1f ms, marks done %.1f ms later, device sync waited "
                "%.1f ms more; %d of %d marks lost\n",
                r, mb, ms(t0, t1), ms(t1, t2), ms(t2, t3), bad, kMarks);
    bad_total += bad;
    gpu::device_free(p);
  }
  gpu::stream_destroy(s);
  std::printf(bad_total ? "FAIL: work on a non-blocking stream ran before memset_sync's fill ended\n" : "PASS\n");
  return bad_total ? 1 : 0;
}
