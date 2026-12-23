#include <array>

#include "advisor/packed_probe.hpp"
#ifdef PACKED_GPU
#include "advisor/packed_device.cuh"
#endif

namespace {
using namespace ragon::advisor;
using namespace packed;
#ifndef PACKED_GPU
struct CpuLaunch {
  template <class Op>
  void operator()(int count, Op op) const {
    for (int i = 0; i < count; ++i) op(i);
  }
};
struct CpuDestination : PackedDestination {
  std::vector<uint8_t> weights;
  std::array<std::array<uint8_t, 256>, 4> windows;
  explicit CpuDestination(size_t bytes) : weights(bytes) {}
  uint8_t* host(size_t lane) override { return windows.at(lane).data(); }
  uintptr_t address(size_t off) const override { return reinterpret_cast<uintptr_t>(weights.data() + off); }
  void copy(size_t off, const void* src, size_t n) override { std::memcpy(&weights.at(off), src, n); }
  void tiles(size_t off, const void* v, const void* s, size_t count) override {
    for (size_t i = 0; i < count; ++i) {
      copy(off + 9 * i, static_cast<const uint8_t*>(v) + 8 * i, 8);
      copy(off + 9 * i + 8, static_cast<const uint8_t*>(s) + i, 1);
    }
  }
};
#endif
}  // namespace
int main(int argc, char** argv) try {
  if (argc != 5) return 2;
  auto half = PackedHalf::open(argv[1], 0, argv[2]);
  Reference reference(argv[1], argv[3], argv[2]);
  constexpr size_t workspace = 1 << 20;
#ifdef PACKED_GPU
  PackedDevice dst(half.weights, 256, [] {}, [] {});
  PackedBuffer buf;
  buf.allocate(workspace);
  Workspace mem{buf.data, workspace};
  DeviceLaunch launch;
  auto read = [](void* to, const void* from, size_t n) {
    packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kD2H));
  };
  auto write = [](void* to, const void* from, size_t n) {
    packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kH2D));
  };
  auto clear = [](void* to, size_t n) {
#ifdef RAGON_BACKEND_HIP
    packed_check(hipMemset(to, 0, n));
#else
    packed_check(cudaMemset(to, 0, n));
#endif
  };
#else
  CpuDestination dst(half.weights);
  std::vector<uint8_t> buf(workspace);
  Workspace mem{buf.data(), workspace};
  CpuLaunch launch;
  auto read = [](void* to, const void* from, size_t n) { std::memcpy(to, from, n); };
  auto write = read;
  auto clear = [](void* to, size_t n) { std::memset(to, 0, n); };
#endif
  upload_half(half, dst, 256, [] {});
  projection_check(half, dst, mem, launch, read, write);
  compare_dense(half, dst, mem, launch, read, clear, reference, std::string(argv[4]) == "decode");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
