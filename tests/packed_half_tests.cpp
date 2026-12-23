#include <array>
#include <cstring>
#include <memory>
#include <utility>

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
  std::array<std::vector<uint8_t>, 4> windows;
  CpuDestination(size_t bytes, size_t window) : weights(bytes) { windows.fill(std::vector<uint8_t>(window)); }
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
  if (argc != 7 && argc != 8) return 2;
  const std::string pack = argv[1], pin = argv[3];
  auto half = PackedHalf::open(pack, std::stoi(argv[2]), pin);
  Reference reference(argv[4], argv[5], pin);
  std::ifstream config(pack + "/config.json");
  const auto geometry = Geometry::read(Json::parse(config));
  const size_t workspace = half.runtime();  // the budget and the context of a real half
  // A small window cuts every tensor of a small pack.
  const size_t window = half.weights >> 30 ? packed_window : 256;
#ifdef PACKED_GPU
  PackedDevice dst(half.weights, window, [] {}, [] {});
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
  CpuDestination dst(half.weights, window);
  const auto buf = std::make_unique_for_overwrite<uint8_t[]>(workspace);
  Workspace mem{buf.get(), workspace};
  CpuLaunch launch;
  auto read = [](void* to, const void* from, size_t n) { std::memcpy(to, from, n); };
  auto write = read;
  auto clear = [](void* to, size_t n) { std::memset(to, 0, n); };
#endif
  upload_half(half, dst, window, [] {});
  projection_check(half, dst, mem, launch, read, write);
  HalfProbe probe(half, dst, geometry, mem, Device{launch, read, write, clear}, reference, 65536,
                  std::stoi(argv[6]));
  if (argc == 7) {
    Journal journal({}, "");
    return check_half(probe, journal, [] { return false; });
  }
  // With a work directory every block ends after one layer, and a new record continues it.
  const fs::path work = argv[7];
  int result, blocks = 0;
  do {
    bool started = false;
    Journal journal(work, pin);
    result = check_half(probe, journal, [&] { return std::exchange(started, true); });
    ++blocks;
  } while (result == 75);
  check(blocks == int(probe.layers().size()) + probe.back(), "the blocks do not match the layers");
  auto refused = [&](const std::string& owner) {
    try {
      Journal(work, owner).rows(reference.tokens.size() * 4 * 32);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  check(!refused(pin) && refused("another pack"), "the record's owner is not checked");
  const auto rows = work / ("rows-" + std::to_string(probe.layers().back()) + ".bf16");
  std::fstream(rows, std::ios::in | std::ios::out | std::ios::binary).put('\x55').put('\x55');
  check(refused(pin), "damaged rows are not refused");
  return result;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
