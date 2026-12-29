#pragma once
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "advisor/packed_half.hpp"
#ifdef RAGON_BACKEND_HIP
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include "backend/error.hpp"
#include "backend/runtime.hpp"

namespace ragon::advisor {
inline void packed_check(gpu::Error err) {
  if (err != gpu::kSuccess) gpu::throw_error(err, "packed stage");
}

inline void packed_zero(void* dst, size_t n) {
#ifdef RAGON_BACKEND_HIP
  packed_check(hipMemset(dst, 0, n));
#else
  packed_check(cudaMemset(dst, 0, n));
#endif
}
class PackedBuffer {
 public:
  PackedBuffer() = default;
  PackedBuffer(const PackedBuffer&) = delete;
  PackedBuffer& operator=(const PackedBuffer&) = delete;
  ~PackedBuffer() {
    if (data) {
      if (pinned)
        (void)gpu::host_free(data);
      else
        (void)gpu::device_free(data);
    }
  }
  void allocate(size_t size, bool host = false) {
    pinned = host;
    if (host)
      packed_check(gpu::host_alloc(reinterpret_cast<void**>(&data), size, gpu::kHostAllocDefault));
    else
      packed_check(gpu::device_alloc(&data, size));
  }
  uint8_t* data = nullptr;

 private:
  bool pinned = false;
};

template <class Op>
__global__ void packed_kernel(int count, Op op) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < count) op(i);
}
struct DeviceLaunch {
  template <class Op>
  void operator()(int count, Op op) const {
    packed_kernel<<<(count + 127) / 128, 128>>>(count, op);
    packed_check(gpu::last_error());
  }
};
struct Retile {
  uint8_t* dest;
  const uint8_t *values, *scales;
  __device__ void operator()(int b) const {
    for (int i = 0; i < 8; ++i) dest[b * 9 + i] = values[b * 8 + i];
    dest[b * 9 + 8] = scales[b];
  }
};
// Makes the runtime take its own memory before the first window: small uses of each kind of allocation, copy, fill and
// kernel that a load makes, in four rounds, because it takes a part only at the third fill and none in 4,096 of each. Its
// shared memory stays after a free: 74,752,000 bytes before and after freeing two blocks. Two further blocks of 4 KiB took
// 983,040 bytes once on Windows; a load makes none after this, and none of its steps added a byte beyond its windows.
inline void packed_start() {
  constexpr size_t size = 4096, values = 2048, scales = 3072;
  constexpr int tiles = 128;
  std::array<uint8_t, size> plain{};
  PackedBuffer host, device;
  host.allocate(size, true);
  std::memset(host.data, 0, size);
  device.allocate(size);
  for (int round = 0; round < 4; ++round) {
    packed_zero(device.data, size);
    packed_check(gpu::device_sync());
    packed_check(gpu::memcpy_sync(device.data, host.data, size, gpu::kH2D));
    packed_check(gpu::memcpy_sync(device.data, plain.data(), size, gpu::kH2D));
    DeviceLaunch{}(tiles, Retile{device.data, device.data + values, device.data + scales});
    packed_check(gpu::device_sync());
    packed_check(gpu::memcpy_sync(plain.data(), device.data, size, gpu::kD2H));
  }
}
class PackedDevice final : public PackedDestination {
 public:
  PackedDevice(size_t bytes, size_t window, const std::function<void()>& guard,
               const std::function<void()>& after_pin) {
    for (auto& h : staging) {
      h.allocate(window, true);
      std::memset(h.data, 0, window);
      after_pin();
    }
    weights.allocate(bytes);
    guard();
    for (auto& d : temporary) {
      d.allocate(window);
      packed_zero(d.data, window);
      packed_check(gpu::device_sync());
      guard();
    }
  }
  uint8_t* host(size_t lane) override { return staging.at(lane).data; }
  uintptr_t address(size_t off) const override { return reinterpret_cast<uintptr_t>(weights.data + off); }
  void copy(size_t off, const void* src, size_t n) override {
    packed_check(gpu::memcpy_sync(weights.data + off, src, n, gpu::kH2D));
  }
  void tiles(size_t off, const void* v, const void* s, size_t count) override {
    packed_check(gpu::memcpy_sync(temporary[0].data, v, count * 8, gpu::kH2D));
    packed_check(gpu::memcpy_sync(temporary[1].data, s, count, gpu::kH2D));
    DeviceLaunch{}(int(count), Retile{weights.data + off, temporary[0].data, temporary[1].data});
    packed_check(gpu::device_sync());
  }

 private:
  PackedBuffer weights;
  std::array<PackedBuffer, packed_lanes> staging;
  std::array<PackedBuffer, 2> temporary;
};
}  // namespace ragon::advisor
