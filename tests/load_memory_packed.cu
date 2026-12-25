// The packed stage's destination for load_memory_tests.cpp: its kernels need the device compiler.
#include <functional>
#include <vector>

#include "advisor/packed_device.cuh"

void load_packed_stage() {
  ragon::advisor::PackedDevice d(4096, 1024, [] {}, [] {});
  const std::vector<uint8_t> values(64), scales(8);
  d.tiles(0, values.data(), scales.data(), scales.size());
  d.copy(128, values.data(), values.size());
}
