#include <cstdio>

#include "packed_ops_cases.hpp"
#ifdef PACKED_GPU
#include "advisor/packed_device.cuh"
#endif

int main() {
  using namespace ragon::advisor;
  constexpr int count = sizeof packed::kCases / sizeof *packed::kCases;
  int failures[count]{};
#ifdef PACKED_GPU
  packed_start();
  PackedBuffer result;
  result.allocate(sizeof failures);
  DeviceLaunch{}(count, packed::OperatorCase{reinterpret_cast<int*>(result.data)});
  packed_check(ragon::gpu::memcpy_sync(failures, result.data, sizeof failures, ragon::gpu::kD2H));
#else
  for (int i = 0; i < count; ++i) packed::OperatorCase{failures}(i);
#endif
  int failed = 0;
  for (int k = 0; k < count; ++k) {
    std::printf("%s: %s\n", packed::kCases[k], failures[k] ? "FAIL" : "pass");
    failed += failures[k];
  }
  return failed != 0;
}
