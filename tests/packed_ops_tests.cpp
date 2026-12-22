#include <cstdio>

#include "packed_ops_cases.hpp"
#ifdef PACKED_GPU
#include "advisor/packed_device.cuh"
#endif

int main() {
  using namespace ragon::advisor;
  int failures[4]{};
#ifdef PACKED_GPU
  PackedBuffer result;
  result.allocate(sizeof failures);
  DeviceLaunch{}(4, packed::OperatorCase{reinterpret_cast<int*>(result.data)});
  packed_check(ragon::gpu::memcpy_sync(failures, result.data, sizeof failures, ragon::gpu::kD2H));
#else
  for (int i = 0; i < 4; ++i) packed::OperatorCase{failures}(i);
#endif
  const char* kinds[]{"linear", "mHC", "KDA", "dense"};
  int failed = 0;
  for (int k = 0; k < 4; ++k) {
    std::printf("%s: %s\n", kinds[k], failures[k] ? "FAIL" : "pass");
    failed += failures[k];
  }
  return failed != 0;
}
