// What src/backend/hip/mem_info.cpp takes of the HIP runtime, for the pair CLI fixture: one device, always there.
#pragma once
#include <cstddef>

enum hipError_t { hipSuccess = 0, hipErrorUnknown = 999 };
struct hipDeviceProp_t {
  char luid[8];
};
inline hipError_t hipGetDevice(int* device) { return *device = 0, hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int) { return hipSuccess; }

namespace ragon::gpu {
using Error = hipError_t;
inline constexpr Error kSuccess = hipSuccess;
Error mem_info(size_t* free_b, size_t* total_b);
Error shared_usage(size_t* bytes);
Error own_memory(size_t* free_b, size_t* total_b);
}  // namespace ragon::gpu
