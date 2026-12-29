// The DXGI adapter as gpu::own_memory asks for it, for the pair CLI fixture on Linux and macOS. Its dedicated memory is
// FIXTURE_GPU_MIB MiB, 98304 without it. FIXTURE_ADAPTER_ERROR names the call that fails (factory, adapter, description,
// usage), from the start or, with FIXTURE_ADAPTER_ERROR_FROM, once that file exists: an adapter lost while a stage runs.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <unistd.h>

using HRESULT = int32_t;
struct LUID {
  uint32_t LowPart;
  int32_t HighPart;
};
#define FAILED(result) ((result) < 0)
#define __uuidof(type) 0  // the compiler's own on Windows; each call below knows the one interface it is asked for

inline bool fixture_adapter_fails(const char* call) {
  const char* const fails = std::getenv("FIXTURE_ADAPTER_ERROR");
  const char* const from = std::getenv("FIXTURE_ADAPTER_ERROR_FROM");
  return fails && !std::strcmp(fails, call) && (!from || ::access(from, F_OK) == 0);
}

struct DXGI_ADAPTER_DESC1 {
  uint64_t DedicatedVideoMemory;
};
struct DXGI_QUERY_VIDEO_MEMORY_INFO {
  uint64_t Budget, CurrentUsage;
};
enum { DXGI_MEMORY_SEGMENT_GROUP_LOCAL };

struct IDXGIAdapter3 {
  HRESULT GetDesc1(DXGI_ADAPTER_DESC1* desc) {
    const char* const total = std::getenv("FIXTURE_GPU_MIB");
    desc->DedicatedVideoMemory = uint64_t(total ? std::atol(total) : 98304) << 20;
    return fixture_adapter_fails("description") ? -1 : 0;
  }
  HRESULT QueryVideoMemoryInfo(int, int, DXGI_QUERY_VIDEO_MEMORY_INFO*) { return -1; }
  void Release() {}
};
struct IDXGIFactory4 {
  HRESULT EnumAdapterByLuid(LUID, int, void** adapter) {
    static IDXGIAdapter3 one;
    *adapter = &one;
    return fixture_adapter_fails("adapter") ? -1 : 0;
  }
  void Release() {}
};
inline HRESULT CreateDXGIFactory1(int, void** factory) {
  static IDXGIFactory4 one;
  *factory = &one;
  return fixture_adapter_fails("factory") ? -1 : 0;
}
