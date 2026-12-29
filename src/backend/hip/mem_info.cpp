// gpu::mem_info, gpu::shared_usage and gpu::own_memory on Windows (HIP builds), read from the adapter the HIP device
// runs on, found by its LUID; gpu::own_memory on Linux from the amdgpu driver's counters (at the end). mem_info is the DXGI budget: hipMemGetInfo reports the carve-out plus shared memory under WDDM and
// over-reports what the process may use (AMD §1.1); the budget (IDXGIAdapter3::QueryVideoMemoryInfo, local segment)
// is what the OS lets this process keep resident. No silent fallback: an adapter that cannot be found or queried is
// an error. own_memory and shared_usage hand its cause to their caller and write nothing: a stage of the advisor reads
// them at its start and every 100 ms, and a write to a full stderr that nobody reads would hold it for good.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winternl.h>  // NTSTATUS, which d3dkmthk.h uses and the lean windows.h leaves out
#include <d3dkmthk.h>
#include <dxgi1_4.h>

#include <cstdio>
#include <cstring>

#include "backend/hip/process_shared.hpp"
#include "backend/hip/runtime.hpp"

namespace ragon::gpu {
namespace {

// The error of a reading that failed in Windows and not in the HIP runtime, with its cause.
Error unread(const char** why, const char* cause) {
  *why = cause;
  return hipErrorUnknown;
}

// The DXGI adapter of the current HIP device and its LUID, or an error and in *why its cause.
Error find_adapter(IDXGIAdapter3** adapter, LUID* luid_out, const char** why) {
  int dev = 0;
  hipDeviceProp_t prop{};
  Error e = hipGetDevice(&dev);
  if (e == hipSuccess) e = hipGetDeviceProperties(&prop, dev);
  if (e != hipSuccess) {
    *why = hipGetErrorString(e);
    return e;
  }
  LUID luid{};
  static_assert(sizeof(luid) == sizeof(prop.luid));
  std::memcpy(&luid, prop.luid, sizeof(luid));
  IDXGIFactory4* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
    return unread(why, "memory info: no DXGI factory");
  const HRESULT found = factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(adapter));
  factory->Release();
  if (FAILED(found)) return unread(why, "memory info: no DXGI adapter with the HIP device's LUID");
  *luid_out = luid;
  return hipSuccess;
}

// Visits the adapter's memory segments as the graphics kernel counts them: with the bytes every process keeps resident
// there (18.6 MiB beside the counter "GPU Adapter Memory / Dedicated Usage"'s 18.6 on an idle Strix Halo), or, with
// `own_process`, those this process has committed there (73,388,032 shared bytes with 64 MiB pinned, the counter "GPU
// Process Memory / Shared Usage" the same). Every account may ask. The performance counters are refused to a service's
// (PDH_CANNOT_READ_NAME_STRINGS), so they are not used here.
template <class Visit>
bool read_segments(LUID luid, bool own_process, Visit visit) {
  D3DKMT_QUERYSTATISTICS adapter{};
  adapter.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
  adapter.AdapterLuid = luid;
  if (D3DKMTQueryStatistics(&adapter) < 0) return false;
  for (ULONG i = 0; i < adapter.QueryResult.AdapterInformation.NbSegments; ++i) {
    D3DKMT_QUERYSTATISTICS segment{};
    segment.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
    segment.AdapterLuid = luid;
    segment.QuerySegment.SegmentId = i;
    bool readable = D3DKMTQueryStatistics(&segment) >= 0;
    const auto& info = segment.QueryResult.SegmentInformation;
    const bool aperture = readable && info.Aperture;
    ULONGLONG bytes = info.BytesResident;
    if (readable && own_process) {
      D3DKMT_QUERYSTATISTICS own{};
      own.Type = D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT;
      own.AdapterLuid = luid;
      own.hProcess = GetCurrentProcess();
      own.QueryProcessSegment.SegmentId = i;
      readable = D3DKMTQueryStatistics(&own) >= 0;
      bytes = own.QueryResult.ProcessSegmentInformation.BytesCommitted;
    }
    visit(aperture, readable ? static_cast<long long>(bytes) : 0, readable);
  }
  return true;
}

}  // namespace

// Only ragon-serve's engine asks for it, and it says its own messages on stderr: so does this.
Error mem_info(size_t* free_b, size_t* total_b) {
  IDXGIAdapter3* adapter = nullptr;
  LUID luid{};
  const char* why = nullptr;
  if (Error e = find_adapter(&adapter, &luid, &why); e != hipSuccess) {
    std::fprintf(stderr, "%s\n", why);
    return e;
  }
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  const HRESULT queried = adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info);
  adapter->Release();
  if (FAILED(queried)) {
    std::fprintf(stderr, "memory info: the DXGI budget query failed\n");
    return hipErrorUnknown;
  }
  *total_b = static_cast<size_t>(info.Budget);
  *free_b = info.Budget > info.CurrentUsage ? static_cast<size_t>(info.Budget - info.CurrentUsage) : 0;
  return hipSuccess;
}

Error shared_usage(size_t* bytes, const char** why) {
  *bytes = 0;
  *why = nullptr;
  IDXGIAdapter3* adapter = nullptr;
  LUID luid{};
  if (Error e = find_adapter(&adapter, &luid, why); e != hipSuccess) return e;
  adapter->Release();
  const auto used = process_shared_usage([&](auto visit) { return read_segments(luid, true, visit); });
  if (used < 0) return unread(why, "memory info: this process's shared GPU memory is unreadable");
  *bytes = static_cast<size_t>(used);
  return hipSuccess;
}

// own_memory: the adapter's dedicated video memory (a carve-out's size, or the 512 MB to 2 GB an integrated GPU keeps
// when it borrows host memory) less what every process holds in it now (own_memory_readings).
Error own_memory(size_t* free_b, size_t* total_b, const char** why) {
  *free_b = *total_b = 0;
  *why = nullptr;
  IDXGIAdapter3* adapter = nullptr;
  LUID luid{};
  if (Error e = find_adapter(&adapter, &luid, why); e != hipSuccess) return e;
  DXGI_ADAPTER_DESC1 desc{};
  const HRESULT described = adapter->GetDesc1(&desc);
  adapter->Release();
  if (FAILED(described)) return unread(why, "memory info: the DXGI adapter description failed");
  const auto usage = [&] {
    return adapter_dedicated_usage([&](auto visit) { return read_segments(luid, false, visit); });
  };
  if (!own_memory_readings(static_cast<long long>(desc.DedicatedVideoMemory), usage, free_b, total_b))
    return unread(why, "memory info: the adapter's dedicated usage is unreadable");
  return hipSuccess;
}

}  // namespace ragon::gpu
#else  // Linux
#include <cctype>
#include <fstream>
#include <string>

#include "backend/hip/process_shared.hpp"
#include "backend/hip/runtime.hpp"

namespace ragon::gpu {

// own_memory: the amdgpu driver's VRAM of the HIP device's PCI function (mem_info_vram_total, mem_info_vram_used in
// sysfs, which the container sees read-only): the dedicated segment, used by every process, as DXGI reports it on
// Windows (own_memory_readings).
Error own_memory(size_t* free_b, size_t* total_b, const char** why) {
  *free_b = *total_b = 0;
  *why = nullptr;
  int dev = 0;
  char bus[64] = {};
  if (Error e = hipGetDevice(&dev); e != hipSuccess) return e;
  if (Error e = hipDeviceGetPCIBusId(bus, sizeof bus, dev); e != hipSuccess) return e;
  for (char* c = bus; *c; ++c) *c = static_cast<char>(std::tolower(static_cast<unsigned char>(*c)));
  const std::string dir = std::string("/sys/bus/pci/devices/") + bus + "/";
  auto read = [&](const char* name) {
    long long v = -1;
    std::ifstream f(dir + name);
    return f >> v ? v : -1;
  };
  const auto usage = [&] { return read("mem_info_vram_used"); };
  return own_memory_readings(read("mem_info_vram_total"), usage, free_b, total_b) ? hipSuccess : hipErrorUnknown;
}

}  // namespace ragon::gpu
#endif  // _WIN32
