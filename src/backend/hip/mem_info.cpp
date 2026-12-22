// gpu::mem_info and gpu::own_memory on Windows (HIP builds), read from the DXGI adapter the HIP device runs on, found
// by its LUID; gpu::own_memory on Linux from the amdgpu driver's counters (at the end). mem_info is the DXGI budget: hipMemGetInfo reports the carve-out plus shared memory under WDDM and
// over-reports what the process may use (AMD §1.1); the budget (IDXGIAdapter3::QueryVideoMemoryInfo, local segment)
// is what the OS lets this process keep resident. No silent fallback: an adapter that cannot be found or queried is
// an error.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <cstdio>
#include <cstring>
#include <cwchar>
#include <vector>

#include "backend/hip/process_shared.hpp"
#include "backend/hip/runtime.hpp"

namespace ragon::gpu {
namespace {

// The DXGI adapter of the current HIP device and its LUID, or an error (said on stderr).
Error find_adapter(IDXGIAdapter3** adapter, LUID* luid_out) {
  int dev = 0;
  if (Error e = hipGetDevice(&dev); e != hipSuccess) return e;
  hipDeviceProp_t prop{};
  if (Error e = hipGetDeviceProperties(&prop, dev); e != hipSuccess) return e;
  LUID luid{};
  static_assert(sizeof(luid) == sizeof(prop.luid));
  std::memcpy(&luid, prop.luid, sizeof(luid));
  IDXGIFactory4* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) {
    std::fprintf(stderr, "memory info: no DXGI factory\n");
    return hipErrorUnknown;
  }
  const HRESULT found = factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(adapter));
  factory->Release();
  if (FAILED(found)) {
    std::fprintf(stderr, "memory info: no DXGI adapter with the HIP device's LUID\n");
    return hipErrorUnknown;
  }
  *luid_out = luid;
  return hipSuccess;
}

// The wildcard query must yield a counter array even when the measured byte count is zero.
template <class Visit>
bool read_counters(const wchar_t* path, Visit visit) {
  struct Query {
    PDH_HQUERY handle = nullptr;
    ~Query() { if (handle) PdhCloseQuery(handle); }
  } query;
  PDH_HCOUNTER counter = nullptr;
  if (PdhOpenQueryW(nullptr, 0, &query.handle) != ERROR_SUCCESS ||
      PdhAddEnglishCounterW(query.handle, path, 0, &counter) != ERROR_SUCCESS ||
      PdhCollectQueryData(query.handle) != ERROR_SUCCESS) return false;
  DWORD bytes = 0, count = 0;
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, nullptr) != PDH_MORE_DATA || !bytes)
    return false;
  using Item = PDH_FMT_COUNTERVALUE_ITEM_W;
  std::vector<Item> items((size_t(bytes) + sizeof(Item) - 1) / sizeof(Item));
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, items.data()) != ERROR_SUCCESS)
    return false;
  for (DWORD i = 0; i < count; ++i) {
    const auto& item = items[i];
    if (!item.szName) return false;
    const auto status = item.FmtValue.CStatus;
    const bool valid = status == PDH_CSTATUS_VALID_DATA || status == PDH_CSTATUS_NEW_DATA;
    visit(item.szName, valid ? item.FmtValue.largeValue : 0, valid);
  }
  return true;
}

// The adapter-wide counter includes dedicated allocations held by other processes.
long long dedicated_usage(LUID luid) {
  wchar_t prefix[64];
  std::swprintf(prefix, 64, L"luid_0x%08lX_0x%08lX_phys_", static_cast<unsigned long>(luid.HighPart),
                static_cast<unsigned long>(luid.LowPart));
  long long used = -1;
  const bool ok = read_counters(L"\\GPU Adapter Memory(*)\\Dedicated Usage",
      [&](const wchar_t* name, long long bytes, bool valid) {
        if (_wcsnicmp(name, prefix, std::wcslen(prefix)) == 0 && valid)
          used = (used < 0 ? 0 : used) + bytes;
      });
  return ok ? used : -1;
}

}  // namespace

Error mem_info(size_t* free_b, size_t* total_b) {
  IDXGIAdapter3* adapter = nullptr;
  LUID luid{};
  if (Error e = find_adapter(&adapter, &luid); e != hipSuccess) return e;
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

Error shared_usage(size_t* bytes) {
  const auto used = process_shared_usage(GetCurrentProcessId(), [](const wchar_t* path, auto visit) {
    return read_counters(path, visit);
  });
  if (used < 0) {
    std::fprintf(stderr, "memory info: missing or invalid PDH shared usage for the packed process\n");
    return hipErrorUnknown;
  }
  *bytes = static_cast<size_t>(used);
  return hipSuccess;
}

// own_memory: the adapter's dedicated video memory (a carve-out's size, or the 512 MB to 2 GB an integrated GPU keeps
// when it borrows host memory) less what every process holds in it now. Total 0 when the usage is unreadable, so the
// plan judges by host memory as it does without a carve-out.
Error own_memory(size_t* free_b, size_t* total_b) {
  *free_b = *total_b = 0;
  IDXGIAdapter3* adapter = nullptr;
  LUID luid{};
  if (Error e = find_adapter(&adapter, &luid); e != hipSuccess) return e;
  DXGI_ADAPTER_DESC1 desc{};
  const HRESULT described = adapter->GetDesc1(&desc);
  adapter->Release();
  if (FAILED(described)) {
    std::fprintf(stderr, "memory info: the DXGI adapter description failed\n");
    return hipErrorUnknown;
  }
  const long long used = dedicated_usage(luid);
  if (used < 0) {
    std::fprintf(stderr, "memory info: the adapter's dedicated usage is unreadable; the plan judges by host memory\n");
    return hipSuccess;
  }
  *total_b = static_cast<size_t>(desc.DedicatedVideoMemory);
  *free_b = *total_b > static_cast<size_t>(used) ? *total_b - static_cast<size_t>(used) : 0;
  return hipSuccess;
}

}  // namespace ragon::gpu
#else  // Linux
#include <cctype>
#include <fstream>
#include <string>

#include "backend/hip/runtime.hpp"

namespace ragon::gpu {

// own_memory: the amdgpu driver's VRAM of the HIP device's PCI function (mem_info_vram_total, mem_info_vram_used in
// sysfs, which the container sees read-only): the dedicated segment, used by every process, as DXGI reports it on
// Windows. Total 0 when the counters cannot be read, so the plan judges by host memory.
Error own_memory(size_t* free_b, size_t* total_b) {
  *free_b = *total_b = 0;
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
  const long long total = read("mem_info_vram_total"), used = read("mem_info_vram_used");
  if (total <= 0 || used < 0) return hipSuccess;
  *total_b = static_cast<size_t>(total);
  *free_b = total > used ? static_cast<size_t>(total - used) : 0;
  return hipSuccess;
}

}  // namespace ragon::gpu
#endif  // _WIN32
