#pragma once
#include <cwchar>
#include <cwctype>
#include <limits>
#include <string>
#include <string_view>

namespace ragon::gpu {
// The sum of a memory counter over every instance whose name starts with prefix, or -1 when none is there or any of
// them is unreadable: a missing part is different from a valid reading of 0 bytes, and a partial sum is too small.
// Without every_part the readable ones are summed, a lower bound.
template <class Read>
long long sum_instances(const wchar_t* path, std::wstring_view prefix, bool every_part, Read read) {
  long long total = 0;
  bool found = false, valid = true;
  const bool collected = read(path,
      [&](std::wstring_view name, long long bytes, bool readable) {
        if (name.size() < prefix.size()) return;
        for (size_t i = 0; i < prefix.size(); ++i)
          if (std::towlower(name[i]) != std::towlower(prefix[i])) return;
        if (!readable && !every_part) return;
        found = true;
        if (!readable || bytes < 0 || bytes > std::numeric_limits<long long>::max() - total)
          valid = false;
        else
          total += bytes;
      });
  return collected && found && valid ? total : -1;
}

// What this process holds in shared memory, as the Windows process monitor counts it.
template <class Read>
long long process_shared_usage(unsigned long pid, Read read) {
  return sum_instances(L"\\GPU Process Memory(*)\\Shared Usage", L"pid_" + std::to_wstring(pid) + L"_", true, read);
}

// What every process together holds in the dedicated memory of the adapter with this LUID.
template <class Read>
long long adapter_dedicated_usage(unsigned long high, unsigned long low, bool every_part, Read read) {
  wchar_t prefix[64];
  std::swprintf(prefix, 64, L"luid_0x%08lX_0x%08lX_phys_", high, low);
  return sum_instances(L"\\GPU Adapter Memory(*)\\Dedicated Usage", prefix, every_part, read);
}
}  // namespace ragon::gpu
