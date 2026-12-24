#pragma once
#include <cwchar>
#include <cwctype>
#include <limits>
#include <string>
#include <string_view>

namespace ragon::gpu {
// A sum of memory readings: -1 when there is none or one of them is invalid. A missing part is different from a valid
// reading of 0 bytes, and a partial sum is too small.
struct UsageSum {
  long long total = 0;
  bool found = false, valid = true;
  void add(long long bytes, bool readable) {
    found = true;
    if (!readable || bytes < 0 || bytes > std::numeric_limits<long long>::max() - total)
      valid = false;
    else
      total += bytes;
  }
  long long value() const { return found && valid ? total : -1; }
};

// What this process holds in shared memory, as the Windows process monitor counts it: the sum over every counter
// instance whose name starts with its PID.
template <class Read>
long long process_shared_usage(unsigned long pid, Read read) {
  const std::wstring prefix = L"pid_" + std::to_wstring(pid) + L"_";
  UsageSum sum;
  const bool collected =
      read(L"\\GPU Process Memory(*)\\Shared Usage", [&](std::wstring_view name, long long bytes, bool readable) {
        if (name.size() < prefix.size()) return;
        for (size_t i = 0; i < prefix.size(); ++i)
          if (std::towlower(name[i]) != std::towlower(prefix[i])) return;
        sum.add(bytes, readable);
      });
  return collected ? sum.value() : -1;
}

// What every process together holds in an adapter's dedicated memory: the sum over its segments (`read` visits each
// with whether it is shared memory, an aperture, its resident bytes and whether they could be read). Without
// every_part an unreadable segment is left out and the sum is a lower bound.
template <class Read>
long long adapter_dedicated_usage(bool every_part, Read read) {
  UsageSum sum;
  const bool collected = read([&](bool aperture, long long bytes, bool readable) {
    if (readable ? !aperture : every_part) sum.add(bytes, readable);
  });
  return collected ? sum.value() : -1;
}
}  // namespace ragon::gpu
