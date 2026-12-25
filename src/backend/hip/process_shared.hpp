#pragma once
#include <cstddef>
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
// with whether it is shared memory, an aperture, its resident bytes and whether they could be read). -1 unless every
// segment was read: a part left out would count as free memory. Shared memory adds 0, so an adapter without a dedicated
// segment holds 0 bytes there.
template <class Read>
long long adapter_dedicated_usage(Read read) {
  UsageSum sum;
  const bool collected = read([&](bool aperture, long long bytes, bool readable) {
    sum.add(aperture ? 0 : bytes, readable);
  });
  return collected ? sum.value() : -1;
}

// What gpu::own_memory returns of its two readings, the memory's size (`total`, below 0: unread) and what is in use
// (`usage`, asked only when there is such memory): *total_b is the size whenever that was read, so that a caller can
// tell a small own memory, which decides nothing, from a large one whose use is unknown. True when both are known.
template <class Usage>
bool own_memory_readings(long long total, Usage usage, size_t* free_b, size_t* total_b) {
  *free_b = *total_b = 0;
  if (total < 0) return false;
  *total_b = static_cast<size_t>(total);
  if (total == 0) return true;
  const long long used = usage();
  if (used < 0) return false;
  *free_b = total > used ? static_cast<size_t>(total - used) : 0;
  return true;
}
}  // namespace ragon::gpu
