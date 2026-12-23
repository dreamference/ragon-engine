#pragma once
#include <cwctype>
#include <limits>
#include <string>
#include <string_view>

namespace ragon::gpu {
// Sum every GPU Process Memory instance of this PID, as the Windows process monitor does.
// A missing instance is different from a valid reading of 0 bytes.
template <class Read>
long long process_shared_usage(unsigned long pid, Read read) {
  const auto prefix = L"pid_" + std::to_wstring(pid) + L"_";
  long long total = 0;
  bool found = false, valid = true;
  const bool collected = read(L"\\GPU Process Memory(*)\\Shared Usage",
      [&](std::wstring_view name, long long bytes, bool readable) {
        if (name.size() < prefix.size()) return;
        for (size_t i = 0; i < prefix.size(); ++i)
          if (std::towlower(name[i]) != static_cast<wint_t>(prefix[i])) return;
        found = true;
        if (!readable || bytes < 0 || bytes > std::numeric_limits<long long>::max() - total)
          valid = false;
        else
          total += bytes;
      });
  return collected && found && valid ? total : -1;
}
}  // namespace ragon::gpu
