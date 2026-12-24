// gpu::own_memory on Windows, read as a service's account reads it: without the groups INTERACTIVE and Administrators,
// which Windows gives the performance counters to. The start plan needs the same figure there as at the desktop: with
// 96 GiB set aside for the GPU the host shows 31.6 GiB, and a plan judged by that refuses a 27B model.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdio>
#include <vector>

#include "backend/hip/runtime.hpp"

namespace {

// This process's token with every group that may read the performance counters turned off, or null.
HANDLE service_like_token() {
  const WELL_KNOWN_SID_TYPE groups[] = {WinInteractiveSid,         WinBuiltinAdministratorsSid, WinLocalServiceSid,
                                        WinNetworkServiceSid,      WinBuiltinPerfMonitoringUsersSid,
                                        WinBuiltinPerfLoggingUsersSid};
  constexpr size_t n = sizeof(groups) / sizeof(groups[0]);
  std::vector<std::vector<BYTE>> sids(n, std::vector<BYTE>(SECURITY_MAX_SID_SIZE));
  std::vector<SID_AND_ATTRIBUTES> off(n);
  for (size_t i = 0; i < n; ++i) {
    DWORD size = SECURITY_MAX_SID_SIZE;
    if (!CreateWellKnownSid(groups[i], nullptr, sids[i].data(), &size)) return nullptr;
    off[i].Sid = sids[i].data();
  }
  HANDLE own = nullptr, limited = nullptr, token = nullptr;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_QUERY, &own)) return nullptr;
  if (CreateRestrictedToken(own, DISABLE_MAX_PRIVILEGE, DWORD(n), off.data(), 0, nullptr, 0, nullptr, &limited))
    DuplicateToken(limited, SecurityImpersonation, &token);
  if (limited) CloseHandle(limited);
  CloseHandle(own);
  return token;
}

}  // namespace

int main() {
  int device = 0;
  if (ragon::gpu::get_device(&device) != ragon::gpu::kSuccess) {
    std::printf("FAIL no HIP device\n");
    return 1;
  }
  // The limited reading comes first: a process that has read the counters once may keep them open.
  const HANDLE token = service_like_token();
  if (!token || !SetThreadToken(nullptr, token)) {
    std::printf("FAIL no limited token (%lu)\n", GetLastError());
    return 1;
  }
  int failures = 0;
  size_t free_b[2] = {}, total_b[2] = {};
  for (int every_part = 0; every_part < 2; ++every_part) {
    const auto e = ragon::gpu::own_memory(&free_b[every_part], &total_b[every_part], every_part != 0);
    if (e != ragon::gpu::kSuccess || !total_b[every_part] || free_b[every_part] > total_b[every_part]) {
      std::printf("FAIL a service's account, every_part %d: the GPU's own memory is unreadable\n", every_part);
      ++failures;
    }
  }
  RevertToSelf();
  CloseHandle(token);
  size_t free_own = 0, total_own = 0;
  if (ragon::gpu::own_memory(&free_own, &total_own) != ragon::gpu::kSuccess || total_own != total_b[0]) {
    std::printf("FAIL this account reads %zu MiB, a service's account %zu\n", total_own >> 20, total_b[0] >> 20);
    ++failures;
  }
  std::printf("own memory: %zu of %zu MiB free as a service's account, %zu of %zu as this one\n", free_b[0] >> 20,
              total_b[0] >> 20, free_own >> 20, total_own >> 20);
  return failures ? 1 : 0;
}
