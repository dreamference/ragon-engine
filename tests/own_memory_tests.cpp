// gpu::own_memory and gpu::shared_usage on Windows, read as a service's account reads them: without the groups
// INTERACTIVE and Administrators, which Windows gives the performance counters to. The start plan needs the same figure
// there as at the desktop: with 96 GiB set aside for the GPU the host shows 31.6 GiB, and a plan judged by that refuses
// a 27B model. The packed advisor refuses to load when this process's shared memory is unread.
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
  const char* why = nullptr;
  size_t free_b = 0, total_b = 0;
  if (ragon::gpu::own_memory(&free_b, &total_b, &why) != ragon::gpu::kSuccess || !total_b || free_b > total_b) {
    std::printf("FAIL a service's account: the GPU's own memory is unreadable (%s)\n", why ? why : "no cause given");
    ++failures;
  }
  // Pinned host memory is shared memory of this process: 64 MiB of it must show, so a reading that is always 0 fails.
  constexpr size_t pinned = size_t(64) << 20;
  size_t shared_before = 0, shared_after = 0;
  void* block = nullptr;
  if (ragon::gpu::shared_usage(&shared_before, &why) != ragon::gpu::kSuccess) {
    std::printf("FAIL a service's account: this process's shared GPU memory is unreadable (%s)\n", why);
    ++failures;
  }
  if (ragon::gpu::host_alloc(&block, pinned, ragon::gpu::kHostAllocDefault) != ragon::gpu::kSuccess) {
    std::printf("FAIL no pinned memory\n");
    ++failures;
  }
  if (ragon::gpu::shared_usage(&shared_after, &why) != ragon::gpu::kSuccess || shared_after < shared_before + pinned) {
    std::printf("FAIL a service's account: 64 MiB pinned, shared memory %zu MiB before and %zu after\n",
                shared_before >> 20, shared_after >> 20);
    ++failures;
  }
  RevertToSelf();
  CloseHandle(token);
  size_t shared_own = 0;
  if (ragon::gpu::shared_usage(&shared_own, &why) != ragon::gpu::kSuccess || shared_own != shared_after) {
    std::printf("FAIL this account reads %zu bytes of shared memory, a service's account %zu\n", shared_own,
                shared_after);
    ++failures;
  }
  if (ragon::gpu::host_free(block) != ragon::gpu::kSuccess) {
    std::printf("FAIL the pinned memory was not freed\n");
    ++failures;
  }
  std::printf("shared memory with 64 MiB pinned: %zu MiB as a service's account (%zu before), %zu as this one\n",
              shared_after >> 20, shared_before >> 20, shared_own >> 20);
  size_t free_own = 0, total_own = 0;
  if (ragon::gpu::own_memory(&free_own, &total_own, &why) != ragon::gpu::kSuccess || total_own != total_b) {
    std::printf("FAIL this account reads %zu MiB, a service's account %zu\n", total_own >> 20, total_b >> 20);
    ++failures;
  }
  std::printf("own memory: %zu of %zu MiB free as a service's account, %zu of %zu as this one\n", free_b >> 20,
              total_b >> 20, free_own >> 20, total_own >> 20);
  return failures ? 1 : 0;
}
