// purge_standby: empties the Windows standby list (the file cache), so the next model load reads the checkpoint from
// the disk: the "cold" load of eng-llama-gap-win-load. Needs an administrator shell (SeProfileSingleProcessPrivilege).
// Build: clang -O2 purge_standby.c -o purge_standby.exe -ladvapi32 -lntdll
#include <windows.h>
#include <stdio.h>

typedef LONG(NTAPI* SetInfo)(int, PVOID, ULONG);

int main(void) {
  HANDLE tok;
  TOKEN_PRIVILEGES tp = {1};
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok) ||
      !LookupPrivilegeValueA(NULL, "SeProfileSingleProcessPrivilege", &tp.Privileges[0].Luid)) {
    fprintf(stderr, "purge_standby: no privilege lookup (%lu)\n", GetLastError());
    return 1;
  }
  tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
  AdjustTokenPrivileges(tok, FALSE, &tp, 0, NULL, NULL);
  if (GetLastError() != ERROR_SUCCESS) {
    fprintf(stderr, "purge_standby: privilege not held (%lu)\n", GetLastError());
    return 1;
  }
  SetInfo f = (SetInfo)GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtSetSystemInformation");
  int cmd = 4;  // MemoryPurgeStandbyList, of SystemMemoryListInformation (80)
  LONG st = f ? f(80, &cmd, sizeof cmd) : -1;
  if (st != 0) {
    fprintf(stderr, "purge_standby: NtSetSystemInformation status 0x%lx\n", (unsigned long)st);
    return 1;
  }
  puts("standby list purged");
  return 0;
}
