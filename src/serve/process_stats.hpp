// The server process's own footprint for /metrics (leak tracking, docs/memory-tracking.md): resident memory, threads
// and open handles, read from the operating system at each scrape, so one HTTP scrape gives a soak the same numbers
// on Linux, Windows and macOS. Resident memory is VmRSS on Linux, the working set on Windows and the physical
// footprint on macOS (what Activity Monitor shows; it counts the Metal buffers the process maps). -1: not readable.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#elif defined(__APPLE__)
#include <libproc.h>
#include <mach/mach.h>
#include <unistd.h>
#else
#include <dirent.h>
#endif

namespace ragon::serve {

struct ProcessStats {
  int64_t resident_bytes = -1;
  int threads = -1;
  int handles = -1;  // open file descriptors (Linux, macOS) or kernel handles (Windows)
};

// The VmRSS and Threads lines of a /proc/<pid>/status text into `out` (the rest is left as it was).
inline void parse_proc_status(const std::string& text, ProcessStats& out) {
  size_t at = 0;
  while (at < text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    const std::string line = text.substr(at, end - at);
    if (line.rfind("VmRSS:", 0) == 0) out.resident_bytes = std::strtoll(line.c_str() + 6, nullptr, 10) * 1024;
    else if (line.rfind("Threads:", 0) == 0) out.threads = static_cast<int>(std::strtol(line.c_str() + 8, nullptr, 10));
    at = end + 1;
  }
}

inline ProcessStats process_stats() {
  ProcessStats s;
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) s.resident_bytes = int64_t(pmc.WorkingSetSize);
  DWORD handles = 0;
  if (GetProcessHandleCount(GetCurrentProcess(), &handles)) s.handles = static_cast<int>(handles);
  const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snap != INVALID_HANDLE_VALUE) {
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    const DWORD pid = GetCurrentProcessId();
    int n = 0;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) n += te.th32OwnerProcessID == pid;
    CloseHandle(snap);
    s.threads = n;
  }
#elif defined(__APPLE__)
  task_vm_info_data_t vi{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&vi), &n) == KERN_SUCCESS)
    s.resident_bytes = int64_t(vi.phys_footprint);
  thread_act_array_t threads = nullptr;
  mach_msg_type_number_t nthreads = 0;
  if (task_threads(mach_task_self(), &threads, &nthreads) == KERN_SUCCESS) {
    s.threads = static_cast<int>(nthreads);
    for (mach_msg_type_number_t i = 0; i < nthreads; ++i) mach_port_deallocate(mach_task_self(), threads[i]);
    vm_deallocate(mach_task_self(), vm_address_t(threads), nthreads * sizeof(thread_act_t));
  }
  int bytes = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, nullptr, 0);  // an upper bound, then the list itself
  if (bytes > 0) {
    std::vector<proc_fdinfo> fds(size_t(bytes) / sizeof(proc_fdinfo) + 16);
    bytes = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, fds.data(), static_cast<int>(fds.size() * sizeof(proc_fdinfo)));
    if (bytes > 0) s.handles = bytes / static_cast<int>(sizeof(proc_fdinfo));
  }
#else
  if (FILE* f = std::fopen("/proc/self/status", "r")) {
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    std::fclose(f);
    parse_proc_status(text, s);
  }
  if (DIR* d = opendir("/proc/self/fd")) {
    int n = 0;
    while (const dirent* e = readdir(d)) n += e->d_name[0] != '.';
    closedir(d);
    s.handles = n - 1;  // the directory's own descriptor is not the process's
  }
#endif
  return s;
}

}  // namespace ragon::serve
