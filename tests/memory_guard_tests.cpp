// The GLM-5.3 stages' memory guard (src/advisor/memory_guard.hpp) on a fake /proc/meminfo: the load refusal, the
// watchdog's reading and its exit code. Host only, no GPU.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

#include "advisor/memory_guard.hpp"

using namespace ragon::advisor;
using namespace std::chrono_literals;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// A meminfo-shaped file with MemAvailable `mb` MiB, replaced in one rename so a reader never sees half of it.
void write_meminfo(const std::string& path, long mb) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    f << "MemTotal:       127535484 kB\nMemFree:          1234567 kB\nMemAvailable:   " << mb * 1024
      << " kB\nBuffers:            4096 kB\n";
  }
  std::filesystem::rename(tmp, path);
}

std::string temp_path(const char* name) {
  return (std::filesystem::temp_directory_path() / (std::string("ragon-guard-") + std::to_string(getpid()) + "-" + name))
      .string();
}

void test_refuse_load() {
  const size_t gib = size_t(1) << 30;
  // Box 0 with the model server stopped, 106 GiB available; the full stage planned at 88.2 GiB of weights + 1 GiB.
  expect(refuse_load(108544, size_t(89.2 * gib)).empty(), "a plan that leaves 16.8 GiB loads");
  expect(refuse_load(10240 + 1024, gib).empty(), "a plan that leaves exactly the reserve loads");
  const std::string why = refuse_load(10240 + 1023, gib);
  expect(!why.empty() && why.find("short by 1 MiB") != std::string::npos, "one MiB short refuses: " + why);
  // Before the fix the loader held 106.8 GiB for the same stage: refused on any box.
  expect(!refuse_load(108544, size_t(106.8 * gib)).empty(), "the old 106.8 GiB hold refuses");
  expect(!refuse_load(-1, 0).empty(), "an unreadable MemAvailable refuses");
  expect(refuse_load(ragon::mem_available_mb("/nonexistent/meminfo"), 0).find("cannot read") == 0,
         "a missing meminfo reads as unreadable");
}

void test_watchdog_reads() {
  const std::string path = temp_path("reads");
  write_meminfo(path, 20480);
  std::mutex m;
  std::condition_variable cv;
  long seen = -2;
  int calls = 0;
  {
    MemoryWatchdog w(path, kFloorMb, 10ms, [&](long mb) {
      std::lock_guard<std::mutex> l(m);
      seen = mb, ++calls;
      cv.notify_all();
    });
    std::this_thread::sleep_for(100ms);
    {
      std::lock_guard<std::mutex> l(m);
      expect(calls == 0, "20 GiB available: no call");
    }
    write_meminfo(path, kFloorMb);
    std::this_thread::sleep_for(100ms);
    {
      std::lock_guard<std::mutex> l(m);
      expect(calls == 0, "exactly the floor: no call");
    }
    write_meminfo(path, 7168);
    std::unique_lock<std::mutex> l(m);
    expect(cv.wait_for(l, 2s, [&] { return calls > 0; }) && seen == 7168, "7 GiB available: called with 7168 MiB");
  }
  expect(calls == 1, "called once");
  std::filesystem::remove(path);
}

void test_watchdog_skips_unreadable() {
  const std::string path = temp_path("missing");
  int calls = 0;
  {
    MemoryWatchdog w(path, kFloorMb, 10ms, [&](long) { ++calls; });
    std::this_thread::sleep_for(100ms);
  }
  expect(calls == 0, "an unreadable meminfo: no call, and the watchdog stops with its owner");
}

// The default action in a child process: exit code 75 within the period once MemAvailable is below the floor, and
// a normal exit while it is not.
int child_status(long avail_mb) {
  const std::string path = temp_path("child");
  write_meminfo(path, avail_mb);
  const pid_t pid = fork();
  if (pid == 0) {
    MemoryWatchdog w(path);  // the stages' settings: kFloorMb, 100 ms, exit_low
    std::this_thread::sleep_for(500ms);
    std::_Exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  std::filesystem::remove(path);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

void test_watchdog_exits() {
  expect(child_status(6144) == kLowMemoryExit, "6 GiB available: the process exits with code 75");
  expect(child_status(20480) == 0, "20 GiB available: the process runs to its own end");
}

}  // namespace

int main() {
  test_refuse_load();
  test_watchdog_reads();
  test_watchdog_skips_unreadable();
  test_watchdog_exits();
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
