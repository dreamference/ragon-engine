// What this process takes of shared and dedicated GPU memory, step by step (dreamference/ragon-tracker#4477). It loads no
// weights. scripts/advisor_shared_memory.ps1 runs it on a Windows box and judges the packed load's rule by it.
// One sequence per process, because a free gives nothing back. Usage: ragon-shared-memory-probe SEQUENCE
//   bare     after the runtime's queries: a 4 KiB pin, four 64 MiB windows
//   windows  four 64 MiB windows with nothing before them, as the refused loads had it
//   start    packed_start(), four windows, then the device steps of a load
//   steps    each kind of use alone, small: pin, device block, fill, copies, kernel. Names the one that costs
//   device   after packed_start(): device blocks of 1, 4 and 8 GiB, each allocated, then 1 GiB of it filled
//   counts   after packed_start(): 4096 times each one fill, copy from pinned, tile kernel and copy to plain memory, small,
//            with a line at every change: the runtime grows by the number of commands, not by their size
//   load     after packed_start() and four windows: one device block of argv[2] GiB (a half: 83), 1 GiB of it filled
// Every line: the step, this process's shared bytes, their change, MiB in use on the adapter, MiB free of its own memory.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "advisor/packed_device.cuh"

using namespace ragon;
using namespace ragon::advisor;
namespace {
constexpr size_t kMiB = size_t(1) << 20, kWindow = 64 * kMiB;
size_t last = 0;
size_t shared_now() {
  size_t shared = 0;
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  const char* why = nullptr;
  // The status of a failed reading is only "unknown error"; the cause says which counter or adapter was missing.
  if (gpu::shared_usage(&shared, &why) != gpu::kSuccess) throw std::runtime_error(why);
#endif
  return shared;
}
void say(const std::string& step) {
  const size_t shared = shared_now();
  size_t free_b = 0, total_b = 0;
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  const char* why = nullptr;
  if (gpu::own_memory(&free_b, &total_b, &why) != gpu::kSuccess) throw std::runtime_error(why);
#else
  packed_check(gpu::mem_info(&free_b, &total_b));  // only to run the sequences elsewhere: no shared reading there
#endif
  std::printf("%-34s shared=%zu change=%lld adapter_used_mib=%zu free_mib=%zu\n", step.c_str(), shared,
              (long long)shared - (long long)last, (total_b - free_b) / kMiB, free_b / kMiB);
  std::fflush(stdout);
  last = shared;
}
using Blocks = std::vector<std::unique_ptr<PackedBuffer>>;
uint8_t* take(Blocks& all, size_t n, bool host) {
  all.push_back(std::make_unique<PackedBuffer>());
  all.back()->allocate(n, host);
  return all.back()->data;
}
void windows(Blocks& all) {
  for (int i = 1; i <= 4; ++i) {
    std::memset(take(all, kWindow, true), 0, kWindow);
    say("window " + std::to_string(i));
  }
}
void fill(uint8_t* p, size_t n) {
  for (size_t at = 0; at < n; at += kWindow) {
    packed_zero(p + at, std::min(kWindow, n - at));
    packed_check(gpu::device_sync());
  }
}
template <class Step>
void repeated(const std::string& name, Step step) {
  for (int i = 1; i <= 4096; ++i) {
    step();
    packed_check(gpu::device_sync());
    if (shared_now() != last) say(name + " " + std::to_string(i));
  }
  say(name + " 4096 times");
}
void freed(Blocks& all) {
  all.clear();
  say("freed");
  packed_check(gpu::device_sync());
  std::this_thread::sleep_for(std::chrono::seconds(2));
  say("freed, synchronized, 2 s later");
}
}  // namespace
int main(int argc, char** argv) try {
  const std::string what = argc > 1 ? argv[1] : "";
  Blocks all;
  say("before");
  if (what == "bare") {
    std::memset(take(all, 4096, true), 0, 4096);
    say("4 KiB pinned");
    windows(all);
  } else if (what == "windows") {
    windows(all);
  } else if (what == "start" || what == "load") {
    packed_start();
    say("packed_start");
    windows(all);
    const size_t gib = what == "load" ? std::stoul(argc > 2 ? argv[2] : "") : 1;
    auto* block = take(all, gib << 30, false);
    say(std::to_string(gib) + " GiB on the device");
    fill(block, size_t(1) << 30);  // the program does not fill its weights, and Windows fills at about 0.4 GB/s
    say("1 GiB filled");
    packed_check(gpu::memcpy_sync(block, all.front()->data, kWindow, gpu::kH2D));
    say("64 MiB copied from a window");
    std::vector<uint8_t> plain(kWindow);
    packed_check(gpu::memcpy_sync(plain.data(), block, kWindow, gpu::kD2H));
    say("64 MiB read to plain memory");
  } else if (what == "steps") {
    auto* host = take(all, 4096, true);
    std::memset(host, 0, 4096);
    say("4 KiB pinned");
    auto* block = take(all, 4096, false);
    say("4 KiB on the device");
    packed_zero(block, 4096);
    packed_check(gpu::device_sync());
    say("4 KiB filled");
    packed_check(gpu::memcpy_sync(block, host, 4096, gpu::kH2D));
    say("copy from pinned");
    uint8_t plain[4096]{};
    packed_check(gpu::memcpy_sync(block, plain, 4096, gpu::kH2D));
    say("copy from plain");
    packed_check(gpu::memcpy_sync(plain, block, 4096, gpu::kD2H));
    say("copy to plain");
    DeviceLaunch{}(128, Retile{block, block + 2048, block + 3072});
    packed_check(gpu::device_sync());
    say("kernel");
  } else if (what == "counts") {
    packed_start();
    say("packed_start");
    auto* host = take(all, 4096, true);
    auto* block = take(all, 4096, false);
    std::memset(host, 0, 4096);
    say("4 KiB pinned, 4 KiB on the device");
    uint8_t plain[4096]{};
    repeated("fill", [&] { packed_zero(block, 4096); });
    repeated("copy from pinned", [&] { packed_check(gpu::memcpy_sync(block, host, 4096, gpu::kH2D)); });
    repeated("kernel", [&] { DeviceLaunch{}(128, Retile{block, block + 2048, block + 3072}); });
    repeated("copy to plain", [&] { packed_check(gpu::memcpy_sync(plain, block, 4096, gpu::kD2H)); });
  } else if (what == "device") {
    packed_start();
    say("packed_start");
    for (const size_t gib : {1, 4, 8}) {
      auto* block = take(all, gib << 30, false);
      say(std::to_string(gib) + " GiB on the device");
      fill(block, size_t(1) << 30);
      say("1 GiB of it filled");
    }
  } else {
    std::fprintf(stderr, "usage: ragon-shared-memory-probe bare|windows|start|steps|counts|device|load GIB\n");
    return 2;
  }
  freed(all);
  std::puts("end");
  return 0;
} catch (const std::exception& e) {
  std::printf("FAILED %s\n", e.what());
  return 1;
}
