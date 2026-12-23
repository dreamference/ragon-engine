// The single-stage Windows bring-up command. The launcher supplies the product feature decision.
#include <chrono>
#include <cstdlib>
#include <set>

#include "advisor/packed_device.cuh"
#include "advisor/packed_preflight.hpp"
#include "advisor/packed_probe.hpp"
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
#include "advisor/windows_memory.hpp"
#endif
namespace {
using namespace ragon;
using namespace advisor;
using namespace packed;
using Clock = std::chrono::system_clock;
int64_t now() { return std::chrono::duration_cast<std::chrono::seconds>(Clock::now().time_since_epoch()).count(); }
// Only one stage allocation can consume this machine's preflight headroom at a time.
class StageLease {
 public:
  StageLease() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
    handle_ = CreateMutexW(nullptr, FALSE, L"Global\\RagonPackedAdvisorStage");
    if (!handle_) throw std::runtime_error("cannot lock the packed advisor stage");
    const auto wait = WaitForSingleObject(handle_, 0);
    if (wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED) {
      CloseHandle(handle_);
      throw std::runtime_error("another packed advisor stage holds this machine");
    }
#endif
  }
  StageLease(const StageLease&) = delete;
  StageLease& operator=(const StageLease&) = delete;
  ~StageLease() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
    ReleaseMutex(handle_);
    CloseHandle(handle_);
#endif
  }

 private:
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  HANDLE handle_ = nullptr;
#endif
};
StageMemory sample() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  return windows_memory([](long* f, long* t) {
    size_t free, total;
    packed_check(gpu::own_memory(&free, &total, true));
    *f = static_cast<long>(free >> 20);
    *t = static_cast<long>(total >> 20);
  });
#else
  throw std::runtime_error("packed stage admission requires Windows DXGI on the AMD adapter");
#endif
}
std::string machine_identity() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  char value[37]{};
  DWORD size = sizeof(value);
  if (RegGetValueA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Microsoft\\Cryptography", "MachineGuid",
                   RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY, nullptr, value, &size) != ERROR_SUCCESS ||
      size != sizeof(value) || value[36] != '\0')
    throw std::runtime_error("cannot read the Windows machine identity");
  return packed_machine_key(std::string(value, 36));
#else
  throw std::runtime_error("packed inventory requires a Windows machine identity");
#endif
}
size_t shared_usage() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  size_t bytes;
  packed_check(gpu::shared_usage(&bytes));
  return bytes;
#else
  throw std::runtime_error("packed stage admission requires a shared-segment reading");
#endif
}
}  // namespace
int main(int argc, char** argv) try {
  const char* feature = std::getenv("RAGON_ADVISOR_WINDOWS_PAIR");
  check(feature && std::string(feature) == "1", "packed advisor requires [features] advisor_windows_pair = true");
  const std::set<std::string> options{"--stage",          "--stage-cuts", "--manifest-sha256", "--ckpt",
                                      "--peer-preflight", "--mode",       "--reference",       "--reference-sha256"};
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2) {
    check(i + 1 < argc && options.contains(argv[i]) && args.emplace(argv[i], argv[i + 1]).second,
          "invalid packed stage arguments");
  }
  check(args.at("--stage-cuts") == "24" && (args.at("--stage") == "0" || args.at("--stage") == "1"),
        "invalid stage or cuts");
  const int stage = std::stoi(args.at("--stage"));
  const auto mode = args.at("--mode"), pin = args.at("--manifest-sha256");
  check(pin.size() == 64 && pin.find_first_not_of("0123456789abcdef") == pin.npos, "invalid pack digest");
  const auto baseline = sample();
  const auto shared = shared_usage();
  const auto machine = machine_identity();
  const auto record = packed_receipt(stage, pin, baseline, shared, now(), machine);
  if (mode == "inventory") {
    std::cout << record.dump() << "\n";
    return 0;
  }
  check(mode == "load" || mode == "projection" || (stage == 0 && (mode == "prefill" || mode == "decode")),
        "invalid packed probe mode");
  const auto peer_path = fs::path(args.at("--peer-preflight"));
  check(fs::file_size(peer_path) <= 65536, "invalid preflight record");
  std::ifstream peer(peer_path);
  const auto receipt = Json::parse(peer);
  verify_packed_peer(receipt, 1 - stage, pin, now(), machine);
  auto half = PackedHalf::open(args.at("--ckpt"), stage, pin);
  half.verify_inventory();
  StageLease lease;
  verify_packed_peer(receipt, 1 - stage, pin, now(), machine);
  PackedPressure pressure;
  const auto before_pin = shared_usage();
  pressure.admit(sample(), half.peak(), before_pin);
  std::cerr << "shared_bytes_before_pin=" << before_pin << "\n";
  // Sample the OS after every allocation, at upload boundaries at least every 100 ms, and after the last copy.
  auto sample_now = [&] { pressure.sample(sample(), shared_usage()); };
  auto last = std::chrono::steady_clock::now();
  auto guard = [&] {
    auto t = std::chrono::steady_clock::now();
    if (t - last >= std::chrono::milliseconds(100)) {
      sample_now();
      last = t;
    }
  };
  auto after_pin = [&] {
    const auto bytes = shared_usage();
    std::cerr << "shared_bytes_after_pin=" << bytes << "\n";
    pressure.after_pin(sample(), bytes, packed_window);
  };
  PackedDevice dst(half.weights, packed_window, sample_now, after_pin);
  PackedBuffer runtime;
  runtime.allocate(half.runtime());
  sample_now();
  for (size_t pos = 0; pos < half.runtime(); pos += packed_window) {
    packed_zero(runtime.data + pos, std::min(packed_window, half.runtime() - pos));
    packed_check(gpu::device_sync());
    sample_now();
  }
  upload_half(half, dst, packed_window, guard);
  sample_now();
  std::cout << Json{{"weights", half.weights},
                    {"cache", half.cache()},
                    {"scratch", 244320768},
                    {"rows", half.rows()},
                    {"upload", 6 * packed_window},
                    {"planned", half.peak()},
                    {"peak_adapter_mib", pressure.peak_dedicated_mb},
                    {"min_host_mib", pressure.min_host_mb},
                    {"min_commit_mib", pressure.min_commit_mb},
                    {"min_process_commit_mib", pressure.min_process_mb},
                    {"initial_shared_bytes", before_pin},
                    {"pinned_shared_bytes", pressure.baseline_shared}}
                   .dump()
            << "\n";
  if (mode != "load") {
    auto read = [&](void* out, const void* from, size_t n) {
      packed_check(gpu::memcpy_sync(out, from, n, gpu::kD2H));
      guard();
    };
    if (mode == "projection") {
      auto write = [](void* to, const void* from, size_t n) { packed_check(gpu::memcpy_sync(to, from, n, gpu::kH2D)); };
      projection_check(half, dst, {runtime.data, half.runtime()}, DeviceLaunch{}, read, write);
    } else {
      Reference ref(args.at("--reference"), args.at("--reference-sha256"), pin);
      compare_dense(half, dst, {runtime.data, half.runtime()}, DeviceLaunch{}, read, packed_zero, ref,
                    mode == "decode");
    }
    sample_now();
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "packed advisor: " << e.what() << "\n";
  return 1;
}
