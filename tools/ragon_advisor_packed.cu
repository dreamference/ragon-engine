// One half of the Windows pair: its checks alone, and the stage that serves (docs/advisor-packed-windows.md). The caller
// supplies the product feature decision.
#include <chrono>
#include <cstdlib>
#include <set>
#include <string>

#include "advisor/last_words.hpp"
#include "advisor/packed_chain.hpp"
#include "advisor/packed_device.cuh"
#include "advisor/packed_preflight.hpp"
#include "advisor/packed_probe.hpp"
#include "advisor/packed_stage.hpp"
#ifdef RAGON_TOKENIZER
#include "packed_chat.hpp"
#endif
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
  const StageMemory memory = windows_memory();
  if (memory.unread) throw std::runtime_error(memory.unread);
  return memory;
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
  const char* why;
  if (gpu::shared_usage(&bytes, &why) != gpu::kSuccess) throw std::runtime_error(why);
  return bytes;
#else
  throw std::runtime_error("packed stage admission requires a shared-segment reading");
#endif
}
// The build a work record belongs to is this file.
fs::path own_executable() {
#if defined(_WIN32) && defined(RAGON_BACKEND_HIP)
  std::wstring path(32768, L'\0');
  const DWORD size = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!size || size >= path.size()) throw std::runtime_error("cannot find the running executable");
  path.resize(size);
  return path;
#else
  return fs::read_symlink("/proc/self/exe");
#endif
}
// The link, the stop set and the tokenizer of a stage that serves.
class Serving {
 public:
  Serving(const std::map<std::string, std::string>& args, int stage)
      : stop_(stop_set(args.at("--ckpt"))), stage_(stage) {
    check(!stop_.empty(), "the pack names no stop token");
    const std::string at = args.at(stage ? "--listen" : "--peer");
    const auto colon = at.rfind(':');
    check(colon != at.npos, "an address is HOST:PORT");
    link_.listen = stage == 1;
    link_.host = at.substr(0, colon);
    const int port = std::stoi(at.substr(colon + 1));
    check(port >= 0 && port <= 65535, "invalid port");
    link_.port = uint16_t(port);
    link_.key = link::load_own_key(args.at("--link-key"));
    link_.pinned = link::load_pinned_keys(args.at("--link-peers"));
    // Before the load: a taken port costs none.
    if (stage) link_.held = std::make_shared<link::HeldPort>(link_.host, link_.port, "--listen", link::Addresses::every);
    if (args.contains("--tokenizer")) {
#ifdef RAGON_TOKENIZER
      text_ = chat_text(args.at("--tokenizer"));
#else
      throw std::runtime_error("this build has no tokenizer");
#endif
    }
  }
  void loading() { lines_.say({{"state", "loading"}}); }
  void run(StageModel& model, const std::string& build, const std::string& pin) {
    lines_.say({{"state", "loaded"}});
    link_.me = chain_identity(model, build, pin);
    link::Link link(link_);
    if (stage_) lines_.say({{"state", "listening"}, {"port", link.port()}});
    const LinkWatch watch(link, lines_);
    if (stage_)
      serve_until_closed(model, link, std::cin);
    else
      answer_jobs(model, &link, stop_, text_ ? &*text_ : nullptr, std::cin, lines_, link::Ms(30000));
  }

 private:
  ChainLines lines_{std::cout};
  std::vector<uint32_t> stop_;
  int stage_;
  link::LinkConfig link_;
  std::optional<ChatText> text_;
};
// What the memory readings of a load gave. A check's record holds them too, so they are said only when the load fails.
std::string readings;
// Nobody may be reading stderr, and until this process ends it holds the model's memory.
[[noreturn]] void fail(const std::exception& e, int code) {
  last_words(readings + "packed advisor: " + e.what() + "\n", code);
}
}  // namespace
int main(int argc, char** argv) try {
  const char* feature = std::getenv("RAGON_ADVISOR_WINDOWS_PAIR");
  check(feature && std::string(feature) == "1", "packed advisor requires [features] advisor_windows_pair = true");
  const std::set<std::string> options{"--stage",          "--stage-cuts", "--manifest-sha256", "--ckpt",
                                      "--peer-preflight", "--mode",       "--reference",       "--reference-sha256",
                                      "--work",           "--minutes",    "--listen",          "--peer",
                                      "--link-key",       "--link-peers", "--tokenizer"};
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
  const bool serves = mode == (stage ? "serve" : "drive");
  if (!serves) {
    const auto record = packed_receipt(stage, pin, baseline, shared, now(), machine);
    if (mode == "inventory") {
      std::cout << record.dump() << "\n";
      return 0;
    }
  }
  check(serves || mode == "load" || mode == "half", "invalid packed stage mode");
  const auto began = std::chrono::steady_clock::now();
  // A check loads only when the other box could load too. A stage that serves goes by its own box alone: when it starts
  // again, the other one is loaded and has no room to report.
  Json receipt;
  auto verify_peer = [&] {
    if (!serves) verify_packed_peer(receipt, 1 - stage, pin, now(), machine);
  };
  if (!serves) {
    const auto peer_path = fs::path(args.at("--peer-preflight"));
    check(fs::file_size(peer_path) <= 65536, "invalid preflight record");
    std::ifstream peer(peer_path);
    receipt = Json::parse(peer);
  }
  verify_peer();
  // What a stage that serves needs besides its half is read before the load.
  std::optional<Serving> serving;
  if (serves) serving.emplace(args, stage);
  auto half = PackedHalf::open(args.at("--ckpt"), stage, pin);
  half.verify_inventory();
  StageLease lease;
  verify_peer();
  PackedPressure pressure;
  size_t before_pin = 0, after_start = 0;
  std::vector<size_t> after_pins;
  long initial = 0;
  auto admit = [&](size_t host) {
    before_pin = shared_usage();
    pressure.admit(sample(), half.peak(), before_pin, host);
    initial = pressure.peak_dedicated_mb;
    readings += "shared_bytes_before_pin=" + std::to_string(before_pin) + " host_bytes=" + std::to_string(host) + "\n";
  };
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
    readings += "shared_bytes_after_pin=" + std::to_string(bytes) + "\n";
    after_pins.push_back(bytes);
    pressure.after_pin(sample(), bytes, packed_window);
  };
  auto read = [&](void* out, const void* from, size_t n) {
    packed_check(gpu::memcpy_sync(out, from, n, gpu::kD2H));
    guard();
  };
  auto write = [&](void* to, const void* from, size_t n) {
    packed_check(gpu::memcpy_sync(to, from, n, gpu::kH2D));
    guard();
  };
  // Allocates and loads the half, then hands it to `use`. Every allocation of the command is made in here.
  auto loaded = [&](auto use) {
    packed_start();
    after_start = shared_usage();
    readings += "shared_bytes_after_start=" + std::to_string(after_start) + "\n";
    pressure.after_start(sample(), after_start);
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
    const int result = use(dst, Workspace{runtime.data, half.runtime()});
    sample_now();
    return result;
  };
  // The peak covers the load and the run.
  auto memory = [&](auto say) {
    const long planned_mb = static_cast<long>((half.peak() + (1 << 20) - 1) >> 20);
    say(Json{{"peer", receipt},
             {"weights", half.weights},
             {"cache", half.cache()},
             {"scratch", 244320768},
             {"rows", half.rows()},
             {"upload", 6 * packed_window},
             {"planned", half.peak()},
             {"initial_adapter_mib", initial},
             {"peak_adapter_mib", pressure.peak_dedicated_mb},
             {"min_host_mib", pressure.min_host_mb},
             {"min_commit_mib", pressure.min_commit_mb},
             {"min_process_commit_mib", pressure.min_process_mb},
             {"shared_bytes_before_pin", before_pin},
             {"shared_bytes_after_start", after_start},
             {"shared_bytes_after_pin", after_pins}});
    check(pressure.peak_dedicated_mb - initial <= planned_mb + 256, "the peak is more than 256 MiB above the plan");
  };
  if (serves) {
    std::ifstream config(fs::path(args.at("--ckpt")) / "config.json");
    // One 65,536-token session, as the plan's cache() holds.
    const StagePlan plan(half, Json::parse(config), 65536, StagePlan::kChunk);
    try {
      admit(0);
    } catch (const std::exception& e) {
      fail(e, 75);  // no room now
    }
    serving->loading();
    return loaded([&](const PackedDevice& dst, Workspace space) {
      PackedStage model(half, dst, plan, space, Device{DeviceLaunch{}, read, write, packed_zero});
      serving->run(model, file_sha256(own_executable()), pin);
      return 0;
    });
  }
  if (mode != "half") {
    admit(0);
    const int result = loaded([](const PackedDevice&, Workspace) { return 0; });
    // Flushed: the check after it may end the process.
    memory([](const Json& reading) { std::cout << reading.dump() << std::endl; });
    return result;
  }
  const int limit = std::stoi(args.at("--minutes"));
  check(limit >= 1 && limit <= 45, "--minutes must be 1 to 45, so that a block ends inside its 60-minute box hold");
  // One 65,536-token session, as the plan's cache() holds.
  const HalfRequest request{.pack = args.at("--ckpt"),
                            .reference = args.at("--reference"),
                            .pin = pin,
                            .digest = args.at("--reference-sha256"),
                            .build = file_sha256(own_executable()),
                            .work = fs::path(args.at("--work")) / "journal"};
  const int result = prepared_half(
      half, request, admit,
      [&](const HalfPlan& plan, const Reference& ref, Journal& journal) {
        return loaded([&](const PackedDevice& dst, Workspace space) {
          if (!journal.started()) projection_check(half, dst, space, DeviceLaunch{}, read, write, journal);
          HalfProbe probe(half, dst, plan, space, Device{DeviceLaunch{}, read, write, packed_zero}, ref, journal);
          return check_half(probe, journal,
                            [&] { return std::chrono::steady_clock::now() - began > std::chrono::minutes(limit); });
        });
      },
      [&](Journal& journal) { memory([&](const Json& reading) { journal.measured(reading); }); });
  std::cout << (result == 75 ? "stopped at the time limit; the same command continues\n"
                             : result ? "half FAIL\n" : "half pass\n");
  return result;
} catch (const std::exception& e) {
  fail(e, 1);
}
