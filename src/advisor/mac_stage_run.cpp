#include "advisor/mac_stage_run.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <sys/resource.h>

#include <nlohmann/json.hpp>

namespace ragon::advisor::mac {
namespace {

constexpr int kUsageExit = 64;
constexpr const char* kUsage =
    "usage: RAGON_ADVISOR_MAC_CHAIN=1 ragon-mac-stage --ckpt DIR --stage 0|1|2 [--rows ID[,ID...]]   (rows: stage 0)";

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string dir;
  int stage = -1;
  std::vector<uint64_t> rows;
};

template <class N>
N number(std::string_view text, const std::string& flag) {
  N n = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
  if (error != std::errc() || end != text.data() + text.size()) throw Usage(flag + " takes numbers, not " + std::string(text));
  return n;
}

Options parse(const std::vector<std::string>& args) {
  Options o;
  for (size_t i = 0; i < args.size(); i += 2) {
    const std::string& flag = args[i];
    if (flag != "--ckpt" && flag != "--stage" && flag != "--rows") throw Usage("unknown argument " + flag);
    if (i + 1 == args.size()) throw Usage(flag + " needs a value");
    const std::string& value = args[i + 1];
    if (flag == "--ckpt") o.dir = value;
    else if (flag == "--stage") o.stage = number<int>(value, flag);
    else
      for (size_t at = 0; at <= value.size();) {
        const size_t end = std::min(value.find(',', at), value.size());
        o.rows.push_back(number<uint64_t>(std::string_view(value).substr(at, end - at), flag));
        at = end + 1;
      }
  }
  if (o.dir.empty()) throw Usage("--ckpt is missing");
  if (o.stage < 0 || o.stage >= kStages) throw Usage("--stage is 0, 1 or 2");
  if (!o.rows.empty() && o.stage != 0) throw Usage("only stage 0 has the n-gram table");
  if (o.rows.size() > kTableRowsPerChunk) throw Usage("--rows takes at most " + std::to_string(kTableRowsPerChunk) + " rows, what is admitted");
  return o;
}

// The available memory at admission and the lowest since. The watchdog reads on its own thread.
struct Readings {
  std::mutex m;
  long before = 0, lowest = 0, count = 0;
  void add(long mb) {
    const std::lock_guard<std::mutex> l(m);
    if (!count++) before = lowest = mb;
    lowest = std::min(lowest, mb);
  }
};

std::string hex(std::span<const uint8_t> bytes) {
  std::string s;
  for (const uint8_t b : bytes) s += "0123456789abcdef"[b >> 4], s += "0123456789abcdef"[b & 15];
  return s;
}

int run(const Options& o, const StageMemoryPolicy& memory, const std::function<std::unique_ptr<StageRunner>()>& open,
        std::ostream& out, std::ostream& err) {
  require_chain(memory);
  const auto readings = std::make_shared<Readings>();
  const StageMemoryPolicy watched{memory.mac_chain, [readings, sample = memory.sample] {
                                    const StageMemory m = sample();
                                    readings->add(m.available_mb());
                                    return m;
                                  }};
  const auto runner = open();
  const auto start = std::chrono::steady_clock::now();
  MacStage stage(o.dir, o.stage, watched, runner->device(), [&] { return runner->buffers(); });
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  auto& weights = stage.weights();

  const std::string name = first_projection(o.stage);
  const metal::Nvfp4Matrix matrix = metal::nvfp4_matrix(weights, name);
  if (uint64_t{matrix.in} + matrix.out > kProjectionValues)
    throw std::runtime_error(name + " is " + std::to_string(matrix.out) + " x " + std::to_string(matrix.in) +
                             ": this command projects at most " + std::to_string(kProjectionValues) + " values in and out");
  const std::vector<float> x = probe_input(matrix.in);
  std::vector<float> y(matrix.out);
  runner->project(weights, name, x, y);

  auto rows = nlohmann::json::array();
  if (!o.rows.empty()) {
    auto& table = *stage.table();
    const size_t w = table.row_weights(), s = table.row_scales();
    std::vector<uint8_t> packed(o.rows.size() * w), scales(o.rows.size() * s);
    table.gather(o.rows, packed, scales);
    for (size_t i = 0; i < o.rows.size(); ++i)
      rows.push_back({{"row", o.rows[i]}, {"weights", hex({&packed[i * w], w})}, {"scales", hex({&scales[i * s], s})}});
  }

  // Nothing of the session exists yet, so its state is not part of what this process may hold.
  const uint64_t plan = weights.plan().resident() + stage.load().table_windows + stage.load().scratch;
  const uint64_t peak = runner->peak_resident();
  const auto locked = runner->locked();
  // Once more with everything still held, judged as the watchdog judges: its last look may be 100 ms old.
  if (const long left = watched.available_mb(); left < kStageReserveMb)
    throw StageRefused(left < 0 ? "Darwin memory pressure or unavailable memory reading with the stage loaded"
                                : "only " + std::to_string(left) + " MiB is available with the stage loaded, below the " +
                                      std::to_string(kStageReserveMb) + " MiB that must stay");
  const std::lock_guard<std::mutex> l(readings->m);
  out << nlohmann::json{{"stage", o.stage},
                        {"tensors", weights.plan().tensors.size()},
                        {"buffers", weights.plan().buffers.size()},
                        {"mapped_bytes", weights.plan().mapped},
                        {"copied_bytes", weights.plan().copied},
                        {"plan_bytes", plan},
                        {"admitted_bytes", plan + stage.load().state},
                        {"peak_resident_bytes", peak},
                        {"locked_bytes", locked.held},
                        {"lock_refused_bytes", locked.refused},
                        {"load_seconds", seconds},
                        {"available_mb", {{"before", readings->before}, {"lowest", readings->lowest}, {"readings", readings->count}}},
                        {"projection", {{"matrix", name}, {"out", matrix.out}, {"in", matrix.in}, {"y", y}}},
                        {"rows", rows}}
             .dump()
      << std::endl;
  if (peak > plan) {
    err << "ragon-mac-stage: the stage held " << peak << " bytes at its peak, over the " << plan << " it planned" << std::endl;
    return 1;
  }
  return 0;
}

}  // namespace

uint64_t StageRunner::peak_resident() {
  struct rusage u {};
  if (::getrusage(RUSAGE_SELF, &u) != 0) throw std::runtime_error("cannot read this process's peak memory");
#ifdef __APPLE__
  return uint64_t(u.ru_maxrss);  // bytes on macOS, KiB on Linux
#else
  return uint64_t(u.ru_maxrss) << 10;
#endif
}

std::string first_projection(int stage) {
  return "model.language_model.layers." + std::to_string(stage * kLayersPerStage) + ".mlp.experts.0.gate_proj";
}

std::vector<float> probe_input(uint32_t n) {
  std::vector<float> x(n);
  for (uint32_t k = 0; k < n; ++k) x[k] = float(int(uint64_t(k) * 37 % 101) - 50) / 64.0f;
  return x;
}

int stage_command(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
                  const std::function<std::unique_ptr<StageRunner>()>& open, std::ostream& out, std::ostream& err) {
  try {
    return run(parse(args), memory, open, out, err);
  } catch (const Usage& e) {
    err << "ragon-mac-stage: " << e.what() << '\n' << kUsage << std::endl;
    return kUsageExit;
  } catch (const StageRefused& e) {
    err << "ragon-mac-stage: refused: " << e.what() << std::endl;
    return kLowMemoryExit;
  } catch (const std::exception& e) {
    err << "ragon-mac-stage: " << e.what() << std::endl;
    return 1;
  }
}

}  // namespace ragon::advisor::mac
