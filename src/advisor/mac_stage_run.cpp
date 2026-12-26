#include "advisor/mac_stage_run.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <sys/resource.h>

#include <nlohmann/json.hpp>

#include "advisor/stage_output.hpp"

namespace ragon::advisor::mac {
namespace {

constexpr int kUsageExit = 64;
constexpr const char* kUsage =
    "usage: RAGON_ADVISOR_MAC_CHAIN=1 ragon-mac-stage --ckpt DIR --stage 0|1|2 [--rows ID[,ID...]] [--run N]   (rows: stage 0)";

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string dir;
  int stage = -1;
  std::vector<uint64_t> rows;
  uint32_t positions = 0;  // of --run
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
    if (flag != "--ckpt" && flag != "--stage" && flag != "--rows" && flag != "--run") throw Usage("unknown argument " + flag);
    if (i + 1 == args.size()) throw Usage(flag + " needs a value");
    const std::string& value = args[i + 1];
    if (flag == "--ckpt") o.dir = value;
    else if (flag == "--stage") o.stage = number<int>(value, flag);
    else if (flag == "--run") {
      o.positions = number<uint32_t>(value, flag);
      if (!o.positions || o.positions > uint32_t(kMaxStageContext))
        throw Usage("--run takes 1 to " + std::to_string(kMaxStageContext) + " positions, what is admitted");
    }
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

// `positions` of a fixed input as one session of the stage; the digest of what it computed and what it held meanwhile.
nlohmann::json session(MacStageModel& model, uint32_t id, uint32_t positions, StageRunner& runner) {
  const auto start = std::chrono::steady_clock::now();
  model.open(id);
  const uint64_t locked = runner.locked().held;
  uint64_t digest = 0;
  nlohmann::json out;
  std::vector<uint32_t> tokens;
  std::vector<uint8_t> rows;
  std::vector<uint64_t> digests;
  for (uint32_t at = 0, n; at < positions; at += n) {
    n = std::min(model.max_rows(), positions - at);
    if (model.has_embed()) {
      tokens.resize(n);
      for (uint32_t i = 0; i < n; ++i) tokens[i] = uint32_t(uint64_t(at + i) * 7919 % model.vocab());
      model.run_tokens(id, tokens.data(), n);
    } else {
      // The values of probe_input, which BF16 holds, running on from row to row.
      const size_t width = model.row_bytes() / 2;
      rows.resize(n * width * 2);
      for (size_t i = 0; i < n * width; ++i) {
        const float f = float(int((at * uint64_t(width) + i) * 37 % 101) - 50) / 64.0f;
        const uint16_t v = uint16_t(std::bit_cast<uint32_t>(f) >> 16);
        std::memcpy(&rows[2 * i], &v, 2);
      }
      model.run_rows(id, rows.data(), n);
    }
    if (model.has_head()) continue;
    rows.resize(size_t(n) * model.row_bytes());
    model.read_rows(rows.data());
    digests.push_back(fnv1a(rows.data(), rows.size()));
  }
  if (model.has_head()) {
    const Pick p = model.pick();
    digest = p.digest;
    out["token"] = p.token, out["gap"] = p.gap;
  } else {
    digest = fnv1a(digests.data(), digests.size() * 8);
  }
  model.close(id);
  out["digest"] = digest;
  out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  out["locked_open"] = locked, out["locked_closed"] = runner.locked().held;
  return out;
}

int run(const Options& o, const StageMemoryPolicy& memory, const OpenStageRunner& open,
        StageOutput& output) {
  require_chain(memory);
  const auto readings = std::make_shared<Readings>();
  const StageMemoryPolicy watched{memory.mac_chain, [readings, sample = memory.sample] {
                                    const StageMemory m = sample();
                                    readings->add(m.available_mb());
                                    return m;
                                  }};
  const auto runner = open({[&output](const std::string& line) { output.note(line); }});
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

  auto sessions = nlohmann::json::array();
  if (o.positions) {
    const ModelConfig config = read_model_config(o.dir);
    MacStageModel model(stage, runner->layers(stage, config), config);
    for (uint32_t id = 1; id <= 2; ++id) sessions.push_back(session(model, id, o.positions, *runner));
  }

  // Without --run there is no session, so its state is not part of what this process may hold.
  const uint64_t admitted = weights.plan().resident() + stage.load().table_windows + stage.load().scratch + stage.load().state;
  const uint64_t plan = o.positions ? admitted : admitted - stage.load().state;
  const uint64_t peak = runner->peak_resident();
  const auto locked = runner->locked();
  // Once more with everything still held, judged as the watchdog judges: its last look may be 100 ms old.
  if (const long left = watched.available_mb(); left < kStageReserveMb)
    throw StageRefused(left < 0 ? "Darwin memory pressure or unavailable memory reading with the stage loaded"
                                : "only " + std::to_string(left) + " MiB is available with the stage loaded, below the " +
                                      std::to_string(kStageReserveMb) + " MiB that must stay");
  const std::lock_guard<std::mutex> l(readings->m);
  output.answer(nlohmann::json{{"stage", o.stage},
                               {"tensors", weights.plan().tensors.size()},
                               {"buffers", weights.plan().buffers.size()},
                               {"mapped_bytes", weights.plan().mapped},
                               {"copied_bytes", weights.plan().copied},
                               {"plan_bytes", plan},
                               {"admitted_bytes", admitted},
                               {"peak_resident_bytes", peak},
                               {"locked_bytes", locked.held},
                               {"lock_refused_bytes", locked.refused},
                               {"load_seconds", seconds},
                               {"available_mb", {{"before", readings->before}, {"lowest", readings->lowest}, {"readings", readings->count}}},
                               {"projection", {{"matrix", name}, {"out", matrix.out}, {"in", matrix.in}, {"y", y}}},
                               {"rows", rows},
                               {"sessions", sessions}}
                    .dump());
  if (peak > plan) {
    output.note("ragon-mac-stage: the stage held " + std::to_string(peak) + " bytes at its peak, over the " +
                std::to_string(plan) + " it planned");
    return 1;
  }
  if (o.positions && sessions[0].at("digest") != sessions[1].at("digest")) {
    output.note("ragon-mac-stage: a second session did not give the first one's values: state was left over");
    return 1;
  }
  return 0;
}

int run_or_say(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
               const OpenStageRunner& open, StageOutput& output) {
  const auto say = [&](const std::string& what, int code) { return output.note("ragon-mac-stage: " + what), code; };
  try {
    return run(parse(args), memory, open, output);
  } catch (const Usage& e) {
    return say(std::string(e.what()) + '\n' + kUsage, kUsageExit);
  } catch (const metal::DeviceFailure& e) {
    output.note(e.what());
    return e.code;
  } catch (const StageRefused& e) {
    return say(std::string("refused: ") + e.what(), kLowMemoryExit);
  } catch (const std::exception& e) {
    return say(e.what(), 1);
  }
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
                  const OpenStageRunner& open, std::ostream& out, std::ostream& err) {
  StageOutput output("ragon-mac-stage", out, err);
  return output.end(run_or_say(args, memory, open, output));  // it waits for a reader with the stage gone
}

}  // namespace ragon::advisor::mac
