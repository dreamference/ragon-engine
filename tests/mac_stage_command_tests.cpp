// The command `ragon-mac-stage` (src/advisor/mac_stage_run.hpp) and the proof of a run on the real checkpoint
// (tests/mac_stage_proof.hpp). Host only:
//   ragon-mac-stage-command-tests                      the command on a small checkpoint, the projection done on the CPU,
//                                                      with its switch on and off, and the proof's own rules
//   ragon-mac-stage-command-tests OWN COMMAND          the built command, on and off, on the same small checkpoint: OWN
//                                                      reads the memory the test gives it, COMMAND this Mac's
//   ragon-mac-stage-command-tests COMMAND DIR STAGE    the built command on a stage of Qwen3.8-Flash-Next-NVFP4
//                                                      (revision 6c01ac378d22f6652c9f392c87700496eca8e5dc): once as the
//                                                      files are, once warm, once cold; on stage 0 also every pin
//   ragon-mac-stage-command-tests --command ARGS...    is the command itself, on the CPU (the first two's stand-in)
// COMMAND is shell text. Exit 0: all passed; 64: another number of arguments, and nothing ran.
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <regex>
#include <sstream>
#include <thread>

#include "advisor/mac_stage_run.hpp"
#include "mac_stage_fixture.hpp"
#include "mac_stage_proof.hpp"

namespace fs = std::filesystem;
using namespace mac_stage_fixture;
using namespace mac_stage_proof;
using namespace ragon::advisor;
using ragon::metal::StageBuffers;
using ragon::metal::StageWeights;
using nlohmann::json;

namespace {

int failures = 0;
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                 \
    }                                                             \
  } while (0)
void check(const std::string& why, const std::string& what) {
  std::printf("%s %s%s%s\n", why.empty() ? "ok  " : "FAIL", what.c_str(), why.empty() ? "" : ": ", why.c_str());
  if (!why.empty()) ++failures;
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

// Reads every page it wraps, as locking them does on a Mac.
struct HostBuffers : StageBuffers {
  std::vector<std::vector<uint8_t>> own;
  uint64_t* held;
  explicit HostBuffers(uint64_t* h) : held(h) {}
  bool wrap(const void* pages, size_t bytes) override {
    for (size_t i = 0; i < bytes; i += 4096) (void)static_cast<const volatile uint8_t*>(pages)[i];
    *held += bytes;
    return true;
  }
  void* add(size_t bytes) override { return own.emplace_back(bytes).data(); }
};
struct HostRunner : mac::StageRunner {
  uint64_t held = 0;
  mac::StageDevice device() override { return {64 * mac::kGiB, 51 * mac::kGiB, 38 * mac::kGiB, uint64_t(::sysconf(_SC_PAGESIZE))}; }
  std::unique_ptr<StageBuffers> buffers() override { return std::make_unique<HostBuffers>(&held); }
  void project(StageWeights& w, const std::string& prefix, std::span<const float> x, std::span<float> y) override {
    const auto m = ragon::metal::nvfp4_matrix(w, prefix);
    ragon::metal::check_room(m, 1, x.size_bytes(), y.size_bytes());
    for (uint32_t n = 0; n < m.out; ++n)
      y[n] = float(nvfp4_row(w.host(*m.weights), w.host(*m.scales), m.scale, m.in, n, x.data()));
  }
  std::unique_ptr<mac::StageLayers> layers(mac::MacStage&, const mac::ModelConfig&) override {
    throw std::logic_error("this checkpoint does not run");  // mac_stage_model_tests.cpp has one that does
  }
  Locked locked() override { return {held, 0}; }
};

StageMemoryPolicy reading(const char* chain, std::function<long()> mb = [] { return 64000L; }) {
  return darwin_stage_memory(chain, std::move(mb));
}

struct Result {
  int code = 0, opened = 0;
  std::string out, err;
};
template <class Runner = HostRunner>
Result command(const std::vector<std::string>& args, const StageMemoryPolicy& memory = reading("1")) {
  Result r;
  std::ostringstream out, err;
  r.code = mac::stage_command(args, memory, [&](const auto&) { return ++r.opened, std::make_unique<Runner>(); }, out, err);
  r.out = out.str(), r.err = err.str();
  return r;
}

// The small checkpoint's projection, from the bytes it was written from.
std::vector<double> small_projection() {
  const std::string w = "0123456789abcdef0123456789ABCDEF", s = "\x5B\x7E\x01\x60";
  const auto x = mac::probe_input(32);
  std::vector<double> y;
  for (uint32_t n = 0; n < 2; ++n)
    y.push_back(nvfp4_row(reinterpret_cast<const uint8_t*>(w.data()), reinterpret_cast<const uint8_t*>(s.data()), 6.6e-5f, 32, n, x.data()));
  return y;
}
bool is_small(const json& projection) {
  const auto want = small_projection();
  const auto y = projection.at("y").get<std::vector<double>>();
  bool same = y.size() == 2 && projection.at("out") == 2 && projection.at("in") == 32;
  for (size_t i = 0; same && i < 2; ++i) same = std::fabs(want[i]) > 1e-6 && std::fabs(y[i] - want[i]) < 1e-6 * std::fabs(want[i]) + 1e-9;
  return same;
}

// An output that takes nothing until it is told to.
struct Unread : std::streambuf {
  std::promise<void> read;
  std::shared_future<void> reads = read.get_future().share();
  std::string text;
  std::streamsize xsputn(const char* s, std::streamsize n) override { return reads.wait(), text.append(s, size_t(n)), n; }
  int overflow(int c) override { return reads.wait(), text += char(c), c; }
};

// Whoever reads the result late, or never, does not keep the stage loaded.
void unread_result() {
  Dir d;
  write(d.path, model());
  std::promise<void> freed;
  struct Watched : HostRunner {
    std::promise<void>& freed;
    explicit Watched(std::promise<void>& f) : freed(f) {}
    ~Watched() override { freed.set_value(); }
  };
  Unread sink;
  std::ostream out(&sink);
  std::ostringstream err;
  auto code = std::async(std::launch::async, [&] {
    return mac::stage_command({"--ckpt", d.path.string(), "--stage", "0"}, reading("1"),
                              [&](const auto&) { return std::make_unique<Watched>(freed); }, out, err);
  });
  EXPECT(freed.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready);
  EXPECT(code.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
  sink.read.set_value();
  EXPECT(code.get() == 0 && is_small(json::parse(sink.text).at("projection")));
}

// A backend warning and a fatal open error both reach the command's reader after the open has returned.
void device_messages_during_open() {
  Unread unread;
  std::ostream err(&unread);
  std::ostringstream out;
  std::promise<void> warned;
  auto code = std::async(std::launch::async, [&] {
    return mac::stage_command({"--ckpt", ".", "--stage", "0"}, reading("1"),
                              [&](const ragon::metal::DeviceMessages& messages) -> std::unique_ptr<mac::StageRunner> {
                                messages.note("device warning");
                                warned.set_value();
                                messages.fail("device open failed", 2);
                              }, out, err);
  });
  const bool returned = warned.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  unread.read.set_value();
  EXPECT(returned && code.get() == 2);
  EXPECT(out.str().empty() && unread.text == "device warning\ndevice open failed\n");
}

void on_and_off() {
  Dir d;
  write(d.path, model());
  const std::string dir = d.path.string();
  EXPECT(mac::probe_input(200)[101] == -50 / 64.0f && mac::probe_input(200)[3] == (111 % 101 - 50) / 64.0f);
  // Off in every spelling but 1: neither the GPU, nor the checkpoint, nor the memory is looked at.
  int reads = 0;
  for (const char* v : {static_cast<const char*>(nullptr), "0", "true"})
    for (const std::string& at : {dir, std::string("/nonexistent")}) {
      const auto r = command({"--ckpt", at, "--stage", "0"}, reading(v, [&] { return ++reads, 64000L; }));
      EXPECT(r.code == kLowMemoryExit && r.opened == 0 && r.out.empty() && has(r.err, "switched off"));
    }
  EXPECT(reads == 0);
  // On: every stage loads its own ranges and gives its first projection.
  for (int s = 0; s < mac::kStages; ++s) {
    const auto r = command({"--ckpt", dir, "--stage", std::to_string(s)});
    EXPECT(r.code == 0 && r.opened == 1 && r.err.empty());
    const auto j = json::parse(r.out);
    EXPECT(j.at("stage") == s && j.at("projection").at("matrix") == expert(s) && is_small(j.at("projection")));
    EXPECT(j.at("mapped_bytes") > 0 && j.at("copied_bytes") == 0 && j.at("rows").empty());
    const uint64_t weights = j.at("mapped_bytes"), windows = s ? 0 : mac::kGiB + 512 * 16 * 90;
    EXPECT(j.at("plan_bytes") == weights + windows + 3 * mac::kGiB);
    EXPECT(j.at("admitted_bytes") == j.at("plan_bytes").get<uint64_t>() + 4 * mac::kGiB);
  }
  // Rows of the table, in the order asked.
  const auto r = command({"--ckpt", dir, "--stage", "0", "--rows", "1151,48"});
  EXPECT(r.code == 0);
  const auto rows = json::parse(r.out).at("rows");
  const auto hex = [](int shard, uint64_t row, size_t n, bool scale) {
    std::string s;
    char b[3];
    for (size_t i = 0; i < n; ++i) std::snprintf(b, sizeof b, "%02x", table_byte(shard, row, i, scale)), s += b;
    return s;
  };
  EXPECT(rows.size() == 2 && rows[0].at("row") == 1151 && rows[0].at("weights") == hex(127, 8, 80, false) &&
         rows[0].at("scales") == hex(127, 8, 10, true) && rows[1].at("weights") == hex(5, 3, 80, false));
}

void refusals() {
  Dir d;
  write(d.path, model());
  const std::string dir = d.path.string();
  for (const std::vector<std::string>& args : std::vector<std::vector<std::string>>{
           {}, {"--ckpt", dir}, {"--stage", "0"}, {"--ckpt", dir, "--stage", "3"}, {"--ckpt", dir, "--stage", "-1"},
           {"--ckpt", dir, "--stage", "0x"}, {"--ckpt", dir, "--stage"}, {"--ckpt", dir, "--stage", "0", "--draft", "1"},
           {"--ckpt", dir, "--stage", "0", "--rows", "1,"}, {"--ckpt", dir, "--stage", "1", "--rows", "1"},
           {"--ckpt", dir, "--stage", "1", "--run", "0"}, {"--ckpt", dir, "--stage", "1", "--run", "65537"}}) {
    const auto r = command(args);
    EXPECT(r.code == 64 && r.opened == 0 && has(r.err, "usage:"));
  }
  auto r = command({"--ckpt", dir, "--stage", "0"}, reading("1", [] { return 20000L; }));
  EXPECT(r.code == kLowMemoryExit && r.out.empty() && has(r.err, "short by"));
  r = command({"--ckpt", dir, "--stage", "0", "--rows", "1152"});
  EXPECT(r.code == 1 && r.out.empty() && has(r.err, "past the table"));
  r = command({"--ckpt", dir, "--stage", "0", "--run", "65536"});
  EXPECT(r.code == 1 && r.out.empty() && has(r.err, "cannot open config.json"));
  r = command({"--ckpt", dir + "/none", "--stage", "0"});
  EXPECT(r.code == 1 && r.out.empty() && has(r.err, "cannot open"));
  // A checkpoint of other dimensions is computed in its own, and is not taken for the pinned one.
  auto v = model();
  for (auto& t : v) {
    if (t.name == kExpert + ".weight") t.shape = {24, 48}, t.data = std::string(24 * 48, 'w');
    if (t.name == kExpert + ".weight_scale") t.shape = {24, 6}, t.data = std::string(24 * 6, '\x40');
  }
  write(d.path, v);
  r = command({"--ckpt", dir, "--stage", "0"});
  EXPECT(r.code == 0);
  const auto p = json::parse(r.out).at("projection");
  EXPECT(p.at("out") == 24 && p.at("in") == 96 && p.at("y").size() == 24);
  EXPECT(has(off_pins(p), "24 x 96 with 24 values, the pinned one is 640 x 2560"));
}

// The command's own last reading, with the stage still loaded, refuses as the watchdog does. The watchdog has its own
// thread and sees enough memory throughout; the command's thread reads at admission and then at the end.
std::string shipped(const Run& r, const std::string& said, bool pressure);
void last_reading() {
  Dir d;
  write(d.path, model());
  const auto self = std::this_thread::get_id();
  for (const auto& [last, why] : std::vector<std::pair<long, const char*>>{
           {16384, nullptr}, {16383, "only 16383 MiB"}, {0, "only 0 MiB"}, {-1, "unavailable memory reading"}}) {
    int own = 0;
    const auto r = command({"--ckpt", d.path.string(), "--stage", "0"},
                           reading("1", [&, last = last] { return std::this_thread::get_id() == self && ++own == 2 ? last : 64000L; }));
    EXPECT(own == 2);
    if (why) EXPECT(r.code == kLowMemoryExit && r.out.empty() && has(r.err, why) && shipped({r.code, ""}, r.err, false).empty());
    else EXPECT(r.code == 0 && json::parse(r.out).at("available_mb").at("lowest") == 16384);
  }
}

// The projection's vectors are sized by the checkpoint: a matrix over the bound is refused before there is one.
void wide_matrices() {
  for (const uint64_t over : {0, 1}) {
    Dir d;
    const uint64_t out = mac::kProjectionValues - 32 + over;
    auto v = model();
    for (auto& t : v) {
      if (t.name == kExpert + ".weight") t.shape = {out, 16}, t.data = std::string(out * 16, 'w');
      if (t.name == kExpert + ".weight_scale") t.shape = {out, 2}, t.data = std::string(out * 2, '\x40');
    }
    write(d.path, v);
    const auto r = command({"--ckpt", d.path.string(), "--stage", "0"});
    if (over) EXPECT(r.code == 1 && r.out.empty() && has(r.err, "65505 x 32: this command projects at most 65536 values"));
    else EXPECT(r.code == 0 && json::parse(r.out).at("projection").at("y").size() == out);
  }
}

// Memory taken and given back while the stage loads is in the report: the lowest reading, not the last.
std::atomic<int> reads{0};
struct SlowRunner : HostRunner {
  void project(StageWeights& w, const std::string& prefix, std::span<const float> x, std::span<float> y) override {
    HostRunner::project(w, prefix, x, y);
    while (reads < 4) std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the watchdog's, every 100 ms
  }
};
struct LargeRunner : HostRunner {
  uint64_t peak_resident() override { return 60 * mac::kGiB; }
};
void peak() {
  Dir d;
  write(d.path, model());
  const std::vector<std::string> args{"--ckpt", d.path.string(), "--stage", "0"};
  reads = 0;
  auto r = command<SlowRunner>(args, reading("1", [] { return ++reads == 3 ? 30000L : 64000L; }));
  EXPECT(r.code == 0);
  auto j = json::parse(r.out);
  EXPECT(j.at("available_mb").at("before") == 64000 && j.at("available_mb").at("lowest") == 30000 && j.at("available_mb").at("readings") >= 5);
  EXPECT(has(over_budget(j), "available memory fell by 34000 MiB"));
  r = command<LargeRunner>(args);
  EXPECT(r.code == 1 && has(r.err, "over the") && json::parse(r.out).at("peak_resident_bytes") == 60 * mac::kGiB);
  // The kernel's own mark: 64 MiB taken and given back stays in it.
  const uint64_t was = HostRunner().peak_resident();
  {
    std::vector<uint8_t> big(size_t(64 << 20) + was, 1);
    EXPECT(big[big.size() / 2] == 1);
  }
  EXPECT(was > 0 && HostRunner().peak_resident() >= was + (64 << 20));
}

void budget_rules() {
  const uint64_t gib = mac::kGiB;
  const json good{{"plan_bytes", 28 * gib}, {"admitted_bytes", 32 * gib}, {"peak_resident_bytes", 25 * gib}, {"mapped_bytes", 24 * gib},
                  {"copied_bytes", 0}, {"locked_bytes", 24 * gib + 4096}, {"available_mb", {{"before", 50000}, {"lowest", 25000}}}};
  EXPECT(over_budget(good).empty());
  const auto with = [&](const char* key, uint64_t v) {
    json j = good;
    j[key] = v;
    return over_budget(j);
  };
  EXPECT(has(with("admitted_bytes", 48 * gib + 1), "48 GiB") && has(with("peak_resident_bytes", 28 * gib + 1), "planned"));
  EXPECT(has(with("peak_resident_bytes", 24 * gib - 1), "never had its weights") && has(with("copied_bytes", 1), "locked in place"));
  EXPECT(has(with("locked_bytes", 48 * gib), "locked in place") && has(with("locked_bytes", 0), "locked in place"));
  json j = good;
  j["available_mb"] = {{"before", 40000}, {"lowest", 16383}};
  EXPECT(has(over_budget(j), "only 16383 MiB"));
  j["available_mb"] = {{"before", 60000}, {"lowest", 60000 - (28 * 1024 + 1)}};
  EXPECT(has(over_budget(j), "fell by"));
}

// Every one of the 640 values is looked at: a lost sign anywhere is found, and so is a small shift.
void pins() {
  json p{{"out", kPinnedOut}, {"in", kPinnedIn}, {"y", std::vector<float>(std::begin(kPinnedProjection), std::end(kPinnedProjection))}};
  EXPECT(off_pins(p).empty());
  int missed = 0;
  for (unsigned i = 0; i < kPinnedOut; ++i)
    for (const double wrong : {-kPinnedProjection[i], kPinnedProjection[i] + 3e-5, std::nan("")}) {
      const json was = p["y"][i];
      p["y"][i] = wrong == wrong ? json(wrong) : json(1e30);
      if (!has(off_pins(p), ("value " + std::to_string(i) + " is").c_str())) ++missed;
      p["y"][i] = was;
    }
  EXPECT(missed == 0);
  p["y"].erase(639);
  EXPECT(has(off_pins(p), "639 values"));
  p["y"].push_back(kPinnedProjection[639]), p["in"] = 1280;
  EXPECT(has(off_pins(p), "640 x 1280"));

  json rows = json::array();
  for (const auto& r : kPinnedRows) rows.push_back({{"row", r.row}, {"weights", r.weights + std::string(144, '0')}, {"scales", r.scales}});
  EXPECT(off_rows(rows).empty());
  auto bad = rows;
  bad[4]["scales"] = "01010101010101010102";
  EXPECT(has(off_rows(bad), "row 320001535"));
  bad = rows, bad.erase(0);
  EXPECT(!off_rows(bad).empty());
  bad = rows, bad[1]["weights"] = kPinnedRows[1].weights;  // a row of 8 bytes
  EXPECT(!off_rows(bad).empty());
}

std::string joined(const std::vector<uint64_t>& rows) {
  std::string s;
  for (const uint64_t r : rows) s += (s.empty() ? "" : ",") + std::to_string(r);
  return s;
}

// Runs `command` on a stage three times, judging before each start what is in memory; returns why it stopped, empty
// after three runs. The table's rows are read through their own windows, so they have their own share: 5 rows would not
// show beside 24 GiB. Both shares must be cold, or both warm.
std::string prove(const std::string& command, const std::string& dir, int stage, const std::vector<uint64_t>& rows,
           const std::function<void(const json&)>& judge) {
  const auto files = mac::read_stage_files(dir, stage);
  const auto weights = pages_of(dir, files.tensors), looked_up = pages_of(dir, row_ranges(files.table, rows));
  const std::string line = "RAGON_ADVISOR_MAC_CHAIN=1 " + command + " --ckpt '" + dir + "' --stage " + std::to_string(stage) +
                           (rows.empty() ? "" : " --rows " + joined(rows));
  for (const std::string how : {"first", "warm", "cold"}) {
    if (how == "cold") evict(weights), evict(looked_up);
    const double share = cached(weights), of_rows = looked_up.empty() ? share : cached(looked_up);
    std::printf("%s: %.2f %% of the weights and %.2f %% of the rows are in memory before the start\n", how.c_str(), share * 100, of_rows * 100);
    const std::string why = how == "warm" ? not_warm(std::min(share, of_rows)) : how == "cold" ? not_cold(std::max(share, of_rows)) : "";
    if (!why.empty()) return why;
    const auto start = std::chrono::steady_clock::now();
    const Run r = shell(line);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (r.code != 0) return how + " run: exit " + std::to_string(r.code);
    auto j = json::parse(r.out);
    judge(j);
    j["projection"].erase("y"), j.erase("rows");
    std::printf("%s: %.1f s in all; %s\n", how.c_str(), seconds, j.dump().c_str());
  }
  return "";
}

std::string error(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

// The files lie in the working directory, a drive's: a memory file system keeps its pages, and then nothing is cold.
void cold_and_warm(const std::string& self) {
  Dir d(fs::current_path());
  write(d.path, model());
  const std::string dir = d.path.string();
  EXPECT(shell("sync '" + dir + "'/*").code == 0);  // only clean pages can be dropped
  const std::string command = "'" + self + "' --command";
  int runs = 0;
  EXPECT(prove(command, dir, 0, {0, 1151}, [&](const json& j) { runs += is_small(j.at("projection")) && j.at("rows").size() == 2; }).empty());
  EXPECT(runs == 3);
  // A stage without a table is judged by its weights alone.
  runs = 0;
  EXPECT(prove(command, dir, 1, {}, [&](const json&) { ++runs; }).empty() && runs == 3);
  // Pages somebody holds are not dropped, and then the run is not called cold; nor is a dropped file called warm.
  const auto files = mac::read_stage_files(dir, 0);
  for (const auto& tensors : {files.tensors, row_ranges(files.table, {0, 1151})}) {
    const auto ranges = pages_of(dir, tensors);
    EXPECT(!ranges.empty());
    each_mapping(ranges, [&](int, void* p, const Pages& r) {
      if (::mlock(p, size_t(r.bytes)) != 0) return false;
      const std::string refused = error([&] { evict(ranges); });  // a system may keep locked pages or refuse the call
      EXPECT(!refused.empty() || has(not_cold(cached(ranges)), "cold run unavailable"));
      return true;
    });
    evict(ranges);
    EXPECT(cached(ranges) == 0 && has(not_warm(cached(ranges)), "warm run unavailable"));
  }
  // Warm needs both: with only the weights or only the looked-up row dropped after the first run, there is no second.
  // The row is the table's last, behind 128 KiB in both files that no stage loads: its pages hold none of the weights.
  auto apart = model();
  for (const char* gap : {"model.visual.a.weight", "model.visual.b.weight"})
    apart.insert(apart.end() - 2, {gap, "U8", {128 << 10}, std::string(128 << 10, 'v')});
  write(d.path, apart);
  EXPECT(shell("sync '" + dir + "'/*").code == 0);
  const auto moved = mac::read_stage_files(dir, 0);
  const auto weights = pages_of(dir, moved.tensors), last_row = pages_of(dir, row_ranges(moved.table, {1151}));
  for (const bool drop_row : {true, false}) {
    runs = 0;
    const std::string why = prove(command, dir, 0, {1151}, [&](const json&) {
      ++runs;
      evict(drop_row ? last_row : weights);
      EXPECT(cached(drop_row ? weights : last_row) == 1 && cached(drop_row ? last_row : weights) == 0);
    });
    EXPECT(runs == 1 && has(why, "warm run unavailable"));
  }
  EXPECT(has(error([&] { evict({{dir + "/none", 0, 4096}}); }), "cannot open") && has(error([&] { cached({}); }), "no pages"));
  EXPECT(not_cold(0.01).empty() && !not_cold(0.011).empty() && not_warm(0.95).empty() && !not_warm(0.94).empty());
}

// The proof turns row numbers into file ranges before any stage loads, so it refuses a table without usable dimensions
// itself, by name: run as the real proof is, in its own process, with a command that is never reached.
void bad_tables(const std::string& self) {
  // Every shard alike, its scales too: nothing but the missing or zero dimension is wrong.
  for (const auto& [shape, bytes] : std::vector<std::pair<std::vector<uint64_t>, size_t>>{{{}, 1}, {{720}, 720}, {{0, 80}, 0}, {{9, 0}, 0}}) {
    Dir d;
    auto v = model();
    for (auto& t : v)
      if (t.name.starts_with(kTable + "shard_")) {
        const bool scale = t.name.ends_with("_scale") && shape.size() == 2;
        t.shape = scale ? std::vector<uint64_t>{shape[0], shape[1] / 8} : shape, t.data = std::string(bytes, 'w');
      }
    write(d.path, v);
    const Run r = shell("'" + self + "' 'echo reached;' '" + d.path.string() + "' 0");
    EXPECT(r.code == 1 && has(r.out, "FAIL no exception: shard 0 of the n-gram table does not have the table's shape"));
  }
  Dir d;
  write(d.path, model());
  const auto files = mac::read_stage_files(d.path, 0);
  EXPECT(has(error([&] { row_ranges(files.table, {1152}); }), "row 1152 is past the table") && row_ranges(files.table, {1151}).size() == 2);
}

// Whether the shipped command's answer is right on a Mac that other programs may have left short of memory: the first
// projection, or a refusal by numbers that are short, or by a kernel that reports memory `pressure`. Once the stage was
// let in, the watchdog or the last look may still end it, below 16,384 MiB or by the kernel's word: `pressure` is read
// after the run and may be over by then, and a reading that never works is refused before the load.
std::string shipped(const Run& r, const std::string& said, bool pressure) {
  if (r.code == 0) return is_small(json::parse(r.out).at("projection")) ? "" : "a wrong projection: " + r.out;
  static const std::regex loaded(
      "refused: only ([0-9]+) MiB is available with the stage loaded, below the 16384 MiB that must stay|"
      "memory guard: ([0-9]+) MiB available, below 16 GiB; deferring stage|"
      "refused: Darwin memory pressure or unavailable memory reading with the stage loaded|"
      "memory guard: Darwin memory pressure or unavailable memory reading; deferring stage");
  if (std::smatch m; r.code == kLowMemoryExit && std::regex_search(said, m, loaded)) {
    const std::string left = m[1].str() + m[2].str();  // one of them, or neither: the kernel's word has no number
    return left.empty() || std::stol(left) < mac::kStageReserveMb ? "" : "a refusal with enough left: " + said;
  }
  long need = 0, reserve = 0, avail = 0, lack = 0;
  const auto at = said.find(" needs ");
  const bool counted = at != std::string::npos &&
                       std::sscanf(said.c_str() + at, " needs %ld MiB and must leave %ld MiB available, but only %ld MiB "
                                   "is available: short by %ld MiB", &need, &reserve, &avail, &lack) == 4;
  if (r.code == kLowMemoryExit && counted ? lack > 0 && lack == need + reserve - avail
                                          : r.code == kLowMemoryExit && pressure && has(said, "memory"))
    return "";
  return "exit " + std::to_string(r.code) + " " + said;
}

// How the watchdog of a stage ends its process at this reading.
Run guarded(long mb) {
  Dir d;
  const std::string said = (d.path / "stderr").string();
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  if (pid == 0) {
    if (!std::freopen(said.c_str(), "w", stderr)) ::_exit(1);
    const MemoryWatchdog guard(reading("1", [mb] { return mb; }));
    std::this_thread::sleep_for(std::chrono::seconds(30));
    ::_exit(0);
  }
  int status = 0;
  if (pid < 0 || ::waitpid(pid, &status, 0) != pid) throw std::runtime_error("no watchdog process");
  std::stringstream text;
  text << std::ifstream(said).rdbuf();
  return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, text.str()};
}

void shipped_answers() {
  const std::string needs = "ragon-mac-stage: refused: advisor stage 0 needs 8193 MiB and must leave 24576 MiB available, but only ";
  EXPECT(shipped({75, ""}, needs + "31202 MiB is available: short by 1567 MiB. Close", false).empty());
  EXPECT(!shipped({75, ""}, needs + "31202 MiB is available: short by 1566 MiB. Close", true).empty());
  EXPECT(!shipped({75, ""}, needs + "32769 MiB is available: short by 0 MiB. Close", false).empty());
  EXPECT(!shipped({1, ""}, needs + "31202 MiB is available: short by 1567 MiB. Close", false).empty());
  const std::string unread = "ragon-mac-stage: refused: cannot read this Mac's available memory";
  EXPECT(shipped({75, ""}, unread, true).empty() && !shipped({75, ""}, unread, false).empty());
  EXPECT(!shipped({75, ""}, "ragon-mac-stage: switched off", true).empty());
  // Ended with the stage loaded: right whatever the pressure is afterwards, and only by a number below the reserve.
  const std::string only = "ragon-mac-stage: refused: only ", stay = " MiB is available with the stage loaded, below the 16384 MiB that must stay";
  const std::string guard = "memory guard: ", below = " MiB available, below 16 GiB; deferring stage";
  for (const long mb : {15000L, 0L, -1L}) {
    const Run r = guarded(mb);
    EXPECT(r.code == kLowMemoryExit && shipped({r.code, ""}, r.out, false).empty() && shipped({r.code, ""}, r.out, true).empty());
  }
  for (const bool pressed : {false, true}) {
    EXPECT(shipped({75, ""}, only + "16383" + stay, pressed).empty() && !shipped({75, ""}, only + "16384" + stay, pressed).empty());
    EXPECT(shipped({75, ""}, guard + "15000" + below, pressed).empty() && !shipped({75, ""}, guard + "16384" + below, pressed).empty());
    EXPECT(!shipped({1, ""}, only + "15000" + stay, pressed).empty() && !shipped({1, ""}, guard + "15000" + below, pressed).empty());
  }
}

// The built command on the small checkpoint: the switch in the environment, the real device, and the memory reading of
// the test (`own`) or of this Mac (`command`).
void built(const std::string& own, const std::string& command) {
  Dir d;
  write(d.path, model());
  const std::string args = " --ckpt '" + d.path.string() + "' --stage ";
  for (const char* off : {"env -u RAGON_ADVISOR_MAC_CHAIN ", "RAGON_ADVISOR_MAC_CHAIN=0 "}) {
    const Run r = shell(off + command + args + "0 2>&1");
    check(r.code == kLowMemoryExit && has(r.out, "switched off") ? "" : "exit " + std::to_string(r.code) + " " + r.out, "switch off: refused");
  }
  for (int s = 0; s < mac::kStages; ++s) {
    const Run r = shell("RAGON_ADVISOR_MAC_CHAIN=1 " + own + args + std::to_string(s));
    check(r.code == 0 && is_small(json::parse(r.out).at("projection")) ? "" : "exit " + std::to_string(r.code) + " " + r.out,
          "switch on: stage " + std::to_string(s) + " gives its first projection");
  }
  // Stage 0 needs 8,193 MiB beside a reserve of 16,384 MiB (a 64 GB Mac) or more: one MiB short there, more on a larger one.
  const Run low = shell("FIXTURE_HOST_MIB=24576 RAGON_ADVISOR_MAC_CHAIN=1 " + own + args + "0 2>&1");
  check(low.code == kLowMemoryExit && has(low.out, "only 24576 MiB is available") ? "" : "exit " + std::to_string(low.code) + " " + low.out,
        "24,576 MiB available: refused");
  const fs::path err = d.path / "stderr";
  const Run real = shell("RAGON_ADVISOR_MAC_CHAIN=1 " + command + args + "0 2>'" + err.string() + "'");
  const bool pressure = shell("sysctl -n kern.memorystatus_vm_pressure_level").out != "1\n";
  std::stringstream said;
  said << std::ifstream(err).rdbuf();
  if (real.code) std::printf("the shipped command on this Mac: %s", said.str().c_str());
  check(shipped(real, said.str(), pressure), "the shipped command, this Mac's own memory reading");
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  if (!args.empty() && args[0] == "--command")
    return mac::stage_command({args.begin() + 1, args.end()}, reading(std::getenv("RAGON_ADVISOR_MAC_CHAIN")),
                              [](const auto&) { return std::make_unique<HostRunner>(); }, std::cout, std::cerr);
  if (args.size() == 1 || args.size() > 3) {
    std::fprintf(stderr, "usage: ragon-mac-stage-command-tests [OWN COMMAND | COMMAND DIR STAGE | --command ARGS...]\n");
    return 64;
  }
  try {
    if (args.size() == 3) {
      const int stage = std::atoi(args[2].c_str());
      std::vector<uint64_t> rows;
      if (stage == 0)
        for (const auto& r : kPinnedRows) rows.push_back(r.row);
      int runs = 0;
      const std::string why = prove(args[0], args[1], stage, rows, [&](const json& j) {
        ++runs;
        if (stage == 0) check(off_pins(j.at("projection")), "all 640 values of the pinned projection"), check(off_rows(j.at("rows")), "the pinned rows");
        check(over_budget(j), "memory within what was admitted, at its peak");
      });
      check(why.empty() && runs != 3 ? "only " + std::to_string(runs) : why, "three runs");
    } else if (args.size() == 2) {
      built(args[0], args[1]);
    } else {
      on_and_off();
      unread_result();
      device_messages_during_open();
      refusals();
      last_reading();
      wide_matrices();
      peak();
      budget_rules();
      shipped_answers();
      pins();
      cold_and_warm(fs::absolute(argv[0]).string());
      bad_tables(fs::absolute(argv[0]).string());
    }
  } catch (const std::exception& e) {
    check(e.what(), "no exception");
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
