#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#include "advisor/packed_half.hpp"
#include "advisor/packed_plan.hpp"
#include "advisor/packed_preflight.hpp"
#include "backend/hip/process_shared.hpp"

using namespace ragon::advisor;
namespace {
constexpr size_t window = 32;
struct Destination final : PackedDestination {
  std::vector<uint8_t> block;
  // The largest ordinary fixture tensor is 96 bytes. An oversized read must reach the 32-byte copy assertion.
  std::array<std::array<uint8_t, 3 * window>, 4> staging{};
  size_t max_copy = 0;
  explicit Destination(size_t size) : block(size, 0) {}
  uint8_t* host(size_t lane) override { return staging.at(lane).data(); }
  uintptr_t address(size_t off) const override { return reinterpret_cast<uintptr_t>(block.data() + off); }
  void copy(size_t off, const void* src, size_t n) override {
    if (n > window || off + n > block.size()) throw std::runtime_error("upload exceeded bound");
    max_copy = std::max(max_copy, n);
    std::memcpy(&block.at(off), src, n);
  }
  void tiles(size_t off, const void* v, const void* s, size_t count) override {
    if (8 * count > window) throw std::runtime_error("retile exceeded bound");
    for (size_t i = 0; i < count; ++i) {
      copy(off + 9 * i, static_cast<const uint8_t*>(v) + 8 * i, 8);
      copy(off + 9 * i + 8, static_cast<const uint8_t*>(s) + i, 1);
    }
  }
};
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void must_refuse(const char* reason, F check) {
  try {
    check();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()) == reason) return;
    throw;
  }
  throw std::runtime_error(std::string("expected refusal: ") + reason);
}

// The runtime's own shared memory is no part of a window. Two boxes read 73,388,032 and 73,383,936 bytes after a first
// 64 MiB window, and the first of them 1,363,968 more after a 1 GiB device fill.
void check_runtime_start(StageMemory memory, size_t planned) {
  constexpr size_t fill = 1363968;
  for (const size_t first : {size_t(73388032), size_t(73383936)}) {
    PackedPressure unstarted;
    unstarted.admit(memory, planned, 0);
    must_refuse("shared usage rose beyond the pinned upload window",
                [&] { unstarted.after_pin(memory, first, packed_window); });
    // Not a measured sequence: all of the excess at the start and windows of exactly their own size.
    const size_t start = first - packed_window + fill;
    const auto pinned = [&](size_t windows) {
      PackedPressure p;
      p.admit(memory, planned, 0);
      p.after_start(memory, start);
      for (size_t i = 1; i <= windows; ++i) p.after_pin(memory, start + i * packed_window, packed_window);
      return p;
    };
    pinned(4).sample(memory, start + 4 * packed_window);
    for (size_t windows = 0; windows < 4; ++windows)
      must_refuse("shared usage rose beyond the pinned upload window", [&] {
        pinned(windows).after_pin(memory, start + (windows + 1) * packed_window + 1, packed_window);
      });
    must_refuse("packed load spilled into shared memory",
                [&] { pinned(4).sample(memory, start + 4 * packed_window + 1); });
    // The readings of a real forced spill, in MiB, are refused after the start and after every window.
    for (const size_t spilled : {5639, 21461, 30389})
      for (size_t windows = 0; windows <= 4; ++windows)
        must_refuse("packed load spilled into shared memory",
                    [&] { pinned(windows).sample(memory, spilled << 20); });
  }
  // Measured on a Radeon 8060S with 96 GiB set aside, the same in every run: the start with its repeats, four windows of
  // exactly their size, and nothing for a block of 83 GiB, its fill and the copies after it.
  constexpr size_t measured = 12832768, late = 983040;
  PackedPressure load;
  load.admit(memory, planned, 0);
  load.after_start(memory, measured);
  for (size_t i = 1; i <= 4; ++i) load.after_pin(memory, measured + i * packed_window, packed_window);
  load.sample(memory, measured + 4 * packed_window);
  // A start with one use of each kind left that late part to the first fill of the load, which is refused as a spill.
  PackedPressure once;
  once.admit(memory, planned, 0);
  once.after_start(memory, measured - late);
  for (size_t i = 1; i <= 4; ++i) once.after_pin(memory, measured - late + i * packed_window, packed_window);
  must_refuse("packed load spilled into shared memory", [&] { once.sample(memory, measured + 4 * packed_window); });
  // A spill at the start itself is no start.
  PackedPressure spilt;
  spilt.admit(memory, planned, 0);
  must_refuse("the GPU runtime took more shared memory than its bound",
              [&] { spilt.after_start(memory, size_t(5639) << 20); });
  // The bound counts from what the process held before, and holds to the byte.
  for (const size_t before : {size_t(0), size_t(4096)}) {
    PackedPressure p;
    p.admit(memory, planned, before);
    must_refuse("the GPU runtime took more shared memory than its bound",
                [&] { p.after_start(memory, before + (size_t(13) << 20) + 1); });
    p.after_start(memory, before + (size_t(13) << 20));
    // What the start took is no allowance for later: the next byte is a spill.
    must_refuse("packed load spilled into shared memory", [&] { p.sample(memory, before + (size_t(13) << 20) + 1); });
  }
}

void check_shared_pressure(StageMemory memory, size_t planned) {
  constexpr long long mib = 1LL << 20;
  // Windows forced-spill trace of one process: its shared memory was 0, 5639, 21461, then 30389 MiB. The kernel's
  // statistics have one reading per segment, and the process's own memory (30000 MiB here) is no part of the sum.
  auto reading = [&](long long bytes, bool valid = true) {
    return ragon::gpu::process_shared_usage([&](auto visit) {
      visit(false, 30000 * mib, true);
      visit(true, bytes, valid);
      return true;
    });
  };
  require(reading(0) == 0 && reading(5639 * mib) == 5639 * mib, "wrong process shared memory");
  require(reading(21461 * mib, false) < 0 && reading(-1) < 0, "an invalid shared reading was accepted");
  require(ragon::gpu::process_shared_usage([](auto) { return true; }) < 0, "no segment was read as zero");
  require(ragon::gpu::process_shared_usage([](auto) { return false; }) < 0, "a failed query was read as zero");
  // A segment whose statistics fail does not say whether it is shared: it is no reading, whatever the others hold.
  require(ragon::gpu::process_shared_usage([&](auto visit) {
            visit(true, 5639 * mib, true);
            visit(false, 0, false);
            return true;
          }) < 0, "a partial shared usage was accepted");
  require(ragon::gpu::process_shared_usage([&](auto visit) {
            visit(true, 5639 * mib, true);
            visit(true, mib, true);
            return true;
          }) == 5640 * mib, "shared segments were not summed");
  // Exercise both limits of the four-window plan.
  for (size_t pin_growth : {size_t(0), packed_window}) {
    PackedPressure pressure;
    pressure.admit(memory, planned, reading(0));
    size_t pinned = 0;
    for (int i = 0; i < 4; ++i) {
      pinned += pin_growth;
      pressure.after_pin(memory, pinned, packed_window);
    }
    pressure.sample(memory, pinned);
    must_refuse("packed load spilled into shared memory", [&] { pressure.sample(memory, pinned + 1); });
    for (long long observed : {5639, 21461, 30389})
      must_refuse("packed load spilled into shared memory", [&] { pressure.sample(memory, reading(observed * mib)); });
  }
  PackedPressure pressure;
  pressure.admit(memory, planned, reading(0));
  must_refuse("shared usage rose beyond the pinned upload window",
              [&] { pressure.after_pin(memory, packed_window + 1, packed_window); });
  check_runtime_start(memory, planned);
}

// The adapter's own memory has one reading per segment; the packed load is judged by the sum of the dedicated ones.
void check_dedicated_usage(StageMemory memory, size_t planned) {
  constexpr long long mib = 1LL << 20;
  auto reading = [&](long long second, bool second_valid, long long shared = 4096LL << 20, bool first = true) {
    return ragon::gpu::adapter_dedicated_usage([&](auto visit) {
      if (first) {
        visit(false, 256 * mib, true);
        visit(false, second, second_valid);
      }
      visit(true, shared, true);
      return true;
    });
  };
  // As windows_memory reports it: an unreadable usage leaves -1 for both.
  auto admit = [&](long long used) {
    const long total = used < 0 ? -1 : 98304;
    PackedPressure{}.admit({memory.host_mb, used < 0 ? -1 : total - long(used / mib), memory.commit_mb, true, total,
                            memory.process_commit_mb}, planned, 0);
  };
  require(reading(13 * mib, true) == 269 * mib, "adapter parts were not summed");
  admit(reading(13 * mib, true));
  require(reading(13 * mib, true, -1) == 269 * mib, "a shared segment's reading decided");
  require(ragon::gpu::adapter_dedicated_usage([](auto) { return false; }) < 0, "a failed query was accepted");
  require(reading(1024 * mib, true) == 1280 * mib, "adapter parts were not summed");
  bool refused = false;
  try {
    admit(reading(1024 * mib, true));
  } catch (const std::runtime_error&) {
    refused = true;
  }
  require(refused, "a full adapter was admitted");
  require(reading(0, false) < 0, "a partial dedicated usage was accepted");
  require(reading(0, true, 4096 * mib, false) == 0, "an adapter with shared segments alone was not read as 0 bytes");
  const char* unread = "the GPU's dedicated memory and its use: not known, and the stage does not load without it. Read "
                       "this computer's memory again.";
  must_refuse(unread, [&] { admit(reading(0, false)); });
  // The packed load takes the stage's floor: 256 MiB below 96 GiB, and no lower.
  auto floor = memory;
  floor.dedicated_mb = floor.dedicated_total_mb = 98048;
  PackedPressure{}.admit(floor, size_t(1) << 30, 0);
  const std::string front(64, 'a'), back(64, 'b');
  auto receipt = packed_receipt(1, "pinned", floor, 0, 10000, back);
  verify_packed_peer(receipt, 1, "pinned", 10000, front);
  // Below it a readable box is told its reading and the setting, in the stage's own words, wherever it is judged.
  floor.dedicated_mb = floor.dedicated_total_mb = 98047;
  const char* too_small = "dedicated GPU memory: the adapter has 98047 MiB and the stage needs at least 98048 MiB. "
                          "Set the dedicated GPU memory to 96 GiB.";
  require(floor.refusal(size_t(1) << 30) == too_small, "the stage and the packed load name the floor differently");
  must_refuse(too_small, [&] { PackedPressure{}.admit(floor, size_t(1) << 30, 0); });
  must_refuse(too_small, [&] { PackedPressure{}.sample(floor, 0); });
  for (int stage : {0, 1}) must_refuse(too_small, [&] { packed_receipt(stage, "pinned", floor, 0, 10000, back); });
  receipt["dedicated_mb"] = receipt["total_mb"] = 98047;
  must_refuse(too_small, [&] { verify_packed_peer(receipt, 1, "pinned", 10000, front); });
  // A counter that is missing or contradicts another keeps its own message, on a small box too, before and during a load.
  const std::string rest = ": not known, and the stage does not load without it. Read this computer's memory again.";
  const std::pair<long StageMemory::*, std::string> fields[] = {
      {&StageMemory::dedicated_mb, unread},
      {&StageMemory::dedicated_total_mb, unread},
      {&StageMemory::host_mb, "available host memory" + rest},
      {&StageMemory::commit_mb, "available system commit" + rest},
      {&StageMemory::process_commit_mb, "available process commit" + rest}};
  for (const auto& [field, why] : fields) {
    auto missing = floor;
    missing.*field = -1;
    must_refuse(why.c_str(), [&] { PackedPressure{}.admit(missing, size_t(1) << 30, 0); });
    must_refuse(why.c_str(), [&] { PackedPressure{}.sample(missing, 0); });
  }
  ++floor.dedicated_mb;
  must_refuse(unread, [&] { PackedPressure{}.admit(floor, size_t(1) << 30, 0); });
}

// The four rows arrays of a 4,096-token check are 512 MiB of ordinary host memory beside the pinned windows.
void check_host_rows(StageMemory memory, size_t planned) {
  constexpr size_t rows = size_t(4) * 4096 * 4 * 4096 * 2;
  const long windows = 256, held = long(rows >> 20);
  memory.host_mb = kStartReserveMb + windows + held;
  PackedPressure{}.admit(memory, planned, 0, rows);
  --memory.host_mb;
  must_refuse("host memory: 11007 MiB is available and the stage needs 11008 MiB: short by 1 MiB. Close other programs.",
              [&] { PackedPressure{}.admit(memory, planned, 0, rows); });
  PackedPressure{}.admit(memory, planned, 0);
  // Below the reserve too the refusal names all that is missing, so that closing that much is enough.
  memory.host_mb = kStartReserveMb - 1;
  must_refuse("host memory: 10239 MiB is available and the stage needs 10496 MiB: short by 257 MiB. Close other programs.",
              [&] { PackedPressure{}.admit(memory, planned, 0); });
  memory.host_mb = kStartReserveMb + windows + held;
  for (auto field : {&StageMemory::commit_mb, &StageMemory::process_commit_mb}) {
    auto low = memory;
    low.*field = kStartReserveMb + long((planned + rows + (1 << 20) - 1) >> 20);
    PackedPressure{}.admit(low, planned, 0, rows);
    --(low.*field);
    PackedPressure{}.admit(low, planned, 0);
    const std::string why =
        field == &StageMemory::commit_mb
            ? "system commit: the stage plans 86195 MiB and must leave 10240 MiB, but only 96434 MiB is available: short "
              "by 1 MiB. Enlarge that computer's page file by at least 2049 MB. The size that Windows manages does not "
              "grow in time for this load. In Windows, open System, Advanced system settings, Performance, Settings, "
              "Advanced, Virtual memory, Change. Turn off the automatic size and choose Custom size."
            : "process commit: the stage plans 86195 MiB and must leave 10240 MiB, but this process can commit only 96434 "
              "MiB: short by 1 MiB. Remove the memory limit of the Windows job that starts it.";
    must_refuse(why.c_str(), [&] { PackedPressure{}.admit(low, planned, 0, rows); });
  }
}

// The model's own shapes and settings pass every check that comes before an allocation, and settings that do not fit
// them are refused.
void check_model_plan(const PackedHalf& half) {
  using namespace packed;
  const Geometry model{64, 512, 8};
  const ShapeCheck fits(half, model);
  check_extents(half, model, 65536, HalfPlan::kChunk);
  require_model_run(model, 4096);
  require_model_run(model, 2060);
  must_refuse("the reference has 2059 tokens; a box check needs 2060 to leave a group out and replay it",
              [&] { require_model_run(model, 2059); });
  must_refuse("config.json is not the model's", [&] { require_model_run({32, 512, 8}, 4096); });
  const std::string layer = layer_prefix(HalfShape(half).layers.back());
  auto unfit = [&](Geometry g) {
    try {
      const ShapeCheck shapes(half, g);
    } catch (const std::runtime_error&) {
      return;
    }
    throw std::runtime_error("a geometry that does not fit the shapes was accepted");
  };
  unfit({64, 512, 289});
  unfit({63, 512, 8});
  must_refuse("packed layer exceeds its workspace", [&] { check_extents(half, {64, 16384, 8}, 65536, HalfPlan::kChunk); });
  // One wrong tensor is enough.
  auto other = half;
  other.tensors.at(layer + "mlp.gate.e_score_correction_bias").bytes -= 4;
  must_refuse(("the geometry does not fit " + layer + "mlp.gate.e_score_correction_bias").c_str(),
              [&] { const ShapeCheck shapes(other, model); });
}

// What a 128 GB Windows box set to 96 GiB reported: 98,128 MiB of dedicated memory with 18 MiB in use, 24,613 MiB of
// host memory, and 55,251 MiB of commit left with a page file of 30,720 MiB.
StageMemory measured_box() { return {24613, 98110, 55251, true, 98128, 55251}; }

// Both halves fit the GPU part of that box: the reserve holds the desktop's share, so only what other programs were
// measured to use comes off the free memory.
void check_measured_gpu() {
  const std::string front(64, 'a'), back(64, 'b');
  for (int stage : {0, 1}) {
    auto box = measured_box();
    box.commit_mb = box.process_commit_mb = 128 * 1024;
    const size_t planned = packed_stage_peak(stage);
    const long need = long((planned + (1 << 20) - 1) >> 20) + kDedicatedReserveMb;
    require(need == (stage ? 97433 : 97971), "the plan of a half changed");
    verify_packed_peer(packed_receipt(stage, "pinned", box, 0, 10000, front), stage, "pinned", 10000, back);
    // The driver's 64 MiB come on top of the reserve.
    box.dedicated_mb = need + 64;
    packed_receipt(stage, "pinned", box, 0, 10000, front);
    --box.dedicated_mb;
    // The refusal says what other programs hold and all of what is missing: freeing that much admits the half.
    auto short_of = [&](long held, long lack) {
      return "dedicated GPU memory: the stage plans " + std::string(stage ? "85145" : "85683") +
             " MiB and must leave 12352 MiB free, but only " + std::to_string(98128 - held) +
             " of 98128 MiB is free and other programs hold " + std::to_string(held) + " MiB: short by " +
             std::to_string(lack) + " MiB, which would spill into shared memory. Close what else uses the GPU.";
    };
    for (long lack : {1L, 64L, 65L}) {
      box.dedicated_mb = need + 64 - lack;
      must_refuse(short_of((stage ? 631 : 93) + lack, lack).c_str(),
                  [&] { packed_receipt(stage, "pinned", box, 0, 10000, front); });
    }
    // The smallest box that passes the floor holds either half too.
    box.dedicated_mb = box.dedicated_total_mb = 98048;
    packed_receipt(stage, "pinned", box, 0, 10000, front);
    box.dedicated_mb = box.dedicated_total_mb = 98047;
    must_refuse("dedicated GPU memory: the adapter has 98047 MiB and the stage needs at least 98048 MiB. Set the "
                "dedicated GPU memory to 96 GiB.",
                [&] { packed_receipt(stage, "pinned", box, 0, 10000, front); });
  }
}

// A page file one MiB too small refuses either half and names the setting and the size to enter. That size admits.
void check_page_file() {
  const std::string front(64, 'a');
  for (int stage : {0, 1}) {
    auto box = measured_box();
    box.page_file_mb = 30720;
    const size_t planned = packed_stage_peak(stage);
    const long need = long((planned + (1 << 20) - 1) >> 20) + kStartReserveMb, lack = need - box.commit_mb;
    require(lack == (stage ? 40134 : 40672), "the shortfall of the measured box changed");
    const std::string why =
        "system commit: the stage plans " + std::string(stage ? "85145" : "85683") +
        " MiB and must leave 10240 MiB, but only 55251 MiB is available: short by " + std::to_string(lack) +
        " MiB. The page file is 30720 MB now. The size that Windows manages does not grow in time for this load. In "
        "Windows, open System, Advanced system settings, Performance, Settings, Advanced, Virtual memory, Change. Turn "
        "off the automatic size and choose Custom size, then enter 73728 MB as both the initial and the maximum size.";
    must_refuse(why.c_str(), [&] { packed_receipt(stage, "pinned", box, 0, 10000, front); });
    auto resized = [&](long page_file_mb) {
      auto changed = box;
      const long more = page_file_mb - box.page_file_mb;
      changed.page_file_mb += more;
      changed.commit_mb += more;
      changed.process_commit_mb += more;
      return changed;
    };
    // The size named leaves room for the rows of the longest prompt beside the plan.
    PackedPressure{}.admit(resized(73728), planned, 0, size_t(512) << 20);
    packed_receipt(stage, "pinned", resized(30720 + lack), 0, 10000, front);
    const auto one_less = resized(30720 + lack - 1);
    require(one_less.refusal(planned).find("short by 1 MiB. The page file is " + std::to_string(30720 + lack - 1)) !=
                std::string::npos,
            "a page file one MiB too small was admitted");
    // A box with less commit left than the reserve alone is told the same.
    auto tiny = box;
    tiny.page_file_mb = 4096;
    tiny.commit_mb = tiny.process_commit_mb = kStartReserveMb - 1;
    must_refuse(tiny.refusal(planned).c_str(), [&] { packed_receipt(stage, "pinned", tiny, 0, 10000, front); });
    // The other computer's receipt does not hold its page file, so no size is made up for it.
    box.page_file_mb = -1;
    const auto peer = box.refusal(planned);
    require(peer.find("Enlarge that computer's page file by at least " + std::to_string(lack + kPageFileSpareMb) +
                      " MB.") != std::string::npos && peer.find("enter") == std::string::npos,
            "a peer's shortfall names a size");
  }
}

// Prints the table in `path` with the engine's own answers in it. packed_load.py compares them with the table's, and the
// product's planner must give the same ones: its tests hold a copy of the file. A null is a reading that is missing.
void print_planner_cases(const char* path) {
  std::ifstream file(path);
  auto table = nlohmann::ordered_json::parse(file);
  table["planned_bytes"] = {packed_stage_peak(0), packed_stage_peak(1)};
  for (auto& row : table.at("cases")) {
    auto reading = [&](const char* name) {
      const auto& value = row.at(name);
      return value.is_null() ? -1L : value.get<long>();
    };
    const long total = reading("dedicated_mib");
    const long held = row.at("in_use_mib").is_null() ? total + 1 : reading("in_use_mib");
    const StageMemory box{reading("host_mib"), total - held, reading("commit_mib"), true, total,
                          reading("process_commit_mib"), reading("page_file_mib")};
    const int stage = row.at("stage");
    const size_t rows = row.at("rows_mib").get<size_t>() << 20;
    row["refusal"] = "";
    try {
      if (rows)
        PackedPressure{}.admit(box, packed_stage_peak(stage), 0, rows);
      else
        packed_receipt(stage, "pinned", box, 0, 10000, std::string(64, 'a'));
    } catch (const std::runtime_error& error) {
      row["refusal"] = error.what();
    }
  }
  std::cout << table.dump(1) << "\n";
}

void check_peer_origin(StageMemory memory) {
  const std::string front(64, 'a'), back(64, 'b');
  for (int stage : {0, 1}) {
    const auto& issuer = stage ? back : front;
    const auto& other = stage ? front : back;
    auto receipt = nlohmann::json::parse(packed_receipt(stage, "pinned", memory, 0, 10000, issuer).dump());
    must_refuse("peer preflight came from this machine",
                [&] { verify_packed_peer(receipt, stage, "pinned", 13540, issuer); });
    verify_packed_peer(receipt, stage, "pinned", 10000, other);
    verify_packed_peer(receipt, stage, "pinned", 13600, other);
    auto bad_counter = receipt;
    bad_counter["shared"] = -1;
    must_refuse("missing or invalid peer shared usage",
                [&] { verify_packed_peer(bad_counter, stage, "pinned", 10000, other); });
    receipt.erase("machine");
    must_refuse("missing or invalid preflight machine identity",
                [&] { verify_packed_peer(receipt, stage, "pinned", 10000, other); });
    receipt["machine"] = "unhashed";
    must_refuse("missing or invalid preflight machine identity",
                [&] { verify_packed_peer(receipt, stage, "pinned", 10000, other); });
  }
}

void check_machine_key() {
  const auto front = packed_machine_key("AAAAAAAA-0000-4000-8000-000000000001");
  const auto back = packed_machine_key("bbbbbbbb-0000-4000-8000-000000000002");
  require(front == packed_machine_key("aaaaaaaa-0000-4000-8000-000000000001") && front != back,
          "inconsistent machine identity");
  must_refuse("invalid Windows machine identity", [] { packed_machine_key(""); });
}
}  // namespace
int main(int argc, char** argv) try {
  PackedPressure pressure;
  const auto planned = PackedHalf{0, {}, {}, 88671735808ULL}.peak();
  StageMemory memory{32768, 96 * 1024 - 269, 128 * 1024, true, 96 * 1024, 128 * 1024};
  if (argc == 2 && std::string(argv[1]) == "pressure") {
    check_shared_pressure(memory, planned);
    check_dedicated_usage(memory, planned);
    check_host_rows(memory, planned);
    check_measured_gpu();
    check_page_file();
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "planner") {
    print_planner_cases(argv[2]);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "peer") {
    check_peer_origin(memory);
    check_machine_key();
    return 0;
  }
  pressure.admit(memory, planned, 0);
  auto refuses = [&](auto check) {
    try {
      check();
    } catch (const std::runtime_error&) {
      return;
    }
    throw std::runtime_error("memory limit failed open");
  };
  const std::string issuer(64, 'a'), local(64, 'b');
  for (int stage : {0, 1}) {
    auto receipt = packed_receipt(stage, "pinned", memory, 0, 10000, issuer);
    verify_packed_peer(receipt, stage, "pinned", 13600, local);
    refuses([&] { verify_packed_peer(receipt, 1 - stage, "pinned", 10000, local); });
    refuses([&] { verify_packed_peer(receipt, stage, "other", 10000, local); });
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 9999, local); });
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 13601, local); });
    receipt["total_mb"] = 65536;
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 10000, local); });
  }
  --memory.dedicated_mb;
  refuses([&] { pressure.admit(memory, planned, 0); });
  refuses([&] { pressure.sample(memory, 1); });
  for (auto field : {&StageMemory::host_mb, &StageMemory::commit_mb, &StageMemory::process_commit_mb}) {
    auto low = memory;
    low.*field = 10239;
    refuses([&] { pressure.sample(low, 0); });
  }
  if (argc != 4) return 2;
  if (std::string(argv[1]) == "plan") {
    std::ifstream index(argv[3]);
    auto plan = PackedHalf::plan(nlohmann::json::parse(index), std::stoi(argv[2]));
    plan.verify_inventory();
    check_model_plan(plan);
    std::cout << plan.weights << " " << plan.peak() << "\n";
    return 0;
  }
  auto p = PackedHalf::open(argv[1], std::stoi(argv[2]), argv[3]);
  Destination dst(p.weights);
  upload_half(p, dst, window, [] {});
  // The caller supplies the expected tensor bytes and offsets independently of the loader.
  std::cout << p.weights << " " << p.peak() << " " << dst.max_copy << "\n";
  for (const auto& [name, t] : p.tensors) {
    if (name.ends_with("input_scale") || t.block_scale) continue;
    std::cout << name << " " << t.offset << " ";
    const bool tiles = p.tensors.contains(name + "_scale") && p.tensors.at(name + "_scale").block_scale;
    for (size_t i = 0; i < (tiles ? t.bytes + t.bytes / 8 : t.bytes); ++i) {
      constexpr char hex[] = "0123456789abcdef";
      auto v = dst.block.at(t.offset + i);
      std::cout << hex[v >> 4] << hex[v & 15];
    }
    std::cout << "\n";
  }
  for (const auto& g : p.groups)
    for (size_t i = 0; i < g.prefixes.size(); ++i) {
      uint64_t ptr;
      std::memcpy(&ptr, &dst.block.at(g.pointers + i * 8), 8);
      if (ptr != dst.address(p.tensors.at(g.prefixes[i] + "gate_proj.weight").offset)) return 3;
    }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
