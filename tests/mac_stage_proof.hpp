// What a run of `ragon-mac-stage` on the real checkpoint must show, as host functions: every value of the pinned
// projection, pinned rows of the n-gram table, whether the files were in memory before it started, and what it held.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "advisor/mac_stage.hpp"
#include "mac_stage_pins.hpp"

namespace mac_stage_proof {

// Why `projection` is not the pinned one; empty when it is. The dimensions first, then all 640 values: the tolerance is
// 2e-5 where a row's sum of |W||x| is up to 12, and the smallest value is 5.5e-4, so a lost sign shows in any of them.
inline constexpr double kPinTolerance = 2e-5;
inline std::string off_pins(const nlohmann::json& projection) {
  const uint64_t out = projection.at("out"), in = projection.at("in");
  const auto y = projection.at("y").get<std::vector<double>>();
  if (out != kPinnedOut || in != kPinnedIn || y.size() != kPinnedOut)
    return "the projection is " + std::to_string(out) + " x " + std::to_string(in) + " with " + std::to_string(y.size()) +
           " values, the pinned one is " + std::to_string(kPinnedOut) + " x " + std::to_string(kPinnedIn);
  for (size_t i = 0; i < y.size(); ++i)
    if (!(std::fabs(y[i] - kPinnedProjection[i]) < kPinTolerance))
      return "value " + std::to_string(i) + " is " + std::to_string(y[i]) + ", not " + std::to_string(kPinnedProjection[i]);
  return "";
}

// Rows at both ends of the table's first and last shards: the first 8 of 80 packed bytes, and the 10 scales.
struct PinnedRow {
  uint64_t row;
  const char *weights, *scales;
};
inline constexpr PinnedRow kPinnedRows[] = {{0, "5c5d3b2a21e75a16", "717370737372756b7172"},
                                            {2500011, "b7c1ea5cd6f40e31", "6a6468666b6c686e6b69"},
                                            {2500012, "34cfc9065dcaa54e", "6a6b6c6a6d6b656c6868"},
                                            {317501524, "3eb4943a4457a9d7", "6a6e6c6a6b686b666a6a"},
                                            {320001535, "8080008808080800", "01010101010101010101"}};
inline std::string off_rows(const nlohmann::json& rows) {
  if (rows.size() != std::size(kPinnedRows)) return "not every pinned row was looked up";
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& p = kPinnedRows[i];
    const std::string w = rows[i].at("weights"), s = rows[i].at("scales");
    if (rows[i].at("row") != p.row || w.size() != 160 || w.substr(0, 16) != p.weights || s != p.scales)
      return "row " + std::to_string(p.row) + " reads " + w + " " + s;
  }
  return "";
}

// Whole pages of a file.
struct Pages {
  std::string path;
  uint64_t offset = 0, bytes = 0;
};

// The pages that hold `tensors`, each page once.
inline std::vector<Pages> pages_of(const std::string& dir, std::vector<ragon::metal::StageTensor> tensors) {
  const uint64_t page = uint64_t(::sysconf(_SC_PAGESIZE));
  std::sort(tensors.begin(), tensors.end(), [](const auto& a, const auto& b) {
    return a.shard != b.shard ? a.shard < b.shard : a.offset < b.offset;
  });
  std::vector<Pages> out;
  for (const auto& t : tensors) {
    if (!t.bytes) continue;
    const std::string path = dir + "/" + t.shard;
    const uint64_t lo = t.offset / page * page, hi = (t.offset + t.bytes + page - 1) / page * page;
    if (out.empty() || out.back().path != path || lo > out.back().offset + out.back().bytes) out.push_back({path, lo, 0});
    out.back().bytes = std::max<uint64_t>(out.back().bytes, hi - out.back().offset);
  }
  return out;
}

// The bytes a lookup of `rows` reads, as tensors for pages_of. Throws for a table the loader would refuse, by its rule.
inline std::vector<ragon::metal::StageTensor> row_ranges(const std::vector<ragon::metal::StageTensor>& table,
                                                         const std::vector<uint64_t>& rows) {
  std::vector<ragon::metal::StageTensor> out;
  if (rows.empty()) return out;
  const auto shards = ragon::metal::table_shards(table);
  for (const uint64_t row : rows) {
    if (row / shards.rows >= shards.weights.size()) throw std::out_of_range("row " + std::to_string(row) + " is past the table");
    for (const auto* of : {&shards.weights, &shards.scales}) {
      auto t = *(*of)[size_t(row / shards.rows)];
      t.bytes /= shards.rows, t.offset += row % shards.rows * t.bytes;
      out.push_back(t);
    }
  }
  return out;
}

// Calls f(address, bytes) on a mapping of each range. Nothing is touched. Throws when the system refuses a step.
template <class F>
void each_mapping(const std::vector<Pages>& ranges, F f) {
  for (const auto& r : ranges) {
    const int fd = ::open(r.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + r.path);
    void* p = ::mmap(nullptr, size_t(r.bytes), PROT_READ, MAP_SHARED, fd, off_t(r.offset));
    if (p == MAP_FAILED) ::close(fd), throw std::runtime_error("cannot map " + r.path);
    const bool ok = f(fd, p, r);
    ::munmap(p, size_t(r.bytes)), ::close(fd);
    if (!ok) throw std::runtime_error("the system refused a cache call on " + r.path);
  }
}

// The share of the ranges' pages that are in memory, 0 to 1.
inline double cached(const std::vector<Pages>& ranges) {
  const uint64_t page = uint64_t(::sysconf(_SC_PAGESIZE));
  uint64_t all = 0, in = 0;
  each_mapping(ranges, [&](int, void* p, const Pages& r) {
#ifdef __APPLE__
    using Flag = char;
#else
    using Flag = unsigned char;
#endif
    std::vector<Flag> flags(size_t(r.bytes / page));
    if (::mincore(p, size_t(r.bytes), flags.data()) != 0) return false;
    all += flags.size();
    for (const Flag f : flags) in += f & 1;
    return true;
  });
  if (!all) throw std::runtime_error("no pages to look at");
  return double(in) / double(all);
}

// Asks the system to drop the ranges' clean pages. It may keep some (a page somebody locks or maps): ask cached().
inline void evict(const std::vector<Pages>& ranges) {
  each_mapping(ranges, [](int fd, void* p, const Pages& r) {
#ifdef __APPLE__
    (void)fd;
    return ::msync(p, size_t(r.bytes), MS_INVALIDATE) == 0;
#else
    (void)p;
    return ::posix_fadvise(fd, off_t(r.offset), off_t(r.bytes), POSIX_FADV_DONTNEED) == 0;
#endif
  });
}

// A run is cold when at most 1 % of what it reads was in memory before it, warm when at least 95 % was. Anything
// between is neither, and its numbers stand for nothing: the proof stops there instead of calling it one of them.
inline std::string not_cold(double share) {
  return share <= 0.01 ? "" : "cold run unavailable: " + std::to_string(share * 100) + " % of the ranges are still in memory";
}
inline std::string not_warm(double share) {
  return share >= 0.95 ? "" : "warm run unavailable: only " + std::to_string(share * 100) + " % of the ranges are in memory";
}

// Why a run's memory is not what was admitted; empty when it is. `plan_bytes` is the weights, the table's windows and
// the scratch; both the process's own peak and the fall of the Mac's available memory at its lowest stay within it,
// the reserve stays free throughout, and the weights are locked once, in place. 1 MiB: the projection's own vectors.
inline std::string over_budget(const nlohmann::json& r) {
  const uint64_t plan = r.at("plan_bytes"), peak = r.at("peak_resident_bytes"), mapped = r.at("mapped_bytes");
  const uint64_t locked = r.at("locked_bytes");
  const long before = r.at("available_mb").at("before"), lowest = r.at("available_mb").at("lowest");
  if (r.at("admitted_bytes").get<uint64_t>() > ragon::advisor::mac::kWiredCeiling) return "admitted over 48 GiB";
  if (peak < mapped) return "the process never had its weights in memory: the peak is not one of a loaded stage";
  if (peak > plan) return "the process held " + std::to_string(peak) + " bytes, planned " + std::to_string(plan);
  if (before - lowest > long(plan >> 20))
    return "available memory fell by " + std::to_string(before - lowest) + " MiB, planned " + std::to_string(plan >> 20);
  if (lowest < ragon::advisor::mac::kStageReserveMb) return "only " + std::to_string(lowest) + " MiB stayed available";
  if (r.at("copied_bytes") != 0 || locked < mapped || locked > mapped + (1 << 20)) return "the weights are not locked in place, once";
  return "";
}

struct Run {
  int code = -1;
  std::string out;
};
// `command` through the shell, its output kept; stderr stays the caller's.
inline Run shell(const std::string& command) {
  Run r;
  std::FILE* p = ::popen(command.c_str(), "r");
  if (!p) throw std::runtime_error("cannot run " + command);
  char b[4096];
  for (size_t n; (n = std::fread(b, 1, sizeof b, p)) > 0;) r.out.append(b, n);
  const int status = ::pclose(p);
  r.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return r;
}

}  // namespace mac_stage_proof
