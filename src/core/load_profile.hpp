// Load-time instrumentation (eng-llama-gap-win-load), off unless asked for:
//   RAGON_LOAD_PROFILE=1  one stderr line per start phase ("load: <phase> <s> s") and the weight upload's split
//                         (device allocation, host-to-device copy, GPU repack, host-side rounding).
//   RAGON_LOAD_PROFILE=2  the same, and every checkpoint tensor's pages are read once before its copy, so the copy
//                         no longer pays the file read: the read gets a row of its own (slower start; measurement only).
//   RAGON_LOAD_PROFILE=3  the same as 2, and every single timed step over 20 ms gets a line of its own (row, tag, size).
//                         Also: a wait for each memset to finish (settle) and host stamps inside the target load.
//   RAGON_LOAD_HASH=PATH  after the engine is built, every weight tensor the loader put on the device is read back and
//                         hashed: one line per tensor (order, label, bytes, hash) into PATH and a summary on stderr. Two
//                         loaders that put the same bytes on the device write the same file.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backend/device.hpp"

namespace ragon::loadprof {

inline int level() {
  static const int l = [] {
    const char* e = std::getenv("RAGON_LOAD_PROFILE");
    return e && *e ? std::atoi(e) : 0;
  }();
  return l;
}
inline bool on() { return level() > 0; }

using Clock = std::chrono::steady_clock;

// The upload's split, seconds summed over every tensor (the rows of the summary line).
struct Split {
  double alloc = 0, read = 0, h2d = 0, repack = 0, host = 0;
};
inline Split& split() {
  static Split s;
  return s;
}

// Adds the scope's wall time to one row of the split (no cost when the profile is off).
class Timer {
 public:
  explicit Timer(double& row, const char* tag = nullptr, size_t bytes = 0)
      : row_(on() ? &row : nullptr), tag_(tag), bytes_(bytes) {
    if (row_) t0_ = Clock::now();
  }
  ~Timer() {
    if (!row_) return;
    const double dt = std::chrono::duration<double>(Clock::now() - t0_).count();
    *row_ += dt;
    if (level() >= 3 && dt > 0.02)
      std::fprintf(stderr, "load: slow %s %.3f s (%.1f MB)\n", tag_ ? tag_ : "step", dt, bytes_ / 1e6);
  }
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;

 private:
  double* row_;
  const char* tag_;
  size_t bytes_;
  Clock::time_point t0_;
};

// One line per phase: the time since the previous mark (the first mark counts from its own call) and the device
// memory the phase took (gpu::mem_info's used bytes: the budget's usage on Windows), so every GB of the footprint has
// an owner. The device is synchronised first, so a phase carries the GPU work it queued (an asynchronous memset, a
// kernel) and not the next one.
inline void mark(const char* phase) {
  if (!on()) return;
  (void)gpu::device_sync();
  static Clock::time_point last = Clock::now(), first = last;
  static double used_last = -1;
  size_t free_b = 0, total_b = 0;
  const double used = gpu::mem_info(&free_b, &total_b) == gpu::kSuccess ? double(total_b - free_b) / 1e9 : 0;
  const Clock::time_point now = Clock::now();
  std::fprintf(stderr, "load: %-24s %7.3f s (at %7.3f s) device %+7.3f GB (%7.3f GB)\n", phase,
               std::chrono::duration<double>(now - last).count(), std::chrono::duration<double>(now - first).count(),
               used_last < 0 ? 0.0 : used - used_last, used);
  last = now;
  used_last = used;
}

// RAGON_LOAD_PROFILE=3: the host time since the previous stamp, one line (a phase's own steps, no device sync).
inline void stamp(const char* what) {
  if (level() < 3) return;
  static Clock::time_point last = Clock::now();
  const Clock::time_point now = Clock::now();
  std::fprintf(stderr, "load: stamp %-20s %7.3f s\n", what, std::chrono::duration<double>(now - last).count());
  last = now;
}

inline void print_split(const char* what) {
  if (!on()) return;
  Split& s = split();
  std::fprintf(stderr, "load: %s split: alloc %.3f s, read %.3f s, h2d %.3f s, repack %.3f s, host %.3f s\n", what,
               s.alloc, s.read, s.h2d, s.repack, s.host);
  s = Split{};
}

// RAGON_LOAD_PROFILE=2: every page of [p, p + n) read once (the file read, timed as its own row).
inline void touch(const void* p, size_t n) {
  if (level() < 2 || !n) return;
  Timer t(split().read, "read", n);
  const volatile uint8_t* b = static_cast<const volatile uint8_t*>(p);
  uint8_t x = 0;
  for (size_t i = 0; i < n; i += 4096) x ^= b[i];
  x ^= b[n - 1];
  static volatile uint8_t sink;
  sink = x;
}

// RAGON_LOAD_PROFILE=3: waits for the device after a step that may finish asynchronously (a memset) and reports the
// wait when it is long ("load: slow gpu <tag>").
inline void settle(const char* tag, size_t bytes) {
  if (level() < 3) return;
  double sink = 0;
  Timer t(sink, tag, bytes);
  (void)gpu::device_sync();
}

struct Recorded {
  std::string label;
  const void* dev;
  size_t bytes;
};
inline const char* hash_path() {
  static const char* p = [] {
    const char* e = std::getenv("RAGON_LOAD_HASH");
    return e && *e ? e : nullptr;
  }();
  return p;
}
inline std::vector<Recorded>& recorded() {
  static std::vector<Recorded> r;
  return r;
}
// A weight tensor the loader put on the device (kept only with RAGON_LOAD_HASH).
inline void record(const std::string& label, const void* dev, size_t bytes) {
  if (hash_path()) recorded().push_back({label, dev, bytes});
}

// RAGON_LOAD_HASH: every recorded tensor read back and hashed (64-bit FNV-1a over 8-byte words, then the tail bytes).
inline void write_hashes() {
  const char* path = hash_path();
  if (!path) return;
  if (gpu::device_sync() != gpu::kSuccess) std::fprintf(stderr, "load-hash: device sync failed\n");
  std::FILE* f = std::fopen(path, "w");
  if (!f) {
    std::fprintf(stderr, "load-hash: cannot write %s\n", path);
    return;
  }
  constexpr size_t kChunk = size_t(64) << 20;
  std::vector<uint64_t> buf(kChunk / 8);
  uint64_t all = 1469598103934665603ull, total = 0;
  int i = 0;
  for (const Recorded& r : recorded()) {
    uint64_t h = 1469598103934665603ull;
    for (size_t off = 0; off < r.bytes; off += kChunk) {
      const size_t n = std::min(kChunk, r.bytes - off);
      if (gpu::memcpy_sync(buf.data(), static_cast<const uint8_t*>(r.dev) + off, n, gpu::kD2H) != gpu::kSuccess) {
        std::fprintf(stderr, "load-hash: read-back of %s failed\n", r.label.c_str());
        std::fclose(f);
        return;
      }
      const size_t words = n / 8;
      for (size_t w = 0; w < words; ++w) h = (h ^ buf[w]) * 1099511628211ull;
      const uint8_t* tail = reinterpret_cast<const uint8_t*>(buf.data()) + words * 8;
      for (size_t b = 0; b < n % 8; ++b) h = (h ^ tail[b]) * 1099511628211ull;
    }
    std::fprintf(f, "%d\t%s\t%zu\t%016llx\n", i++, r.label.c_str(), r.bytes, static_cast<unsigned long long>(h));
    all = (all ^ h) * 1099511628211ull;
    total += r.bytes;
  }
  std::fclose(f);
  std::fprintf(stderr, "load-hash: %d tensors, %.3f GB, all %016llx (%s)\n", i, total / 1e9,
               static_cast<unsigned long long>(all), path);
}

}  // namespace ragon::loadprof
