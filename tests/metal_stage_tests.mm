// ragon-metal-stage-tests: a stage's weights through Metal (src/backend/metal/stage_buffers.mm). Without arguments, on
// a small file: an NVFP4 matrix at every 4-byte position modulo 16, wrapped in place, gives the bits its aligned copy
// gives through the node's kernel, and the values of a CPU reference; the same when the wrap is refused.
// `ragon-metal-stage-tests DIR STAGE` loads a stage of Qwen3.8-Flash-Next-NVFP4 (revision
// 6c01ac378d22f6652c9f392c87700496eca8e5dc) three times, the last after dropping its cached pages, through the
// chain's admission and watchdog, and prints and judges what it held; on stage 0 also a pinned projection and
// pinned rows of the n-gram table. Exit 0: all passed; 75: refused (memory, or RAGON_ADVISOR_MAC_CHAIN is not 1).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "advisor/mac_stage_load.hpp"
#include "backend/metal/args.hpp"
#include "backend/metal/stage_buffers.hpp"
#include "serve/host_memory.hpp"

using namespace ragon::metal;
using namespace ragon::advisor;
namespace fs = std::filesystem;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

double e2m1(uint8_t v) {
  static const double m[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (v & 8 ? -1 : 1) * m[v & 7];
}
double e4m3(uint8_t b) {
  const int e = b >> 3 & 15, m = b & 7;
  return e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}

struct RefusingBuffers : MetalStageBuffers {
  using MetalStageBuffers::MetalStageBuffers;
  bool wrap(const void*, size_t) override { return false; }
};

void projection_in_place(Queue& q) {
  constexpr uint32_t N = 40, K = 256;
  std::mt19937 rng(11);
  std::vector<uint8_t> w(N * K / 2), s(N * K / 16);
  for (auto& b : w) b = uint8_t(rng());
  for (auto& b : s) b = uint8_t(90 + rng() % 36);
  const float global = 6.6e-5f;
  const fs::path dir = fs::temp_directory_path() / ("ragon-metal-stage-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  for (const uint32_t rows : {1u, 11u}) {
    View x = q.alloc(rows * K * 4), want = q.alloc(rows * N * 4), aw = q.alloc(w.size()), as = q.alloc(s.size());
    std::normal_distribution<float> nd;
    for (uint32_t i = 0; i < rows * K; ++i) x.host<float>()[i] = nd(rng);
    std::memcpy(aw.host<uint8_t>(), w.data(), w.size());
    std::memcpy(as.host<uint8_t>(), s.data(), s.size());
    // The node's kernel on a 16-byte-aligned copy.
    const GemvArgs a{N, K, K, N, rows, global, 0, 0, 0};
    id<MTLComputeCommandEncoder> e = q.encoder();
    [e setComputePipelineState:q.pipe("gemv_nvfp4", rows == 1 ? 1 : 8)];
    bind(e, {x, aw, as, want});
    bind_args(e, 4, a);
    [q.pre(e) dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (rows + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q.sync();
    double worst = 0;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        double y = 0, size = 0;
        for (uint32_t k = 0; k < K; ++k) {
          const uint8_t b = w[n * K / 2 + k / 2];
          const double v = e2m1(k % 2 ? b >> 4 : b & 15) * e4m3(s[n * K / 16 + k / 16]) * global * x.host<float>()[r * K + k];
          y += v, size += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(want.host<float>()[r * N + n] - y) / size);
      }
    check(worst < 1e-6, std::to_string(rows) + " rows: the aligned copy agrees with the CPU (worst " + std::to_string(worst) + ")");
    for (const size_t mod : {0u, 4u, 8u, 12u}) {
      const size_t page = size_t(::getpagesize()), at = 3 * page - 64 + mod;  // the matrix crosses pages
      std::string file(at, '\0');
      file.append(reinterpret_cast<const char*>(w.data()), w.size()).append(reinterpret_cast<const char*>(s.data()), s.size());
      file.append(reinterpret_cast<const char*>(&global), 4);
      std::ofstream(dir / "t", std::ios::binary) << file;
      const std::vector<StageTensor> tensors{{"m.weight", "t", "U8", {N, K / 2}, at, w.size()},
                                             {"m.weight_scale", "t", "F8_E4M3", {N, K / 16}, at + w.size(), s.size()},
                                             {"m.weight_scale_2", "t", "F32", {}, at + w.size() + s.size(), 4}};
      for (const bool refuse : {false, true}) {
        std::unique_ptr<MetalStageBuffers> own;
        if (refuse) own = std::make_unique<RefusingBuffers>(q);
        else own = std::make_unique<MetalStageBuffers>(q);
        const MetalStageBuffers& b = *own;
        const StageWeights sw(dir.string(), plan_stage(tensors, page, [q.dev maxBufferLength]), std::move(own));
        View y = q.alloc(rows * N * 4);
        encode_projection(q, sw, b, "m", x, y, rows);
        q.sync();
        const bool in_place = sw.plan().copied == 0;
        check(in_place != refuse && b.view(sw.at("m.weight")).off % 16 == mod &&
                  std::memcmp(y.host<float>(), want.host<float>(), rows * N * 4) == 0,
              std::to_string(rows) + " rows, weights at " + std::to_string(mod) + " mod 16, " +
                  (in_place ? "in place" : "copied") + ": the aligned copy's bits");
      }
    }
  }
  fs::remove_all(dir);
}

// Discards the clean cached pages of the shards the stage reads, so that the next load comes from the drive.
void drop_cache(const std::string& dir, const mac::StageFiles& files) {
  std::set<std::string> shards;
  for (const auto& t : files.tensors) shards.insert(t.shard);
  for (const auto& s : shards) {
    const int fd = ::open((dir + "/" + s).c_str(), O_RDONLY);
    const size_t n = size_t(fs::file_size(dir + "/" + s));
    void* p = ::mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) ::msync(p, n, MS_INVALIDATE), ::munmap(p, n);
    ::close(fd);
  }
}

// y = W x for layer 0, expert 0's gate_proj [640][2560] and x[k] = ((37 k) mod 101 - 50) / 64, computed in double
// precision by NumPy from the published bytes; a row's sum of |W||x| is 12.0 at most.
void pinned_projection(Queue& q, mac::MacStage& stage, const MetalStageBuffers& b) {
  View x = q.alloc(2560 * 4), y = q.alloc(640 * 4);
  for (int k = 0; k < 2560; ++k) x.host<float>()[k] = float(k * 37 % 101 - 50) / 64.0f;
  encode_projection(q, stage.weights(), b, "model.language_model.layers.0.mlp.experts.0.gate_proj", x, y, 1);
  q.sync();
  const std::pair<int, double> want[] = {{0, -0.018441200256347656}, {1, -0.29947835206985474}, {2, 0.19873115420341492},
                                         {7, -0.1475711613893509},   {8, -0.2806341052055359},  {319, 0.5489352941513062},
                                         {638, -0.5880999565124512}, {639, -0.11233633011579514}};
  double worst = 0, norm = 0;
  for (const auto& [i, v] : want) worst = std::max(worst, std::fabs(y.host<float>()[i] - v));
  for (int i = 0; i < 640; ++i) norm += double(y.host<float>()[i]) * y.host<float>()[i];
  norm = std::sqrt(norm);
  std::printf("projection: worst difference %.2e, norm %.9f\n", worst, norm);
  check(worst < 2e-5 && std::fabs(norm - 7.424431457135857) < 2e-5, "the pinned projection");
}

// The first 8 packed bytes and the 10 scale bytes of rows at both ends of the first and last shards.
void pinned_rows(TableWindows& t) {
  const struct { uint64_t row; const char* bytes; } want[] = {
      {0, "5c5d3b2a21e75a16717370737372756b7172"},
      {2500011, "b7c1ea5cd6f40e316a6468666b6c686e6b69"},
      {2500012, "34cfc9065dcaa54e6a6b6c6a6d6b656c6868"},
      {317501524, "3eb4943a4457a9d76a6e6c6a6b686b666a6a"},
      {320001535, "808000880808080001010101010101010101"},
  };
  bool same = true;
  for (const auto& r : want) {
    uint8_t w[80], s[10];
    t.gather(&r.row, 1, w, s);
    char hex[37];
    for (int i = 0; i < 18; ++i) std::snprintf(hex + 2 * i, 3, "%02x", i < 8 ? w[i] : s[i - 8]);
    if (std::strcmp(hex, r.bytes) != 0) same = false, std::printf("row %llu: %s\n", (unsigned long long)r.row, hex);
  }
  check(same && t.rows() == 320001536, "pinned rows of the n-gram table");
}

int real(Queue& q, const std::string& dir, int n) {
  const auto memory = stage_memory_policy();
  const mac::StageDevice device{uint64_t(ragon::serve::host_total_mb()) << 20, [q.dev recommendedMaxWorkingSetSize],
                                [q.dev maxBufferLength], uint64_t(::getpagesize())};
  for (const char* from : {"first", "warm", "cold"}) {  // admission comes before anything here opens a shard
    if (std::string(from) == "cold") drop_cache(dir, mac::read_stage_files(dir, n));
    const long before = memory.available_mb();
    const size_t locked = Queue::wired_bytes;
    const auto t0 = std::chrono::steady_clock::now();
    const MetalStageBuffers* b = nullptr;
    mac::MacStage stage(dir, n, memory, device, [&] {
      auto own = std::make_unique<MetalStageBuffers>(q);
      b = own.get();
      return own;
    });
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (n == 0) pinned_projection(q, stage, *b), pinned_rows(*stage.table());
    const auto& plan = stage.weights().plan();
    const long after = memory.available_mb();
    const uint64_t held = Queue::wired_bytes - locked;
    std::printf("%s: stage %d in %.1f s, %zu buffers, mapped %.3f GiB, copied %.3f GiB, locked %.3f GiB (refused %.3f), "
                "GPU %.3f GiB; available %ld -> %ld MiB\n",
                from, n, s, plan.buffers.size(), double(plan.mapped) / double(mac::kGiB), double(plan.copied) / double(mac::kGiB),
                double(held) / double(mac::kGiB), double(Queue::wire_refused_bytes) / double(mac::kGiB),
                double([q.dev currentAllocatedSize]) / double(mac::kGiB), before, after);
    // The test's own vectors are locked too: under 1 MiB.
    check(plan.copied == 0 && held >= plan.resident() && held < plan.resident() + (1 << 20), std::string(from) + ": locks its plan, once");
    check(before - after <= long((plan.resident() + mac::kScratchCap) >> 20), std::string(from) + ": takes its weights and at most the scratch");
    check(after >= mac::kStageReserveMb, std::string(from) + ": leaves the reserve");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    Queue q;
    q.open();
    try {
      if (argc == 3) real(q, argv[1], std::atoi(argv[2]));
      else projection_in_place(q);
    } catch (const mac::StageRefused& e) {
      std::printf("refused: %s\n", e.what());
      return kLowMemoryExit;
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
