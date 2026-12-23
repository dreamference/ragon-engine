// ragon-metal-stage-tests: a stage's weights through Metal (src/backend/metal/stage_buffers.mm). Without arguments, on
// a small file: an NVFP4 matrix at every 4-byte position modulo 16, wrapped in place, gives the bits its aligned copy
// gives through the node's kernel, and the values of a CPU reference; the same when the wrap is refused.
// Then the command `ragon-mac-stage` through Metal, with its switch on and off, and a projection that does not fit its
// destination. A Metal device, no model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "advisor/mac_stage_run.hpp"
#include "backend/metal/args.hpp"
#include "backend/metal/stage_buffers.hpp"
#include "mac_stage_fixture.hpp"

using namespace ragon::metal;
using namespace ragon::advisor;
namespace fixture = mac_stage_fixture;
namespace fs = std::filesystem;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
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
        double size = 0;
        const double y = fixture::nvfp4_row(w.data(), s.data(), global, K, n, x.host<float>() + r * K, &size);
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

// x or y shorter than the matrix needs: refused before the GPU writes.
void projection_room(Queue& q) {
  const fixture::Dir d;
  fixture::write(d.path, fixture::model());
  auto own = std::make_unique<MetalStageBuffers>(q);
  const MetalStageBuffers& b = *own;
  const auto files = mac::read_stage_files(d.path, 0);
  const StageWeights w(d.path.string(), plan_stage(files.tensors, uint64_t(::getpagesize()), [q.dev maxBufferLength]), std::move(own));
  const View x = q.alloc(32 * 4), y = q.alloc(3 * 4);
  std::fill_n(y.host<uint8_t>(), 12, uint8_t(0xAA));
  for (const auto& [in, out] : {std::pair{x, y.at(8)}, std::pair{x.at(4), y}, std::pair{x, y.at(64)}}) {
    bool refused = false;
    try {
      encode_projection(q, w, b, fixture::kExpert, in, out, 1);
    } catch (const std::length_error&) {
      refused = true;
    }
    q.sync();
    check(refused && std::all_of(y.host<uint8_t>(), y.host<uint8_t>() + 12, [](uint8_t v) { return v == 0xAA; }),
          "a projection that does not fit is refused, and nothing is written");
  }
}

// `ragon-mac-stage` with its Metal half, on a small checkpoint and a fixed memory reading: every stage with the switch
// on, none with it off. The built program and the real checkpoint: ragon-mac-stage-command-tests.
void command() {
  const fixture::Dir d;
  fixture::write(d.path, fixture::model());
  for (const char* chain : {"1", "0"})
    for (int stage = 0; stage < mac::kStages; ++stage) {
      std::ostringstream out, err;
      const int code = mac::stage_command({"--ckpt", d.path.string(), "--stage", std::to_string(stage)},
                                          darwin_stage_memory(chain, [] { return 64000L; }), mac::metal_runner, out, err);
      if (*chain == '0') {
        check(code == kLowMemoryExit && out.str().empty(), "switch off: stage " + std::to_string(stage) + " is refused");
        continue;
      }
      double worst = code ? 1 : 0;
      if (!code) {
        const auto y = nlohmann::json::parse(out.str()).at("projection").at("y").get<std::vector<double>>();
        const std::string w = "0123456789abcdef0123456789ABCDEF", s = "\x5B\x7E\x01\x60";
        const auto x = mac::probe_input(32);
        for (uint32_t n = 0; n < 2; ++n) {
          double size = 0;
          const double want = fixture::nvfp4_row(reinterpret_cast<const uint8_t*>(w.data()), reinterpret_cast<const uint8_t*>(s.data()),
                                                 6.6e-5f, 32, n, x.data(), &size);
          worst = std::max(worst, y.size() == 2 ? std::fabs(y[n] - want) / size : 1);
        }
      }
      check(code == 0 && worst < 1e-6, "switch on: stage " + std::to_string(stage) + "'s first projection " + err.str());
    }
}

}  // namespace

int main() {
  @autoreleasepool {
    Queue q;
    q.open();
    try {
      projection_in_place(q);
      projection_room(q);
      command();
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
