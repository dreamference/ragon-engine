// The Metal half of `ragon-mac-stage` (mac_stage_run.hpp).
#include <algorithm>

#include <unistd.h>

#include "advisor/mac_stage_run.hpp"
#include "backend/metal/stage_buffers.hpp"
#include "serve/host_memory.hpp"

namespace ragon::advisor::mac {
namespace {

class MetalRunner : public StageRunner {
 public:
  MetalRunner() {
    @autoreleasepool {
      q_.open();
    }
  }
  StageDevice device() override {
    const long mb = serve::host_total_mb();
    return {mb > 0 ? uint64_t(mb) << 20 : 0, uint64_t([q_.dev recommendedMaxWorkingSetSize]),
            uint64_t([q_.dev maxBufferLength]), uint64_t(::getpagesize())};
  }
  std::unique_ptr<metal::StageBuffers> buffers() override { return std::make_unique<metal::MetalStageBuffers>(q_); }
  void project(metal::StageWeights& w, const std::string& prefix, std::span<const float> x, std::span<float> y) override {
    @autoreleasepool {
      const metal::View in = q_.alloc(x.size_bytes()), out = q_.alloc(y.size_bytes());
      std::copy(x.begin(), x.end(), in.host<float>());
      metal::encode_projection(q_, w, static_cast<metal::MetalStageBuffers&>(w.buffers()), prefix, in, out, 1);
      q_.sync();
      std::copy_n(out.host<float>(), y.size(), y.begin());
      metal::Queue::unwire(in), metal::Queue::unwire(out);
    }
  }
  Locked locked() override { return {metal::Queue::wired_bytes, metal::Queue::wire_refused_bytes}; }

 private:
  metal::Queue q_;
};

}  // namespace

std::unique_ptr<StageRunner> metal_runner() { return std::make_unique<MetalRunner>(); }

}  // namespace ragon::advisor::mac
