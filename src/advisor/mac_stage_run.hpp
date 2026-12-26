// The command of one stage of the three-Mac advisor chain, `ragon-mac-stage` (tools/ragon_mac_stage.cpp): it admits
// the stage, loads its own byte ranges, runs the stage's first expert projection on a fixed input, looks up n-gram rows
// and runs its 16 layers when asked, and prints one JSON line with what it computed and the most it held. It is how one Mac shows that its
// third of the model loads and computes before the chain is joined. The GPU's half is StageRunner, so the command runs
// in tests without one.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <vector>

#include "advisor/mac_stage_load.hpp"
#include "advisor/mac_stage_model.hpp"
#include "backend/metal/device_messages.hpp"

namespace ragon::advisor::mac {

class StageRunner {
 public:
  virtual ~StageRunner() = default;
  virtual StageDevice device() = 0;
  virtual std::unique_ptr<metal::StageBuffers> buffers() = 0;
  // y = W x for one row, with the matrix `prefix` of a stage loaded into buffers() of this runner.
  virtual void project(metal::StageWeights& w, const std::string& prefix, std::span<const float> x,
                       std::span<float> y) = 0;
  // The layers of a stage loaded into buffers() of this runner, their scratch and state inside what was admitted.
  virtual std::unique_ptr<StageLayers> layers(MacStage& stage, const ModelConfig& config) = 0;
  // Bytes locked in memory now, and bytes the system refused to lock since the start.
  struct Locked {
    uint64_t held = 0, refused = 0;
  };
  virtual Locked locked() { return {}; }
  // The most memory this process has had resident, mapped file pages included: the kernel's own high-water mark, so
  // memory taken and given back between two looks still counts.
  virtual uint64_t peak_resident();
};

using OpenStageRunner = std::function<std::unique_ptr<StageRunner>(const metal::DeviceMessages&)>;

// The most values, in and out together, of the matrix the command projects. The checkpoint gives the dimensions, and the
// vectors are made on the host and again for the GPU: 512 KiB at most, inside the scratch that was admitted. The
// model's matrix has 3,200.
inline constexpr uint64_t kProjectionValues = 65536;

// The first projection of a stage: gate_proj of expert 0 in its first layer.
std::string first_projection(int stage);
// Its fixed input: x[k] = ((37 k) mod 101 - 50) / 64, exact in f32.
std::vector<float> probe_input(uint32_t n);

// `args` without the program's name: --ckpt DIR --stage 0|1|2 [--rows ID,...] [--run N]. --run takes N positions of a
// fixed input (stage 0: tokens; the others: rows of four streams) through the stage's layers twice, each time as a session
// of its own, in chunks as the chain's runtime does. The second must give the first one's digest: that of the rows for the
// next stage, on the last stage that of the last position's logits. `open` is called only when `memory`
// has the chain's switch on. Returns the exit code: 0; 1 when the checkpoint cannot be used, the process held more than
// was admitted or the two sessions differ; 64 for bad arguments; kLowMemoryExit (75) when the stage is refused, or when
// less than the reserve is available, or the reading fails, while it is loaded; 3 when the reader of `out` left or read
// nothing for 5 minutes (stage_output.hpp). The reasons go to `err`, and a refusal prints no result.
// `memory` is read at admission, by the watchdog every 100 ms and once at the end, and the lowest reading is reported; macOS
// gives it in steps of 1 % of the memory.
int stage_command(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
                  const OpenStageRunner& open, std::ostream& out, std::ostream& err);

#ifdef __APPLE__
std::unique_ptr<StageRunner> metal_runner(const metal::DeviceMessages& messages = {});  // mac_stage_metal.mm
#endif

}  // namespace ragon::advisor::mac
