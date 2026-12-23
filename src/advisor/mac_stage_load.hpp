// Loads one stage of the three-Mac advisor chain: admission first (mac_stage.hpp), then the memory watchdog, then the
// weights. Nothing of the checkpoint is mapped and no buffer is made for a stage that is refused.
#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "advisor/mac_stage.hpp"
#include "advisor/memory_guard.hpp"
#include "backend/metal/stage_ranges.hpp"

namespace ragon::advisor::mac {

// The stage may not load here and now; the process exits with kLowMemoryExit.
struct StageRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Throws StageRefused unless `memory` was made with the chain's switch on.
void require_chain(const StageMemoryPolicy& memory);

struct StageDevice {
  uint64_t memsize = 0;      // physical memory (hw.memsize)
  uint64_t working_set = 0;  // recommendedMaxWorkingSetSize
  uint64_t max_buffer = 0;   // maxBufferLength
  uint64_t page = 0;
};

// The n-gram rows one chunk looks up: a row for each of the 16 hash heads of each position.
inline constexpr uint64_t kTableRowsPerChunk = uint64_t{kMaxStageChunk} * 16;

class MacStage {
 public:
  // `memory` judges the load and then feeds the watchdog; a policy without the chain's switch refuses. `buffers` is
  // called once, after admission. Throws StageRefused, or std::runtime_error for a checkpoint that cannot be used.
  MacStage(const std::filesystem::path& dir, int stage, const StageMemoryPolicy& memory, const StageDevice& device,
           const std::function<std::unique_ptr<metal::StageBuffers>()>& buffers);

  const StageLoad& load() const { return load_; }  // what was admitted besides the weights
  metal::StageWeights& weights() { return *weights_; }
  metal::TableWindows* table() { return table_.get(); }  // stage 0 only

 private:
  StageLoad load_;
  std::unique_ptr<MemoryWatchdog> guard_;  // from before the first mapping to the end of the stage
  std::unique_ptr<metal::StageWeights> weights_;
  std::unique_ptr<metal::TableWindows> table_;
};

}  // namespace ragon::advisor::mac
