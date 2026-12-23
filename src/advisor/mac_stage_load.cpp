#include "advisor/mac_stage_load.hpp"

#include <algorithm>
#include <utility>

namespace ragon::advisor::mac {

void require_chain(const StageMemoryPolicy& memory) {
  if (!memory.mac_chain) throw StageRefused("the Mac advisor chain is switched off (RAGON_ADVISOR_MAC_CHAIN=1 turns it on)");
}

MacStage::MacStage(const std::filesystem::path& dir, int stage, const StageMemoryPolicy& memory,
                   const StageDevice& device, const std::function<std::unique_ptr<metal::StageBuffers>()>& buffers) {
  require_chain(memory);
  const StageFiles files = read_stage_files(dir, stage);
  metal::check_scale_shapes(files.tensors);
  metal::StagePlan plan = metal::plan_stage(files.tensors, device.page, device.max_buffer);
  // The session state and the scratch are charged at their caps, before a buffer of either exists; what the layers then
  // take is held to the same caps (StageLayers).
  load_ = StageLoad::at_caps(stage);
  if (stage == 0) {
    uint64_t row = 0;
    for (const auto& t : files.table)
      if (t.shape.size() == 2 && t.shape[0]) row = std::max(row, t.bytes / t.shape[0]);
    load_.table_windows = metal::TableWindows::kBudget + kTableRowsPerChunk * (row + row / 8);
  }
  const StageHost host{device.memsize, device.working_set, memory.available_mb()};
  if (const std::string why = refuse_stage(load_, plan.resident(), host); !why.empty()) throw StageRefused(why);
  guard_ = std::make_unique<MemoryWatchdog>(memory);
  if (stage == 0) table_ = std::make_unique<metal::TableWindows>(dir.string(), files.table);
  weights_ = std::make_unique<metal::StageWeights>(dir.string(), std::move(plan), buffers());
}

}  // namespace ragon::advisor::mac
