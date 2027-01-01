// Admission of one stage of the three-Mac advisor chain (Qwen3.8-Flash-Next-NVFP4, 48 layers, 16 per 64 GB Mac):
// whether the stage may load, decided from the checkpoint's shard headers before any weight is mapped or a Metal buffer
// is made. A stage is refused when a part of its plan is over that part's cap, when it asks for more than one session,
// 65,536 tokens of context, 512-row chunks or a draft model, or when the whole plan does not fit the Mac. Stage 0's
// weights are 23.7 GiB and its n-gram table 26.8 GiB: together over the 48 GiB a 64 GB Mac may wire, so the table stays
// in its file and only the windows over it are charged. Host-only.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "backend/metal/stage_ranges.hpp"

namespace ragon::advisor::mac {

inline constexpr int kStages = 3;
inline constexpr int kLayersPerStage = 16;
inline constexpr int kLayers = kStages * kLayersPerStage;

inline constexpr int kMaxStageSessions = 1;
inline constexpr int kMaxStageContext = 65536;
inline constexpr int kMaxStageChunk = 512;

inline constexpr uint64_t kGiB = uint64_t{1} << 30;
inline constexpr uint64_t kWeightCap = 30 * kGiB;  // the layers, and the embeddings or the output head
inline constexpr uint64_t kTableCap = 2 * kGiB;    // stage 0 only: table windows, gathered rows and scales
inline constexpr uint64_t kStateCap = 4 * kGiB;    // one session's KV and recurrent state
inline constexpr uint64_t kScratchCap = 3 * kGiB;  // scratch, staging, page rounding and allocator slack
inline constexpr uint64_t kWiredCeiling = 48 * kGiB;  // 64 GiB less the 16 GiB macOS and the desktop keep
inline constexpr long kStageReserveMb = 16384;        // the least left available, whatever the Mac's size

// The stage that loads a tensor, kNotLoaded for the vision tower and the draft layer (a stage runs the target model
// only). Throws std::runtime_error for a name the 48-layer model does not have: a tensor nobody counts would be loaded
// uncharged.
inline constexpr int kNotLoaded = -1;
int tensor_stage(const std::string& name);

struct StageWeights {
  uint64_t bytes = 0;  // resident: every tensor of the stage but the n-gram table's
  uint64_t table = 0;  // stage 0: the n-gram table, read through windows
};

// Sums a stage's tensors from the headers of the shards that hold them; the other shards need not be on this Mac. Reads
// each file's header and size, never its data. Throws std::runtime_error when the sum could come out short: a layer, an
// embedding or a head missing from the index, a tensor missing from its shard or there but not in the index, a byte
// range that does not match its shape, or a shard shorter than its header says.
StageWeights read_stage_weights(const std::filesystem::path& dir, int stage);

// The same tensors one by one, for the loader: read_stage_weights is their sum, so what is admitted is what is loaded.
struct StageFiles {
  std::vector<metal::StageTensor> tensors, table;
};
StageFiles read_stage_files(const std::filesystem::path& dir, int stage);
uint32_t row_bytes(const StageFiles& files, int stage);  // a row's between the stages: StageModel::row_bytes() before the load

// What the loader plans besides the weights. A loader without a measurement plans the caps (at_caps).
struct StageLoad {
  int stage = 0;
  int sessions = kMaxStageSessions;
  int context = kMaxStageContext;
  int chunk = kMaxStageChunk;
  bool draft = false;
  uint64_t table_windows = 0;
  uint64_t state = 0;
  uint64_t scratch = 0;

  static StageLoad at_caps(int stage) {
    StageLoad l;
    l.stage = stage, l.table_windows = stage == 0 ? kTableCap : 0, l.state = kStateCap, l.scratch = kScratchCap;
    return l;
  }
};

struct StageHost {
  uint64_t memsize = 0;      // physical memory (hw.memsize)
  uint64_t working_set = 0;  // the Metal device's recommendedMaxWorkingSetSize
  long avail_mb = -1;        // serve::host_available_mb
};

// Why a stage with `weights` resident bytes must not load; empty when it may. A reading the host could not give (0, or a
// negative avail_mb) refuses.
std::string refuse_stage(const StageLoad& load, uint64_t weights, const StageHost& host);

// refuse_stage on the checkpoint in `dir`; a checkpoint read_stage_weights rejects is a refusal with its reason.
std::string refuse_stage(const StageLoad& load, const std::filesystem::path& dir, const StageHost& host);

}  // namespace ragon::advisor::mac
