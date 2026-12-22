#pragma once
#include <nlohmann/json.hpp>

#include "advisor/packed_half.hpp"
#include "advisor/packed_pressure.hpp"

namespace ragon::advisor {
inline size_t packed_stage_peak(int stage) {
  return PackedHalf{stage, {}, {}, stage ? 88188108800ULL : 88671735808ULL}.peak();
}

inline nlohmann::json packed_receipt(int stage, const std::string& pin, StageMemory memory, size_t shared,
                                     int64_t now) {
  const size_t planned = packed_stage_peak(stage);
  PackedPressure{}.admit(memory, planned, shared);
  return {{"stage", stage}, {"manifest", pin}, {"time", now}, {"planned", planned},
          {"host_mb", memory.host_mb}, {"dedicated_mb", memory.dedicated_mb},
          {"total_mb", memory.dedicated_total_mb}, {"commit_mb", memory.commit_mb},
          {"process_mb", memory.process_commit_mb}, {"shared", shared}};
}

inline void verify_packed_peer(const nlohmann::json& j, int stage, const std::string& pin, int64_t now) {
  const size_t planned = packed_stage_peak(stage);
  if (j.at("stage") != stage || j.at("manifest") != pin || j.at("planned") != planned)
    throw std::runtime_error("wrong peer preflight");
  const auto sampled = j.at("time").get<int64_t>();
  if (sampled < now - 3600 || sampled > now) throw std::runtime_error("expired peer preflight");
  StageMemory memory{j.at("host_mb"), j.at("dedicated_mb"), j.at("commit_mb"), true,
                     j.at("total_mb"), j.at("process_mb")};
  PackedPressure{}.admit(memory, planned, j.at("shared"));
}
}  // namespace ragon::advisor
