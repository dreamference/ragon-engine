#pragma once
#include <nlohmann/json.hpp>

#include "advisor/packed_half.hpp"
#include "advisor/packed_pressure.hpp"
#include "advisor/pair_run.hpp"

namespace ragon::advisor {
inline size_t packed_stage_peak(int stage) {
  return PackedHalf{stage, {}, {}, stage ? 88188108800ULL : 88671735808ULL}.peak();
}

inline std::string packed_machine_key(std::string guid) {
  if (guid.size() != 36 || guid == "00000000-0000-0000-0000-000000000000")
    throw std::runtime_error("invalid Windows machine identity");
  for (size_t i = 0; i < guid.size(); ++i) {
    auto& c = guid[i];
    if (c >= 'A' && c <= 'F') c += 'a' - 'A';
    const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
    if (dash ? c != '-' : !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      throw std::runtime_error("invalid Windows machine identity");
  }
  return sha256_hex("ragon-packed-preflight:" + guid);
}

inline bool packed_machine_digest(const std::string& id) {
  return id.size() == 64 && id.find_first_not_of("0123456789abcdef") == id.npos;
}

inline nlohmann::json packed_receipt(int stage, const std::string& pin, StageMemory memory, size_t shared,
                                     int64_t now, const std::string& machine) {
  const size_t planned = packed_stage_peak(stage);
  PackedPressure{}.admit(memory, planned, shared);
  if (!packed_machine_digest(machine)) throw std::runtime_error("invalid local machine identity");
  return {{"machine", machine}, {"stage", stage}, {"manifest", pin}, {"time", now}, {"planned", planned},
          {"host_mb", memory.host_mb}, {"dedicated_mb", memory.dedicated_mb},
          {"total_mb", memory.dedicated_total_mb}, {"commit_mb", memory.commit_mb},
          {"process_mb", memory.process_commit_mb}, {"shared", shared}};
}

inline void verify_packed_peer(const nlohmann::json& j, int stage, const std::string& pin, int64_t now,
                               const std::string& machine) {
  const size_t planned = packed_stage_peak(stage);
  if (j.at("stage") != stage || j.at("manifest") != pin || j.at("planned") != planned)
    throw std::runtime_error("wrong peer preflight");
  const auto origin = j.find("machine");
  if (!packed_machine_digest(machine) || origin == j.end() || !origin->is_string() ||
      !packed_machine_digest(origin->get_ref<const std::string&>()))
    throw std::runtime_error("missing or invalid preflight machine identity");
  if (*origin == machine) throw std::runtime_error("peer preflight came from this machine");
  const auto sampled = j.at("time").get<int64_t>();
  if (sampled < now - 3600 || sampled > now) throw std::runtime_error("expired peer preflight");
  StageMemory memory{j.at("host_mb"), j.at("dedicated_mb"), j.at("commit_mb"), true,
                     j.at("total_mb"), j.at("process_mb")};
  const auto shared = j.find("shared");
  if (shared == j.end() || !shared->is_number_unsigned())
    throw std::runtime_error("missing or invalid peer shared usage");
  PackedPressure{}.admit(memory, planned, shared->get<size_t>());
}
}  // namespace ragon::advisor
