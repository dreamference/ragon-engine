#pragma once

#include <nlohmann/json.hpp>

#include "core/spec_stats.hpp"

namespace ragon::serve {

inline nlohmann::ordered_json spec_counters(const SpecStats& spec) {
  nlohmann::ordered_json j = {{"steps", spec.steps}, {"drafted", spec.drafted}, {"accepted", spec.accepted},
            {"accept_histogram", spec.accept_hist}, {"draft_seconds", spec.draft_seconds},
            {"verify_seconds", spec.verify_seconds}, {"commit_seconds", spec.commit_seconds},
            {"lookup_steps", spec.lookup_steps}, {"lookup_accepted", spec.lookup_accepted},
            {"batched_steps", spec.batched_steps}, {"fanout_steps", spec.fanout_steps}, {"tree_steps", spec.tree_steps},
            {"tree_branch_steps", spec.tree_branch_steps}, {"tree_off_chain", spec.tree_off_chain},
            {"sparse_steps", spec.sparse_steps}, {"sparse_fallbacks", spec.sparse_fallbacks},
            {"drafter_off_steps", spec.drafter_off_steps}, {"drafter_switches", spec.drafter_switches},
            {"ride_steps", spec.ride_steps},
            {"plain_rows", {{"sampling", spec.plain_sampling}, {"guard_off", spec.drafter_off_steps},
                            {"fanout", spec.plain_fanout}}},
            {"shadow_total_steps", spec.shadow_total_steps}, {"shadow_dflash_all", spec.shadow_dflash_all},
            {"shadow_best", spec.shadow_best}};
  for (int b = 0; b < 5; ++b) {
    j["shadow_steps"].push_back(spec.shadow_steps[b]);
    j["shadow_lookup"].push_back(spec.shadow_lookup[b]);
    j["shadow_dflash"].push_back(spec.shadow_dflash[b]);
  }
  return j;
}

}  // namespace ragon::serve
