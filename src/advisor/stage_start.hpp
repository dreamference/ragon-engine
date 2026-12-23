// What a stage of the pair starts with, as the tool's options give it: the conversations it holds and the memory it
// plans. Admission, the server's places and the loaded stage all read this one description.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "advisor/reuse.hpp"

namespace ragon::advisor {

struct StageStart {
  std::string dir;
  int stage = 0, first = 0, last = 0;  // layers [first, last]
  int max_chunk = 512, max_context = 65536;
  Glm53WeightFormat weights = kGlm53DefaultWeights;
  std::vector<std::string> shards;
  int draft = 0;
  size_t reuse_bytes = 0;  // the context reuse store's budget, 0 without one
  bool split = false;      // --stage-cuts: one full-context conversation on every box
  bool low_head = false;   // --draft-head 2bit

  // Stage 0 holds the driver's one conversation; the pair's receiving stage as many as it admits.
  int sessions() const {
    return stage == 0 || split ? 1 : int(StageServer::sessions_for(draft > 0, reuse_bytes > 0));
  }
  // The bytes the stage takes, its store and the GPU runtime's own included, before anything loads.
  size_t plan() const {
    const size_t device = plan_with_reuse(Glm53StageModel::plan_bytes(dir, first, last, max_chunk, max_context, sessions(),
                                                                      weights, stage, shards, draft, reuse_bytes > 0,
                                                                      low_head),
                                          reuse_bytes);
    return plan_with_reuse(device, Glm53StageModel::runtime_bytes(device));  // the same checked addition
  }
};

}  // namespace ragon::advisor
