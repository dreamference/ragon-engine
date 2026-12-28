// What a stage of the pair starts with, as the tool's options give it: the conversations it holds and the memory it
// plans. Admission, the server's places and the loaded stage all read this one description.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/memory_guard.hpp"
#include "advisor/pair.hpp"
#include "advisor/reuse.hpp"

namespace ragon::advisor {

// Prompt rows a run takes without --max-chunk.
inline constexpr int kPromptChunk = 2048;

struct StageStart {
  std::string dir;
  int stage = 0, first = 0, last = 0;  // layers [first, last]
  int max_chunk = kPromptChunk, max_context = 65536;
  Glm53WeightFormat weights = kGlm53DefaultWeights;
  std::vector<std::string> shards;
  int draft = 0;
  size_t reuse_bytes = 0;  // the context reuse store's budget, 0 without one
  bool split = false;      // --stage-cuts: one full-context conversation on every box
  int conversations = 1;   // --conversations: the questions the pair answers at once
  bool cpu_lists = true;   // StageMemory::cpu_lists of the box

  // Stage 0 holds the driver's conversations; the pair's receiving stage as many as it admits, and never fewer.
  int sessions() const {
    if (split) return 1;
    return stage == 0 ? conversations
                      : std::max(conversations, int(StageServer::sessions_for(draft > 0, reuse_bytes > 0)));
  }
  // The bytes the stage takes, before anything loads: its own, its store, what the kernel's lists per CPU take meanwhile
  // (lists_grow_mb) and the GPU runtime's part. The lists stand in the sum the runtime's 10 MiB a GiB are taken of, so a MiB
  // moved between them and the store leaves the plan as it is.
  size_t plan() const {
    const size_t held = plan_with_reuse(Glm53StageModel::plan_bytes(dir, first, last, max_chunk, max_context, sessions(),
                                                                    weights, stage, shards, draft, reuse_bytes > 0),
                                        reuse_bytes);
    const size_t device = plan_with_reuse(held, size_t(cpu_lists ? lists_grow_mb(stage) : 0) << 20);
    return plan_with_reuse(device, Glm53StageModel::runtime_bytes(device));  // the same checked addition
  }
};

}  // namespace ragon::advisor
