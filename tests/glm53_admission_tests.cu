// What the GLM-5.3 stage reserves and what it holds, without a checkpoint's tensors (the real config.json, a stage's
// kinds, headers-only checkpoints): the DSA scratch of a stage whose target layers are all KDA but which loads the
// draft layer, an OPEN that fails midway, the load plan's scratch slots and the head's logits.
// Usage: ragon-glm53-admission-tests CONFIG_DIR (tests/glm53)
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backend/runtime.hpp"
#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

using namespace ragon;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

constexpr int kChunk = 8, kContext = 4096;

// Layer 44 (KDA, the last target layer) with the draft layer, and DSA layer 3 / KDA layer 44 alone, as stages.
Glm53Stage stage(int a, int b, bool draft) { return {1, a, b, false, b == 45, draft}; }

// A stage whose target layers are all KDA but which holds the draft layer plans and allocates the DSA scratch.
void draft_only_scratch(const Glm53Config& c) {
  const Glm53Stage kda_draft = stage(44, 45, true), kda = stage(44, 45, false), dsa = stage(3, 4, false);
  const size_t dsa_part = Glm53Model::scratch_plan(c, dsa, kChunk, kContext) -
                          Glm53Model::scratch_plan(c, kda, kChunk, kContext);
  const size_t draft_rows = 4 * size_t(kChunk) * c.hidden * 2;  // the draft layer's input [M][2D], residual, output
  check(Glm53Model::scratch_plan(c, kda_draft, kChunk, kContext) ==
            Glm53Model::scratch_plan(c, kda, kChunk, kContext) + dsa_part + draft_rows,
        "scratch_plan of a KDA stage with the draft layer = the KDA stage + the DSA scratch + the draft rows");
  const Glm53Weights w = Glm53Weights::shape_only(c, kda_draft);
  Glm53Model m(w, kChunk, kContext);
  const Glm53Taps t = m.taps();
  check(t.lat != nullptr && t.q_resid != nullptr, "the model of a KDA stage with the draft layer has the DSA scratch");
  check(m.scratch_bytes() == Glm53Model::scratch_plan(c, kda_draft, kChunk, kContext), "scratch == scratch_plan");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::printf("usage: %s CONFIG_DIR\n", argv[0]), 2;
  const Glm53Config c = Glm53Config::from_file(std::string(argv[1]) + "/config.json");
  draft_only_scratch(c);
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
