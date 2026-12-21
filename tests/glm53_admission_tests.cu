// What the GLM-5.3 stage reserves and what it holds, without a checkpoint's tensors (the real config.json, a stage's
// kinds, headers-only checkpoints): the DSA scratch of a stage whose target layers are all KDA but which loads the
// draft layer, an OPEN that fails midway, the load plan's scratch slots and the head's logits.
// Usage: ragon-glm53-admission-tests CONFIG_DIR (tests/glm53)
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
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

// The device with a count: the allocation number `fail_at` (0-based) fails as an out-of-memory error.
struct CountingMemory final : Glm53SessionMemory {
  std::map<void*, size_t> live;
  int count = 0, fail_at = -1;
  size_t bytes() const {
    size_t n = 0;
    for (const auto& [p, b] : live) n += b;
    return n;
  }
  gpu::Error alloc(void** p, size_t n) override {
    if (count++ == fail_at) return gpu::Error(2);
    const gpu::Error e = gpu::device_alloc(p, n);
    if (e == gpu::kSuccess) live[*p] = n;
    return e;
  }
  void free(void* p) override {
    if (live.erase(p)) gpu::device_free(p);
  }
};

// An OPEN that fails at any one of its allocations leaves the device as it was, and the session open before it works.
void failed_open(const Glm53Config& c) {
  const Glm53Stage st = stage(3, 5, true);  // a DSA layer, a KDA layer, the draft layer: every kind of allocation
  const Glm53Weights w = Glm53Weights::shape_only(c, st);
  Glm53Model m(w, kChunk, kContext, 3);
  CountingMemory mem;
  m.set_session_memory(&mem);
  Glm53Session probe = m.open_session();
  const int n = mem.count;
  check(mem.bytes() == m.session_bytes(), "an OPEN holds session_bytes()");
  m.close_session(probe);
  check(mem.bytes() == 0, "close_session frees everything");
  Glm53Session first = m.open_session();
  const size_t base = mem.bytes();
  for (int i = 0; i < n; ++i) {
    mem.count = 0, mem.fail_at = i;
    bool threw = false;
    try {
      m.open_session();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    mem.fail_at = -1;
    check(threw, "the OPEN fails when its allocation " + std::to_string(i) + " fails");
    check(mem.bytes() == base,
          "device bytes outstanding after a failure at allocation " + std::to_string(i) + " of " + std::to_string(n) +
              " == before it (" + std::to_string(mem.bytes()) + " v " + std::to_string(base) + ")");
  }
  check(gpu::memset_sync(first.dsa[0].latent, 0, 16) == gpu::kSuccess, "the first session still works");
  m.close_session(first);
  check(mem.bytes() == 0, "closing the first session leaves nothing");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::printf("usage: %s CONFIG_DIR\n", argv[0]), 2;
  const Glm53Config c = Glm53Config::from_file(std::string(argv[1]) + "/config.json");
  draft_only_scratch(c);
  failed_open(c);
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
