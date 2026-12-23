// Rung d, in-process form: stage 0 and stage 1 of a checkpoint in one process, the streams handed over in memory,
// against one stage holding every layer, embedding and head. Usage:
//   ragon-glm53-two-stage-check CKPT_DIR CUT TOKENS STEPS [bf16|w8]
// prefills TOKENS (comma-separated ids), then takes STEPS greedy decode steps, the matrices held
// in the given form (default the pair tool's). Pass: every logit of the prefill and of
// every step bit-identical, and so every greedy token. A whole real checkpoint does not fit one box (204 GB), so this
// form runs on tests/glm53/synth_ckpt.py's checkpoint; on real weights rung d is the two-box run against itself.
#include "glm53/check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/glm53_config.hpp"
#include "core/glm53_model.hpp"
#include "core/glm53_weights.hpp"

using namespace ragon::test;
namespace gpu = ragon::gpu;
using ragon::Glm53Config;
using ragon::Glm53Model;
using ragon::Glm53Session;
using ragon::Glm53Stage;
using ragon::Glm53Weights;

namespace {

// One way of running the model: its stages in order on one device, streams handed over in memory.
struct Runner {
  std::vector<std::unique_ptr<Glm53Weights>> w;
  std::vector<std::unique_ptr<Glm53Model>> m;
  std::vector<Glm53Session> ses;

  Runner(const std::string& ckpt, const Glm53Config& cfg, const std::vector<Glm53Stage>& stages, int max_chunk,
         ragon::Glm53WeightFormat format) {
    for (const Glm53Stage& st : stages) {
      w.push_back(std::make_unique<Glm53Weights>(ckpt, cfg, st, format));
      m.push_back(std::make_unique<Glm53Model>(*w.back(), max_chunk, 4096));
      ses.push_back(m.back()->open_session());
    }
  }
  ~Runner() {
    for (size_t i = 0; i < m.size(); ++i) m[i]->close_session(ses[i]);
  }
  // tokens (device, M ids) -> logits [M][vocab].
  void step(const int* tokens, int M, gpu::bf16* streams, float* logits) {
    m.front()->embed(tokens, M, streams, nullptr);
    for (size_t i = 0; i < m.size(); ++i) m[i]->forward(streams, M, ses[i], nullptr);
    m.back()->head(streams, M, logits, nullptr);
  }
};

// FNV-1a 64 of the last row's logits: the digest ragon-glm53-pair prints per token (link/frame.hpp's Pick).
unsigned long long digest_last(const std::vector<float>& logits, int M, int vocab) {
  const auto* p = reinterpret_cast<const unsigned char*>(logits.data() + size_t(M - 1) * vocab);
  unsigned long long h = 1469598103934665603ull;
  for (size_t i = 0; i < size_t(vocab) * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

int argmax_last(const std::vector<float>& logits, int M, int vocab) {
  const float* row = logits.data() + size_t(M - 1) * vocab;
  return int(std::max_element(row, row + vocab) - row);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: %s CKPT_DIR CUT TOKENS STEPS [bf16|w8]\n", argv[0]); return 2; }
  const std::string ckpt = argv[1];
  const ragon::Glm53WeightFormat format = argc > 5 ? ragon::glm53_weight_format(argv[5]) : ragon::kGlm53DefaultWeights;
  const int cut = std::stoi(argv[2]), steps = std::stoi(argv[4]);
  std::vector<int> tokens;
  {
    std::stringstream ss(argv[3]);
    for (std::string t; std::getline(ss, t, ',');) tokens.push_back(std::stoi(t));
  }
  const Glm53Config cfg = Glm53Config::from_file(ckpt + "/config.json");
  const int M = static_cast<int>(tokens.size()), V = cfg.vocab, D = cfg.hidden;
  Runner one(ckpt, cfg, {Glm53Stage{0, 0, cfg.layers, true, true}}, M, format);
  Runner two(ckpt, cfg, ragon::glm53_stages(cfg, cut), M, format);
  std::printf("layers %d, cut at %d: one stage vs stages 0-%d and %d-%d\n", cfg.layers, cut, cut - 1, cut,
              cfg.layers - 1);

  auto* s1 = alloc<gpu::bf16>(size_t(M) * 4 * D);
  auto* s2 = alloc<gpu::bf16>(size_t(M) * 4 * D);
  auto* l1 = alloc<float>(size_t(M) * V);
  auto* l2 = alloc<float>(size_t(M) * V);
  int* tok = upload(tokens);
  bool ok = true;
  int n = M;
  std::vector<int> greedy;
  for (int k = 0; k <= steps; ++k) {
    one.step(tok, n, s1, l1);
    two.step(tok, n, s2, l2);
    if (const char* e = sync_error()) { std::printf("CUDA error at step %d: %s\nFAIL\n", k, e); return 1; }
    const auto a = download(l1, size_t(n) * V), b = download(l2, size_t(n) * V);
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(&a[i], &b[i], 4) != 0 && diff++ == 0) first = i;
    const int ta = argmax_last(a, n, V), tb = argmax_last(b, n, V);
    std::printf("%s %d: %zu logits, %zu differ%s, greedy %d vs %d, last row digest %016llx\n", k ? "step" : "prefill",
                k, a.size(), diff, diff ? (" (first [" + std::to_string(first) + "])").c_str() : "", ta, tb,
                digest_last(a, n, V));
    ok &= diff == 0 && ta == tb;
    greedy.push_back(ta);
    h2d(tok, &ta, sizeof(int));
    n = 1;
  }
  std::printf("greedy:");
  for (int t : greedy) std::printf(" %d", t);
  std::printf("\n%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
