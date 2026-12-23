// Speculation on the GPU against the plain greedy run, on tests/glm53/synth_ckpt.py's checkpoint made with --mtp:
// one stage holding every layer, the embedding, the head and the draft layer. Usage:
//   ragon-glm53-draft-check CKPT_DIR LAST_LAYER TOKENS MAX_NEW [bf16|w8] [path]
// (the matrices' form, default the pair tool's)
// The synthetic draft layer is random and its drafts are all rejected, so beside the stage's own drafts (K = 1, 3)
// the check runs K = 3 with the drafts replaced by the reference answer's tokens, wrong at generated indexes
// g % 7 == 0 or g % 5 == 2: rounds that keep 0, 1, 2 and 3 drafts, each rolled back as on the real model. The stage's draft layer still runs
// every step (its cache and mark are what the substitution must not disturb). Pass: every answer's tokens and
// picks (token, gap and logit digest) equal the run without drafts, and the substituted run has rounds that keep
// each of 0, 1, 2 and 3 drafts. All of it with the drafts picked by the whole head and by its 2-bit copy (w2.cuh);
// the substituted runs step alike, so the two stages' own drafts are compared one by one: at least 9 of 10 agree.
// With `path` the kernel that scores the 2-bit copy does not run (RAGON_PROBE_SKIP): every answer is still the
// reference, and the two stages' drafts now differ on most steps. A stage told to use the copy that runs the whole head
// instead drafts alike in both modes, so it fails here.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"

using namespace ragon::advisor;

namespace {

// The stage with its drafts replaced: the draft at generated index g is the reference's token there, or the one
// after it where wrong(g). Counts the rounds by drafts kept (what the next run's start says).
class Substituted : public StageModel {
 public:
  Substituted(StageModel& s, uint32_t prompt_n, const std::vector<uint32_t>& ref) : s_(s), prompt_n_(prompt_n), ref_(ref) {}
  uint32_t row_bytes() const override { return s_.row_bytes(); }
  uint32_t max_rows() const override { return s_.max_rows(); }
  bool has_embed() const override { return s_.has_embed(); }
  bool has_head() const override { return s_.has_head(); }
  uint64_t max_context() const override { return s_.max_context(); }
  uint32_t vocab() const override { return s_.vocab(); }
  uint32_t max_draft() const override { return s_.max_draft(); }
  void open(uint32_t id) override { s_.open(id); }
  void close(uint32_t id) override { s_.close(id); }
  bool knows(uint32_t id) const override { return s_.knows(id); }
  uint64_t position(uint32_t id) const override { return s_.position(id); }
  void run_tokens(uint32_t id, const uint32_t* t, uint32_t n) override {
    const uint64_t pos = s_.position(id);
    if (last_n_ == 4 && start_ >= prompt_n_ && pos > start_ && pos - start_ - 1 < 4) ++kept[pos - start_ - 1];
    start_ = pos;
    last_n_ = n;
    s_.run_tokens(id, t, n);
  }
  void run_rows(uint32_t id, const uint8_t* r, uint32_t n) override {
    start_ = s_.position(id);
    s_.run_rows(id, r, n);
  }
  void read_rows(uint8_t* r) override { s_.read_rows(r); }
  std::vector<Pick> picks(uint32_t n) override { return s_.picks(n); }
  void digests(std::vector<Pick>* p) override { s_.digests(p); }
  void rewind(uint32_t id, uint64_t pos) override { s_.rewind(id, pos); }
  uint32_t kept[4] = {};
  std::vector<uint32_t> own;  // the stage's own drafts, before they are replaced
  void draft(uint32_t id, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    s_.draft(id, rows, next, k, out);
    own.insert(own.end(), out, out + k);
    for (uint32_t i = 0; i < k; ++i) {  // row r's next token sits at index start + r + 1; out[i] one past the last
      const uint64_t g = start_ + rows + 1 + i - prompt_n_;
      if (g >= ref_.size()) continue;
      out[i] = g % 7 == 0 || g % 5 == 2 ? (ref_[g] + 1) % 1000 : ref_[g];
    }
  }

 private:
  StageModel& s_;
  uint32_t prompt_n_;
  std::vector<uint32_t> ref_;
  uint64_t start_ = 0;
  uint32_t last_n_ = 0;
};

std::vector<uint32_t> ids(const std::string& s) {
  std::vector<uint32_t> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(uint32_t(std::stoul(t)));
  return v;
}

bool same(const char* what, const Answer& a, const Answer& ref) {
  bool ok = a.end == ref.end && a.tokens == ref.tokens && a.picks.size() == ref.picks.size();
  for (size_t i = 0; ok && i < a.picks.size(); ++i)
    ok = a.picks[i].token == ref.picks[i].token && a.picks[i].digest == ref.picks[i].digest &&
         std::memcmp(&a.picks[i].gap, &ref.picks[i].gap, 4) == 0;
  std::printf("%s: %zu tokens, %u steps, %u drafted, %u kept: %s\n", what, a.tokens.size(), a.steps, a.drafted,
              a.accepted, ok ? "ok" : "DIFFERS");
  if (a.end == Answer::End::kFailed) std::printf("    failed: %s\n", a.why.c_str());
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const bool path = argc == 7 && !std::strcmp(argv[6], "path");
  if (argc != 5 && argc != 6 && !path) {
    std::fprintf(stderr, "usage: ragon-glm53-draft-check CKPT_DIR LAST_LAYER TOKENS MAX_NEW [bf16|w8] [path]\n");
    return 2;
  }
  if (path) setenv("RAGON_PROBE_SKIP", "glm53_w2_scores", 1);  // read at the first launch
  const std::vector<uint32_t> prompt = ids(argv[3]);
  GenerateConfig g;
  g.max_new = uint32_t(std::stoul(argv[4]));
  const ragon::Glm53WeightFormat format =
      argc > 5 ? ragon::glm53_weight_format(argv[5]) : ragon::kGlm53DefaultWeights;
  std::printf("weights %s\n", ragon::glm53_weight_format_name(format));
  bool ok = true;
  std::vector<uint32_t> whole_prompt;  // the whole head's drafts of the first chunk size
  for (int chunk : {64, 4}) {
    if (path && chunk != 64) break;
    // The reference comes from a stage built without drafts (no draft layer, no step buffers, no kept keys), freed
    // before the speculative stage loads: a fault shared by the drafting kernels cannot hide in both answers.
    Answer ref;
    {
      Glm53StageModel off(argv[1], 0, std::stoi(argv[2]), chunk, 4096, format, -1, {}, 0);
      // The drafts a stage 1 admits (an OPEN's K) are the ones it was loaded for: none here.
      if (off.max_draft() != 0) {
        std::printf("FAILED: a stage loaded without drafts admits %u a step\n", off.max_draft());
        ok = false;
      }
      Driver d0(off, nullptr);
      ref = d0.generate(prompt, g);
    }
    if (ref.end == Answer::End::kFailed) {
      std::printf("reference failed: %s\n", ref.why.c_str());
      return 1;
    }
    std::printf("chunk %d: reference %zu tokens (stage without drafts)\n", chunk, ref.tokens.size());
    std::vector<uint32_t> full_own;
    for (const bool low : {false, true}) {
      std::printf("  drafts by the %s\n", low ? "2-bit head and the best 32" : "whole head");
      Glm53StageModel st(argv[1], 0, std::stoi(argv[2]), chunk, 4096, format, -1, {}, 3, false, low);
      if (st.max_draft() != (st.has_head() ? 3u : 0u)) {
        std::printf("FAILED: a stage loaded for 3 drafts admits %u a step\n", st.max_draft());
        ok = false;
      }
      Driver plain(st, nullptr);
      for (uint32_t k : {1u, 3u}) {
        GenerateConfig d = g;
        d.draft = k;
        ok &= same(k == 1 ? "  own drafts, K = 1" : "  own drafts, K = 3", plain.generate(prompt, d), ref);
      }
      Substituted sub(st, uint32_t(prompt.size()), ref.tokens);
      Driver drv(sub, nullptr);
      GenerateConfig d = g;
      d.draft = 3;
      const Answer a = drv.generate(prompt, d);
      ok &= same("  reference drafts, some wrong, K = 3", a, ref);
      std::printf("  rounds keeping 0/1/2/3 drafts: %u/%u/%u/%u\n", sub.kept[0], sub.kept[1], sub.kept[2], sub.kept[3]);
      for (uint32_t n : sub.kept) ok &= n > 0;
      if (!low) {
        full_own = sub.own;
        if (whole_prompt.empty()) whole_prompt = full_own;
        // A draft comes from the last row it was given: the prompt's last row, however many rows came with it.
        const bool alike = full_own == whole_prompt;
        std::printf("  own drafts, as with the first chunk size: %s\n", alike ? "ok" : "DIFFER");
        ok &= alike;
        continue;
      }
      size_t agree = 0;
      for (size_t i = 0; i < sub.own.size() && i < full_own.size(); ++i) agree += sub.own[i] == full_own[i];
      std::printf("  own drafts, the 2-bit head's as the whole head's: %zu of %zu\n", agree, full_own.size());
      ok &= sub.own.size() == full_own.size() && !full_own.empty() &&
            (path ? agree * 2 < full_own.size() : agree * 10 >= full_own.size() * 9);
    }
  }
  std::printf("%s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
