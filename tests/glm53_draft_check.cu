// Speculation on the GPU against the plain greedy run, on tests/glm53/synth_ckpt.py's checkpoint made with --mtp:
// one stage holding every layer, the embedding, the head and the draft layer. Usage:
//   ragon-glm53-draft-check CKPT_DIR LAST_LAYER TOKENS MAX_NEW [bf16|w8]
// (the matrices' form, default the pair tool's)
// The synthetic draft layer is random and its drafts are all rejected, so beside the stage's own drafts (K = 1, 3)
// the check runs K = 3 with the drafts replaced by the reference answer's tokens, wrong at generated indexes
// g % 7 == 0 or g % 5 == 2: rounds that keep 0, 1, 2 and 3 drafts, each rolled back as on the real model. The stage's draft layer still runs
// every step (its cache and mark are what the substitution must not disturb). Pass: every answer's tokens and
// picks (token, gap and logit digest) equal the run without drafts, and the substituted run has rounds that keep
// each of 0, 1, 2 and 3 drafts. Last, two conversations on the stage take a drafted batch each in turn: the stage has
// one set of rollback states for both, and each answer is still the reference's.
#include <algorithm>
#include <cstdio>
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
  const char* close(uint32_t id) override { return s_.close(id); }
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
  void draft(uint32_t id, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    s_.draft(id, rows, next, k, out);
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
  return ok;
}

// One batch of each conversation in turn, with the substituted drafts, until both have the reference's tokens.
bool in_turn(Glm53StageModel& st, const std::vector<uint32_t>& prompt, const Answer& ref) {
  struct Conversation {
    uint32_t id;
    Substituted stage;
    DraftState ds;
    uint64_t pos = 0;
    std::vector<uint32_t> batch, drafts;
    std::vector<Pick> picks;
  };
  std::vector<Conversation> both;
  for (const uint32_t id : {901u, 902u})
    both.push_back({id, Substituted(st, uint32_t(prompt.size()), ref.tokens), {3, st.max_context(), prompt, {}}});
  const auto run = [](Conversation& c, const uint32_t* tokens, uint32_t n, bool final, bool drafted) {
    c.stage.run_tokens(c.id, tokens, n);
    uint32_t kept = 0;
    const std::vector<Pick> picks = head_answer(c.stage, c.id, c.ds, c.pos, n, final, drafted, &kept, &c.drafts);
    c.pos += drafted ? kept + 1 : n;
    if (!final) return;
    c.picks.insert(c.picks.end(), picks.begin(), picks.begin() + kept + 1);
    c.batch.assign(1, picks[kept].token);
    c.batch.insert(c.batch.end(), c.drafts.begin(), c.drafts.end());
  };
  for (Conversation& c : both) {
    c.stage.open(c.id);
    for (size_t at = 0; at < prompt.size();) {
      const uint32_t n = uint32_t(std::min<size_t>(st.max_rows(), prompt.size() - at));
      at += n;
      run(c, prompt.data() + at - n, n, at == prompt.size(), false);
    }
  }
  while (both[0].picks.size() < ref.picks.size() || both[1].picks.size() < ref.picks.size())
    for (Conversation& c : both) {
      const std::vector<uint32_t> batch = c.batch;
      run(c, batch.data(), uint32_t(batch.size()), true, true);
    }
  bool ok = true;
  for (Conversation& c : both) {
    for (size_t i = 0; i < ref.picks.size(); ++i)
      ok = ok && c.picks[i].token == ref.picks[i].token && c.picks[i].digest == ref.picks[i].digest;
    c.stage.close(c.id);
  }
  std::printf("  two conversations in turn, K = 3: %s\n", ok ? "ok" : "DIFFERS");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::fprintf(stderr, "usage: ragon-glm53-draft-check CKPT_DIR LAST_LAYER TOKENS MAX_NEW [bf16|w8]\n");
    return 2;
  }
  const std::vector<uint32_t> prompt = ids(argv[3]);
  GenerateConfig g;
  g.max_new = uint32_t(std::stoul(argv[4]));
  const ragon::Glm53WeightFormat format =
      argc > 5 ? ragon::glm53_weight_format(argv[5]) : ragon::kGlm53DefaultWeights;
  std::printf("weights %s\n", ragon::glm53_weight_format_name(format));
  bool ok = true;
  for (int chunk : {64, 4}) {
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
    Glm53StageModel st(argv[1], 0, std::stoi(argv[2]), chunk, 4096, format, -1, {}, 3, false, 2);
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
    ok &= in_turn(st, prompt, ref);
  }
  std::printf("%s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
