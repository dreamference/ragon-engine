// Several questions at once on the GPU against each question alone, on tests/glm53/synth_ckpt.py's checkpoint made with
// --mtp: both stages of the pair in this process, joined by the stage link over loopback. Usage:
//   ragon-glm53-together-check CKPT_DIR LAST_LAYER CUT MAX_NEW [bf16|w8]
// (stage 0 holds layers 0..CUT, stage 1 the rest; the matrices' form, default the pair tool's)
// The synthetic draft layer's own drafts are all rejected, so with drafts on they are replaced by the single run's
// tokens, wrong at every third position: the rounds of one question keep and drop drafts between the others' runs.
// Pass, for two and for four at once, without drafts and with K = 3: every answer's tokens and picks (token, gap and
// logit digest) equal the single run's; one starts and ends while the first is written; one is cancelled and its
// place is taken by another; and stage 0 changes from one question to another at least once for every 4 runs.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "link/link.hpp"

using namespace ragon::advisor;
using ragon::link::Link;
using ragon::link::LinkConfig;
using ragon::link::Ms;

namespace {

// Both stages' model: counts stage 0's runs and changes, and replaces stage 1's drafts by the known text.
class Watched : public StageModel {
 public:
  explicit Watched(StageModel& s) : s_(s) {}
  std::vector<std::vector<uint32_t>> texts;  // prompt and answer of every question; set while no question runs
  std::atomic<uint32_t> runs{0}, turns{0};
  uint32_t row_bytes() const override { return s_.row_bytes(); }
  uint32_t max_rows() const override { return s_.max_rows(); }
  bool has_embed() const override { return s_.has_embed(); }
  bool has_head() const override { return s_.has_head(); }
  uint64_t max_context() const override { return s_.max_context(); }
  uint32_t vocab() const override { return s_.vocab(); }
  uint32_t max_draft() const override { return s_.max_draft(); }
  void open(uint32_t id) override { s_.open(id); }
  const char* close(uint32_t id) override {
    seen_.erase(id);
    return s_.close(id);
  }
  void settle() override { s_.settle(); }
  bool knows(uint32_t id) const override { return s_.knows(id); }
  uint64_t position(uint32_t id) const override { return s_.position(id); }
  void run_tokens(uint32_t id, const uint32_t* t, uint32_t n) override {
    ++runs;
    if (id != last_) ++turns;
    last_ = id;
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
  void draft(uint32_t id, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    s_.draft(id, rows, next, k, out);
    std::vector<uint32_t>& seen = seen_[id];  // seen[j]: the token at position j + 1
    seen.resize(start_);
    seen.insert(seen.end(), next, next + rows);
    if (k == 0) return;
    for (const auto& t : texts) {
      if (seen.size() >= t.size() || !std::equal(seen.begin(), seen.end(), t.begin() + 1)) continue;
      for (uint32_t i = 0; i < k; ++i) {
        const size_t at = seen.size() + 1 + i;
        if (at < t.size()) out[i] = at % 3 ? t[at] : (t[at] + 1) % s_.vocab();
      }
      return;
    }
  }

 private:
  StageModel& s_;
  uint32_t last_ = 0;
  uint64_t start_ = 0;
  std::map<uint32_t, std::vector<uint32_t>> seen_;
};

struct Question {
  std::vector<uint32_t> prompt;
  uint32_t max_new;
};

std::vector<uint32_t> prompt_of(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> p(n);
  for (uint32_t& t : p) t = 1 + rng() % 900;
  return p;
}

ragon::link::OwnKey key() {
  static std::mt19937_64 rng(76);
  ragon::link::Ed25519Key seed;
  for (auto& b : seed) b = uint8_t(rng());
  return ragon::link::key_from_seed(seed);
}

LinkConfig config(uint32_t stage, const ragon::link::OwnKey& own, const ragon::link::OwnKey& peer, uint16_t port, uint32_t row_bytes) {
  LinkConfig c;
  c.listen = stage == 1;
  c.host = "127.0.0.1";
  c.port = port;
  c.key = own;
  c.pinned = {peer.pub};
  c.me.build = c.me.manifest = "together-check";
  c.me.row_bytes = row_bytes;
  c.me.stage = stage;
  c.me.stages = 2;
  return c;
}

bool same(const Answer& a, const Answer& ref) {
  bool ok = a.end != Answer::End::kFailed && a.end == ref.end && a.tokens == ref.tokens && a.picks.size() == ref.picks.size();
  for (size_t i = 0; ok && i < a.picks.size(); ++i) {
    ok = a.picks[i].token == ref.picks[i].token && a.picks[i].digest == ref.picks[i].digest &&
         std::memcmp(&a.picks[i].gap, &ref.picks[i].gap, 4) == 0;
  }
  return ok;
}

bool failed = false;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  failed |= !ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::fprintf(stderr, "usage: ragon-glm53-together-check CKPT_DIR LAST_LAYER CUT MAX_NEW [bf16|w8]\n");
    return 2;
  }
  const int last = std::stoi(argv[2]), cut = std::stoi(argv[3]);
  const uint32_t n = uint32_t(std::stoul(argv[4]));
  const auto format = argc > 5 ? ragon::glm53_weight_format(argv[5]) : ragon::kGlm53DefaultWeights;
  constexpr int kChunk = 64, kDrafts = 3, kMost = 4;
  Glm53StageModel front(argv[1], 0, cut, kChunk, 4096, format, 0, {}, kDrafts, false, kMost);
  Glm53StageModel back(argv[1], cut + 1, last, kChunk, 4096, format, 1, {}, kDrafts, false, kMost);
  Watched st0(front), st1(back);
  const auto k0 = key(), k1 = key();
  Link listen(config(1, k1, k0, 0, back.row_bytes()));
  StageServer server(st1, listen);
  std::thread serving([&] { server.run(); });
  Link dial(config(0, k0, k1, listen.port(), front.row_bytes()));
  expect(dial.wait_up(Ms(5000)), "the pair is up");

  // A long answer, a long prompt, a short question, one in between, and one that is cancelled in the middle.
  const std::vector<Question> qs{{prompt_of(9, 1), 4 * n}, {prompt_of(700, 2), n}, {prompt_of(3, 3), 5}, {prompt_of(90, 4), 2 * n},
                                 {prompt_of(20, 5), 8 * n}};
  const auto ask = [&](Driver& d, const Question& q, uint32_t k, const std::atomic<bool>* cancel = nullptr) {
    return std::async(std::launch::async, [&d, &q, k, cancel] {
      GenerateConfig g;
      g.max_new = q.max_new;
      g.draft = k;
      g.cancel = cancel;
      return d.generate(q.prompt, g);
    });
  };
  const auto until_run = [&](uint32_t more) {
    const uint32_t from = st0.runs;
    while (st0.runs < from + more) std::this_thread::sleep_for(Ms(1));
  };
  for (const uint32_t k : {0u, uint32_t(kDrafts)}) {
    const std::string with = k ? ", drafts: " : ": ";
    std::vector<Answer> alone;
    {
      Driver one(st0, &dial);
      for (const Question& q : qs) alone.push_back(ask(one, q, k).get());
      if (k) expect(alone[0].accepted > 0 && alone[0].accepted < alone[0].drafted, "drafts are kept and dropped");
    }
    if (k == 0) {
      for (size_t i = 0; i < qs.size(); ++i) {
        st1.texts.push_back(qs[i].prompt);
        st1.texts[i].insert(st1.texts[i].end(), alone[i].tokens.begin(), alone[i].tokens.end());
      }
    }
    for (const uint32_t places : {2u, 4u}) {
      const std::string name = std::to_string(places) + " at once" + with;
      Driver d(st0, &dial, nullptr, [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); }, places);
      const uint32_t runs = st0.runs, turns = st0.turns;
      std::vector<std::future<Answer>> f;
      for (uint32_t i = 0; i < places; ++i) f.push_back(ask(d, qs[i], k));
      for (uint32_t i = 0; i < places; ++i) expect(same(f[i].get(), alone[i]), name + "answer " + std::to_string(i) + " as alone");
      expect((st0.turns - turns) * 4 >= st0.runs - runs, name + std::to_string(st0.turns - turns) + " turns in " + std::to_string(st0.runs - runs) + " runs");
    }
    Driver d(st0, &dial, nullptr, [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); }, 2);
    auto longest = ask(d, qs[0], k);
    until_run(8);
    expect(same(ask(d, qs[2], k).get(), alone[2]) && longest.wait_for(Ms(0)) == std::future_status::timeout,
           "one starts and ends in the middle" + with + "as alone");
    std::atomic<bool> cancel{false};
    auto gone = ask(d, qs[4], k, &cancel);
    until_run(12);
    auto next = ask(d, qs[3], k);
    cancel = true;
    const Answer c = gone.get();
    expect(c.code == ragon::link::Code::kCancelled && c.tokens.size() < alone[4].tokens.size() &&
               std::equal(c.tokens.begin(), c.tokens.end(), alone[4].tokens.begin()),
           "one is cancelled" + with + "right until then (" + std::to_string(c.tokens.size()) + " tokens)");
    expect(same(next.get(), alone[3]) && same(longest.get(), alone[0]), "one is cancelled" + with + "the others as alone");
  }
  server.stop();
  serving.join();
  std::printf("%s\n", failed ? "FAILED" : "ok");
  return failed ? 1 : 0;
}
