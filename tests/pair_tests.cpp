// The advisor pair's greedy loop and stage server (src/advisor/pair.hpp) without weights or a GPU: the stand-in
// stage's integer arithmetic (link/standin.hpp) behind StageModel, over a real encrypted link on loopback. Every run
// must give the tokens standin::reference() computes in one process position by position.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <functional>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <map>
#include <mutex>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using namespace ragon::advisor;
using standin::History;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

OwnKey key() {
  static std::mt19937_64 rng(20261218);
  Ed25519Key seed;
  for (auto& b : seed) b = uint8_t(rng());
  return key_from_seed(seed);
}

const standin::Model kModel{256, 2, 50};  // 64 floats a row, two stages, a vocabulary of 50

// Stages [first, last] of the stand-in model as one StageModel; `skip_first` drops the first stage's arithmetic
// (a stage that skipped a layer must change the tokens).
// A draft model for the stand-in: from `seen` (seen[j] is the token at position j + 1 of the conversation) drafts k
// tokens after seen.back() into out.
using Drafter = std::function<void(const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out)>;

class Standin final : public StageModel {
 public:
  Standin(uint32_t first, uint32_t last, uint32_t max_rows, bool skip_first = false, std::chrono::microseconds per_run = {},
          Drafter drafter = {})
      : first_(first), last_(last), max_rows_(max_rows), skip_first_(skip_first), per_run_(per_run),
        drafter_(std::move(drafter)), rows_(size_t(max_rows) * kModel.floats()) {}
  uint32_t row_bytes() const override { return kModel.row_bytes; }
  uint32_t max_rows() const override { return max_rows_; }
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ + 1 == kModel.stages; }
  void open(uint32_t s) override {
    hist_[s] = std::vector<History>(last_ - first_ + 1);
    open_ = int(hist_.size());
  }
  void close(uint32_t s) override {
    hist_.erase(s);
    seen_.erase(s);
    open_ = int(hist_.size());
  }
  int open_count() const { return open_; }  // readable from another thread
  // Called at the end of every run on the thread that runs it (stage 1: the server's); set before that thread starts.
  void set_on_run(std::function<void()> f) { on_run_ = std::move(f); }
  bool knows(uint32_t s) const override { return hist_.count(s) != 0; }
  uint64_t position(uint32_t s) const override { return hist_.at(s)[0].end(); }
  // As the GPU stage: a run past the context throws length_error, and so does a draft step past it (the draft
  // model's steps after the rows sit at the positions that follow them).
  uint64_t max_context() const override { return max_context_; }
  void set_max_context(uint64_t n) { max_context_ = n; }  // before the conversations start
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    for (uint32_t i = 0; i < n; ++i) kModel.embed(tokens[i], rows_.data() + size_t(i) * kModel.floats());
    apply(s, n);
  }
  void run_rows(uint32_t s, const uint8_t* rows, uint32_t n) override {
    std::memcpy(rows_.data(), rows, size_t(n) * kModel.row_bytes);
    apply(s, n);
  }
  void read_rows(uint8_t* rows) override { std::memcpy(rows, rows_.data(), size_t(n_) * kModel.row_bytes); }
  std::vector<Pick> picks(uint32_t n) override {
    if (n == 0 || n > n_) throw std::logic_error("picks of rows the last run did not have");
    std::vector<Pick> p;
    for (uint32_t r = n_ - n; r < n_; ++r) {
      const float* row = rows_.data() + size_t(r) * kModel.floats();
      p.push_back({kModel.sample(row), 0.f, fnv1a(row, kModel.row_bytes)});
    }
    return p;
  }
  void rewind(uint32_t s, uint64_t pos) override {
    std::vector<History>& h = hist_.at(s);
    const uint64_t end = h[0].end();
    if (pos <= end - n_ || pos > end) throw std::logic_error("rewind outside the last run");
    for (History& hs : h) hs.rewind(pos);
    n_ -= uint32_t(end - pos);
    rewinds_++;
  }
  void draft(uint32_t s, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    if (!drafter_) throw std::logic_error("no draft model");
    if (rows == 0 || rows > n_) throw std::logic_error("draft over rows the last run did not have");
    std::vector<uint32_t>& seen = seen_[s];
    seen.resize(hist_.at(s)[0].end() - n_);  // the draft model's own state drops what follows the run's start
    seen.insert(seen.end(), next, next + rows);
    if (k > 1 && seen.size() + k - 1 > max_context_) throw std::length_error("a draft step past the context");
    if (k) drafter_(seen, k, out);
  }
  int rewinds() const { return rewinds_; }

 private:
  void apply(uint32_t s, uint32_t n) {
    if (n > max_rows_) throw std::invalid_argument("more rows than a run takes");
    std::vector<History>& h = hist_.at(s);
    const uint64_t pos = h[0].end();
    if (pos + n > max_context_) throw std::length_error("context of " + std::to_string(max_context_) + " exceeded");
    for (uint32_t st = first_; st <= last_; ++st) {
      History& hs = h[st - first_];
      if (st == first_ && skip_first_) {
        for (uint32_t r = 0; r < n; ++r) hs.prefix.push_back(hs.prefix.back());
        continue;
      }
      standin::apply_stage(kModel, st, hs, pos, rows_.data(), n);
    }
    n_ = n;
    if (per_run_.count()) std::this_thread::sleep_for(per_run_);
    if (on_run_) on_run_();
  }
  uint32_t first_, last_, max_rows_;
  bool skip_first_;
  std::chrono::microseconds per_run_;
  Drafter drafter_;
  std::function<void()> on_run_;
  std::map<uint32_t, std::vector<uint32_t>> seen_;
  std::atomic<int> rewinds_{0};
  std::vector<float> rows_;
  uint32_t n_ = 0;
  std::map<uint32_t, std::vector<History>> hist_;
  std::atomic<int> open_{0};
  uint64_t max_context_ = uint64_t(1) << 40;
};

LinkConfig config(uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port) {
  LinkConfig c;
  c.listen = listen;
  c.host = "127.0.0.1";
  c.port = port;
  c.key = own;
  c.pinned = {peer.pub};
  c.me.build = "pair-test";
  c.me.manifest = "standin";
  c.me.row_bytes = kModel.row_bytes;
  c.me.stage = stage;
  c.me.stages = 2;
  c.ping_every = Ms(100);
  c.dead_after = Ms(600);
  c.reconnect_min = Ms(20);
  c.reconnect_max = Ms(200);
  return c;
}

// Stage 1 on its own thread behind a listening link; destroyed = killed. `on_run` runs on the server's thread after
// each of the model's runs (installed before the thread starts).
struct Stage1 {
  std::unique_ptr<Link> link;
  Standin model;
  std::unique_ptr<StageServer> server;
  std::thread thread;
  Stage1(const OwnKey& k1, const OwnKey& k0, uint16_t port, uint32_t chunk, bool skip_first = false,
         std::chrono::microseconds per_run = {}, Drafter drafter = {},
         std::function<void(const StageServer&)> on_run = {})
      : link(std::make_unique<Link>(config(1, true, k1, k0, port))),
        model(1, 1, chunk, skip_first, per_run, std::move(drafter)) {
    server = std::make_unique<StageServer>(model, *link);
    if (on_run) model.set_on_run([this, on_run] { on_run(*server); });
    thread = std::thread([this] { server->run(); });
  }
  ~Stage1() {
    server->stop();
    thread.join();
    link->stop();
  }
};

std::vector<uint32_t> prompt_of(size_t n, uint32_t seed) {
  std::vector<uint32_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = (seed * 31 + uint32_t(i) * 17) % 50;
  return p;
}

GenerateConfig gen(uint32_t max_new, std::vector<uint32_t> stop = {}) {
  GenerateConfig g;
  g.max_new = max_new;
  g.stop = std::move(stop);
  g.chunk_deadline = Ms(5000);
  g.decode_deadline = Ms(5000);
  return g;
}

// One process with both stages: the reference's tokens, whatever the chunking.
void test_single() {
  for (uint32_t chunk : {1u, 3u, 64u}) {
    Standin whole(0, 1, chunk);
    Driver d(whole, nullptr);
    for (size_t n : {1, 7, 10}) {
      const auto p = prompt_of(n, uint32_t(n));
      const Answer a = d.generate(p, gen(40));
      expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, p, 40) && a.picks.size() == 40,
             "single process, chunk " + std::to_string(chunk) + ", prompt " + std::to_string(n) + ": the reference");
      expect(whole.open_count() == 0, "single process: the conversation's state is freed");
    }
  }
}

// Two stages over the link equal one process, token and digest; a stop token ends the answer and is kept.
void test_pair() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 3);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "pair: the link comes up");
  Standin st0(0, 0, 3), whole(0, 1, 3);
  Driver pair(st0, &l0), one(whole, nullptr);
  for (size_t n : {1, 3, 10}) {
    const auto p = prompt_of(n, uint32_t(n) + 5);
    const Answer a = pair.generate(p, gen(30)), b = one.generate(p, gen(30));
    bool digests = a.picks.size() == b.picks.size();
    for (size_t i = 0; digests && i < a.picks.size(); ++i) digests = a.picks[i].digest == b.picks[i].digest;
    expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, p, 30) && digests,
           "pair, prompt " + std::to_string(n) + " (" + std::to_string((n + 2) / 3) +
               " chunks): the reference's tokens and the single process's digests");
  }
  const auto p = prompt_of(9, 2);
  const auto ref = standin::reference(kModel, p, 30);
  const uint32_t stop = ref[6];
  const size_t first = size_t(std::find(ref.begin(), ref.end(), stop) - ref.begin());
  const Answer a = pair.generate(p, gen(30, {49 == stop ? 48u : 49u, stop}));
  expect(a.end == Answer::End::kStop && a.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + first + 1),
         "pair: the first stop token ends the answer and is kept (" + std::to_string(a.tokens.size()) + " tokens)");
  const Answer m = pair.generate(prompt_of(4, 1), gen(1));
  expect(m.end == Answer::End::kMaxNew && m.tokens.size() == 1, "pair: max_new 1 is the prompt's pick only");
  // Stage 1 frees on the CLOSE frame, which may still be on its way.
  for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
  expect(st0.open_count() == 0 && s1.model.open_count() == 0, "pair: both stages free a finished conversation");
}

// The forced-prefix probe: forced tokens replace the picks as decode steps, their picks are still recorded, and the
// step after them is the model's choice after prompt + prefix; pair and single process agree bit for bit.
void test_forced() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 3);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "forced: the link comes up");
  Standin st0(0, 0, 3), whole(0, 1, 3);
  Driver pair(st0, &l0), one(whole, nullptr);
  const auto p = prompt_of(7, 3);
  const Answer free = one.generate(p, gen(20));
  auto same_picks = [](const std::vector<Pick>& a, const std::vector<Pick>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
      if (a[i].token != b[i].token || a[i].gap != b[i].gap || a[i].digest != b[i].digest) return false;
    return true;
  };
  for (Driver* d : {&one, &pair}) {
    const std::string who = d == &one ? "single process" : "pair";
    GenerateConfig g = gen(13);
    g.forced.assign(free.tokens.begin(), free.tokens.begin() + 12);
    const Answer own = d->generate(p, g);
    expect(own.end == Answer::End::kMaxNew && own.tokens == std::vector<uint32_t>(free.tokens.begin(), free.tokens.begin() + 13) &&
               same_picks(own.picks, free.picks, 13),
           "forced, " + who + ": its own free run's prefix gives the free run's tokens, gaps and digests");
    // Another token at position 3: every later pick is the model's choice after prompt + the forced tokens before it.
    GenerateConfig h = gen(6);
    h.forced.assign(free.tokens.begin(), free.tokens.begin() + 5);
    h.forced[3] = (h.forced[3] + 1) % 50;
    h.stop = {h.forced[1], h.forced[4]};  // a stop id among the forced tokens does not end the answer
    const Answer alt = d->generate(p, h);
    bool picks = alt.picks.size() == 6;
    for (size_t i = 0; picks && i < 6; ++i) {
      std::vector<uint32_t> hist = p;
      hist.insert(hist.end(), h.forced.begin(), h.forced.begin() + i);
      picks = alt.picks[i].token == standin::reference(kModel, hist, 1)[0];
    }
    expect(alt.tokens.size() == 6 && std::equal(h.forced.begin(), h.forced.end(), alt.tokens.begin()) &&
               alt.tokens[5] == alt.picks[5].token && picks,
           "forced, " + who + ": an altered prefix runs to its end and each pick is the reference's after it");
    if (d == &pair) {
      const Answer alone = one.generate(p, h);
      expect(same_picks(alt.picks, alone.picks, 6), "forced: the pair's picks equal the single process's bit for bit");
    }
    // An empty prefix (an item that diverges at the answer's first token) is one free step: the free run's first pick.
    GenerateConfig e = gen(1);
    e.forced.clear();
    const Answer first = d->generate(p, e);
    expect(first.end != Answer::End::kFailed && first.tokens == std::vector<uint32_t>{free.tokens[0]} &&
               first.picks.size() == 1 && same_picks(first.picks, free.picks, 1),
           "forced, " + who + ": an empty prefix gives the free run's first pick, its gap and digest");
  }
}

// --force's file: the jobs it names, each with its prefix and max_new = prefix + 1 (an empty prefix: one free step);
// a bad line is refused; a probe line carries "forced" and "picks" whatever its prefix length, a free run's neither.
void test_forced_jobs() {
  const std::vector<PairJob> jobs = {{"p1", "low", {1, 2}, 2048, "", {}}, {"p1", "high", {1, 3}, 4096, "", {}},
                                     {"p2", "low", {4}, 2048, "", {}}};
  std::istringstream f("{\"prompt_id\": \"p2\", \"effort\": \"low\", \"prefix\": [9, 8, 7]}\n\n"
                       "{\"prompt_id\": \"p1\", \"effort\": \"high\", \"prefix\": [5]}\n"
                       "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": []}\n");
  const auto got = forced_jobs(jobs, f);
  expect(got.size() == 3 && got[1].id == "p1" && got[1].effort == "high" && got[1].forced == std::vector<uint32_t>{5} &&
             got[1].max_new == 2 && got[1].tokens == jobs[1].tokens && got[2].id == "p2" &&
             got[2].forced == std::vector<uint32_t>{9, 8, 7} && got[2].max_new == 4,
         "forced jobs: the named jobs in prompt order, each with its prefix and max_new = prefix + 1");
  expect(got.size() == 3 && got[0].id == "p1" && got[0].effort == "low" && got[0].forced &&
             got[0].forced->empty() && got[0].max_new == 1 && got[0].tokens == jobs[0].tokens,
         "forced jobs: an empty prefix is kept as one free step (max_new 1)");
  if (got.size() == 3) {
    nlohmann::ordered_json at0, free_line;
    add_probe_fields(at0, got[0], {42});
    add_probe_fields(free_line, jobs[0], {42});
    expect(at0.contains("forced") && at0["forced"] == 0 && at0["picks"] == nlohmann::ordered_json::array({42}),
           "forced jobs: an empty prefix's line carries forced 0 and its one pick");
    expect(!free_line.contains("forced") && !free_line.contains("picks"), "forced jobs: a free run's line has neither");
  }
  for (const char* bad : {"{\"prompt_id\": \"p3\", \"effort\": \"low\", \"prefix\": [1]}",
                          "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": [1]}\n"
                          "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": [2]}"}) {
    std::istringstream b(bad);
    bool refused = false;
    try {
      forced_jobs(jobs, b);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    expect(refused, std::string("forced jobs: refused: ") + bad);
  }
}

// A stage 1 that skips its first layer gives other tokens; rows at a wrong position end the conversation with ERROR.
void test_wrong() {
  const OwnKey k0 = key(), k1 = key();
  {
    Stage1 s1(k1, k0, 0, 4, true);
    Link l0(config(0, false, k0, k1, s1.link->port()));
    l0.wait_up(Ms(3000));
    Standin st0(0, 0, 4);
    Driver d(st0, &l0);
    const auto p = prompt_of(8, 3);
    expect(d.generate(p, gen(20)).tokens != standin::reference(kModel, p, 20), "mutation: a skipped layer is seen");
  }
  Stage1 s1(k1, k0, 0, 4);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  const uint32_t e = l0.epoch();
  Header open;
  open.kind = Kind::Open;
  open.session = 7;
  l0.send(e, open, {}, Ms(1000));
  Header rows;
  rows.kind = Kind::Rows;
  rows.session = 7;
  rows.rows = 1;
  rows.flags = flag::kFinal;
  rows.step = 0;
  l0.send(e, rows, std::vector<uint8_t>(kModel.row_bytes), Ms(1000));
  Event ev;
  bool token = false;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage) { token = ev.msg.h.kind == Kind::Token; break; }
  }
  // A conversation opened at position 5 (the link allows it) that this stage holds at 0.
  open.session = 8;
  open.step = 5;
  l0.send(e, open, {}, Ms(1000));
  rows.session = 8;
  rows.step = 5;
  l0.send(e, rows, std::vector<uint8_t>(kModel.row_bytes), Ms(1000));
  bool error = false;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage) { error = ev.msg.h.kind == Kind::Error && ev.msg.h.session == 8; break; }
  }
  expect(token && error && s1.model.open_count() == 1 && l0.epoch() == e,
         "a chunk at a position the stage does not hold: ERROR, that conversation dropped, the link stays");
}

// Stage 1 killed mid-answer: that answer fails at once with advisor_peer_lost; the next runs once stage 1 is back.
void test_kill() {
  const OwnKey k0 = key(), k1 = key();
  auto s1 = std::make_unique<Stage1>(k1, k0, 0, 4);
  const uint16_t port = s1->link->port();
  Link l0(config(0, false, k0, k1, port));
  l0.wait_up(Ms(3000));
  Standin st0(0, 0, 4, false, std::chrono::microseconds(1000));
  Driver d(st0, &l0);
  std::thread killer([&] {
    std::this_thread::sleep_for(Ms(300));
    s1.reset();
  });
  const auto t0 = std::chrono::steady_clock::now();
  const Answer a = d.generate(prompt_of(6, 4), gen(1000000));
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  killer.join();
  expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost && !a.tokens.empty() && ms < 3000,
         "kill: the answer fails with " + std::string(code_name(a.code)) + " after " + std::to_string(a.tokens.size()) +
             " tokens, " + std::to_string(int(ms - 300)) + " ms after the kill");
  expect(st0.open_count() == 0, "kill: stage 0 frees the failed conversation");
  const Answer down = d.generate(prompt_of(6, 4), gen(5));
  expect(down.end == Answer::End::kFailed && down.code == Code::kPeerLost, "kill: while down, an answer fails at once");
  s1 = std::make_unique<Stage1>(k1, k0, port, 4);
  expect(l0.wait_up(Ms(5000)), "kill: the link comes back by itself");
  const auto p = prompt_of(6, 4);
  const Answer b = d.generate(p, gen(25));
  expect(b.end == Answer::End::kMaxNew && b.tokens == standin::reference(kModel, p, 25),
         "kill: the next answer runs and equals the reference");
}

void test_picks_payload() {
  const std::vector<Pick> p{{154820, 1.5f, 0x0123456789abcdefull}, {7, 0.f, 1}};
  std::vector<Pick> q;
  const auto bytes = encode_picks(p);
  expect(bytes.size() == 2 * ragon::link::kPickBytes && decode_picks(bytes, 2, &q) && q[0].token == 154820 && q[0].gap == 1.5f &&
             q[0].digest == 0x0123456789abcdefull && q[1].token == 7 && !decode_picks(bytes, 3, &q),
         "TOKEN payload: 16 bytes per pick, the row count checked");
}

// The greedy pick: the first of equal maxima and its gap; any non-finite logit anywhere in the row fails the pick.
void test_pick() {
  const std::vector<float> row{1.f, 3.f, 3.f, 2.5f};
  const Pick p = pick_of(row.data(), row.size());
  expect(p.token == 1 && p.gap == 0.f && p.digest == fnv1a(row.data(), 16), "pick: the first of equal maxima, gap 0");
  const std::vector<float> lead{0.f, -1.f, 2.f};
  expect(pick_of(lead.data(), 3).token == 2 && pick_of(lead.data(), 3).gap == 2.f, "pick: the top-2 gap");
  for (float bad : {std::nanf(""), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
    for (size_t at : {0, 2, 3}) {
      std::vector<float> l{1.f, 5.f, 2.f, 0.f};
      l[at] = bad;
      bool threw = false;
      try {
        pick_of(l.data(), l.size());
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect(threw, "pick: " + std::to_string(bad) + " at " + std::to_string(at) + " fails the pick");
    }
  }
}

bool refused(const std::function<void()>& f, const std::string& word) {
  try {
    f();
  } catch (const RunMismatch& e) {
    return std::string(e.what()).find(word) != std::string::npos;
  }
  return false;
}

// The pair tool's run record: renders judged against the reference hash; resume only into the same run identity.
void test_run_record() {
  expect(ids_sha256({1, 2, 154820}) == "710d038521d72e31297720d0ff460970bc2da3f39fe8fe4a3da2a19ecc98173e",
         "run record: ids_sha256 is the sha256 of json.dumps(ids)");
  const PairJob a{"p1", "low", {1, 2, 154820}, 2048, ids_sha256({1, 2, 154820})};
  PairJob b{"p2", "high", {7, 8}, 4096, ids_sha256({7, 9})}, c{"p3", "low", {5}, 2048, ""};
  const auto bad = render_mismatches({a, b, c});
  expect(bad == std::vector<std::string>{"p2 high"}, "run record: a render that differs from its hash is named");

  nlohmann::ordered_json run;
  run["build"] = "aa";
  run["ckpt"] = {{"revision", "r1"}, {"digest", "0011"}};
  run["cut"] = 24;
  run["layers"] = 46;
  run["stop"] = {154820, 154827};
  run["max_chunk"] = 512;
  auto line = [&](const PairJob& j, const nlohmann::ordered_json& r) {
    nlohmann::ordered_json o;
    o["prompt_id"] = j.id;
    o["effort"] = j.effort;
    o["run"] = r;
    o["prompt_sha256"] = ids_sha256(j.tokens);
    o["max_new"] = j.max_new;
    o["ids"] = {3, 154820};
    return o.dump() + "\n";
  };
  std::istringstream same(line(a, run));
  const AnsweredMap done = read_answered(same, run);
  expect(done.size() == 1 && already_answered(done, a) && !already_answered(done, c),
         "run record: an answer of the same run is kept, others run");
  for (const char* key : {"build", "cut", "stop", "max_chunk"}) {
    nlohmann::ordered_json other = run;
    other[key] = 1;
    expect(refused([&] { std::istringstream in(line(a, other)); read_answered(in, run); }, key),
           std::string("run record: another ") + key + " is refused");
  }
  nlohmann::ordered_json rev = run;
  rev["ckpt"]["revision"] = "r2";
  expect(refused([&] { std::istringstream in(line(a, rev)); read_answered(in, run); }, "ckpt"),
         "run record: another checkpoint revision is refused");
  nlohmann::ordered_json old = nlohmann::ordered_json::parse(line(a, run));
  old.erase("run");
  expect(refused([&] { std::istringstream in(old.dump()); read_answered(in, run); }, "no run identity"),
         "run record: a line from before the record is refused");
  PairJob more = a;
  more.max_new = 4096;
  expect(refused([&] { already_answered(done, more); }, "max_new"), "run record: another max_new is refused");
  PairJob other_prompt = a;
  other_prompt.tokens = {1, 2, 154827};
  expect(refused([&] { already_answered(done, other_prompt); }, "prompt ids"),
         "run record: another render of the same prompt is refused");

  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("pair-tests-ckpt-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  auto write = [&](const fs::path& f, const std::string& text) { std::ofstream(f, std::ios::binary) << text; };
  write(dir / "config.json", "{\"num_hidden_layers\": 46}");
  write(dir / "model-00001-of-00002.safetensors", "12345678");
  write(dir / "model-00002-of-00002.safetensors", "1234");
  const auto c1 = checkpoint_identity(dir.string());
  const auto c1_slash = checkpoint_identity(dir.string() + "/");
  write(dir / "model-00002-of-00002.safetensors", "12345");
  const auto c2 = checkpoint_identity(dir.string());
  write(dir.string() + ".revision", "1d00738646cbb0c6d0a9eb403dac5f366f1473a7\n");
  const auto c3 = checkpoint_identity(dir.string());
  write(dir / "config.json", "{\"num_hidden_layers\": 47}");
  const auto c4 = checkpoint_identity(dir.string());
  expect(c1 == c1_slash && c1["revision"] == "" && c1 != c2 && c2["digest"] == c3["digest"] &&
             c3["revision"] == "1d00738646cbb0c6d0a9eb403dac5f366f1473a7" && c3["digest"] != c4["digest"],
         "run record: the checkpoint identity follows a weight file's size, the config and the revision file");
  fs::remove_all(dir);
  fs::remove(dir.string() + ".revision");
}

// Stage 1 holds at most kMaxSessions conversations per connection: one more OPEN is answered by ERROR oom.
void test_session_cap() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 4);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  const uint32_t e = l0.epoch();
  Header open;
  open.kind = Kind::Open;
  const uint32_t cap = uint32_t(StageServer::kMaxSessions);
  for (uint32_t id = 1; id <= cap + 1; ++id) {
    open.session = id;
    l0.send(e, open, {}, Ms(1000));
  }
  Event ev;
  uint32_t err_session = 0, err_code = 0;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage && ev.msg.h.kind == Kind::Error) {
      err_session = ev.msg.h.session;
      if (ev.msg.payload.size() >= 4) std::memcpy(&err_code, ev.msg.payload.data(), 4);
      break;
    }
  }
  expect(err_session == cap + 1 && Code(err_code) == Code::kOom && s1.model.open_count() == int(cap),
         "cap: OPEN number " + std::to_string(cap + 1) + " on one connection gets ERROR " +
             code_name(Code(err_code)) + ", " + std::to_string(s1.model.open_count()) + " stay open");
  Header close;
  close.kind = Kind::Close;
  close.session = 1;
  l0.send(e, close, {}, Ms(1000));
  open.session = cap + 2;
  l0.send(e, open, {}, Ms(1000));
  std::string error;
  while (l0.next(&ev, Ms(500))) {
    if (ev.type == Event::Type::kMessage && ev.msg.h.kind == Kind::Error) {
      error += " ERROR on " + std::to_string(ev.msg.h.session);
    } else if (ev.type != Event::Type::kMessage) {
      error += " link event " + std::to_string(int(ev.type));
    }
  }
  expect(error.empty() && s1.model.open_count() == int(cap) && l0.epoch() == e,
         "cap: a CLOSE frees a place for the next OPEN (" + std::to_string(s1.model.open_count()) +
             " open" + error + ")");
}

// Answers that fail while the link stays up (stage 1 too slow for the deadline) release stage 1's conversation:
// more failures than the cap on one connection, then an answer that runs and equals the reference.
void test_release() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 4, false, std::chrono::microseconds(30000));
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  Standin st0(0, 0, 4);
  Driver d(st0, &l0);
  const auto p = prompt_of(6, 9);
  int failed = 0;
  const int n = int(StageServer::kMaxSessions) * 2 + 1;
  for (int i = 0; i < n; ++i) {
    GenerateConfig g = gen(5);
    g.chunk_deadline = Ms(5);
    failed += d.generate(p, g).end == Answer::End::kFailed;
  }
  const Answer b = d.generate(p, gen(5));
  for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
  expect(failed == n && b.end == Answer::End::kMaxNew && b.tokens == standin::reference(kModel, p, 5) &&
             s1.model.open_count() == 0,
         "release: " + std::to_string(failed) + " timed-out answers free stage 1's conversations; the next runs");
}


// Draft models for the speculation tests. `truth` is prompt + the reference's answer: seen[j] is truth[j + 1].
Drafter oracle(std::vector<uint32_t> truth) {
  return [truth](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    for (uint32_t i = 0; i < k; ++i) {
      const size_t at = seen.size() + 1 + i;
      out[i] = at < truth.size() ? truth[at] : 0;
    }
  };
}
Drafter never(std::vector<uint32_t> truth) {
  const Drafter right = oracle(std::move(truth));
  return [right](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    right(seen, k, out);
    for (uint32_t i = 0; i < k; ++i) out[i] = (out[i] + 1) % kModel.vocab;
  };
}
// Right except at positions divisible by 3: batches end at every kind of cut.
Drafter mixed(std::vector<uint32_t> truth) {
  const Drafter right = oracle(std::move(truth));
  return [right](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    right(seen, k, out);
    for (uint32_t i = 0; i < k; ++i) {
      if ((seen.size() + 1 + i) % 3 == 0) out[i] = (out[i] + 1) % kModel.vocab;
    }
  };
}

bool same_digests(const Answer& a, const Answer& b) {
  if (a.picks.size() != b.picks.size()) return false;
  for (size_t i = 0; i < a.picks.size(); ++i) {
    if (a.picks[i].digest != b.picks[i].digest || a.picks[i].token != b.picks[i].token) return false;
  }
  return true;
}

GenerateConfig drafted(uint32_t max_new, uint32_t k, std::vector<uint32_t> stop = {}) {
  GenerateConfig g = gen(max_new, std::move(stop));
  g.draft = k;
  return g;
}

// The acceptance rule: draft i is kept while it equals pick i; the last pick is never compared.
void test_kept() {
  auto picks = [](std::vector<uint32_t> t) {
    std::vector<Pick> p;
    for (uint32_t x : t) p.push_back({x, 0.f, 0});
    return p;
  };
  expect(kept_drafts(picks({5, 6, 7, 8}), {5, 6, 7}) == 3, "kept: every draft equal to the pick before it is kept");
  expect(kept_drafts(picks({5, 6, 7, 8}), {5, 9, 7}) == 1, "kept: the first mismatch ends the batch (a later match does not count)");
  expect(kept_drafts(picks({5, 6, 7, 8}), {4, 6, 7}) == 0, "kept: a wrong first draft keeps none");
  expect(kept_drafts(picks({5}), {}) == 0, "kept: no drafts, nothing kept");
  std::vector<uint32_t> prompt{3, 1, 4, 1, 5};
  DraftState st;
  expect(parse_open(open_payload(prompt, 0, 4096), &st) && st.k == 0 &&
             open_payload(prompt, 0, 4096) == std::vector<uint8_t>({'{', '"', 'p', 'r', 'o', 'm', 'p', 't', '_', 't', 'o', 'k',
                                                              'e', 'n', 's', '"', ':', '5', '}'}),
         "open: without drafts the payload is unchanged");
  expect(parse_open(open_payload(prompt, 3, 4096), &st) && st.k == 3 && st.prompt == prompt && st.context == 4096,
         "open: with drafts the head stage gets k, the driver's context and the prompt's ids");
  expect(parse_open(open_payload(prompt, 3, uint64_t(1) << 40), &st) && st.context == 999999999,
         "open: a context past 9 digits is sent as 999,999,999");
  auto bad = open_payload(prompt, 3, 4096);
  bad.pop_back();
  expect(!parse_open(bad, &st), "open: a short id list is refused");
  auto refused = [&](const std::string& json, size_t ids) {
    std::vector<uint8_t> p(json.begin(), json.end());
    p.resize(p.size() + ids * 4);
    try {
      return !parse_open(p, &st);
    } catch (const std::exception&) {
      return false;  // a throw escapes the server's OPEN handling
    }
  };
  expect(refused("{\"prompt_tokens\":5,\"draft\":x}", 0), "open: a draft field that is not a number is refused");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3x}\n", 5), "open: a numeric prefix is refused");
  expect(refused("{\"prompt_tokens\":5x,\"draft\":3}\n", 5), "open: a prompt count with a suffix is refused");
  expect(refused("{\"prompt_tokens\":4611686018427387909,\"draft\":3}\n", 5),
         "open: a count past the bytes received is refused before anything is allocated");
  expect(refused("{\"draft\":3}\n", 0), "open: drafts without a prompt count are refused");
  expect(parse_open(open_payload(prompt, 0, 4096), &st) && st.k == 0 &&
             !refused("{\"prompt_tokens\":5,\"draft\":0}", 0),
         "open: \"draft\":0 and no draft field are both k = 0 (an OPEN of a build before drafts)");
  // The header is a JSON object read by its grammar: whitespace where JSON allows it, the fields at its top level.
  auto opened = [&](const std::string& json, size_t ids) {
    std::vector<uint8_t> p(json.begin(), json.end());
    for (size_t i = 0; i < ids; ++i) p.insert(p.end(), {uint8_t(i), 0, 0, 0});
    try {
      return parse_open(p, &st);
    } catch (const std::exception&) {
      return false;
    }
  };
  expect(opened("{ \"prompt_tokens\" : 5 ,\t\"draft\" :3, \"context\"\r\n: 100 }\n", 5) && st.k == 3 &&
             st.context == 100 && st.prompt.size() == 5 && st.prompt[4] == 4,
         "open: whitespace before and after a colon and a value is read as JSON reads it (k " + std::to_string(st.k) +
             ")");
  expect(opened("{\"prompt_tokens\":5 ,\"draft\":3 ,\"context\":100 }\n", 5) && st.k == 3,
         "open: whitespace after a value is accepted");
  expect(refused("{\"prompt_tokens\":5,\"draft\":0,\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"draft\":0,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n", 5),
         "open: a field given twice is refused");
  expect(opened("{\"prompt_tokens\":5,\"sampling\":{\"draft\":3,\"context\":100}}", 0) && st.k == 0,
         "open: a nested draft field is not the OPEN's (k 0)");
  expect(opened("{\"note\":\"\\\"draft\\\":3,\",\"prompt_tokens\":5}", 0) && st.k == 0,
         "open: a draft field inside a string is not the OPEN's (k 0)");
  expect(opened("{\"prompt_tokens\":5,\"sampling\":{\"draft\":0},\"draft\":3,\"context\":100}\n", 5) && st.k == 3,
         "open: the top-level draft field counts, not a nested one before it");
  expect(opened("{\"dr\\u0061ft\":3,\"prompt_tokens\":5,\"context\":100}\n", 5) && st.k == 3,
         "open: an escaped key is the key it spells");
  expect(refused("{\"prompt_tokens\":5,\"draft\":\"3\",\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3.0,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":-1,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":03,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3e0,\"context\":100}\n", 5),
         "open: a draft field that is not a plain integer is refused, not read as no drafts");
  expect(opened("", 0) && st.k == 0, "open: an empty payload is k = 0 (no header at all)");
  expect(refused("{\"prompt_tokens\":5", 0) && refused("{\"prompt_tokens\":5,}", 0) && refused(" ", 0) &&
             refused("{\"prompt_tokens\":5,\"x\":[1,}", 0),
         "open: a header that is not a JSON object is refused, also without drafts");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":100} \n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":100}\r\n", 5),
         "open: with drafts the newline follows the object directly (the ids start after it)");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":0}\n", 5),
         "open: drafts without the driver's context are refused");
  // Without drafts the object is the whole header: JSON whitespace may follow it, nothing else.
  expect(opened("{}", 0) && st.k == 0 && opened("{\"prompt_tokens\":5} \r\n\t", 0) && st.k == 0 &&
             opened("{\"prompt_tokens\":5,\"draft\":0}\n", 0) && st.k == 0,
         "open: without drafts (no draft field or draft 0), whitespace after the object is accepted");
  expect(refused("{}{\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5}{\"draft\":3}", 0) &&
             refused("{\"prompt_tokens\":5,\"draft\":0} {\"draft\":3}", 0),
         "open: a second JSON object after the first is refused, not read as k 0");
  expect(refused("{\"prompt_tokens\":5}x", 0) && refused("{\"prompt_tokens\":5}\n", 5),
         "open: without drafts, bytes other than whitespace after the object (ids, text) are refused");
  // Every string is UTF-8 that decodes to Unicode: keys, skipped values and nested strings alike.
  expect(opened("{\"note\":\"caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80 \xf4\x8f\xbf\xbf\",\"n\xc3\xb6te\":[\"\xed\x9f\xbf\"],"
                "\"e\":\"\\ud83d\\ude00\\u00e9\",\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n",
                5) &&
             st.k == 3,
         "open: valid non-ASCII strings (2, 3 and 4 bytes, U+10FFFF, a key, an escaped surrogate pair) are accepted");
  const char* invalid[] = {
      "\xff",              // never a UTF-8 byte
      "\x80",              // a continuation byte where a sequence starts
      "\xc3",              // a sequence cut by the closing quote
      "\xc0\xaf",          // overlong
      "\xe0\x80\xaf",      // overlong
      "\xed\xa0\x80",      // a surrogate
      "\xf4\x90\x80\x80",  // past U+10FFFF
      "\xf5\x80\x80\x80",  // never a lead byte
      "\\ud800",           // a high surrogate escape alone
      "\\udc00",           // a low surrogate escape alone
      "\\ud800\\u0041",    // a high surrogate escape followed by a non-surrogate
  };
  bool all_refused = true;
  for (const char* bad_string : invalid) {
    const std::string s = bad_string;
    all_refused = all_refused && refused("{\"note\":\"a" + s + "b\",\"prompt_tokens\":5}", 0) &&
                  refused("{\"prompt_tokens\":5,\"x\":{\"y\":[\"" + s + "\"]},\"draft\":3,\"context\":100}\n", 5) &&
                  refused("{\"" + s + "\":1,\"prompt_tokens\":5}", 0);
  }
  expect(all_refused, "open: a string that is not valid UTF-8 or escapes a lone surrogate is refused (value, nested, key)");
}

// One process: drafted runs give the tokens and the picks (digests) of the run without drafts, whatever the drafts,
// the batch size, the chunking and the cut; right drafts take fewer steps, wrong ones none fewer.
void test_draft_single() {
  for (uint32_t chunk : {1u, 4u, 64u}) {
    for (size_t n : {1, 6, 11}) {
      const auto p = prompt_of(n, uint32_t(n) * 3 + chunk);
      const auto ref = standin::reference(kModel, p, 40);
      std::vector<uint32_t> truth = p;
      truth.insert(truth.end(), ref.begin(), ref.end());
      Standin plain(0, 1, chunk);
      Driver d0(plain, nullptr);
      const Answer base = d0.generate(p, gen(40));
      struct Kind {
        const char* name;
        Drafter dr;
      } kinds[] = {{"right", oracle(truth)}, {"wrong", never(truth)}, {"mixed", mixed(truth)}};
      for (const Kind& kd : kinds) {
        for (uint32_t k : {1u, 3u, 4u}) {
          Standin whole(0, 1, std::max(chunk, k + 1), false, {}, kd.dr);
          Driver d(whole, nullptr);
          const Answer a = d.generate(p, drafted(40, k));
          const std::string what = std::string("draft single, ") + kd.name + ", k " + std::to_string(k) + ", chunk " +
                                   std::to_string(chunk) + ", prompt " + std::to_string(n);
          expect(a.end == Answer::End::kMaxNew && a.tokens == ref && same_digests(a, base),
                 what + ": the tokens and digests of the run without drafts");
          if (kd.name[0] == 'r') {
            expect(a.accepted == a.drafted && a.steps <= (39 + k) / (k + 1) + 1,
                   what + ": every draft kept (" + std::to_string(a.steps) + " steps for 39 tokens)");
          } else if (kd.name[0] == 'w') {
            expect(a.accepted == 0 && a.steps == 39 && whole.rewinds() == 38,
                   what + ": none kept, one step a token, every step rewound");
          } else {
            expect(a.accepted > 0 && a.accepted < a.drafted, what + ": some kept (" + std::to_string(a.accepted) +
                                                                 " of " + std::to_string(a.drafted) + ")");
          }
          expect(whole.open_count() == 0, what + ": state freed");
        }
      }
    }
  }
}

// Two stages over the link: drafted batches with rejected suffixes roll both stages back; the answer equals the
// single process without drafts token for token and digest for digest; a stop token inside a kept batch ends it.
void test_draft_pair() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(10, 77);
  const auto ref = standin::reference(kModel, p, 60);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  for (int kind = 0; kind < 3; ++kind) {
    const Drafter dr = kind == 0 ? oracle(truth) : kind == 1 ? mixed(truth) : never(truth);
    Stage1 s1(k1, k0, 0, 4, false, {}, dr);
    Link l0(config(0, false, k0, k1, s1.link->port()));
    expect(l0.wait_up(Ms(3000)), "draft pair: the link comes up");
    Standin st0(0, 0, 4), whole(0, 1, 4);
    Driver pair(st0, &l0), one(whole, nullptr);
    const Answer base = one.generate(p, gen(60));
    const Answer a = pair.generate(p, drafted(60, 3));
    const std::string what = std::string("draft pair, ") + (kind == 0 ? "right" : kind == 1 ? "mixed" : "wrong");
    expect(a.end == Answer::End::kMaxNew && a.tokens == ref && same_digests(a, base),
           what + ": the reference's tokens and the single process's digests (" + std::to_string(a.steps) +
               " steps, " + std::to_string(a.accepted) + " of " + std::to_string(a.drafted) + " kept)");
    expect(kind != 0 || a.steps < 20, what + ": right drafts take a quarter of the round trips");
    expect(kind == 0 || (st0.rewinds() > 0 && s1.model.rewinds() > 0), what + ": both stages rolled back");
    // A stop token in the middle of a batch: the answer ends there, as without drafts.
    const uint32_t stop = ref[22];
    const size_t first = size_t(std::find(ref.begin(), ref.end(), stop) - ref.begin());
    const Answer b = pair.generate(p, drafted(60, 3, {stop}));
    expect(b.end == Answer::End::kStop && b.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + first + 1),
           what + ": a stop token inside a batch ends the answer there (" + std::to_string(b.tokens.size()) + ")");
    // max_new inside a batch: exactly max_new tokens.
    const Answer c = pair.generate(p, drafted(9, 3));
    expect(c.end == Answer::End::kMaxNew && c.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + 9),
           what + ": max_new inside a batch gives exactly max_new tokens");
    for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
    expect(st0.open_count() == 0 && s1.model.open_count() == 0, what + ": both stages free the conversations");
  }
}

// The end of the context: with r = 0 .. K positions left after the prompt, an answer with K = 3 ends, stops and fails
// where the one without drafts does, with its tokens, digests and code, in one process and over the link, also when
// the two stages hold different contexts (the smaller one ends the answer).
void test_draft_context() {
  const OwnKey k0 = key(), k1 = key();
  const uint32_t K = 3;
  const auto p = prompt_of(9, 41);
  const auto ref = standin::reference(kModel, p, 20);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  for (uint32_t r = 0; r <= K; ++r) {
    const uint64_t limit = p.size() + r;
    // max_new at the last position that fits; a stop token there; no end before the context runs out.
    const GenerateConfig cases[] = {gen(r + 1), gen(20, {ref[r]}), gen(20)};
    for (int dk = 0; dk < 2; ++dk) {
      const Drafter dr = dk == 0 ? oracle(truth) : mixed(truth);
      for (size_t c = 0; c < 3; ++c) {
        GenerateConfig g = cases[c];
        const std::string what = "draft context, room " + std::to_string(r) + (dk ? ", mixed" : ", right") +
                                 (c == 0 ? ", max_new at the end" : c == 1 ? ", stop at the end" : ", runs out");
        Standin plain(0, 1, 4), whole(0, 1, 4, false, {}, dr);
        plain.set_max_context(limit);
        whole.set_max_context(limit);
        Driver d0(plain, nullptr), d(whole, nullptr);
        g.draft = 0;
        const Answer base = d0.generate(p, g);
        g.draft = K;
        const Answer a = d.generate(p, g);
        expect(base.tokens.size() == r + 1 || c == 1, what + ": without drafts, " + std::to_string(r + 1) + " tokens");
        expect(a.end == base.end && a.code == base.code && a.tokens == base.tokens && same_digests(a, base),
               what + ", one process: the end, code, tokens and digests of the run without drafts (" +
                   std::to_string(a.tokens.size()) + " v " + std::to_string(base.tokens.size()) + " tokens: " +
                   a.why + ")");
        // Over the link, the stages' contexts equal or either one larger: the answer runs out at the smaller.
        const uint64_t sizes[][2] = {{limit, limit}, {limit, limit + K}, {limit + K, limit}, {limit, limit + 1},
                                     {limit + 1, limit}};
        for (const auto& sz : sizes) {
          const std::string at = what + ", pair, contexts " + std::to_string(sz[0]) + " (driver) and " +
                                 std::to_string(sz[1]) + " (head)";
          Stage1 s1(k1, k0, 0, 4, false, {}, dr), s1p(k1, k0, 0, 4);
          s1.model.set_max_context(sz[1]);
          s1p.model.set_max_context(sz[1]);
          Link l0(config(0, false, k0, k1, s1.link->port())), l0p(config(0, false, k0, k1, s1p.link->port()));
          expect(l0.wait_up(Ms(3000)) && l0p.wait_up(Ms(3000)), at + ": the links come up");
          Standin st0(0, 0, 4), st0p(0, 0, 4);
          st0.set_max_context(sz[0]);
          st0p.set_max_context(sz[0]);
          Driver pair(st0, &l0), pair0(st0p, &l0p);
          g.draft = 0;
          const Answer pbase = pair0.generate(p, g);
          g.draft = K;
          const Answer pa = pair.generate(p, g);
          expect(pa.end == pbase.end && pa.code == pbase.code && pa.tokens == pbase.tokens &&
                     same_digests(pa, pbase) && pa.tokens == base.tokens,
                 at + ": the end, code, tokens and digests of the pair without drafts (" +
                     std::to_string(pa.tokens.size()) + " v " + std::to_string(pbase.tokens.size()) + " tokens: " +
                     pa.why + ")");
        }
      }
    }
  }
}

// The stage server keeps speculation state only for conversations with drafts: a plain pair holds none, and a closed
// one leaves none. Read on the server's thread in each of stage 1's runs: the conversation's OPEN, and the CLOSE of
// the one before it (a connection's frames arrive in order), are done by then.
void test_draft_states() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(6, 5);
  const auto ref = standin::reference(kModel, p, 30);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  std::mutex mu;
  std::vector<size_t> held;  // one entry a run of stage 1
  Stage1 s1(k1, k0, 0, 4, false, {}, oracle(truth), [&](const StageServer& server) {
    const size_t n = server.draft_states();
    std::lock_guard<std::mutex> l(mu);
    held.push_back(n);
  });
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "draft states: the link comes up");
  Standin st0(0, 0, 4);
  Driver pair(st0, &l0);
  // k 0, then k 3, then k 0 again: the last one's runs see the k 3 conversation closed.
  for (uint32_t k : {0u, 3u, 0u}) {
    {
      std::lock_guard<std::mutex> l(mu);
      held.clear();
    }
    const Answer a = pair.generate(p, drafted(30, k));
    std::lock_guard<std::mutex> l(mu);  // the answer came after the runs: their entries are in
    const size_t due = k ? 1 : 0;
    const bool all = !held.empty() && std::all_of(held.begin(), held.end(), [&](size_t n) { return n == due; });
    std::string seen;
    for (size_t n : held) seen += std::to_string(n);
    expect(a.end == Answer::End::kMaxNew && all, "draft states, k " + std::to_string(k) + ": " + std::to_string(due) +
                                                     " held in each of stage 1's runs (" + seen + ")");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {{"payload", test_picks_payload}, {"single", test_single},   {"pair", test_pair},
               {"wrong", test_wrong},           {"kill", test_kill},       {"pick", test_pick},
               {"run", test_run_record},        {"cap", test_session_cap}, {"release", test_release},
               {"forced", test_forced},         {"forced-jobs", test_forced_jobs}, {"kept", test_kept},
               {"draft-single", test_draft_single}, {"draft-pair", test_draft_pair},
               {"draft-context", test_draft_context}, {"draft-states", test_draft_states}};
  for (const Case& c : cases) {
    if (only.empty() || only == c.name) c.fn();
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
