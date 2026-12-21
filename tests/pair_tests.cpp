// The advisor pair's greedy loop and stage server (src/advisor/pair.hpp) without weights or a GPU: the stand-in
// stage's integer arithmetic (link/standin.hpp) behind StageModel, over a real encrypted link on loopback. Every run
// must give the tokens standin::reference() computes in one process position by position.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "advisor/memory_guard.hpp"
#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"
#include "advisor/reuse.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using namespace ragon::advisor;
using standin::History;

// A controlled allocation failure: while g_fail_size is set, the next allocation of exactly that many bytes, on any
// thread (stage 1's server runs on its own), throws std::bad_alloc once and counts in g_fail_fired; every other
// allocation is malloc's. A test arms it with a size only the allocation under test has.
static std::atomic<size_t> g_fail_size{0};
static std::atomic<int> g_fail_fired{0};

void* operator new(std::size_t n) {
  size_t want = n;
  if (g_fail_size.load(std::memory_order_relaxed) == n && n != 0 && g_fail_size.compare_exchange_strong(want, 0)) {
    ++g_fail_fired;
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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

// Options of the stages a test makes from here on (read when a Standin is made).
// g_kv_sensitive: each row first adds a sum over its stage's whole history, so every earlier position's cache value
// changes the tokens and digests (standin::apply_stage alone reads only the last one, the state). Such runs are
// compared with an uncached run of the same stages, not with standin::reference().
// g_kv_bytes: the reuse cache per position; 0 is a stage of recurrent layers only (GLM-5.3's KDA): the state alone
// carries the history, no per-position cache is kept.
// g_context: the most positions a conversation holds.
bool g_kv_sensitive = false;
size_t g_kv_bytes = 64;
uint64_t g_context = 1 << 20;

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
        drafter_(std::move(drafter)), rows_(size_t(max_rows) * kModel.floats()), kv_sensitive_(g_kv_sensitive),
        kv_bytes_(g_kv_bytes), context_(g_context) {}
  // Faults: the n-th next cache or state store throws (0: the next one); a restore flips the cache value of one
  // earlier position (a corrupted entry the tokens must show).
  int fail_kv_in = -1, fail_state_in = -1, corrupt_restore_pos = -1;
  uint64_t max_context() const override { return context_; }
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
  void set_max_context(uint64_t n) { context_ = n; }  // before the conversations start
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
  uint64_t rows_run() const { return rows_run_; }  // positions computed, readable from another thread

  // Context reuse: a position's cache is each stage's history value after it, the state is the value at the
  // session's position (a restore takes it from there, not from the cache: a wrong state changes the tokens). The
  // sizes are padded so the store's budget, not the arena's 256-byte rounding, decides what fits.
  size_t reuse_kv_bytes() const override { return kv_bytes_; }
  size_t reuse_state_bytes() const override { return 256; }
  uint32_t reuse_align() const override { return 2; }
  void* reuse_region(size_t bytes) override {
    region_.assign(bytes, 0);
    return region_.data();
  }
  void reuse_store_kv(uint32_t s, void* buf, int buf_start, int buf_len, int from, int to) override {
    const std::vector<History>& h = hist_.at(s);
    if (from < buf_start || to > buf_start + buf_len || uint64_t(to) > h[0].end()) throw std::logic_error("store");
    if (fail_kv_in >= 0 && fail_kv_in-- == 0) throw std::runtime_error("reuse store: copy failed");
    if (kv_bytes_ == 0) return;
    auto* b = static_cast<uint8_t*>(buf);
    for (int p = from; p < to; ++p)
      for (size_t k = 0; k < h.size(); ++k)
        std::memcpy(b + size_t(p - buf_start) * 64 + k * 8, &h[k].prefix[size_t(p) + 1], 8);
  }
  void reuse_store_state(uint32_t s, void* dst) override {
    const std::vector<History>& h = hist_.at(s);
    if (fail_state_in >= 0 && fail_state_in-- == 0) throw std::runtime_error("reuse state: copy failed");
    for (size_t k = 0; k < h.size(); ++k) std::memcpy(static_cast<uint8_t*>(dst) + k * 8, &h[k].prefix.back(), 8);
  }
  void reuse_restore(uint32_t s, const std::vector<ragon::PrefixKvTree::Segment>& segs, int n,
                     const void* state) override {
    std::vector<History>& h = hist_.at(s);
    if (h[0].end() != 0) throw std::logic_error("restore into a used session");
    for (size_t k = 0; k < h.size(); ++k) {
      if (kv_bytes_ == 0) {  // no cache: the positions before the state hold the state's value (never read)
        uint64_t v = 0;
        std::memcpy(&v, static_cast<const uint8_t*>(state) + k * 8, 8);
        for (int p = 0; p + 1 < n; ++p) h[k].prefix.push_back(v);
      }
      for (const auto& g : segs)
        for (int p = g.from; p < g.to && p + 1 < n; ++p) {
          uint64_t v = 0;
          std::memcpy(&v, static_cast<const uint8_t*>(g.buf) + size_t(p - g.buf_start) * 64 + k * 8, 8);
          h[k].prefix.push_back(v);
        }
      uint64_t v = 0;
      std::memcpy(&v, static_cast<const uint8_t*>(state) + k * 8, 8);
      h[k].prefix.push_back(v);
      if (h[k].end() != uint64_t(n)) throw std::logic_error("restore: segments do not cover the prefix");
    }
    if (corrupt_restore_pos >= 0 && corrupt_restore_pos + 1 < n) h[0].prefix[size_t(corrupt_restore_pos) + 1] ^= 1;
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
    if (k > 1 && seen.size() + k - 1 > context_) throw std::length_error("a draft step past the context");
    if (k) drafter_(seen, k, out);
  }
  int rewinds() const { return rewinds_; }

 private:
  void apply(uint32_t s, uint32_t n) {
    if (n > max_rows_) throw std::invalid_argument("more rows than a run takes");
    std::vector<History>& h = hist_.at(s);
    const uint64_t pos = h[0].end();
    if (pos + n > context_) throw std::length_error("context of " + std::to_string(context_) + " exceeded");
    for (uint32_t st = first_; st <= last_; ++st) {
      History& hs = h[st - first_];
      if (st == first_ && skip_first_) {
        for (uint32_t r = 0; r < n; ++r) hs.prefix.push_back(hs.prefix.back());
        continue;
      }
      if (!kv_sensitive_) {
        standin::apply_stage(kModel, st, hs, pos, rows_.data(), n);
        continue;
      }
      for (uint32_t r = 0; r < n; ++r) {
        float* row = rows_.data() + size_t(r) * kModel.floats();
        uint64_t sum = 0;
        for (uint64_t v : hs.prefix) sum = sum * 31 + v;
        for (size_t j = 0; j < kModel.floats(); ++j) row[j] += float((sum >> (j % 8)) % 5);
        standin::apply_stage(kModel, st, hs, pos + r, row, 1);
      }
    }
    n_ = n;
    rows_run_ += n;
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
  std::atomic<uint64_t> rows_run_{0};
  std::vector<uint8_t> region_;
  bool kv_sensitive_;
  size_t kv_bytes_;
  uint64_t context_;
};

uint32_t g_fragment = 0;  // a test's smaller fragment (both stages), 0: the link's default

LinkConfig config(uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port) {
  LinkConfig c;
  if (g_fragment) c.fragment_bytes = g_fragment;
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
  std::unique_ptr<PrefixReuse> reuse;  // with reuse_bytes > 0
  std::unique_ptr<StageServer> server;
  std::thread thread;
  Stage1(const OwnKey& k1, const OwnKey& k0, uint16_t port, uint32_t chunk, bool skip_first = false,
         std::chrono::microseconds per_run = {}, size_t reuse_bytes = 0, uint32_t stride = 0, Drafter drafter = {},
         std::function<void(const StageServer&)> on_run = {})
      : link(std::make_unique<Link>(config(1, true, k1, k0, port))),
        model(1, 1, chunk, skip_first, per_run, std::move(drafter)) {
    if (reuse_bytes) reuse = std::make_unique<PrefixReuse>(model, reuse_bytes, stride);
    server = std::make_unique<StageServer>(model, *link, StageServer::kMaxSessions, reuse.get());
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
  // parse_open reads in place; the server copies the ids (open_prompt) only once it admits the OPEN.
  size_t at = 0;
  const auto read_open = [&](const std::vector<uint8_t>& p) {
    if (!parse_open(p, &st, &at)) return false;
    if (st.k > 0) open_prompt(p, at, &st);
    return true;
  };
  {
    const auto p = open_payload(prompt, 3, 4096);
    g_fail_fired = 0;
    g_fail_size = prompt.size() * 4;
    const bool read = parse_open(p, &st, &at) && st.k == 3 && st.prompt.empty();
    const int before = g_fail_fired;
    bool copy_failed = false;
    try {
      open_prompt(p, at, &st);
    } catch (const std::bad_alloc&) {
      copy_failed = true;
    }
    g_fail_size = 0;
    expect(read && before == 0 && copy_failed && g_fail_fired == 1,
           "open: parse_open allocates nothing; the ids' copy is open_prompt's (the armed 20-byte fault fired " +
               std::to_string(g_fail_fired.load()) + " time(s), " + std::to_string(before) + " in parse_open)");
  }
  expect(read_open(open_payload(prompt, 0, 4096)) && st.k == 0 &&
             open_payload(prompt, 0, 4096) == std::vector<uint8_t>({'{', '"', 'p', 'r', 'o', 'm', 'p', 't', '_', 't', 'o', 'k',
                                                              'e', 'n', 's', '"', ':', '5', '}'}),
         "open: without drafts the payload is unchanged");
  expect(read_open(open_payload(prompt, 3, 4096)) && st.k == 3 && st.prompt == prompt && st.context == 4096,
         "open: with drafts the head stage gets k, the driver's context and the prompt's ids");
  expect(read_open(open_payload(prompt, 3, uint64_t(1) << 40)) && st.context == 999999999,
         "open: a context past 9 digits is sent as 999,999,999");
  auto bad = open_payload(prompt, 3, 4096);
  bad.pop_back();
  expect(!read_open(bad), "open: a short id list is refused");
  auto refused = [&](const std::string& json, size_t ids) {
    std::vector<uint8_t> p(json.begin(), json.end());
    p.resize(p.size() + ids * 4);
    try {
      return !read_open(p);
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
  expect(read_open(open_payload(prompt, 0, 4096)) && st.k == 0 &&
             !refused("{\"prompt_tokens\":5,\"draft\":0}", 0),
         "open: \"draft\":0 and no draft field are both k = 0 (an OPEN of a build before drafts)");
  // The header is a JSON object read by its grammar: whitespace where JSON allows it, the fields at its top level.
  auto opened = [&](const std::string& json, size_t ids) {
    std::vector<uint8_t> p(json.begin(), json.end());
    for (size_t i = 0; i < ids; ++i) p.insert(p.end(), {uint8_t(i), 0, 0, 0});
    try {
      return read_open(p);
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
    Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, dr);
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
          Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, dr), s1p(k1, k0, 0, 4);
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
  Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, oracle(truth), [&](const StageServer& server) {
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

// Context reuse (advisor/reuse.hpp). Chunk 4, a state every 8 positions: a prompt resumes from the largest multiple
// of 8 below the length it shares with a stored prompt (and below its own length), on both stages; the tokens and
// digests equal an uncached run's and only the positions after the resume point are computed.
constexpr uint32_t kReuseChunk = 4, kReuseStride = 8;

std::vector<uint32_t> spliced(const std::vector<uint32_t>& head, size_t keep, size_t n, uint32_t seed) {
  std::vector<uint32_t> p(head.begin(), head.begin() + keep);
  for (uint32_t t : prompt_of(n - keep, seed)) p.push_back(t);
  if (keep < head.size() && keep < n && p[keep] == head[keep]) p[keep] = (head[keep] + 1) % 50;  // diverge AT keep
  return p;
}

// A pair with reuse on both stages, and an uncached single process to compare against.
struct ReusePair {
  OwnKey k0 = key(), k1 = key();
  std::unique_ptr<Stage1> s1;
  uint16_t port = 0;
  std::unique_ptr<Link> l0;
  Standin st0{0, 0, kReuseChunk}, whole{0, 1, kReuseChunk};
  std::unique_ptr<PrefixReuse> r0;
  std::unique_ptr<Driver> pair, one;
  explicit ReusePair(size_t budget0 = 1 << 20, size_t budget1 = 1 << 20, bool reuse1 = true) {
    s1 = std::make_unique<Stage1>(k1, k0, 0, kReuseChunk, false, std::chrono::microseconds{}, reuse1 ? budget1 : 0,
                                  kReuseStride);
    port = s1->link->port();
    l0 = std::make_unique<Link>(config(0, false, k0, k1, port));
    l0->wait_up(Ms(3000));
    r0 = std::make_unique<PrefixReuse>(st0, budget0, kReuseStride);
    pair = std::make_unique<Driver>(st0, l0.get(), r0.get());
    one = std::make_unique<Driver>(whole, nullptr);
  }
  // Runs `p` on the pair; checks it against the uncached run, the reuse point and the positions each stage computed.
  Answer run(const std::vector<uint32_t>& p, uint32_t want_reused, const std::string& what, uint32_t max_new = 12) {
    const uint64_t rows0 = st0.rows_run(), rows1 = s1->model.rows_run();
    const Answer a = pair->generate(p, gen(max_new));
    const Answer b = one->generate(p, gen(max_new));
    // Stage 1 counts the last decode step's rows after it answered: wait for it.
    const uint64_t want = p.size() - want_reused + max_new - 1;
    for (int i = 0; i < 100 && s1->model.rows_run() - rows1 < want; ++i) std::this_thread::sleep_for(Ms(5));
    const uint64_t ran0 = st0.rows_run() - rows0, ran1 = s1->model.rows_run() - rows1;
    expect(a.end == Answer::End::kMaxNew && (g_kv_sensitive || a.tokens == standin::reference(kModel, p, max_new)) &&
               same_digests(a, b),
           what + ": the uncached run's tokens and digests" + (a.why.empty() ? "" : " (" + a.why + ")"));
    expect(a.reused == want_reused && ran0 == want && ran1 == want,
           what + ": resumed at " + std::to_string(a.reused) + " (want " + std::to_string(want_reused) +
               "), computed " + std::to_string(ran0) + " / " + std::to_string(ran1) + " positions (want " +
               std::to_string(want) + ")");
    return a;
  }
};

void test_reuse_hit_miss_partial() {
  ReusePair r;
  const auto a = prompt_of(30, 7);
  r.run(a, 0, "reuse: first prompt (a miss)");
  // Shares 27 positions with a: resumes from 24, the largest state at most 27 (8, 16, 24 were stored).
  const auto b = spliced(a, 27, 40, 11);
  r.run(b, 24, "reuse: hit, shares 27 of 30");
  // b again: its own states up to 40 are stored, but its last position always runs: resumes from 32.
  r.run(b, 32, "reuse: the same prompt again");
  // A shorter shared prefix: 13 positions, so 8.
  r.run(spliced(a, 13, 20, 12), 8, "reuse: partial prefix of 13");
  // Fewer than one stride shared: a miss.
  r.run(spliced(a, 7, 20, 13), 0, "reuse: 7 shared, below the first state");
  r.run(prompt_of(25, 40), 0, "reuse: nothing shared");
  // A prompt that ends exactly on a stored state: the state before it.
  r.run(std::vector<uint32_t>(a.begin(), a.begin() + 24), 16, "reuse: a stored prefix as the whole prompt");
  // Single process with reuse: the same rule without the exchange.
  Standin solo(0, 1, kReuseChunk);
  PrefixReuse rs(solo, 1 << 20, kReuseStride);
  Driver d(solo, nullptr, &rs);
  d.generate(a, gen(5));
  const uint64_t before = solo.rows_run();
  const Answer s = d.generate(b, gen(5));
  expect(s.reused == 24 && solo.rows_run() - before == 40 - 24 + 4 && s.tokens == standin::reference(kModel, b, 5),
         "reuse: single process resumes from 24 and equals the reference");
  for (int i = 0; i < 100 && (r.st0.open_count() || r.s1->model.open_count()); ++i) std::this_thread::sleep_for(Ms(5));
  expect(r.st0.open_count() == 0 && r.s1->model.open_count() == 0, "reuse: both stages free finished conversations");
}

// The store's bound: whatever is asked, it never holds more than its budget, in the tree's account and in the region;
// the least recently used prefixes go first.
void test_reuse_bound() {
  bool threw = false;
  try {
    Standin t(0, 0, kReuseChunk);
    PrefixReuse bad(t, 1 << 20, 6);  // not a multiple of the chunk
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "reuse bound: a stride off the chunk grid is refused");
  threw = false;
  try {
    Standin t(0, 0, kReuseChunk);
    PrefixReuse bad(t, 100, kReuseStride);  // below one state
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "reuse bound: a budget below one state is refused");
  // One 30-position prompt stores 3 states (3 x 256) and 24 positions (24 x 64): 2,304 bytes; 4,096 holds one.
  const size_t budget = 4096;
  ReusePair r(budget, budget);
  const auto a = prompt_of(30, 21);
  r.run(a, 0, "reuse bound: a");
  r.run(spliced(a, 29, 33, 22), 24, "reuse bound: a's prefix is held");
  r.run(prompt_of(30, 23), 0, "reuse bound: c, unrelated, evicts a's oldest leaves");
  bool within = r.r0->bytes() <= budget && r.r0->region_in_use() <= budget && r.s1->reuse->bytes() <= budget &&
                r.s1->reuse->region_in_use() <= budget;
  std::mt19937 rng(7);
  std::vector<uint32_t> last;
  for (int i = 0; i < 30; ++i) {
    const size_t n = 9 + rng() % 40;  // up to 48 positions: 6 states and 48 positions, 4,608 bytes, above the budget
    auto p = prompt_of(n, 100 + uint32_t(i));
    if (p[0] == a[0]) p[0] = (p[0] + 1) % 50;  // nothing of a: a's prefixes only age
    last = p;
    const Answer x = r.pair->generate(p, gen(3));
    within = within && x.end == Answer::End::kMaxNew && x.tokens == standin::reference(kModel, p, 3) &&
             r.r0->bytes() <= budget && r.r0->region_in_use() <= budget && r.s1->reuse->bytes() <= budget &&
             r.s1->reuse->region_in_use() <= budget;
  }
  expect(within, "reuse bound: 30 more prompts, every answer right and both stores within " +
                     std::to_string(budget) + " bytes (stage 0 holds " + std::to_string(r.r0->bytes()) + ")");
  // Evicting does not stop storing: the last prompt is held on both stages.
  const Answer h = r.pair->generate(last, gen(3));
  expect(h.reused >= kReuseStride && h.tokens == standin::reference(kModel, last, 3),
         "reuse bound: after the evictions the last prompt (" + std::to_string(last.size()) + " positions) resumes from " +
             std::to_string(h.reused));
  // a was used least recently: it is gone (or only partly there); the answer is still right.
  const Answer again = r.pair->generate(a, gen(5));
  expect(again.reused < 24 && again.tokens == standin::reference(kModel, a, 5),
         "reuse bound: a after the others resumes from " + std::to_string(again.reused) + " (evicted) and is right");
}

// A restart of either box empties its store: the next prompt resumes from 0 (the points both hold), right; the one
// after it is cached again on both.
void test_reuse_restart() {
  ReusePair r;
  const auto a = prompt_of(30, 31);
  const auto b = spliced(a, 27, 40, 32);
  r.run(a, 0, "reuse restart: a");
  r.s1.reset();
  r.s1 = std::make_unique<Stage1>(r.k1, r.k0, r.port, kReuseChunk, false, std::chrono::microseconds{}, 1 << 20,
                                  kReuseStride);
  expect(r.l0->wait_up(Ms(5000)), "reuse restart: the link comes back to the new stage 1");
  r.run(b, 0, "reuse restart: stage 1 restarted, stage 0 holds a: resumes from 0");
  r.run(spliced(b, 39, 44, 33), 32, "reuse restart: both hold b again");
  r.pair.reset();
  r.r0.reset();
  r.r0 = std::make_unique<PrefixReuse>(r.st0, 1 << 20, kReuseStride);
  r.pair = std::make_unique<Driver>(r.st0, r.l0.get(), r.r0.get());
  r.run(spliced(b, 39, 44, 34), 0, "reuse restart: stage 0 restarted, stage 1 holds b: resumes from 0");
  r.run(spliced(b, 39, 44, 35), 32, "reuse restart: both hold it again");
}

// An OPEN with the prompt's ids larger than one fragment (4 KiB here; 256 KiB on the pair, about 37,000 ids) arrives
// whole, RESUME and all.
void test_reuse_fragmented_open() {
  g_fragment = 4096;
  {
    ReusePair r;
    const auto a = prompt_of(2000, 51);  // the OPEN's JSON is about 6.6 KB: two fragments
    r.run(a, 0, "reuse, fragmented OPEN: a (2,000 positions)");
    r.run(spliced(a, 1990, 2010, 52), 1984, "reuse, fragmented OPEN: shares 1,990");
  }
  g_fragment = 0;
}

// The cache-sensitive oracle: with every earlier cache value feeding the rows, a resumed answer still equals the
// uncached one, and a restore that corrupts a single earlier position's value (3 of 24) is seen in the digests.
void test_reuse_kv_oracle() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 61);
    r.run(a, 0, "reuse, cache-sensitive: a");
    r.run(spliced(a, 27, 40, 62), 24, "reuse, cache-sensitive: shares 27 with a");
    const auto c = spliced(a, 27, 44, 63);
    r.st0.corrupt_restore_pos = 3;
    const Answer bad = r.pair->generate(c, gen(12));
    r.st0.corrupt_restore_pos = -1;
    const Answer good = r.one->generate(c, gen(12));
    expect(bad.reused == 24 && bad.end == Answer::End::kMaxNew && !same_digests(bad, good),
           "reuse, cache-sensitive: a restore with position 3's cache value corrupted changes the digests");
  }
  g_kv_sensitive = false;
}

// Stage 0 by hand on its own link: OPENs and ROWS as the driver sends them, for tests of what stage 1 accepts.
struct RawStage0 {
  OwnKey k0 = key(), k1 = key();
  std::unique_ptr<Stage1> s1;
  std::unique_ptr<Link> l0;
  Standin st0{0, 0, kReuseChunk};
  std::map<uint32_t, std::vector<Message>> inbox;  // answers read while waiting for another session's
  explicit RawStage0(size_t budget1) {
    s1 = std::make_unique<Stage1>(k1, k0, 0, kReuseChunk, false, std::chrono::microseconds{}, budget1, kReuseStride);
    l0 = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
    l0->wait_up(Ms(3000));
  }
  void send(Kind kind, uint32_t session, uint64_t step, uint32_t flags, std::vector<uint8_t> payload = {},
            uint32_t rows = 0) {
    Header h;
    h.kind = kind;
    h.session = session;
    h.step = step;
    h.flags = flags;
    h.rows = rows;
    l0->send(l0->epoch(), h, std::move(payload), Ms(1000));
  }
  void open(uint32_t session, uint32_t flags, uint64_t step, const std::string& json) {
    send(Kind::Open, session, step, flags, std::vector<uint8_t>(json.begin(), json.end()));
  }
  // The next answer for `session` within `wait`; false if none came.
  bool answer(uint32_t session, Ms wait, Message* m) {
    const auto until = std::chrono::steady_clock::now() + wait;
    while (true) {
      auto& q = inbox[session];
      if (!q.empty()) {
        *m = q.front();
        q.erase(q.begin());
        return true;
      }
      const auto left = std::chrono::duration_cast<Ms>(until - std::chrono::steady_clock::now());
      Event ev;
      if (left.count() <= 0 || !l0->next(&ev, left)) return false;
      if (ev.type == Event::Type::kMessage) inbox[ev.msg.h.session].push_back(ev.msg);
    }
  }
  // Stage 0's rows of prompt[pos, pos + n) for `session` (computed here), sent as one ROWS frame.
  void rows(uint32_t session, const std::vector<uint32_t>& prompt, uint64_t pos, uint32_t n, bool send_it) {
    st0.run_tokens(session, prompt.data() + pos, n);
    std::vector<uint8_t> out(size_t(n) * kModel.row_bytes);
    st0.read_rows(out.data());
    if (send_it) send(Kind::Rows, session, pos, pos + n == prompt.size() ? flag::kFinal : 0, std::move(out), n);
  }
};

std::string offer(size_t prompt_tokens, const std::vector<uint32_t>& have, const std::vector<uint32_t>& tokens,
                  uint32_t stride = kReuseStride) {
  return nlohmann::json{{"prompt_tokens", prompt_tokens},
                        {"reuse", {{"stride", stride}, {"have", have}, {"tokens", tokens}}}}
      .dump();
}

uint32_t error_code(const Message& m) {
  uint32_t c = 0;
  if (m.h.kind == Kind::Error && m.payload.size() >= 4) std::memcpy(&c, m.payload.data(), 4);
  return c;
}

// A stage 1 without reuse still answers an OPEN that carries the reuse fields (resume from 0) instead of leaving
// stage 0 waiting; the pair tool's manifest keeps such a pair from connecting at all. A RESUME OPEN that names drafts
// is refused there too (ERROR protocol, opening nothing), as by a stage with a store: speculation does not resume.
void test_reuse_stage1_off() {
  {
    ReusePair r(1 << 20, 0, false);
    const auto a = prompt_of(30, 41);
    r.run(a, 0, "reuse, stage 1 without: a");
    r.run(spliced(a, 27, 40, 42), 0, "reuse, stage 1 without: resumes from 0, right");
  }
  RawStage0 r(0);
  const auto p = prompt_of(30, 43);
  nlohmann::json j = nlohmann::json::parse(offer(30, {}, p));
  j["draft"] = 3;
  const std::string with_draft = j.dump();
  const std::vector<uint8_t> drafted = open_payload(p, 3, 4096);  // the drafted OPEN's payload, ids after the JSON
  struct Try {
    uint32_t session;
    std::vector<uint8_t> payload;
    std::string what;
  };
  const auto bytes = [](const std::string& x) { return std::vector<uint8_t>(x.begin(), x.end()); };
  // "draft" behind a field parse_open would refuse (a fraction, a string, a repeat) is named all the same.
  const std::string reuse_tail = R"("reuse":{"stride":8,"have":[],"tokens":[]}})";
  const Try tries[] = {
      {300, bytes(with_draft), "the offer with \"draft\":3"},
      {301, drafted, "a drafted OPEN's payload (K = 3, the ids after the JSON)"},
      {303, bytes(R"({"prompt_tokens":30.0,"draft":3,)" + reuse_tail), "\"draft\" after \"prompt_tokens\":30.0"},
      {304, bytes(R"({"context":"x","draft":3})"), "\"draft\" after \"context\":\"x\""},
      {305, bytes(R"({"prompt_tokens":1,"prompt_tokens":1,"draft":3})"), "\"draft\" after a repeated key"}};
  for (const Try& t : tries) {
    r.send(Kind::Open, t.session, 0, flag::kResume, t.payload);
    Message m;
    const bool got = r.answer(t.session, Ms(2000), &m);
    const std::string why = got && m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : "";
    expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol &&
               why.find("with drafts") != std::string::npos && r.s1->model.open_count() == 0,
           std::string("reuse, stage 1 without: a RESUME OPEN naming drafts is refused by ERROR protocol, opening "
                       "nothing: ") + t.what + " (" + why + ")");
  }
  r.open(302, flag::kResume, 0, offer(30, {}, p));
  Message m;
  const bool acked = r.answer(302, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
  expect(acked && r.s1->model.open_count() == 1, "reuse, stage 1 without: the offer without drafts is answered by ACK 0");
  r.send(Kind::Close, 302, 0, 0);
}

// Stage 1 admits an OPEN only when its RESUME flag, payload and step agree: a flagged OPEN with missing or
// inconsistent reuse fields gets ERROR at once and holds nothing; an unflagged OPEN is the old exchange whatever its
// payload holds (no answer, no restore).
void test_reuse_open_checks() {
  g_context = 4096;
  {
    RawStage0 r(1 << 20);
    const auto p = prompt_of(30, 91);
    struct Bad {
      const char* what;
      uint64_t step;
      std::string json;
    };
    const std::vector<uint32_t> long_ids(5000, 7);
    std::vector<Bad> bad = {
        {"no reuse fields", 0, "{\"prompt_tokens\":30}"},
        {"not JSON", 0, "{\"prompt_tokens\":"},
        {"29 ids for 30 tokens", 0, offer(30, {}, std::vector<uint32_t>(p.begin(), p.end() - 1))},
        {"step 8 with nothing named", 8, offer(30, {}, p)},
        {"a point off the grid (6)", 6, offer(30, {6}, p)},
        {"points not largest first", 8, offer(30, {8, 16}, p)},
        {"a point not below the prompt (32)", 32, offer(30, {32}, p)},
        {"step 16 against the largest point 8", 16, offer(30, {8}, p)},
        {"5,000 tokens against a context of 4,096", 0, offer(5000, {}, long_ids)},
        {"another stride (16)", 0, offer(30, {}, p, 16)},
    };
    // Wire values by JSON type and range, checked before conversion: a fraction or a number past 32 bits would
    // otherwise convert into a valid stride, id or point (8.5 -> 8, 2^32 + 8 -> 8, -1 -> 2^32 - 1).
    const auto edited = [&](uint64_t step, const std::vector<uint32_t>& have,
                            const std::function<void(nlohmann::json&)>& edit) {
      nlohmann::json j = nlohmann::json::parse(offer(30, have, p));
      edit(j);
      return Bad{"", step, j.dump()};
    };
    const uint64_t past32 = uint64_t(1) << 32;
    std::vector<std::pair<const char*, Bad>> typed = {
        {"a fractional stride (8.5)", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["stride"] = 8.5; })},
        {"a stride of 8.0", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["stride"] = 8.0; })},
        {"a stride of 2^32 + 8", edited(0, {}, [&](nlohmann::json& j) { j["reuse"]["stride"] = past32 + 8; })},
        {"prompt_tokens 30.0", edited(0, {}, [](nlohmann::json& j) { j["prompt_tokens"] = 30.0; })},
        {"prompt_tokens -30", edited(0, {}, [](nlohmann::json& j) { j["prompt_tokens"] = -30; })},
        {"an id of 2^32 + id", edited(0, {}, [&](nlohmann::json& j) { j["reuse"]["tokens"][3] = past32 + p[3]; })},
        {"an id of -1", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"][3] = -1; })},
        {"an id of 7.5", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"][3] = 7.5; })},
        {"a point of 2^32 + 8", edited(8, {8}, [&](nlohmann::json& j) { j["reuse"]["have"][0] = past32 + 8; })},
        {"a point of 8.0", edited(8, {8}, [](nlohmann::json& j) { j["reuse"]["have"][0] = 8.0; })},
        {"tokens not an array", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"] = "abc"; })},
        {"have not an array", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["have"] = 8; })},
        {"an extra top-level field", edited(0, {}, [](nlohmann::json& j) { j["model"] = "x"; })},
        {"an extra reuse field", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["chunk"] = 4; })},
        {"more points than the grid holds", edited(0, {}, [](nlohmann::json& j) {
           j["reuse"]["have"] = std::vector<uint32_t>(1000, 8);
         })},
    };
    for (auto& [what, b] : typed) {
      b.what = what;
      bad.push_back(b);
    }
    uint32_t session = 100;
    for (const Bad& b : bad) {
      r.open(++session, flag::kResume, b.step, b.json);
      Message m;
      const bool got = r.answer(session, Ms(2000), &m);
      expect(got && Code(error_code(m)) == Code::kProtocol,
             std::string("reuse OPEN checks: ") + b.what + ": ERROR protocol (got " +
                 (got ? kind_name(m.h.kind) : "nothing") + ")");
      if (got && m.h.kind != Kind::Error) r.send(Kind::Close, session, 0, 0);  // each case starts with nothing open
    }
    // Unflagged, with reuse fields naming 8: the old exchange, no answer to the OPEN; its first chunk runs at 0.
    r.open(++session, 0, 0, offer(30, {8}, p));
    Message m;
    const bool early = r.answer(session, Ms(300), &m);
    r.st0.open(session);
    r.rows(session, p, 0, kReuseChunk, true);
    const bool acked = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    expect(!early && acked, std::string("reuse OPEN checks: an unflagged OPEN is not answered") +
                                (early ? " (it was)" : "") + " and its first chunk at 0 runs");
    r.send(Kind::Close, session, 0, 0);
    // A consistent flagged OPEN: ACK at 0.
    r.open(++session, flag::kResume, 0, offer(30, {}, p));
    const bool ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    for (int i = 0; i < 100 && r.s1->model.open_count() != 1; ++i) std::this_thread::sleep_for(Ms(10));
    expect(ok && r.s1->model.open_count() == 1,
           "reuse OPEN checks: a consistent OPEN gets ACK 0; refused OPENs hold nothing (" +
               std::to_string(r.s1->model.open_count()) + " open, want 1)");
  }
  g_context = 1 << 20;
}

// Two live conversations on stage 1, their chunks interleaved, in a store that holds about one of them: each
// evicts the other's older points while it runs. Both answers equal the uncached run, and a third conversation
// resumes from what is left, right.
void test_reuse_interleaved() {
  g_kv_sensitive = true;
  {
    const size_t budget = 4096;  // a 40-position prompt stores 4 states and 32 positions: 3,072 bytes
    RawStage0 r(budget);
    Standin whole(0, 1, kReuseChunk);
    Driver one(whole, nullptr);
    const auto a = prompt_of(40, 95), b = prompt_of(40, 96);
    const std::vector<uint32_t> ids[2] = {a, b};
    for (uint32_t s : {1u, 2u}) {
      r.open(s, flag::kResume, 0, offer(40, {}, ids[s - 1]));
      r.st0.open(s);
    }
    bool acks = true;
    Message m;
    for (uint32_t s : {1u, 2u}) acks = acks && r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    Pick last[2];
    bool right = acks;
    for (uint64_t pos = 0; pos < 40; pos += kReuseChunk) {
      for (uint32_t s : {1u, 2u}) {
        r.rows(s, ids[s - 1], pos, kReuseChunk, true);
        const bool final_chunk = pos + kReuseChunk == 40;
        std::vector<Pick> picks;
        right = right && r.answer(s, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
        if (right && final_chunk) right = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1;
        if (right && final_chunk) last[s - 1] = picks[0];
      }
    }
    const bool within = r.s1->reuse->bytes() <= budget && r.s1->reuse->region_in_use() <= budget;
    for (uint32_t s : {1u, 2u}) {
      const Answer u = one.generate(ids[s - 1], gen(1));
      right = right && !u.picks.empty() && u.picks[0].token == last[s - 1].token &&
              u.picks[0].digest == last[s - 1].digest;
      r.send(Kind::Close, s, 0, 0);
      r.st0.close(s);
    }
    expect(right && within, "reuse interleaved: two live conversations through evictions equal the uncached run, "
                            "the store within " + std::to_string(budget) + " bytes");
    // A third resumes b's prefix from the largest point stage 1 still holds.
    const auto c = spliced(b, 37, 40, 97);
    r.open(3, flag::kResume, 32, offer(40, {32, 24, 16, 8}, c));
    r.st0.open(3);
    const bool ack = r.answer(3, Ms(2000), &m) && m.h.kind == Kind::Ack;
    const uint64_t at = ack ? m.h.step : 0;
    bool third = ack && at >= kReuseStride;
    for (uint64_t pos = 0; third && pos < 40; pos += kReuseChunk) {
      r.rows(3, c, pos, kReuseChunk, pos >= at);
      if (pos < at) continue;
      const bool final_chunk = pos + kReuseChunk == 40;
      std::vector<Pick> picks;
      third = r.answer(3, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
      if (third && final_chunk) {
        const Answer u = one.generate(c, gen(1));
        third = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1 && picks[0].digest == u.picks[0].digest;
      }
    }
    expect(third, "reuse interleaved: a third conversation resumes from " + std::to_string(at) + ", right");
  }
  g_kv_sensitive = false;
}

// Eviction while two conversations are live: a's points, stored before b's OPEN, are pushed out by b's points while a
// is still open (b's OPEN starts a later epoch, so a's leaves are no longer protected); both answers equal the
// uncached run. Budget 3,072 bytes: one 40-token prompt's four points (768 bytes each), a's two must go.
void test_reuse_live_evict() {
  g_kv_sensitive = true;
  {
    RawStage0 r(3072);
    Standin whole(0, 1, kReuseChunk);
    Driver one(whole, nullptr);
    const auto a = prompt_of(40, 101), b = prompt_of(40, 102);
    Message m;
    const auto open = [&](uint32_t s, const std::vector<uint32_t>& p) {
      r.open(s, flag::kResume, 0, offer(40, {}, p));
      r.st0.open(s);
      return r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    };
    Pick last[2];
    const auto run = [&](uint32_t s, const std::vector<uint32_t>& p, uint64_t from, uint64_t to) {
      bool ok = true;
      for (uint64_t pos = from; ok && pos < to; pos += kReuseChunk) {
        r.rows(s, p, pos, kReuseChunk, true);
        const bool final_chunk = pos + kReuseChunk == p.size();
        std::vector<Pick> picks;
        ok = r.answer(s, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
        if (ok && final_chunk) ok = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1;
        if (ok && final_chunk) last[s - 1] = picks[0];
      }
      return ok;
    };
    bool right = open(1, a) && run(1, a, 0, 16);
    const std::vector<uint32_t> held_a = r.s1->reuse->have(a);
    expect(right && held_a == std::vector<uint32_t>{16, 8}, "reuse live evict: a's points 16 and 8 are held, a open");
    right = right && open(2, b) && run(2, b, 0, 40);
    const std::vector<uint32_t> after_b = r.s1->reuse->have(a), held_b = r.s1->reuse->have(b);
    expect(right && after_b.empty() && held_b == std::vector<uint32_t>{32, 24, 16, 8},
           "reuse live evict: b's points pushed a's out while a is open (a holds " + std::to_string(after_b.size()) +
               ", b " + std::to_string(held_b.size()) + ")");
    right = right && run(1, a, 16, 40);
    const bool within = r.s1->reuse->bytes() <= 3072 && r.s1->reuse->region_in_use() <= 3072;
    for (uint32_t s : {1u, 2u}) {
      const Answer u = one.generate(s == 1 ? a : b, gen(1));
      right = right && !u.picks.empty() && u.picks[0].token == last[s - 1].token &&
              u.picks[0].digest == last[s - 1].digest;
      r.send(Kind::Close, s, 0, 0);
      r.st0.close(s);
    }
    expect(right && within, "reuse live evict: both live answers equal the uncached run, the store within budget");
  }
  g_kv_sensitive = false;
}

// A reused prompt's prefill ROWS end at the offered length: a full chunk that crosses it is refused before it runs,
// the exact remainder runs.
void test_reuse_rows_bound() {
  RawStage0 r(1 << 20);
  const auto p32 = prompt_of(32, 103);
  const std::vector<uint32_t> p30(p32.begin(), p32.begin() + 30);
  uint32_t session = 200;
  for (const uint32_t last_rows : {4u, 2u}) {
    ++session;
    r.open(session, flag::kResume, 0, offer(30, {}, p30));
    r.st0.open(session);
    Message m;
    bool ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack;
    for (uint64_t pos = 0; ok && pos < 28; pos += kReuseChunk) {
      r.rows(session, p30, pos, kReuseChunk, true);
      ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack;
    }
    r.rows(session, last_rows == 4 ? p32 : p30, 28, last_rows, true);
    const bool got = ok && r.answer(session, Ms(2000), &m);
    if (last_rows == 4) {
      expect(got && Code(error_code(m)) == Code::kProtocol,
             std::string("reuse rows bound: rows [28, 32) of a 30-token prompt: ERROR protocol (got ") +
                 (got ? kind_name(m.h.kind) : "nothing") + ")");
    } else {
      expect(got && m.h.kind == Kind::Token, "reuse rows bound: rows [28, 30) end the prompt and answer a token");
    }
    r.send(Kind::Close, session, 0, 0);
    r.st0.close(session);
  }
}

// A copy into the store that fails fails its answer, and leaves the store as if it had not been tried: the retry
// equals the uncached run (no half-copied point is offered) and the region holds what the store accounts.
void test_reuse_copy_fail() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 71);
    r.st0.fail_state_in = 0;
    const Answer f = r.pair->generate(a, gen(12));
    std::this_thread::sleep_for(Ms(100));
    expect(f.end == Answer::End::kFailed && r.r0->region_in_use() == r.r0->bytes(),
           "reuse copy fail: a failed state copy fails the answer (" + f.why + "); region " +
               std::to_string(r.r0->region_in_use()) + " = store " + std::to_string(r.r0->bytes()) + " bytes");
    r.run(a, 0, "reuse copy fail: the retry after a failed state copy");
    const auto c = prompt_of(30, 72);
    r.st0.fail_kv_in = 0;
    const Answer g = r.pair->generate(c, gen(12));
    std::this_thread::sleep_for(Ms(100));
    expect(g.end == Answer::End::kFailed && r.r0->region_in_use() == r.r0->bytes(),
           "reuse copy fail: a failed cache copy fails the answer and gives its space back; region " +
               std::to_string(r.r0->region_in_use()) + " = store " + std::to_string(r.r0->bytes()) + " bytes");
    r.run(c, 0, "reuse copy fail: the retry after a failed cache copy");
  }
  g_kv_sensitive = false;
}

// A stage 0 whose chunk differs from stage 1's (a restart with another --max-chunk) cannot fill or use stage 1's
// store: its chunks are off stage 1's grid, so stage 1 refuses them; the stage 0 with the right chunk still resumes.
void test_reuse_chunk_change() {
  ReusePair r;
  const auto a = prompt_of(30, 81);
  r.run(a, 0, "reuse chunk: a, chunk 4");
  {
    Standin other(0, 0, 2);
    PrefixReuse ro(other, 1 << 20, kReuseStride);
    Driver d(other, r.l0.get(), &ro);
    const Answer x = d.generate(spliced(a, 27, 40, 82), gen(12));
    expect(x.end == Answer::End::kFailed && x.code == Code::kProtocol,
           "reuse chunk: a stage 0 with chunk 2 against stage 1's 4 is refused (" + x.why + ")");
  }
  std::this_thread::sleep_for(Ms(100));
  r.run(spliced(a, 27, 40, 83), 24, "reuse chunk: the chunk-4 stage 0 still resumes from 24");
}

// A stage of recurrent layers only (no per-position cache, GLM-5.3 cut inside its KDA layers): the store keeps
// states alone. Prompts that share prefixes and diverge anywhere (splits), through constant eviction: every answer
// equals the uncached run and each region holds exactly the bytes its store accounts.
void test_reuse_state_only() {
  g_kv_bytes = 0;
  {
    const size_t budget = 4 * 256;  // four states
    ReusePair r(budget, budget);
    std::mt19937 rng(11);
    std::vector<std::vector<uint32_t>> seen;
    bool right = true, held = true;
    int resumed = 0;
    for (int i = 0; i < 80; ++i) {
      std::vector<uint32_t> p;
      if (!seen.empty() && rng() % 4) {
        const auto& h = seen[rng() % seen.size()];
        const size_t keep = 1 + rng() % h.size();
        p = spliced(h, keep, keep + 1 + rng() % 24, 200 + uint32_t(i));
      } else {
        p = prompt_of(9 + rng() % 40, 300 + uint32_t(i));
      }
      seen.push_back(p);
      const Answer x = r.pair->generate(p, gen(4));
      const Answer y = r.one->generate(p, gen(4));
      right = right && x.end == Answer::End::kMaxNew && same_digests(x, y);
      resumed += x.reused > 0;
      for (int k = 0; k < 100 && r.s1->model.open_count(); ++k) std::this_thread::sleep_for(Ms(2));
      held = held && r.r0->region_in_use() == r.r0->bytes() && r.s1->reuse->region_in_use() == r.s1->reuse->bytes() &&
             r.r0->bytes() <= budget && r.s1->reuse->bytes() <= budget;
    }
    expect(right, "reuse, states only: 80 prompts sharing prefixes, every answer equals the uncached run (" +
                      std::to_string(resumed) + " resumed)");
    expect(held && resumed >= 10, "reuse, states only: each region holds exactly what its store accounts, within " +
                                      std::to_string(budget) + " bytes");
  }
  g_kv_bytes = 64;
}

// A stage of recurrent layers only: a state copy that fails stores no run for its prefix. Such a run would hold no
// budget bytes, so no eviction would ever take it; 20 failed first consults of distinct prompts leave stage 0's tree
// at its 3 runs. Earlier states stay usable, and a retry stores and resumes.
void test_reuse_state_only_copy_fail() {
  g_kv_bytes = 0;
  {
    ReusePair r;
    const auto a = prompt_of(30, 91);
    r.run(a, 0, "reuse state-only copy fail: first prompt (stores 8, 16, 24)");
    const int stored = r.r0->nodes();
    bool failed = true;
    for (uint32_t i = 0; i < 20; ++i) {
      r.st0.fail_state_in = 0;
      const Answer f = r.pair->generate(prompt_of(30, 400 + i), gen(4));
      std::this_thread::sleep_for(Ms(100));
      failed = failed && f.end == Answer::End::kFailed;
    }
    expect(failed && stored == 3 && r.r0->nodes() == stored && r.r0->region_in_use() == r.r0->bytes(),
           "reuse state-only copy fail: 20 failed state copies of distinct prompts leave stage 0's tree at " +
               std::to_string(stored) + " runs (holds " + std::to_string(r.r0->nodes()) + ")");
    // Sharing a's first 20 positions: resumes from 16, its copy at 24 fails; a's run [16, 24) stays, cut at 20.
    r.st0.fail_state_in = 0;
    const Answer s = r.pair->generate(spliced(a, 20, 30, 92), gen(4));
    std::this_thread::sleep_for(Ms(100));
    expect(s.end == Answer::End::kFailed && r.r0->nodes() == stored + 1,
           "reuse state-only copy fail: a failed copy after a shared prefix keeps only the cut (" +
               std::to_string(r.r0->nodes()) + " runs)");
    r.run(a, 24, "reuse state-only copy fail: the earlier prompt still resumes from 24");
    const auto f0 = prompt_of(30, 400);
    r.run(f0, 0, "reuse state-only copy fail: the retry of a failed prompt");
    r.run(f0, 24, "reuse state-only copy fail: the retried prompt resumes from 24");
  }
  g_kv_bytes = 64;
}

// --reuse-mb: a whole non-negative decimal number of MiB whose bytes fit; the plan plus the budget must fit too.
void test_reuse_budget_input() {
  expect(reuse_budget_bytes("0") == 0 && reuse_budget_bytes("4096") == (size_t(4096) << 20),
         "reuse budget: 0 and 4096 MiB are read");
  for (const char* bad : {"", "-1", "12abc", " 12", "+5", "0x10", "1e3", "18446744073709551615", "17592186044416"}) {
    bool refused = false;
    try {
      reuse_budget_bytes(bad);
    } catch (const std::exception&) {
      refused = true;
    }
    expect(refused, std::string("reuse budget: --reuse-mb '") + bad + "' is refused");
  }
  bool over = false;
  try {
    plan_with_reuse(std::numeric_limits<size_t>::max() - 5, size_t(1) << 20);
  } catch (const std::overflow_error&) {
    over = true;
  }
  expect(over, "reuse budget: a plan plus a budget past the largest size is refused");
  // The admission decision itself: the largest budget plus a 1-byte plan lies in size_t's last MiB, where rounding
  // up by adding 1 MiB - 1 wraps to 0 MiB and would load. It must refuse even with a huge MemAvailable.
  const size_t biggest = reuse_budget_bytes(std::to_string(std::numeric_limits<size_t>::max() >> 20));
  const size_t total = plan_with_reuse(1, biggest);
  expect(!refuse_load(long(1) << 40, total).empty(), "reuse budget: the guard refuses a plan in size_t's last MiB");
  expect(refuse_load(10240 + 5121, (size_t(5120) << 20) + 1).empty() &&
             !refuse_load(10240 + 5120, (size_t(5120) << 20) + 1).empty(),
         "reuse budget: the guard rounds a partial MiB up (5 GiB + 1 byte needs 5,121 MiB)");
}

// Speculation and context reuse are refused together: the store holds no cache of the draft layer, so a resumed
// conversation's draft layer would not have read the prefix. The driver refuses before it opens anything; stage 1
// answers a RESUME OPEN that names drafts by ERROR protocol, opening nothing; each feature alone still runs there.
void test_draft_reuse_refused() {
  const auto p = prompt_of(30, 91);
  const auto ref = standin::reference(kModel, p, 10);
  {
    Standin whole(0, 1, kReuseChunk, false, {}, never(p));
    PrefixReuse r(whole, 1 << 20, kReuseStride);
    Driver d(whole, nullptr, &r);
    bool refused = false;
    try {
      d.generate(p, drafted(10, 3));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    expect(refused && whole.open_count() == 0, "draft with reuse: the driver refuses K = 3 before it opens anything");
    const Answer a = d.generate(p, gen(10));
    expect(a.end == Answer::End::kMaxNew && a.tokens == ref, "draft with reuse: the same driver runs K = 0");
  }
  {
    RawStage0 r(1 << 20);
    nlohmann::json j = nlohmann::json::parse(offer(30, {}, p));
    j["draft"] = 3;
    r.open(200, flag::kResume, 0, j.dump());
    Message m;
    const bool got = r.answer(200, Ms(2000), &m);
    const std::string why = got && m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : "";
    expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol &&
               why.find("with drafts") != std::string::npos && r.s1->model.open_count() == 0,
           "draft with reuse: stage 1 refuses a RESUME OPEN with drafts by ERROR protocol, opening nothing (" + why +
               ")");
    // So is one naming drafts behind a field the offer's check would refuse first: the reason is still the drafts.
    r.open(204, flag::kResume, 0, R"({"prompt_tokens":30.0,"draft":3,"reuse":{"stride":8,"have":[],"tokens":[]}})");
    const bool got4 = r.answer(204, Ms(2000), &m);
    const std::string why4 = got4 && m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : "";
    expect(got4 && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol &&
               why4.find("with drafts") != std::string::npos && r.s1->model.open_count() == 0,
           "draft with reuse: stage 1 refuses \"draft\" after \"prompt_tokens\":30.0 for its drafts (" + why4 + ")");
    // The same OPEN without drafts is admitted: ACK at 0.
    r.open(201, flag::kResume, 0, offer(30, {}, p));
    const bool acked = r.answer(201, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    expect(acked, "draft with reuse: the RESUME OPEN without drafts is answered by ACK 0");
    r.send(Kind::Close, 201, 0, 0);
    for (int i = 0; i < 100 && r.s1->model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
    // An unflagged OPEN with drafts (valid: K = 3, its ids after the JSON) asks for no reuse, but this stage keeps a
    // store and so no draft layer: refused before it opens anything. Unflagged OPENs are not answered when admitted.
    r.send(Kind::Open, 202, 0, 0, open_payload(p, 3, 4096));
    const bool got2 = r.answer(202, Ms(2000), &m);
    const std::string why2 = got2 && m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : "";
    expect(got2 && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol &&
               why2.find("context reuse") != std::string::npos && r.s1->model.open_count() == 0,
           "draft with reuse: stage 1 with a store refuses an unflagged OPEN with drafts by ERROR protocol, opening "
           "nothing (" + why2 + ")");
    // The unflagged OPEN without drafts is still admitted there (no answer; the conversation is open).
    r.send(Kind::Open, 203, 0, 0, open_payload(p, 0, 4096));
    bool opened = false;
    for (int i = 0; i < 200 && !opened; ++i) {
      opened = r.s1->model.open_count() == 1;
      if (!opened) std::this_thread::sleep_for(Ms(10));
    }
    expect(opened && !r.answer(203, Ms(200), &m), "draft with reuse: an unflagged OPEN without drafts is admitted");
    r.send(Kind::Close, 203, 0, 0);
  }
}

std::vector<uint8_t> bytes_of(const std::string& s) { return std::vector<uint8_t>(s.begin(), s.end()); }

std::string error_text(const Message& m) {
  return m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : std::string();
}

// Waits up to 2 s for stage 1 to hold `want` open conversations; returns what it holds.
int open_count(RawStage0& r, int want) {
  for (int i = 0; i < 200 && r.s1->model.open_count() != want; ++i) std::this_thread::sleep_for(Ms(10));
  return r.s1->model.open_count();
}

// The OPEN header's reader keeps JSON's nesting to 32 (a value 33 deep stops it). A RESUME OPEN whose scan stops there
// cannot have "draft" ruled out, so every stage 1 refuses it (ERROR protocol, opening nothing), as it refuses one that
// is not JSON; a stage without a store answers by ACK 0 only an object read to its end without the key. An unflagged
// OPEN at the limit is unreadable (ERROR protocol); one at 32 is admitted.
void test_open_nesting() {
  g_context = 4096;
  const auto p = prompt_of(30, 47);
  // A value n deep: n arrays (or objects) inside each other, the innermost empty.
  const auto deep = [](int n, bool object) {
    std::string v = object ? "{}" : "[]";
    for (int i = 1; i < n; ++i) v = object ? "{\"a\":" + v + "}" : "[" + v + "]";
    return v;
  };
  const std::string reuse_tail = R"("reuse":{"stride":8,"have":[],"tokens":[]}})";
  struct Try {
    std::string what, json;
    bool named;  // refused for naming drafts (else: does not read to its end)
  };
  const std::vector<Try> refused = {
      {"\"draft\" after an array 32 deep", "{\"x\":" + deep(32, false) + ",\"draft\":3," + reuse_tail, true},
      {"\"draft\" after an array 33 deep", "{\"x\":" + deep(33, false) + ",\"draft\":3," + reuse_tail, false},
      {"\"draft\" after an object 33 deep", "{\"x\":" + deep(33, true) + ",\"draft\":3," + reuse_tail, false},
      {"an array 33 deep, no \"draft\"", "{\"prompt_tokens\":30,\"x\":" + deep(33, false) + "," + reuse_tail, false},
      {"text that is not JSON before the end", "{\"prompt_tokens\":30,\"x\":tru,\"draft\":3}", false},
      {"an object that does not close", "{\"prompt_tokens\":30", false},
      {"no JSON object at all (an empty payload)", "", false}};
  for (const size_t budget : {size_t(0), size_t(1) << 20}) {
    const std::string stage = budget ? "stage 1 with a store: " : "stage 1 without a store: ";
    RawStage0 r(budget);
    uint32_t session = 500;
    for (const Try& t : refused) {
      r.open(++session, flag::kResume, 0, t.json);
      Message m;
      const bool got = r.answer(session, Ms(2000), &m);
      const std::string why = got ? error_text(m) : "";
      const bool reason = budget || why.find(t.named ? "with drafts" : "ruled out") != std::string::npos;
      expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol && reason &&
                 open_count(r, 0) == 0,
             "open nesting, " + stage + "a RESUME OPEN with " + t.what + ": ERROR protocol, nothing opened (" +
                 (got ? kind_name(m.h.kind) : "nothing") + ": " + why + ")");
      if (got && m.h.kind != Kind::Error) r.send(Kind::Close, session, 0, 0);
    }
    // "draft" only inside a value (an object in 30 arrays, its 3 at depth 32) is not the OPEN's: a stage without a
    // store resumes from 0; one with a store refuses the extra field as any offer not exactly {prompt_tokens, reuse}.
    nlohmann::json j = nlohmann::json::parse(offer(30, {}, p));
    std::string nested = "{\"draft\":3}";
    for (int i = 0; i < 30; ++i) nested = "[" + nested + "]";
    const std::string inner = "{\"x\":" + nested + "," + j.dump().substr(1);
    r.open(++session, flag::kResume, 0, inner);
    Message m;
    bool got = r.answer(session, Ms(2000), &m);
    expect(got && (budget ? Code(error_code(m)) == Code::kProtocol : m.h.kind == Kind::Ack && m.h.step == 0),
           "open nesting, " + stage + "\"draft\" inside a nested value is not the OPEN's (" +
               (got ? kind_name(m.h.kind) : "nothing") + ")");
    if (got && m.h.kind == Kind::Ack) r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
    // The ordinary offer is still answered by ACK 0.
    r.open(++session, flag::kResume, 0, offer(30, {}, p));
    got = r.answer(session, Ms(2000), &m);
    expect(got && m.h.kind == Kind::Ack && m.h.step == 0 && open_count(r, 1) == 1,
           "open nesting, " + stage + "the ordinary offer after them is answered by ACK 0");
    r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
    // Unflagged: a value 33 deep is unreadable; 32 deep is admitted without drafts (no answer).
    r.send(Kind::Open, ++session, 0, 0, bytes_of("{\"prompt_tokens\":30,\"x\":" + deep(33, false) + "}"));
    got = r.answer(session, Ms(2000), &m);
    expect(got && Code(error_code(m)) == Code::kProtocol && open_count(r, 0) == 0,
           "open nesting, " + stage + "an unflagged OPEN with a value 33 deep: ERROR protocol, nothing opened");
    r.send(Kind::Open, ++session, 0, 0, bytes_of("{\"prompt_tokens\":30,\"x\":" + deep(32, true) + "}"));
    expect(open_count(r, 1) == 1 && !r.answer(session, Ms(200), &m),
           "open nesting, " + stage + "an unflagged OPEN with a value 32 deep is admitted");
    r.send(Kind::Close, session, 0, 0);
  }
}

// An allocation that fails while stage 1 admits an OPEN ends that OPEN with ERROR oom and opens nothing; the server goes
// on, and the same OPEN is admitted once memory is there. An OPEN refused before admission (the session cap, drafts
// on a stage with a store) copies nothing: the armed fault does not fire. The fault is the copy of a drafted OPEN's
// prompt, 777 ids or 3,108 bytes, a size nothing else on the path allocates.
void test_open_oom() {
  g_context = 4096;
  const auto p = prompt_of(777, 61);
  const size_t ids_bytes = p.size() * 4;
  const std::vector<uint8_t> drafted = open_payload(p, 3, 4096), plain = open_payload(p, 0, 4096);
  const auto armed = [&](RawStage0& r, uint32_t session, const std::vector<uint8_t>& payload, Message* m) {
    g_fail_fired = 0;
    g_fail_size = ids_bytes;
    r.send(Kind::Open, session, 0, 0, payload);
    const bool got = r.answer(session, Ms(2000), m);
    g_fail_size = 0;
    return got;
  };
  {
    RawStage0 r(0);
    Message m;
    bool got = armed(r, 400, drafted, &m);
    expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kOom && g_fail_fired == 1 &&
               open_count(r, 0) == 0,
           "open oom: the prompt's copy failing answers that OPEN by ERROR oom, opening nothing (" + error_text(m) +
               ", fault fired " + std::to_string(g_fail_fired.load()) + ")");
    r.send(Kind::Open, 401, 0, 0, drafted);
    r.send(Kind::Open, 402, 0, 0, plain);
    expect(open_count(r, 2) == 2 && !r.answer(401, Ms(200), &m) && !r.answer(402, Ms(200), &m),
           "open oom: the server goes on: the same drafted OPEN and an ordinary one are then admitted");
    r.send(Kind::Open, 403, 0, 0, plain);
    r.send(Kind::Open, 404, 0, 0, plain);
    const int full = open_count(r, 4);
    got = armed(r, 405, drafted, &m);
    expect(full == 4 && got && Code(error_code(m)) == Code::kOom &&
               error_text(m).find("the most it holds") != std::string::npos && g_fail_fired == 0 &&
               open_count(r, 4) == 4,
           "open oom: a drafted OPEN past the session cap is refused before its ids are copied (" + error_text(m) +
               ", fault fired " + std::to_string(g_fail_fired.load()) + ")");
    for (uint32_t s = 401; s <= 404; ++s) r.send(Kind::Close, s, 0, 0);
  }
  {
    RawStage0 r(1 << 20);
    Message m;
    const bool got = armed(r, 410, drafted, &m);
    expect(got && Code(error_code(m)) == Code::kProtocol && error_text(m).find("context reuse") != std::string::npos &&
               g_fail_fired == 0 && open_count(r, 0) == 0,
           "open oom: drafts on a stage with a store are refused before the ids are copied (fault fired " +
               std::to_string(g_fail_fired.load()) + ")");
  }
}

// The RESUME path: the offer's check copies the prompt's ids (777, 3,108 bytes) after the session cap; that copy
// failing answers the OPEN by ERROR oom, opens nothing, and the same offer then resumes from 0.
void test_resume_oom() {
  g_context = 4096;
  const auto p = prompt_of(777, 62);
  const std::string json = offer(p.size(), {}, p);
  RawStage0 r(1 << 20);
  g_fail_fired = 0;
  g_fail_size = p.size() * 4;
  r.open(420, flag::kResume, 0, json);
  Message m;
  bool got = r.answer(420, Ms(2000), &m);
  g_fail_size = 0;
  expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kOom && g_fail_fired == 1 &&
             open_count(r, 0) == 0,
         "resume oom: the offer's copy failing answers ERROR oom, opening nothing (" + error_text(m) + ", fault fired " +
             std::to_string(g_fail_fired.load()) + ")");
  r.open(421, flag::kResume, 0, json);
  got = r.answer(421, Ms(2000), &m);
  expect(got && m.h.kind == Kind::Ack && m.h.step == 0 && open_count(r, 1) == 1,
         "resume oom: the server goes on: the same offer is then answered by ACK 0");
  r.send(Kind::Close, 421, 0, 0);
}

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {{"payload", test_picks_payload}, {"single", test_single},   {"pair", test_pair},
               {"wrong", test_wrong},           {"kill", test_kill},       {"pick", test_pick},
               {"run", test_run_record},        {"cap", test_session_cap}, {"release", test_release},
               {"forced", test_forced},         {"forced-jobs", test_forced_jobs},
               {"reuse", test_reuse_hit_miss_partial}, {"reuse-bound", test_reuse_bound},
               {"reuse-restart", test_reuse_restart}, {"reuse-stage1-off", test_reuse_stage1_off},
               {"reuse-fragmented", test_reuse_fragmented_open}, {"reuse-kv-oracle", test_reuse_kv_oracle},
               {"reuse-open-checks", test_reuse_open_checks}, {"reuse-interleaved", test_reuse_interleaved},
               {"reuse-copy-fail", test_reuse_copy_fail}, {"reuse-chunk", test_reuse_chunk_change},
               {"reuse-state-only", test_reuse_state_only}, {"reuse-budget-input", test_reuse_budget_input},
               {"reuse-live-evict", test_reuse_live_evict},   {"reuse-rows-bound", test_reuse_rows_bound},
               {"reuse-state-only-copy-fail", test_reuse_state_only_copy_fail},
               {"kept", test_kept}, {"draft-single", test_draft_single}, {"draft-pair", test_draft_pair},
               {"draft-context", test_draft_context}, {"draft-states", test_draft_states},
               {"draft-reuse-refused", test_draft_reuse_refused}, {"open-nesting", test_open_nesting},
               {"open-oom", test_open_oom}, {"resume-oom", test_resume_oom}};
  int ran = 0;
  for (const Case& c : cases) {
    if (only.empty() || only == c.name) {
      c.fn();
      ++ran;
    }
  }
  if (ran == 0) {  // a misspelt case must not pass for a green run
    std::printf("no case named %s\n", only.c_str());
    return 2;
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
