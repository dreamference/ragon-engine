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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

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
class Standin final : public StageModel {
 public:
  Standin(uint32_t first, uint32_t last, uint32_t max_rows, bool skip_first = false, std::chrono::microseconds per_run = {},
          uint32_t stages = 2)
      : stages_(stages), first_(first), last_(last), max_rows_(max_rows), skip_first_(skip_first), per_run_(per_run),
        rows_(size_t(max_rows) * kModel.floats()), kv_sensitive_(g_kv_sensitive), kv_bytes_(g_kv_bytes),
        context_(g_context) {}
  // Faults: the n-th next cache or state store throws (0: the next one); a restore flips the cache value of one
  // earlier position (a corrupted entry the tokens must show).
  int fail_kv_in = -1, fail_state_in = -1, corrupt_restore_pos = -1;
  // The next restores that throw. Each leaves what a real one can: wrong history at position 0, which position() does
  // not show and only a newly opened conversation is free of.
  std::atomic<int> fail_restores{0};
  uint64_t max_context() const override { return context_; }
  uint32_t row_bytes() const override { return kModel.row_bytes; }
  uint32_t max_rows() const override { return max_rows_; }
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ + 1 == stages_; }
  void open(uint32_t s) override {
    hist_[s] = std::vector<History>(last_ - first_ + 1);
    open_ = int(hist_.size());
  }
  void close(uint32_t s) override {
    hist_.erase(s);
    open_ = int(hist_.size());
  }
  int open_count() const { return open_; }  // readable from another thread
  bool knows(uint32_t s) const override { return hist_.count(s) != 0; }
  uint64_t position(uint32_t s) const override { return hist_.at(s)[0].end(); }
  std::function<void()> before_tokens;
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    if (before_tokens) before_tokens();
    for (uint32_t i = 0; i < n; ++i) kModel.embed(tokens[i], rows_.data() + size_t(i) * kModel.floats());
    apply(s, n);
  }
  void run_rows(uint32_t s, const uint8_t* rows, uint32_t n) override {
    std::memcpy(rows_.data(), rows, size_t(n) * kModel.row_bytes);
    apply(s, n);
  }
  void read_rows(uint8_t* rows) override { std::memcpy(rows, rows_.data(), size_t(n_) * kModel.row_bytes); }
  Pick pick() override {
    const float* row = rows_.data() + size_t(n_ - 1) * kModel.floats();
    return {kModel.sample(row), 0.f, fnv1a(row, kModel.row_bytes)};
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
    if (fail_restores > 0) {
      --fail_restores;
      for (History& x : h) x.prefix[0] ^= 0x5a5a;
      throw std::runtime_error("reuse restore: copy failed");
    }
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

 private:
  void apply(uint32_t s, uint32_t n) {
    if (n > max_rows_) throw std::invalid_argument("more rows than a run takes");
    std::vector<History>& h = hist_.at(s);
    const uint64_t pos = h[0].end();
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
  }
  uint32_t stages_, first_, last_, max_rows_;
  bool skip_first_;
  std::chrono::microseconds per_run_;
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

// Stage 1 on its own thread behind a listening link; destroyed = killed.
struct Stage1 {
  std::unique_ptr<Link> link;
  Standin model;
  std::unique_ptr<PrefixReuse> reuse;  // with reuse_bytes > 0
  std::unique_ptr<StageServer> server;
  std::thread thread;
  Stage1(const OwnKey& k1, const OwnKey& k0, uint16_t port, uint32_t chunk, bool skip_first = false,
         std::chrono::microseconds per_run = {}, size_t reuse_bytes = 0, uint32_t stride = 0)
      : link(std::make_unique<Link>(config(1, true, k1, k0, port))), model(1, 1, chunk, skip_first, per_run) {
    if (reuse_bytes) reuse = std::make_unique<PrefixReuse>(model, reuse_bytes, stride);
    server = std::make_unique<StageServer>(model, *link, StageServer::kMaxSessions, reuse.get());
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

// A chain of real StageServers and pinned loopback links around deterministic CPU stage models.
struct ChainStage {
  Standin model;
  std::unique_ptr<Link> incoming, outgoing;
  std::unique_ptr<StageServer> server;
  std::thread thread;
  ChainStage(uint32_t index, uint32_t count, Ms delay)
      : model(index, index, 3, false, delay, count) {}
  ~ChainStage() {
    if (server) server->stop();
    if (thread.joinable()) thread.join();
  }
};

struct Chain {
  std::vector<std::unique_ptr<ChainStage>> nodes;
  std::vector<OwnKey> keys;
  std::vector<uint16_t> ports;  // each stage's listening port, kept over a restart
  uint32_t count, refuse_at;
  Ms final_delay;
  Chain(uint32_t count, uint32_t refuse_at = 0, Ms final_delay = {})
      : nodes(count), keys(count), ports(count), count(count), refuse_at(refuse_at), final_delay(final_delay) {
    for (auto& k : keys) k = key();
    for (uint32_t n = count; n-- > 0;) start(n);
  }
  // As the pair tool starts a stage: the next stage first, then the listener for the previous one.
  void start(uint32_t n) {
    auto& node = nodes[n] = std::make_unique<ChainStage>(n, count, n + 1 == count ? final_delay : Ms(0));
    if (n + 1 < count) {
      auto cfg = config(n, false, keys[n], keys[n+1], ports[n+1]);
      cfg.me.stages = count;
      if (final_delay.count()) cfg.max_message = cfg.window = 3 * kModel.row_bytes;
      node->outgoing = std::make_unique<Link>(cfg);
      if (!node->outgoing->wait_up(Ms(3000))) throw std::runtime_error("test stage did not connect");
    }
    if (n > 0) {
      auto cfg = config(n, true, keys[n], keys[n-1], ports[n]);
      cfg.me.stages = count;
      if (final_delay.count()) cfg.max_message = cfg.window = 3 * kModel.row_bytes;
      node->incoming = std::make_unique<Link>(cfg);
      ports[n] = node->incoming->port();
      node->server = std::make_unique<StageServer>(node->model, *node->incoming, n == refuse_at ? 0 : 1,
                                                   nullptr, node->outgoing.get());
      node->thread = std::thread([server = node->server.get()] { server->run(); });
    }
  }

  // Killed, not stopped: its links go first, so no CANCEL or ERROR of its own reaches a neighbour.
  void kill(uint32_t n) {
    if (nodes[n]->incoming) nodes[n]->incoming->stop();
    if (nodes[n]->outgoing) nodes[n]->outgoing->stop();
    nodes[n].reset();
  }

  Answer generate(const std::vector<uint32_t>& p, uint32_t tokens) {
    Driver d(nodes[0]->model, nodes[0]->outgoing.get());
    auto g = gen(tokens);
    g.confirm_admission = true;
    return d.generate(p, g);
  }
  bool released() const {
    const auto end = std::chrono::steady_clock::now() + Ms(1500);
    do {
      if (std::all_of(nodes.begin(), nodes.end(), [](const auto& n) { return !n || !n->model.open_count(); }))
        return true;
      std::this_thread::sleep_for(Ms(5));
    } while (std::chrono::steady_clock::now() < end);
    return false;
  }
};

void test_chain_order() {
  const auto p = prompt_of(11, 2);
  for (uint32_t count : {2u, 3u, 4u}) {
    Chain chain(count);
    Standin whole(0, count-1, 3, false, {}, count);
    Driver oracle(whole, nullptr);
    const auto a = chain.generate(p, 14), b = oracle.generate(p, gen(14));
    const auto expected = standin::reference({kModel.row_bytes, count, kModel.vocab}, p, 14);
    expect(a.end == Answer::End::kMaxNew && a.tokens == expected && a.picks.size() == b.picks.size() &&
           std::equal(a.picks.begin(), a.picks.end(), b.picks.begin(),
                      [](const Pick& x, const Pick& y) { return x.digest == y.digest; }),
           std::to_string(count) + " stages: ordered prefill and decode equal the whole model");
    expect(chain.released(), "CLOSE frees every hop");
  }
}

void test_chain_refuse() {
  for (uint32_t count : {2u, 3u, 4u}) {
    for (uint32_t refused = 1; refused < count; ++refused) {
      Chain chain(count, refused);
      const auto a = chain.generate(prompt_of(5, 1), 2);
      expect(a.end == Answer::End::kFailed && a.code == Code::kOom && a.tokens.empty() &&
             a.why.find("stage " + std::to_string(refused)) != std::string::npos &&
             std::all_of(chain.nodes.begin(), chain.nodes.end(), [](const auto& n) { return n->model.rows_run() == 0; }),
             "stage " + std::to_string(refused) + " refuses before any prompt rows run");
      expect(chain.released(), "admission refusal rolls back previously opened stages");
    }
  }
}

void test_chain_loss() {
  for (uint32_t count : {2u, 3u, 4u}) {
    Chain chain(count);
    const uint32_t lost = count == 4 ? 2 : 1;
    const auto p = prompt_of(3, 5);
    chain.nodes[0]->model.before_tokens = [&] {
      if (chain.nodes[0]->model.rows_run() == p.size()) chain.nodes[lost].reset();
    };
    const auto start = std::chrono::steady_clock::now();
    const auto a = chain.generate(p, 4);
    expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost && a.tokens.size() == 1 &&
           (lost == 1 || a.why.find("stage 2") != std::string::npos) &&
           std::chrono::steady_clock::now() - start < Ms(2500),
           std::to_string(count) + " stages: active receiver loss reaches the driver before its deadline");
    expect(chain.released(), "loss frees surviving stages");
  }
}

// The middle stage of three between two bare links: stage 0 and stage 2 are this test, so every frame that crosses
// the middle is seen on both sides. Nothing else joins the ends.
void test_chain_relay() {
  const OwnKey k0 = key(), k1 = key(), k2 = key();
  auto cfg = [](uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port) {
    auto c = config(stage, listen, own, peer, port);
    c.me.stages = 3;
    return c;
  };
  Link last(cfg(2, true, k2, k1, 0));
  ChainStage middle(1, 3, Ms(0));
  middle.outgoing = std::make_unique<Link>(cfg(1, false, k1, k2, last.port()));
  if (!middle.outgoing->wait_up(Ms(3000))) throw std::runtime_error("relay fixture: the middle did not connect");
  middle.incoming = std::make_unique<Link>(cfg(1, true, k1, k0, 0));
  middle.server = std::make_unique<StageServer>(middle.model, *middle.incoming, 4, nullptr, middle.outgoing.get());
  middle.thread = std::thread([&] { middle.server->run(); });
  Link first(cfg(0, false, k0, k1, middle.incoming->port()));
  if (!first.wait_up(Ms(3000)) || !last.wait_up(Ms(3000))) throw std::runtime_error("relay fixture did not connect");

  auto take = [](Link& l, Message* m, Ms wait = Ms(2000)) {
    const auto end = std::chrono::steady_clock::now() + wait;
    for (Event e; l.next(&e, std::max(Ms(0), std::chrono::duration_cast<Ms>(end - std::chrono::steady_clock::now())));)
      if (e.type == Event::Type::kMessage) {
        *m = std::move(e.msg);
        return true;
      }
    return false;
  };
  auto header = [](Kind kind, uint32_t session, uint64_t step = 0, uint32_t rows = 0, uint32_t flags = 0) {
    Header h;
    h.kind = kind;
    h.session = session;
    h.step = step;
    h.rows = rows;
    h.flags = flags;
    return h;
  };
  const auto put = [](Link& l, const Header& h, std::vector<uint8_t> payload = {}) {
    return l.send(l.epoch(), h, std::move(payload), Ms(1000)) == Code::kNone;
  };
  // A reply sent by stage 2 arrives at stage 0 unchanged but for the session number of the hop.
  auto relayed = [&](const Header& reply, const std::vector<uint8_t>& payload, uint32_t session) {
    Message m;
    return put(last, reply, payload) && take(first, &m) && m.h.kind == reply.kind && m.h.session == session &&
           m.h.step == reply.step && m.h.rows == reply.rows && m.h.flags == reply.flags && m.payload == payload;
  };
  auto open = [&](uint32_t session, Message* m) {
    const std::string json = "{\"prompt_tokens\":2}";
    return put(first, header(Kind::Open, session, 0, 0, flag::kResume), {json.begin(), json.end()}) &&
           take(last, m) && m->h.kind == Kind::Open && m->h.flags == flag::kResume &&
           m->payload == std::vector<uint8_t>(json.begin(), json.end());
  };

  Message m;
  const uint32_t up = 77;  // the hops number their sessions apart
  const bool opened = open(up, &m) && m.h.session != up;
  expect(opened, "relay: OPEN goes down under the hop's own session");
  if (!opened) return;
  const uint32_t down = m.h.session;
  expect(relayed(header(Kind::Ack, down), {}, up), "relay: the admission ACK returns 2 to 1 to 0");
  const std::vector<uint8_t> row(kModel.row_bytes);
  expect(put(first, header(Kind::Rows, up, 0, 1), row) && take(last, &m) && m.h.kind == Kind::Rows &&
         m.h.session == down && m.h.step == 0 && m.h.rows == 1 && m.h.flags == 0 && m.payload.size() == row.size(),
         "relay: ROWS go down after the middle layers");
  expect(relayed(header(Kind::Ack, down, 0), {}, up), "relay: a chunk's ACK returns 2 to 1 to 0");
  expect(put(first, header(Kind::Rows, up, 1, 1, flag::kFinal), row) && take(last, &m) &&
         m.h.session == down && m.h.step == 1 && m.h.flags == flag::kFinal, "relay: FINAL reaches the last stage");
  expect(relayed(header(Kind::Token, down, 1, 1, flag::kEos | flag::kStop), encode_picks({{42, 0.5f, 0x1234567890abcdefull}}), up),
         "relay: the terminal TOKEN, its flags and its pick return 2 to 1 to 0");
  expect(put(first, header(Kind::Close, up)) && take(last, &m) && m.h.kind == Kind::Close && m.h.session == down,
         "relay: CLOSE goes down");
  expect(put(last, header(Kind::Token, down, 1, 1), encode_picks({{1, 0.f, 0}})) && !take(first, &m, Ms(200)),
         "relay: a reply to a closed conversation stops at the middle");

  std::vector<uint8_t> error(4);
  const uint32_t code = uint32_t(Code::kContextLimit);
  std::memcpy(error.data(), &code, 4);
  for (char c : std::string("stage 2: full")) error.push_back(uint8_t(c));
  const bool reopened = open(up + 1, &m) && m.h.session != down;
  expect(reopened, "relay: the next conversation opens under a new session");
  if (!reopened) return;
  const uint32_t second = m.h.session;
  // Checked before the ACK is sent: the link keeps the order of one session's frames, not of two sessions'.
  expect(put(last, header(Kind::Token, down, 1, 1), encode_picks({{1, 0.f, 0}})) && !take(first, &m, Ms(200)),
         "relay: a late reply to the closed conversation never reaches the next one");
  expect(relayed(header(Kind::Ack, second), {}, up + 1), "relay: the next conversation is admitted after it");
  expect(relayed(header(Kind::Error, second), error, up + 1),
         "relay: the last stage's ERROR returns with its code and reason");
  expect(take(last, &m) && m.h.kind == Kind::Cancel, "relay: the failed conversation is cancelled below");
  expect(open(up + 2, &m) && put(first, header(Kind::Cancel, up + 2)), "relay: a third conversation opens");
  const uint32_t cancelled = m.h.session;
  expect(take(last, &m) && m.h.kind == Kind::Cancel && m.h.session == cancelled, "relay: CANCEL goes down");
  // CLOSE only goes down (ROWS from below already fail the link's own check and end the connection).
  uint32_t refused = 0;
  expect(open(up + 3, &m) && put(last, header(Kind::Close, m.h.session)) && take(first, &m) &&
         m.h.kind == Kind::Error && m.h.session == up + 3 && m.payload.size() >= 4 &&
         (std::memcpy(&refused, m.payload.data(), 4), Code(refused) == Code::kProtocol),
         "relay: a frame from below that is no reply is refused, not relayed");
  const auto end = std::chrono::steady_clock::now() + Ms(1500);
  while (middle.model.open_count() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(Ms(5));
  expect(middle.model.open_count() == 0, "relay: the middle stage holds nothing afterwards");
}

// The middle of three stages is lost in the prompt and in the answer: both ends free the conversation, an answer
// meanwhile fails at once, and the stage that comes back on its port serves the next one.
void test_chain_restart() {
  Chain chain(3);
  const auto prompt = prompt_of(7, 5);
  const auto expected = standin::reference({kModel.row_bytes, 3, kModel.vocab}, prompt, 12);
  const auto answers = [&](const std::string& what) {
    const auto a = chain.generate(prompt, 12);
    expect(a.end == Answer::End::kMaxNew && a.tokens == expected, what + (a.why.empty() ? "" : " (" + a.why + ")"));
  };
  answers("restart: the chain answers before the loss");
  const Link* const upper = chain.nodes[0]->outgoing.get();
  for (const bool decoding : {false, true}) {
    const std::string when = decoding ? "restart, decode: " : "restart, prefill: ";
    const uint64_t at = chain.nodes[0]->model.rows_run() + (decoding ? prompt.size() + 2 : 3);
    chain.nodes[0]->model.before_tokens = [&] {
      if (chain.nodes[1] && chain.nodes[0]->model.rows_run() >= at) chain.kill(1);
    };
    const auto start = std::chrono::steady_clock::now();
    const auto lost = chain.generate(prompt, 12);
    expect(lost.end == Answer::End::kFailed && lost.code == Code::kPeerLost && !chain.nodes[1] &&
           lost.tokens.size() == (decoding ? 3u : 0u) && std::chrono::steady_clock::now() - start < Ms(2500),
           when + "the loss ends the answer before its deadline (" + std::to_string(lost.tokens.size()) + " tokens, " +
               code_name(lost.code) + ")");
    expect(chain.released(), when + "stages 0 and 2 free the conversation while the middle is away");
    const auto down = std::chrono::steady_clock::now();
    const auto away = chain.generate(prompt, 12);
    expect(away.end == Answer::End::kFailed && away.code == Code::kPeerLost && away.tokens.empty() &&
           std::chrono::steady_clock::now() - down < Ms(500), when + "an answer meanwhile fails at once");
    chain.nodes[0]->model.before_tokens = {};
    chain.start(1);
    // The returned stage's own end first: stage 0 may have redialled the old listener as it went away.
    expect(chain.nodes[1]->incoming->wait_up(Ms(3000)) && chain.nodes[0]->outgoing->wait_up(Ms(3000)) &&
           chain.nodes[0]->outgoing.get() == upper,
           when + "stage 0's link comes back by itself");
    answers(when + "the next answer equals the reference");
    expect(chain.released(), when + "every stage is free again");
  }
}

void test_chain_backpressure() {
  // Three chunks fill the one-chunk window behind a slow final stage.
  const auto prompt = prompt_of(9, 2);
  Chain chain(4, 0, Ms(1250));
  const auto answer = chain.generate(prompt, 1);
  const auto expected = standin::reference({kModel.row_bytes, 4, kModel.vocab}, prompt, 1);
  expect(answer.end == Answer::End::kMaxNew && answer.tokens == expected,
         "four stages: a blocked prefill hop waits for credit and returns the reference token");
  expect(chain.released(), "slow prefill releases all stages");
}

// Made-up readings of a Windows box. Each refusing case breaks one limit only, so its reason names that limit.
void test_dedicated_admission() {
  // At the DXGI floor, charge at least 256 MiB of other use even when the adapter reports only 100.
  const long total = 98304;
  const size_t plan = size_t(total - 256 - 12288) << 20;
  const StageMemory box{10240, total - 100, total - 256 - 12288 + 10240, true, total, 1 << 20};
  expect(box.refusal(plan).empty(), "windows box: a plan at every limit loads");
  const auto refused = [](StageMemory m, size_t planned, const std::string& reason, const std::string& what) {
    const std::string why = m.refusal(planned);
    expect(why.rfind(reason, 0) == 0, "windows box: " + what + " refuses: " + why);
  };
  const auto with = [&](long StageMemory::*field, long mb) {
    StageMemory m = box;
    m.*field = mb;
    return m;
  };

  refused(with(&StageMemory::host_mb, 10239), plan, "host memory: 10239 MiB", "host memory one MiB under 10 GiB");
  refused(with(&StageMemory::commit_mb, box.commit_mb - 1), plan, "system commit: ", "commit one MiB under 10 GiB");
  refused(with(&StageMemory::dedicated_mb, total - 257), plan, "dedicated GPU memory: the stage plans",
          "dedicated memory one MiB under the 12 GiB reserve");
  StageMemory roomy = box;
  roomy.commit_mb = 1 << 20;
  refused(roomy, plan + 1, "dedicated GPU memory: the stage plans", "a plan one byte over the 256 MiB charged for other use");
  expect(roomy.refusal(plan + 1).find("short by 1 MiB") != std::string::npos, "windows box: the refusal says the shortfall");

  // A smaller carve-out refuses whatever the plan.
  const size_t small = size_t(1) << 30;
  refused({20480, 98303, 40960, true, 98303, 40960}, small,
          "dedicated GPU memory: the adapter has 98303 MiB", "one MiB below the DXGI floor");
  refused({20480, 65360, 40960, true, 65360, 40960}, small,
          "dedicated GPU memory: the adapter has 65360 MiB", "a 64 GiB carve-out");
  StageMemory larger = roomy;
  larger.dedicated_mb += 1024;
  larger.dedicated_total_mb += 1024;
  expect(larger.refusal(plan + (size_t(1024) << 20)).empty(), "use measured capacity above the floor");
  refused(with(&StageMemory::process_commit_mb, box.commit_mb - 1), plan, "process commit: ", "a process cap");

  refused(with(&StageMemory::host_mb, -1), plan, "cannot read available host memory", "an unreadable host counter");
  refused(with(&StageMemory::commit_mb, -1), plan, "cannot read available system commit", "an unreadable commit counter");
  for (auto field : {&StageMemory::dedicated_mb, &StageMemory::dedicated_total_mb})
    refused(with(field, -1), plan, "cannot read the GPU's dedicated memory", "an unreadable dedicated counter");
  refused(roomy, ~size_t(0), "dedicated GPU memory: the stage plans", "a plan in size_t's last MiB");

  expect(with(&StageMemory::commit_mb, 100).available_mb() == 100 && with(&StageMemory::host_mb, -1).available_mb() == -1,
         "windows box: the watchdog reads the scarcest of the three");
  expect(StageMemory{10240 + 64}.refusal(size_t(64) << 20).empty() &&
             StageMemory{10240 + 63}.refusal(size_t(64) << 20) == refuse_load(10240 + 63, size_t(64) << 20),
         "elsewhere host memory alone decides, with the same words");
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
  // The new stage's end first: stage 0 may have redialled the old listener as it went away.
  expect(s1->link->wait_up(Ms(5000)) && l0.wait_up(Ms(5000)), "kill: the link comes back by itself");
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

// Both stages take their settings from the same options (link_manifest). Equal ones connect; a pair that holds its
// weights differently is refused at HELLO, whichever side dials, and so is a resume of the other form's answers.
void test_weights_setting() {
  PairSettings bf16;
  bf16.ckpt = {{"revision", "r1"}, {"digest", "0011"}};
  bf16.cut = 24;
  bf16.layers = 45;
  bf16.chunk = 512;
  expect(bf16.weights == ragon::Glm53WeightFormat::kBf16, "weights: a pair that names no form holds bf16");
  PairSettings w8 = bf16;
  w8.weights = ragon::Glm53WeightFormat::kW8;
  auto connects = [](const PairSettings& s0, const PairSettings& s1, std::string* why) {
    const OwnKey k0 = key(), k1 = key();
    LinkConfig c1 = config(1, true, k1, k0, 0);
    c1.me.manifest = link_manifest(s1);
    Link l1(c1);
    LinkConfig c0 = config(0, false, k0, k1, l1.port());
    c0.me.manifest = link_manifest(s0);
    Link l0(c0);
    const bool up = l0.wait_up(Ms(1000));
    *why = l0.stats().last_failure + " / " + l1.stats().last_failure;
    return up;
  };
  std::string why;
  expect(connects(w8, w8, &why) && connects(bf16, bf16, &why), "weights: a pair with one setting connects");
  expect(!connects(w8, bf16, &why) && why.find("manifest") != std::string::npos,
         "weights: stage 0 w8 against stage 1 bf16 is refused (" + why + ")");
  expect(!connects(bf16, w8, &why) && why.find("manifest") != std::string::npos,
         "weights: stage 0 bf16 against stage 1 w8 is refused");
  const PairJob a{"p1", "low", {1, 2}, 16, ""};
  nlohmann::ordered_json line;
  line["prompt_id"] = a.id;
  line["effort"] = a.effort;
  line["run"] = run_identity(w8, "aa");
  line["prompt_sha256"] = ids_sha256(a.tokens);
  line["max_new"] = a.max_new;
  line["ids"] = {3};
  std::istringstream same(line.dump());
  expect(read_answered(same, run_identity(w8, "aa")).size() == 1, "weights: a resume with the same setting is kept");
  expect(refused([&] { std::istringstream in(line.dump()); read_answered(in, run_identity(bf16, "aa")); }, "weights"),
         "weights: a resume with the other setting is refused");
  // A shared split names every cut and the chunk beside the weights; the Spark pair's record has no such key.
  PairSettings cuts = bf16;
  cuts.stage_cuts = {8, 24};
  expect(link_manifest(cuts).find(" stage cuts [8,24] of 45 weights bf16 chunk 512") != std::string::npos,
         "weights: a shared split's manifest (" + link_manifest(cuts) + ")");
  expect(run_identity(cuts, "aa").at("stage_cuts") == cuts.stage_cuts && !run_identity(w8, "aa").contains("stage_cuts"),
         "weights: only a shared split's run names its cuts");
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
  // A key only one of the two has (a file of a build that had another setting) is refused either way round.
  nlohmann::ordered_json extra = run;
  extra["linear"] = "blocked";
  expect(refused([&] { std::istringstream in(line(a, extra)); read_answered(in, run); }, "keys this run does not") &&
             refused([&] { std::istringstream in(line(a, run)); read_answered(in, extra); }, "linear missing"),
         "run record: a key only the file or only the run has is refused");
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
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const fs::path dir = fs::temp_directory_path() / ("pair-tests-ckpt-" + std::to_string(pid));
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
  // One run writes an answer file at a time; the lock goes with the run, and what it wrote stays.
  const std::string out = (dir / "answers.jsonl").string();
  {
    const auto held = open_answers(out);
    std::fputs("kept\n", held.file.get());
    expect(refused([&] { open_answers(out); }, "another run"), "run record: a second writer of --out is refused");
  }
  {
    const auto next = open_answers(out);
    expect(next.text == "kept\n", "run record: --out is read from its beginning");
    std::fputs("more\n", next.file.get());
  }
  std::stringstream text;
  text << std::ifstream(out).rdbuf();
  expect(text.str() == "kept\nmore\n", "run record: the next run appends to --out");
  const auto unreadable = [](const std::string& path, const std::string& says) {
    try {
      open_answers(path);
    } catch (const std::exception& e) {
      return std::string(e.what()).rfind(says, 0) == 0;
    }
    return false;
  };
  expect(unreadable(dir.string(), "cannot open"), "run record: a directory as --out is refused");
#ifdef __linux__  // this file opens for reading and appending, and its first read fails
  expect(unreadable("/proc/self/mem", "cannot read"), "run record: a failed read of --out is refused");
#endif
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

bool same_digests(const Answer& a, const Answer& b) {
  if (a.picks.size() != b.picks.size()) return false;
  for (size_t i = 0; i < a.picks.size(); ++i)
    if (a.picks[i].digest != b.picks[i].digest || a.picks[i].token != b.picks[i].token) return false;
  return true;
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
  expect(r.s1->link->wait_up(Ms(5000)) && r.l0->wait_up(Ms(5000)),
         "reuse restart: the link comes back to the new stage 1");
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

// A stage 1 without reuse still answers an OPEN that carries the reuse fields (resume from 0) instead of leaving
// stage 0 waiting; the pair tool's manifest keeps such a pair from connecting at all.
void test_reuse_stage1_off() {
  ReusePair r(1 << 20, 0, false);
  const auto a = prompt_of(30, 41);
  r.run(a, 0, "reuse, stage 1 without: a");
  r.run(spliced(a, 27, 40, 42), 0, "reuse, stage 1 without: resumes from 0, right");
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

// A restore that fails, on either stage or on a single process, costs the consult its reuse and nothing else: the same
// generate() reads the whole prompt and gives the uncached answer, and the next one resumes again.
void test_reuse_restore_fail() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 81);
    r.run(a, 0, "reuse restore fail: a");
    // Both hold 8, 16 and 24: a failure at 24 goes to 0, not to 16.
    r.s1->model.fail_restores = 1;
    r.run(spliced(a, 27, 40, 82), 0, "reuse restore fail: stage 1 fails");
    r.run(spliced(a, 27, 40, 83), 24, "reuse restore fail: the consult after stage 1's failure");
    r.st0.fail_restores = 1;
    r.run(spliced(a, 27, 40, 84), 0, "reuse restore fail: stage 0 fails, stage 1 already resumed");
    r.run(spliced(a, 27, 40, 85), 24, "reuse restore fail: the consult after stage 0's failure");
    // More in a row than stage 1 holds conversations: an abandoned one left open there would refuse the rest.
    for (uint32_t i = 0; i < StageServer::kMaxSessions + 2; ++i) {
      r.st0.fail_restores = 1;
      r.run(spliced(a, 27, 40, 90 + i), 0, "reuse restore fail: stage 0's failure " + std::to_string(i + 1) + " in a row");
    }
    r.run(a, 24, "reuse restore fail: a resumes after all of them");
    for (int i = 0; i < 100 && (r.st0.open_count() || r.s1->model.open_count()); ++i) std::this_thread::sleep_for(Ms(5));
    expect(r.st0.open_count() == 0 && r.s1->model.open_count() == 0,
           "reuse restore fail: no conversation is left behind (stage 0 holds " + std::to_string(r.st0.open_count()) +
               ", stage 1 " + std::to_string(r.s1->model.open_count()) + ")");
    Standin solo(0, 1, kReuseChunk);
    PrefixReuse rs(solo, 1 << 20, kReuseStride);
    Driver d(solo, nullptr, &rs);
    d.generate(a, gen(12));
    const auto b = spliced(a, 27, 40, 86);
    solo.fail_restores = 1;
    const Answer f = d.generate(b, gen(12)), again = d.generate(b, gen(12)), plain = r.one->generate(b, gen(12));
    expect(f.end == Answer::End::kMaxNew && f.reused == 0 && same_digests(f, plain) && again.reused == 32 &&
               same_digests(again, plain) && solo.open_count() == 0,
           "reuse restore fail: a single process reads the prompt again (" + f.why + "), then resumes at " +
               std::to_string(again.reused));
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

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {{"chain-order", test_chain_order}, {"chain-refuse", test_chain_refuse},
               {"chain-loss", test_chain_loss}, {"chain-relay", test_chain_relay}, {"chain-restart", test_chain_restart},
               {"chain-backpressure", test_chain_backpressure}, {"dedicated-admission", test_dedicated_admission},
               {"payload", test_picks_payload}, {"single", test_single},   {"pair", test_pair},
               {"wrong", test_wrong},           {"kill", test_kill},       {"pick", test_pick},
               {"run", test_run_record},        {"weights", test_weights_setting},
               {"cap", test_session_cap}, {"release", test_release},
               {"forced", test_forced},         {"forced-jobs", test_forced_jobs},
               {"reuse", test_reuse_hit_miss_partial}, {"reuse-bound", test_reuse_bound},
               {"reuse-restart", test_reuse_restart}, {"reuse-stage1-off", test_reuse_stage1_off},
               {"reuse-fragmented", test_reuse_fragmented_open}, {"reuse-kv-oracle", test_reuse_kv_oracle},
               {"reuse-open-checks", test_reuse_open_checks}, {"reuse-interleaved", test_reuse_interleaved},
               {"reuse-copy-fail", test_reuse_copy_fail}, {"reuse-restore-fail", test_reuse_restore_fail},
               {"reuse-chunk", test_reuse_chunk_change},
               {"reuse-state-only", test_reuse_state_only}, {"reuse-budget-input", test_reuse_budget_input},
               {"reuse-live-evict", test_reuse_live_evict},   {"reuse-rows-bound", test_reuse_rows_bound},
               {"reuse-state-only-copy-fail", test_reuse_state_only_copy_fail}};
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
