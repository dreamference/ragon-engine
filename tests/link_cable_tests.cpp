// The direct cable of two DGX Sparks (docs/stage-link.md section 8) without a card: two links over real TLS on loopback
// agree on a stand-in of link/cable.hpp, which copies from one link's buffers into the other's as the card would. The
// answers are compared with one process computing alone; the stand-in keeps what was opened, when, and for how long.
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <openssl/ssl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "link/cable.hpp"
#include "link/frame.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using namespace ragon::link::standin;
using Clock = std::chrono::steady_clock;
using Use = LinkStats::CableUse;

// Every socket this process makes, binds or listens on.
static std::atomic<int> g_sockets{0}, g_binds{0}, g_listens{0};
template <class F>
static F* system_call(const char* name) { return reinterpret_cast<F*>(dlsym(RTLD_NEXT, name)); }
extern "C" int socket(int family, int type, int protocol) noexcept(noexcept(::socket(0, 0, 0))) {
  static const auto real = system_call<int(int, int, int)>("socket");
  ++g_sockets;
  return real(family, type, protocol);
}
extern "C" int bind(int fd, const sockaddr* a, socklen_t size) noexcept(noexcept(::bind(0, nullptr, 0))) {
  static const auto real = system_call<int(int, const sockaddr*, socklen_t)>("bind");
  ++g_binds;
  return real(fd, a, size);
}
extern "C" int listen(int fd, int backlog) noexcept(noexcept(::listen(0, 0))) {
  static const auto real = system_call<int(int, int)>("listen");
  ++g_listens;
  return real(fd, backlog);
}

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

double since_ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool until(const std::function<bool()>& done, int ms = 5000) {
  for (const auto t = Clock::now(); since_ms(t) < ms; std::this_thread::sleep_for(Ms(1)))
    if (done()) return true;
  return done();
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---------------------------------------------------------------------------------------------------------------
class StandCable;

// The cable and what both cards know of each other.
struct Wire {
  struct Range {
    uint8_t* at = nullptr;
    size_t bytes = 0;
  };
  struct Opened {
    CableBuffers buffers;
    CableEnd end;
  };
  std::mutex mu;
  std::map<uint32_t, StandCable*> queues;
  std::map<uint32_t, Range> keys;  // the memory that is open now
  std::vector<Opened> opened;      // everything that ever was
  uint32_t next = 100;
  int writes = 0;
  int cut_at = -1;      // this write is cut in the middle, and nothing passes after it
  int vanish_at = -1;   // from this write on nothing arrives, and no failure is told
  bool cut = false;
  bool held = false;    // what arrives is not shown before release()
  int lie_at = -1;      // this write is told with another frame number, or with another length when `lie_bytes`
  bool lie_bytes = false;
  uint32_t flood = 0;   // the queue that is told of so many writes without a frame, each time it is asked
  uint64_t flooded = 0;
  Ms poll_takes{0};     // so what comes next is there before the link has read what it has
  size_t unread = 0;    // the most arrivals a link still held when it asked for more

  // Whether memory can still be written with `key`.
  bool takes(uint32_t key) {
    std::lock_guard lk(mu);
    return keys.count(key) != 0;
  }
  size_t open_keys() {
    std::lock_guard lk(mu);
    return keys.size();
  }
  int written() {
    std::lock_guard lk(mu);
    return writes;
  }
  void hold(bool on);
};

class StandCable : public Cable {
 public:
  StandCable(Wire& wire, const CableBuffers& b, Ms join_takes) : wire_(wire), buffers_(b), join_takes_(join_takes) {
    if (pipe(pipe_) != 0) std::abort();
    for (int fd : pipe_) fcntl(fd, F_SETFL, O_NONBLOCK);
    std::lock_guard lk(wire_.mu);
    end_.queue = wire_.next++;
    end_.key = wire_.next++;
    end_.first = 7;
    end_.mtu = 5;
    end_.address = reinterpret_cast<uint64_t>(b.in);
    end_.port[15] = uint8_t(end_.queue);
    wire_.queues[end_.queue] = this;
    wire_.keys[end_.key] = {b.in, b.slots * b.slot_bytes};
    wire_.opened.push_back({b, end_});
  }
  ~StandCable() override {
    {
      std::lock_guard lk(wire_.mu);
      wire_.queues.erase(end_.queue);
      wire_.keys.erase(end_.key);
    }
    for (int fd : pipe_) close(fd);
  }
  CableEnd end() const override { return end_; }
  bool join(const CableEnd& peer, std::string*) override {
    std::this_thread::sleep_for(join_takes_);
    peer_ = peer;
    return true;
  }
  bool write(uint32_t slot, uint32_t bytes, uint32_t seq, std::string*) override {
    std::lock_guard lk(wire_.mu);
    const int n = wire_.writes++;
    if (n == wire_.cut_at) wire_.cut = true;
    if (wire_.vanish_at >= 0 && n >= wire_.vanish_at) return true;
    const auto to = wire_.queues.find(peer_.queue);
    const auto range = wire_.keys.find(peer_.key);
    const size_t at = slot * buffers_.slot_bytes;
    if (to == wire_.queues.end() || range == wire_.keys.end() || at + bytes > range->second.bytes ||
        reinterpret_cast<uint64_t>(range->second.at) != peer_.address) {
      failed_ = "the peer's memory is not open";
    } else {
      std::memcpy(range->second.at + at, buffers_.out + at, wire_.cut ? bytes / 2 : bytes);
      if (wire_.cut) {
        failed_ = "the cable is gone";
      } else {
        ++written_;
        const bool lie = n == wire_.lie_at;
        to->second->come_.push_back({seq + (lie && !wire_.lie_bytes), bytes - (lie && wire_.lie_bytes ? 4096 : 0)});
        if (!wire_.held) to->second->tell();
      }
    }
    tell();
    return true;
  }
  bool poll(std::vector<Arrival>* arrivals, uint64_t* written, std::string* why) override {
    std::this_thread::sleep_for(wire_.poll_takes);
    std::lock_guard lk(wire_.mu);
    wire_.unread = std::max(wire_.unread, arrivals->size());
    char c[64];
    while (read(pipe_[0], c, sizeof(c)) > 0) {}
    if (!failed_.empty()) {
      *why = failed_;
      return false;
    }
    *written += std::exchange(written_, 0);
    if (!wire_.held) {
      arrivals->insert(arrivals->end(), come_.begin(), come_.end());
      come_.clear();
    }
    if (wire_.flood == end_.queue) {
      arrivals->insert(arrivals->end(), 16, Arrival{0, 0});
      wire_.flooded += 16;
      tell();
    }
    return true;
  }
  bool arm(bool, std::string*) override { return true; }  // it always tells
  net::Socket ready() const override { return pipe_[0]; }
  void tell() {
    if (::write(pipe_[1], "x", 1) < 0) {}  // full: it is readable anyhow
  }

 private:
  Wire& wire_;
  const CableBuffers buffers_;
  const Ms join_takes_;
  CableEnd end_, peer_;
  int pipe_[2];
  uint64_t written_ = 0;
  std::vector<Arrival> come_;
  std::string failed_;
};

void Wire::hold(bool on) {
  std::lock_guard lk(mu);
  held = on;
  if (!on)
    for (auto& [queue, cable] : queues) cable->tell();
}

struct StandCard : CableCard {
  explicit StandCard(Wire& w) : wire(w) {}
  std::unique_ptr<Cable> open(const CableBuffers& b, std::string* why) override {
    ++opens;
    std::this_thread::sleep_for(open_takes);
    if (no_memory) throw std::bad_alloc();
    if (!refusal.empty()) {
      *why = refusal;
      return nullptr;
    }
    return std::make_unique<StandCable>(wire, b, join_takes);
  }
  Wire& wire;
  std::atomic<int> opens{0};  // on a real card the first one loads the library
  std::string refusal;
  bool no_memory = false;
  Ms open_takes{0}, join_takes{0};
};

// ---------------------------------------------------------------------------------------------------------------
OwnKey random_key() {
  static std::mt19937_64 rng(5453);
  Ed25519Key seed;
  for (auto& b : seed) b = uint8_t(rng());
  return key_from_seed(seed);
}

std::vector<uint32_t> prompt_of(size_t n, uint32_t seed) {
  std::vector<uint32_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = (seed * 31 + uint32_t(i) * 17) % 50;
  return p;
}

// Two stages, each with a card. Change the configurations and the cards, then start().
struct Pair {
  Wire wire;
  std::shared_ptr<StandCard> card0 = std::make_shared<StandCard>(wire), card1 = std::make_shared<StandCard>(wire);
  Model m;
  LinkConfig c0, c1;
  FrontConfig front_cfg;
  std::unique_ptr<Link> l1, l0;
  std::unique_ptr<StageNode> stage;
  std::unique_ptr<Front> front;

  Pair() {
    m.row_bytes = 4096;
    front_cfg.chunk_rows = 1024;
    const OwnKey k0 = random_key(), k1 = random_key();
    for (LinkConfig* c : {&c0, &c1}) {
      const bool listens = c == &c1;
      c->listen = listens;
      c->host = "127.0.0.1";
      c->port = 0;
      c->key = listens ? k1 : k0;
      c->pinned = {listens ? k0.pub : k1.pub};
      c->me.build = "test-build";
      c->me.manifest = "test-manifest";
      c->me.row_bytes = m.row_bytes;
      c->me.stage = listens;
      c->ping_every = Ms(100);
      c->dead_after = Ms(1500);
      c->reconnect_min = Ms(20);
      c->reconnect_max = Ms(200);
      c->cable = listens ? card1 : card0;
    }
  }
  ~Pair() {
    front.reset();
    stage.reset();
    l0.reset();
    l1.reset();
  }
  void start(Link::Decode listener_decodes = decode, Link::Write listener_writes = SSL_write,
             Link::Decode dialer_decodes = decode, Link::Write dialer_writes = SSL_write) {
    l1 = std::make_unique<Link>(c1, listener_writes, listener_decodes);
    c0.port = l1->port();
    l0 = std::make_unique<Link>(c0, dialer_writes, dialer_decodes);
    stage = std::make_unique<StageNode>(m, 1, *l1, nullptr, Us(0));
    front = std::make_unique<Front>(m, *l0, *l0, front_cfg);
  }
  bool in_use() {
    return until([&] { return l0->stats().cable == Use::kInUse && l1->stats().cable == Use::kInUse; });
  }
  // Neither end uses it or still tries to.
  bool off() {
    return until([&] { return l0->stats().epoch && l0->stats().cable == Use::kOff && l1->stats().cable == Use::kOff; });
  }
  void answers(const std::string& what, size_t prompt = 300) {
    const auto p = prompt_of(prompt, 3);
    const Result r = front->generate(p, 12);
    expect(r.code == Code::kNone, what + ": the answer ends well (" + code_name(r.code) + " " + r.why + ")");
    expect(r.tokens == reference(m, p, 12), what + ": the same tokens as one process");
  }
  uint64_t cable_bytes() { return l0->stats().cable_bytes_sent; }
  std::string why(Link& l) { return l.stats().cable_why; }
};

// Agreed over the link, used for the rows, and TLS carries only the headers.
void test_agreed_over_tls() {
  Pair p;
  p.start();
  expect(p.in_use(), "agreed: both ends use the cable (" + p.why(*p.l0) + " | " + p.why(*p.l1) + ")");
  const LinkStats before = p.l0->stats();
  const size_t prompt = 3000;  // 12 MB: every slot of the ring is used more than once
  p.answers("agreed", prompt);
  const LinkStats after = p.l0->stats(), there = p.l1->stats();
  const uint64_t rows = (prompt + 11) * p.m.row_bytes;
  expect(after.cable_bytes_sent == rows, "agreed: all rows went over the cable, " + std::to_string(after.cable_bytes_sent) +
                                             " of " + std::to_string(rows) + " bytes");
  expect(there.cable_bytes_received == rows, "agreed: the other end took them from the cable");
  const uint64_t tls = after.tcp_bytes_sent - before.tcp_bytes_sent;
  expect(tls < 64 << 10, "agreed: TLS carried the headers alone, " + std::to_string(tls) + " bytes");
  expect(after.connections == 1 && after.cable_why.empty(), "agreed: one connection, and no reason against the cable");
}

// Conversations that start before the cable is agreed cross the change from TLS to the cable.
void test_change_while_answering() {
  Pair p;
  p.card1->join_takes = p.card0->join_takes = Ms(30);
  p.front_cfg.chunk_rows = 256;
  p.start();
  expect(p.l0->wait_up(Ms(5000)), "change: the link is up before the cable");
  std::vector<std::thread> asking;
  std::atomic<int> wrong{0};
  // Four answers each, and on until rows went over the cable: a fast machine is done with the four before it is agreed.
  const auto give_up = Clock::now() + Ms(5000);
  for (uint32_t i = 0; i < 4; ++i)
    asking.emplace_back([&, i] {
      for (uint32_t k = 0; k < 4 || (p.cable_bytes() == 0 && Clock::now() < give_up); ++k) {
        const auto prompt = prompt_of(700 + 90 * i, i + k);
        const Result r = p.front->generate(prompt, 8);
        if (r.code != Code::kNone || r.tokens != reference(p.m, prompt, 8)) ++wrong;
      }
    });
  for (auto& t : asking) t.join();
  expect(wrong == 0, "change: " + std::to_string(wrong) + " answers are wrong");
  expect(p.in_use() && p.cable_bytes() > 0, "change: the cable was taken into use");
  expect(p.l0->stats().connections == 1, "change: on the same connection");
}

// Four conversations at once, the most an advisor runs, and more one after the other than the link holds sessions.
void test_many_conversations() {
  Pair p;
  p.front_cfg.chunk_rows = 16;
  p.start();
  expect(p.in_use(), "many: the cable is in use");
  std::vector<std::thread> asking;
  std::atomic<int> wrong{0};
  for (uint32_t i = 0; i < 4; ++i)
    asking.emplace_back([&, i] {
      const auto prompt = prompt_of(40 + i, i);
      const auto want = reference(p.m, prompt, 3);
      for (int k = 0; k < 150; ++k) {
        const Result r = p.front->generate(prompt, 3);
        if (r.code != Code::kNone || r.tokens != want) ++wrong;
      }
    });
  for (auto& t : asking) t.join();
  expect(wrong == 0, "many: " + std::to_string(wrong) + " of 600 answers are wrong");
  expect(p.in_use() && p.l0->stats().connections == 1, "many: on one connection, by the cable");
}

// Whoever is not paired gets no card, no key and no address.
void test_only_after_the_pinned_key() {
  for (const bool listener_knows : {false, true}) {
    Pair p;
    (listener_knows ? p.c0 : p.c1).pinned = {random_key().pub};
    p.start();
    const bool up = p.l0->wait_up(Ms(400));
    expect(!up && p.l1->epoch() == 0, "pinned key: no link with somebody who is not paired");
    expect(p.card0->opens == 0 && p.card1->opens == 0, "pinned key: no card was opened for them");
  }
  Pair p;
  p.start();
  expect(p.in_use(), "pinned key: a paired neighbor gets the cable");
}

// No socket of ours beside the link's.
void test_opens_no_listening_socket() {
  int counts[2][3];
  for (const bool with : {false, true}) {
    g_sockets = g_binds = g_listens = 0;
    Pair p;
    if (!with) p.c0.cable = p.c1.cable = nullptr;
    p.start();
    expect(p.l0->wait_up(Ms(5000)), "no socket: the link is up");
    if (with) expect(p.in_use(), "no socket: the cable is in use");
    p.answers("no socket");
    counts[with][0] = g_sockets, counts[with][1] = g_binds, counts[with][2] = g_listens;
  }
  expect(counts[1][2] == 1, "no socket: the link's port is the only one that listens");
  expect(std::equal(counts[0], counts[0] + 3, counts[1]), "no socket: as many sockets as without the cable");
}

// The link's own slots, and of those only the ones the other end writes into.
void test_only_the_link_buffers_are_open() {
  Pair p;
  p.start();
  expect(p.in_use(), "buffers: the cable is in use");
  p.answers("buffers");
  std::lock_guard lk(p.wire.mu);
  expect(p.wire.opened.size() == 2 && p.wire.keys.size() == 2, "buffers: each end opened one range");
  for (const auto& [b, end] : p.wire.opened) {
    expect(b.slot_bytes == p.c0.fragment_bytes && b.slots == 16, "buffers: 16 slots of one fragment");
    expect(reinterpret_cast<uint64_t>(b.in) % 4096 == 0 && b.slot_bytes * b.slots % 4096 == 0,
           "buffers: whole pages, so nothing else is locked or open with them");
    expect(b.out + b.slots * b.slot_bytes <= b.in || b.in + b.slots * b.slot_bytes <= b.out,
           "buffers: what goes out is not in the open range");
  }
}

// The key ends with the connection.
void test_the_epoch_ends_the_keys() {
  Pair p;
  p.start();
  expect(p.in_use(), "epoch: the cable is in use");
  std::vector<uint32_t> old;
  {
    std::lock_guard lk(p.wire.mu);
    for (const auto& [key, range] : p.wire.keys) old.push_back(key);
  }
  expect(old.size() == 2, "epoch: two keys");
  const uint32_t epoch = p.l0->epoch();
  p.l0->abort_epoch(epoch);
  expect(until([&] { return p.l0->epoch() != 0 && p.l0->epoch() != epoch; }), "epoch: the link comes back");
  expect(p.in_use(), "epoch: and the cable with it");
  for (const uint32_t key : old) expect(!p.wire.takes(key), "epoch: a key of the ended epoch opens nothing");
  expect(p.wire.open_keys() == 2, "epoch: the new epoch has keys of its own");
  p.answers("epoch");
  p.l0->stop();
  p.l1->stop();
  expect(p.wire.open_keys() == 0, "epoch: a stopped link leaves no memory open");
}

// The library is loaded only when both ends want it, and each end says why there is none.
void test_one_end_without_a_card() {
  for (const bool dialer : {false, true}) {
    Pair p;
    (dialer ? p.c0 : p.c1).cable = nullptr;
    p.start();
    expect(p.l0->wait_up(Ms(5000)) && p.off(), "one end: the link is up without the cable");
    p.answers("one end");
    expect(p.card0->opens == 0 && p.card1->opens == 0, "one end: no card was opened");
    expect(p.cable_bytes() == 0, "one end: nothing went over a cable");
    Link &with = dialer ? *p.l1 : *p.l0, &without = dialer ? *p.l0 : *p.l1;
    expect(has(p.why(with), "the other end"), "one end: the reason names the other end (" + p.why(with) + ")");
    expect(p.why(without).empty(), "one end: no reason where none was asked for");
  }
}

// A card that says no leaves the link on TLS, and both ends know why.
void test_a_refusal_leaves_tls() {
  for (const bool dialer : {false, true}) {
    for (const bool no_memory : {false, true}) {
      Pair p;
      StandCard& card = dialer ? *p.card0 : *p.card1;
      card.no_memory = no_memory;
      if (!no_memory) card.refusal = "no port has this address";
      p.start();
      const std::string want = no_memory ? "out of memory" : card.refusal;
      expect(until([&] { return has(p.why(*p.l0), want) && has(p.why(*p.l1), want); }),
             "refusal: both ends give the reason (" + p.why(*p.l0) + " | " + p.why(*p.l1) + ")");
      expect(p.off(), "refusal: the cable is off");
      p.answers("refusal");
      expect(p.l0->stats().connections == 1 && p.cable_bytes() == 0, "refusal: on the connection there was, over TLS");
      expect(p.wire.open_keys() == 0, "refusal: no memory stays open");
    }
  }
}

// An answer that comes too late is not waited for, and does no harm when it comes.
void test_a_late_answer_leaves_tls() {
  for (const bool dialer : {false, true}) {
    Pair p;
    p.c0.cable_wait = Ms(150);
    (dialer ? *p.card0 : *p.card1).open_takes = Ms(600);
    p.start();
    expect(p.l0->wait_up(Ms(5000)), "late: the link is up");
    p.answers("late, while it is awaited");
    expect(until([&] { return has(p.why(*p.l0), "150 ms") && has(p.why(*p.l1), "150 ms"); }),
           "late: both ends give the reason (" + p.why(*p.l0) + " | " + p.why(*p.l1) + ")");
    std::this_thread::sleep_for(Ms(700));
    p.answers("late, after it came");
    expect(p.off() && p.cable_bytes() == 0, "late: the cable stays off");
    expect(p.l0->stats().connections == 1, "late: the connection stays");
    expect(p.wire.open_keys() == 0, "late: no memory stays open");
  }
}

// The running answer fails once, the next goes over TLS, and the cable is not tried again.
void test_a_pulled_cable_falls_back() {
  for (const bool told : {true, false}) {
    Pair p;
    (told ? p.wire.cut_at : p.wire.vanish_at) = 4;
    p.front_cfg.chunk_rows = 256;
    p.start();
    expect(p.in_use(), "pulled: the cable is in use");
    const auto prompt = prompt_of(1500, 3);
    const auto t = Clock::now();
    const Result r = p.front->generate(prompt, 12);
    expect(r.code == Code::kPeerLost, std::string("pulled: the running answer fails (") + code_name(r.code) + ")");
    expect(r.tokens.empty(), "pulled: with no token from half a frame");
    expect(since_ms(t) < 2500, "pulled: within " + std::to_string(int(since_ms(t))) + " ms");
    expect(until([&] { return p.l0->wait_up(Ms(0)) && p.l1->wait_up(Ms(0)); }), "pulled: the link comes back");
    for (int i = 0; i < 3; ++i) p.answers("pulled, over TLS");
    const std::string want = told ? "the cable is gone" : "1500 ms";
    expect(until([&] { return has(p.why(*p.l0), want) && has(p.why(*p.l1), want); }),
           "pulled: both ends give the reason (" + p.why(*p.l0) + " | " + p.why(*p.l1) + ")");
    expect(p.off() && p.l0->stats().connections == 2, "pulled: one connection was lost, no more");
    expect(p.card1->opens == 1, "pulled: the cable is not tried again");
    expect(p.wire.open_keys() == 0, "pulled: no memory stays open");
  }
}

// A header that is there before its bytes waits for them, and the frames after it wait with it.
void test_header_before_bytes() {
  Pair p;
  p.front_cfg.chunk_rows = 256;
  p.start();
  expect(p.in_use(), "order: the cable is in use");
  std::atomic<bool> done{false};
  std::thread holding([&] {
    for (bool on = true; !done; on = !on) {
      p.wire.hold(on);
      std::this_thread::sleep_for(Ms(3));
    }
    p.wire.hold(false);
  });
  for (int i = 0; i < 4; ++i) p.answers("order", 1500);
  done = true;
  holding.join();
  expect(p.l0->stats().connections == 1, "order: on one connection");
}

// The bytes in a slot are taken for a frame only when the card told that frame's number and length with them.
void test_other_bytes_than_the_frames() {
  for (const bool length : {false, true}) {
    Pair p;
    p.wire.lie_at = 2;
    p.wire.lie_bytes = length;
    p.front_cfg.chunk_rows = 256;
    p.start();
    expect(p.in_use(), "other bytes: the cable is in use");
    const Result r = p.front->generate(prompt_of(1500, 3), 12);
    expect(r.code == Code::kPeerLost, std::string("other bytes: the connection ends (") + code_name(r.code) + ")");
    expect(r.tokens.empty(), "other bytes: with no token from them");
    expect(has(p.l1->stats().last_failure, "other bytes"),
           "other bytes: for that reason (" + p.l1->stats().last_failure + ")");
  }
}

// A slot is written again only when its last bytes were read: of more frames than slots the rest waits.
void test_a_slot_waits_until_it_is_read() {
  Pair p;
  p.front_cfg.chunk_rows = 2048;
  p.start();
  expect(p.in_use(), "slots: the cable is in use");
  p.wire.hold(true);
  std::thread release([&] {
    expect(until([&] { return p.wire.written() >= 16; }, 1000), "slots: all 16 are used");
    std::this_thread::sleep_for(Ms(200));
    expect(p.wire.written() == 16,
           "slots: no write into one that is not read, " + std::to_string(p.wire.written()) + " writes");
    p.wire.hold(false);
  });
  p.answers("slots", 2000);  // 32 fragments
  release.join();
}

// A neighbor that writes and never sends the frames: no more than the slots can be under way, so the link ends it.
void test_writes_without_frames() {
  Pair p;
  p.start();
  expect(p.in_use(), "no frames: the cable is in use");
  {
    std::lock_guard lk(p.wire.mu);
    p.wire.flood = p.wire.queues.rbegin()->first;
    p.wire.queues.rbegin()->second->tell();
  }
  const bool ended = until([&] { return p.l1->stats().connections > 1; });
  std::lock_guard lk(p.wire.mu);
  std::printf("  %llu writes without a frame\n", (unsigned long long)p.wire.flooded);
  expect(ended, "no frames: the connection ends");
}

// What was read is forgotten, also while there is always more to read: the link holds no more than the slots.
void test_read_ones_are_forgotten() {
  Pair p;
  p.front_cfg.chunk_rows = 2048;
  p.wire.poll_takes = Ms(3);
  p.start();
  expect(p.in_use(), "forgotten: the cable is in use");
  p.answers("forgotten", 12000);  // 188 fragments
  std::lock_guard lk(p.wire.mu);
  std::printf("  %zu arrivals held at most\n", p.wire.unread);
  expect(p.wire.unread <= 16, "forgotten: no more than the slots");
}

// The neighbor reads nothing, so TLS takes nothing more from us, and half the slots are read and not reported: nothing
// is read until they are, and the I/O thread sleeps although there is something to read.
void test_sleeps_while_it_cannot_report() {
  static std::atomic<bool> freeze, frozen, fill, blocked;
  static std::atomic<int> tries, dialer;
  freeze = frozen = fill = blocked = false;
  tries = 0;
  Pair p;
  p.front_cfg.chunk_rows = 2048;
  p.c0.dead_after = p.c1.dead_after = Ms(10000);
  p.start(
      decode,
      [](SSL* ssl, const void* from, int n) {
        ++tries;
        static const char junk[65536] = {};
        while (fill && send(SSL_get_fd(ssl), junk, sizeof(junk), MSG_DONTWAIT) > 0) {}
        const int wrote = SSL_write(ssl, from, n);
        blocked = fill && wrote <= 0;
        return wrote;
      },
      [](const uint8_t* in, Header* h) {
        for (; freeze; std::this_thread::sleep_for(Ms(1))) frozen = true;
        return decode(in, h);
      },
      [](SSL* ssl, const void* from, int n) {
        dialer = SSL_get_fd(ssl);
        return SSL_write(ssl, from, n);
      });
  expect(p.in_use(), "sleeps: the cable is in use");
  p.wire.hold(true);
  std::thread ask([&] { p.front->generate(prompt_of(2000, 3), 1); });
  expect(until([&] { return p.wire.written() >= 16; }), "sleeps: all the slots are used");
  freeze = true;
  expect(until([&] { return frozen.load(); }), "sleeps: the neighbor reads nothing");
  fill = true;
  expect(until([&] { return blocked.load(); }), "sleeps: TLS takes nothing more");
  p.wire.hold(false);
  expect(until([&] { return p.l1->stats().cable_bytes_received >= 8 * (256u << 10); }), "sleeps: half the slots are read");
  expect(send(dialer, "x", 1, MSG_DONTWAIT) == 1, "sleeps: there is something to read");
  std::this_thread::sleep_for(Ms(50));
  const int before = tries;
  std::this_thread::sleep_for(Ms(300));
  const int turns = tries - before;
  std::printf("  %d turns in 300 ms\n", turns);
  expect(blocked && turns < 50, "sleeps: only the PINGs wake it, 3 times");
  fill = freeze = false;
  p.l0->stop();
  ask.join();
}

// The same stop with a neighbor that reads on after it: the report goes out as soon as TLS takes bytes again and not
// with the next PING, and however late it is, no more writes come than there are slots.
void test_reports_when_tls_takes_bytes_again() {
  static std::atomic<bool> freeze, blocked;
  static std::atomic<uint32_t> epoch;
  static bool begun;            // the listener's I/O thread: a record of PONGs that TLS has not taken whole
  static uint32_t last, added;  // the dialer's: the link's own last frame, and the PONGs put between
  freeze = blocked = begun = false;
  epoch = last = added = 0;
  constexpr uint32_t kOurs = 77;
  Pair p;
  p.front_cfg.chunk_rows = 2048;
  p.c1.ping_every = Ms(3000);
  p.c0.dead_after = p.c1.dead_after = Ms(20000);
  p.start(
      decode,
      [](SSL* ssl, const void* from, int n) {
        static uint8_t pongs[400 * kHeaderBytes];
        while (freeze || begun) {  // ahead of the link's own bytes, until the socket is full
          Header h;
          h.kind = Kind::Pong;
          h.session = kOurs;
          for (size_t i = 0; i < sizeof(pongs); i += kHeaderBytes) encode(h, pongs + i);
          const int wrote = SSL_write(ssl, pongs, sizeof(pongs));
          begun = wrote <= 0;
          if (begun) {
            blocked = true;
            return wrote;
          }
        }
        return SSL_write(ssl, from, n);
      },
      [](const uint8_t* in, Header* h) {
        while (freeze) std::this_thread::sleep_for(Ms(1));
        if (!decode(in, h)) return false;
        if (h->session == kOurs) {
          h->session = 0;
          h->epoch = epoch;
          h->seq = last + ++added;
        } else {
          last = h->seq;
          h->seq += added;
        }
        return true;
      });
  expect(p.in_use(), "again: the cable is in use");
  epoch = p.l0->epoch();
  p.wire.hold(true);
  std::thread ask([&] { p.answers("again", 2000); });  // 32 fragments
  expect(until([&] { return p.wire.written() >= 16; }), "again: all the slots are used");
  freeze = true;
  expect(until([&] { return blocked.load(); }), "again: TLS takes nothing more");
  p.wire.hold(false);
  const auto read = [&] { return p.l1->stats().cable_bytes_received / (256u << 10); };
  expect(until([&] { return read() >= 8; }), "again: half the slots are read");
  std::this_thread::sleep_for(Ms(100));
  expect(read() == 8 && p.wire.written() == 16, "again: and no more before they are reported");
  const auto t = Clock::now();
  freeze = false;
  expect(until([&] { return read() >= 31; }, 1500), "again: the rest follows without waiting for a PING");
  std::printf("  the rest after %.0f ms\n", since_ms(t));
  ask.join();
  expect(p.l1->stats().connections == 1, "again: on the same connection");
  std::lock_guard lk(p.wire.mu);
  expect(p.wire.unread <= 16, "again: no more than the slots");
}

// A frame that says its bytes came by the cable where no cable was agreed ends the connection.
void test_cable_frame_without_a_cable() {
  Pair p;
  p.c0.cable = p.c1.cable = nullptr;
  static std::atomic<bool> lies;
  lies = true;
  p.start([](const uint8_t* in, Header* h) {
    if (!decode(in, h)) return false;
    if (h->kind == Kind::Rows && lies.exchange(false)) h->flags |= flag::kCable;
    return true;
  });
  expect(p.l0->wait_up(Ms(5000)), "no cable: the link is up");
  const Result r = p.front->generate(prompt_of(20, 1), 4);
  expect(r.code == Code::kPeerLost, std::string("no cable: the connection ends (") + code_name(r.code) + ")");
  expect(has(p.l1->stats().last_failure, "cable"), "no cable: for that reason (" + p.l1->stats().last_failure + ")");
  Checker checker(5, 4096, 256u << 10, 64u << 20, Inbound::kAnswers);
  Header h;
  h.kind = Kind::Token;
  h.epoch = 5, h.seq = 1, h.session = 1, h.rows = 1, h.bytes = 16, h.flags = flag::kCable;
  expect(!checker.check(h).empty(), "no cable: only ROWS go by the cable");
}

void test_the_ends_text() {
  CableEnd e;
  e.queue = 0x123456, e.first = 0x654321, e.mtu = 5, e.key = 0x89abcdef, e.address = 0x0102030405060708ull;
  for (size_t i = 0; i < e.port.size(); ++i) e.port[i] = uint8_t(200 + i);
  CableEnd d;
  const std::string text = cable_text(e);
  expect(read_cable_text(text, &d) && d.queue == e.queue && d.first == e.first && d.mtu == e.mtu && d.key == e.key &&
             d.address == e.address && d.port == e.port,
         "end: every field round-trips");
  expect(!read_cable_text(text + "x", &d) && !read_cable_text(text.substr(0, 39), &d) && !read_cable_text("", &d),
         "end: another length is refused");
}

// The real card on a machine that has none, or in a build without the library: the link is whole, on TLS.
void test_no_such_card_here() {
  Pair p;
  p.c0.cable = p.c1.cable = verbs_card("192.0.2.1");  // an address no machine has
  p.start();
  expect(p.l0->wait_up(Ms(5000)) && p.off(), "no card: the link is up without the cable");
  p.answers("no card");
  expect(until([&] { return !p.why(*p.l0).empty() && has(p.why(*p.l1), "the other end"); }),
         "no card: both ends give the reason (" + p.why(*p.l0) + " | " + p.why(*p.l1) + ")");
  std::printf("  the reason here: %s\n", p.why(*p.l0).c_str());
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  const struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {
      {"agreed_over_tls", test_agreed_over_tls},
      {"change_while_answering", test_change_while_answering},
      {"many_conversations", test_many_conversations},
      {"only_after_the_pinned_key", test_only_after_the_pinned_key},
      {"opens_no_listening_socket", test_opens_no_listening_socket},
      {"only_the_link_buffers_are_open", test_only_the_link_buffers_are_open},
      {"the_epoch_ends_the_keys", test_the_epoch_ends_the_keys},
      {"one_end_without_a_card", test_one_end_without_a_card},
      {"a_refusal_leaves_tls", test_a_refusal_leaves_tls},
      {"a_late_answer_leaves_tls", test_a_late_answer_leaves_tls},
      {"a_pulled_cable_falls_back", test_a_pulled_cable_falls_back},
      {"header_before_bytes", test_header_before_bytes},
      {"other_bytes_than_the_frames", test_other_bytes_than_the_frames},
      {"a_slot_waits_until_it_is_read", test_a_slot_waits_until_it_is_read},
      {"writes_without_frames", test_writes_without_frames},
      {"read_ones_are_forgotten", test_read_ones_are_forgotten},
      {"sleeps_while_it_cannot_report", test_sleeps_while_it_cannot_report},
      {"reports_when_tls_takes_bytes_again", test_reports_when_tls_takes_bytes_again},
      {"cable_frame_without_a_cable", test_cable_frame_without_a_cable},
      {"the_ends_text", test_the_ends_text},
      {"no_such_card_here", test_no_such_card_here},
  };
  int ran = 0, red = 0;
  for (const Case& c : cases) {
    if (!only.empty() && only != c.name) continue;
    const auto t = Clock::now();
    const int before = failures;
    c.fn();
    ++ran;
    red += failures != before;
    std::printf("%-32s %s (%.0f ms)\n", c.name, failures == before ? "ok" : "FAILED", since_ms(t));
    std::fflush(stdout);
  }
  std::printf("%d of %d cable cases passed\n", ran - red, ran);
  return ran == 0 || red ? 1 : 0;
}
