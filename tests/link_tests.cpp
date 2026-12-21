// The stage link (docs/stage-link.md) without a model or a GPU: the receive check against lost, repeated and
// reordered frames; keys and pinning; two and three stand-in stages over real TLS on loopback, with and without
// drafts, against one process computing alone; faults injected into the encrypted byte stream by a proxy (a flipped
// byte, dropped bytes, swapped segments, a stall, a cut connection): a conversation ends with the right tokens or a
// clean error, never a wrong token, and the pair reconnects by itself; two conversations filling each other's gaps;
// back-pressure per conversation; a decode row overtaking a prefill chunk on a slow link; the link check's verdict.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "link/check.hpp"
#include "link/frame.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using namespace ragon::link::standin;
using Clock = std::chrono::steady_clock;

// Allocation faults: every allocation on the thread that sets t_fail_all fails, or the next allocation of exactly
// g_fail_bytes on any thread does (once); with g_sticky set, every later allocation on that thread fails too until
// g_sticky is cleared.
static thread_local bool t_fail_all = false;
static thread_local bool t_hit = false;
static std::atomic<size_t> g_fail_bytes{0};
static std::atomic<bool> g_sticky{false};
void* operator new(std::size_t n) {
  if (t_fail_all || (t_hit && g_sticky.load())) throw std::bad_alloc();
  size_t armed = n;
  if (n > 0 && g_fail_bytes.compare_exchange_strong(armed, 0)) {
    t_hit = true;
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
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

double since_ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

OwnKey random_key() {
  static std::mt19937_64 rng(12345);
  Ed25519Key seed;
  for (auto& b : seed) b = uint8_t(rng());
  return key_from_seed(seed);
}

LinkConfig config(const Model& m, uint32_t stage, bool listen, const OwnKey& own, std::vector<Ed25519Key> pins,
                  uint16_t port = 0) {
  LinkConfig c;
  c.listen = listen;
  c.host = "127.0.0.1";
  c.port = port;
  c.key = own;
  c.pinned = std::move(pins);
  c.me.build = "test-build";
  c.me.manifest = "test-manifest";
  c.me.row_bytes = m.row_bytes;
  c.me.stage = stage;
  c.me.stages = m.stages;
  c.ping_every = Ms(100);
  c.dead_after = Ms(600);
  c.handshake_timeout = Ms(2000);
  c.reconnect_min = Ms(20);
  c.reconnect_max = Ms(200);
  return c;
}

std::vector<uint32_t> prompt_of(size_t n, uint32_t seed) {
  std::vector<uint32_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = (seed * 31 + uint32_t(i) * 17) % 50;
  return p;
}

bool is_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

// A TCP forwarder between two stages that breaks the encrypted stream on request.
class Proxy {
 public:
  enum class Fault { kNone, kCorrupt, kDrop, kSwap };
  explicit Proxy(uint16_t target) : target_(target) {
    fd_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int one = 1, small = 64 << 10;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));  // little buffering, as on a congested link
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    listen(fd_, 8);
    socklen_t len = sizeof(a);
    getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    accept_ = std::thread([this] { accept_loop(); });
  }
  ~Proxy() {
    stop_ = true;
    accept_.join();
    kill();
    for (auto& t : pumps_) t.join();
    close(fd_);
  }
  uint16_t port() const { return port_; }
  void inject(Fault f) { fault_ = f; }
  void stall(bool on) { stalled_ = on; }
  void rate(double bytes_per_s) { rate_ = bytes_per_s; }
  void kill() {
    std::lock_guard lk(mu_);
    for (int fd : socks_) shutdown(fd, SHUT_RDWR);
  }

 private:
  void accept_loop() {
    while (!stop_) {
      pollfd p{fd_, POLLIN, 0};
      if (poll(&p, 1, 50) != 1) continue;
      int a = accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC);
      if (a < 0) continue;
      int b = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
      sockaddr_in t{};
      t.sin_family = AF_INET;
      t.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      t.sin_port = htons(target_);
      if (connect(b, reinterpret_cast<sockaddr*>(&t), sizeof(t)) != 0) {
        close(a);
        close(b);
        continue;
      }
      int one = 1;
      setsockopt(a, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      setsockopt(b, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      std::lock_guard lk(mu_);
      socks_.push_back(a);
      socks_.push_back(b);
      pumps_.emplace_back([this, a, b] { pump(a, b, true); });
      pumps_.emplace_back([this, a, b] { pump(b, a, false); });
    }
  }
  void pump(int from, int to, bool forward) {
    std::vector<uint8_t> buf(16 << 10), held;
    while (!stop_) {
      if (stalled_) {
        std::this_thread::sleep_for(Ms(5));
        continue;
      }
      pollfd p{from, POLLIN, 0};
      if (poll(&p, 1, 50) != 1) continue;
      ssize_t n = recv(from, buf.data(), buf.size(), 0);
      if (n <= 0) break;
      if (stalled_) {
        // Bytes read just as the stall began are dropped with it: a black hole loses what it swallowed.
        continue;
      }
      std::vector<uint8_t> chunk(buf.begin(), buf.begin() + n);
      if (forward) {
        Fault f = fault_.exchange(Fault::kNone);
        if (f == Fault::kCorrupt) chunk[chunk.size() / 2] ^= 0x40;
        if (f == Fault::kDrop) continue;
        if (f == Fault::kSwap) {
          held = std::move(chunk);
          continue;
        }
        if (!held.empty()) {
          // The segment after the held one goes first: the two arrive reordered.
          if (send(to, chunk.data(), chunk.size(), MSG_NOSIGNAL) < 0) break;
          chunk = std::move(held);
          held.clear();
        }
        if (double r = rate_; r > 0) std::this_thread::sleep_for(std::chrono::duration<double>(double(n) / r));
      }
      if (send(to, chunk.data(), chunk.size(), MSG_NOSIGNAL) < 0) break;
    }
    shutdown(from, SHUT_RDWR);
    shutdown(to, SHUT_RDWR);
  }

  uint16_t target_;
  int fd_ = -1;
  uint16_t port_ = 0;
  std::atomic<bool> stop_{false}, stalled_{false};
  std::atomic<Fault> fault_{Fault::kNone};
  std::atomic<double> rate_{0};
  std::mutex mu_;
  std::vector<int> socks_;
  std::list<std::thread> pumps_;
  std::thread accept_;
};

// ---------------------------------------------------------------------------------------------------------------
void test_frames() {
  Header h;
  h.kind = Kind::Rows;
  h.flags = flag::kFinal | flag::kDraft;
  h.session = 7;
  h.epoch = 0x12345678;
  h.seq = 99;
  h.step = 0x0102030405060708ull;
  h.rows = 4;
  h.bytes = 131072;
  uint8_t buf[kHeaderBytes];
  encode(h, buf);
  expect(std::memcmp(buf, "GLMS", 4) == 0, "frames: magic reads GLMS on the wire");
  Header d;
  expect(decode(buf, &d), "frames: decode");
  expect(d.kind == h.kind && d.flags == h.flags && d.session == 7 && d.epoch == h.epoch && d.seq == 99 &&
             d.step == h.step && d.rows == 4 && d.bytes == 131072,
         "frames: every field round-trips");
  buf[0] ^= 1;
  expect(!decode(buf, &d), "frames: a wrong magic is refused");
}

Header frame(Kind k, uint32_t seq, uint32_t session = 0, uint64_t step = 0, uint32_t rows = 0, uint32_t flags = 0) {
  Header h;
  h.kind = k;
  h.seq = seq;
  h.epoch = 5;
  h.session = session;
  h.step = step;
  h.rows = rows;
  h.bytes = rows * 100;
  h.flags = flags;
  return h;
}

void test_checker() {
  auto fresh = [] { return Checker(5, 100, 1000, 100000); };
  {
    Checker c = fresh();
    expect(c.check(frame(Kind::Ping, 1)).empty(), "checker: frame 1 after HELLO");
    expect(!c.check(frame(Kind::Ping, 3)).empty(), "checker: a lost frame (2 missing) is caught");
  }
  {
    Checker c = fresh();
    c.check(frame(Kind::Ping, 1));
    expect(!c.check(frame(Kind::Ping, 1)).empty(), "checker: a repeated frame is caught");
  }
  {
    Checker c = fresh();
    c.check(frame(Kind::Ping, 1));
    expect(!c.check(frame(Kind::Ping, 3)).empty() , "checker: frames 3 before 2 (reordered) is caught");
  }
  {
    Checker c = fresh();
    Header h = frame(Kind::Ping, 1);
    h.epoch = 6;
    expect(!c.check(h).empty(), "checker: a frame of another connection is caught");
  }
  uint32_t s = 1;
  {
    Checker c = fresh();
    expect(!c.check(frame(Kind::Rows, s++, 9, 0, 1, flag::kFinal)).empty(), "checker: ROWS of an unopened session");
  }
  {
    Checker c = fresh();
    uint32_t q = 1;
    expect(c.check(frame(Kind::Open, q++, 9, 0)).empty(), "checker: OPEN");
    expect(c.check(frame(Kind::Rows, q++, 9, 0, 8, flag::kMore)).empty(), "checker: first fragment");
    expect(c.check(frame(Kind::Rows, q++, 9, 8, 2)).empty(), "checker: last fragment continues at 8");
    expect(c.check(frame(Kind::Rows, q++, 9, 10, 1, flag::kFinal)).empty(), "checker: decode row at 10");
    expect(!c.check(frame(Kind::Rows, q++, 9, 12, 1, flag::kFinal)).empty(), "checker: a skipped position is caught");
  }
  {
    Checker c = fresh();
    uint32_t q = 1;
    c.check(frame(Kind::Open, q++, 9, 0));
    c.check(frame(Kind::Rows, q++, 9, 0, 4, flag::kMore));
    expect(!c.check(frame(Kind::Rows, q++, 9, 5, 4)).empty(), "checker: a fragment with a gap is caught");
  }
  {
    Checker c = fresh();
    uint32_t q = 1;
    c.check(frame(Kind::Open, q++, 9, 0));
    c.check(frame(Kind::Rows, q++, 9, 0, 4, flag::kMore));
    expect(!c.check(frame(Kind::Token, q++, 9, 0, 1)).empty(), "checker: another kind inside a message is caught");
  }
  {
    // OPEN with RESUME at 8: the first chunk starts anywhere in [0, 8], the chunks after it continue as always.
    for (uint64_t start : {0ull, 4ull, 8ull, 9ull}) {
      Checker c = fresh();
      uint32_t q = 1;
      c.check(frame(Kind::Open, q++, 9, 8, 0, flag::kResume));
      const bool ok = c.check(frame(Kind::Rows, q++, 9, start, 4)).empty();
      expect(ok == (start <= 8), "checker: after an OPEN resuming at most at 8, a first chunk at " +
                                     std::to_string(start) + (ok ? " passed" : " failed"));
      if (ok) {
        expect(!c.check(frame(Kind::Rows, q++, 9, start, 4)).empty(),
               "checker: after the resumed first chunk the next must continue at its end");
      }
    }
    Checker c = fresh();
    uint32_t q = 1;
    c.check(frame(Kind::Open, q++, 9, 8));
    expect(!c.check(frame(Kind::Rows, q++, 9, 0, 4)).empty(), "checker: without RESUME the first chunk is at the OPEN's step");
  }
  {
    // Draft batch [10, 14): the next step may start at 11..14, never at 10 or 15.
    for (uint64_t start : {10ull, 11ull, 14ull, 15ull}) {
      Checker c = fresh();
      uint32_t q = 1;
      c.check(frame(Kind::Open, q++, 9, 0));
      c.check(frame(Kind::Rows, q++, 9, 0, 10));
      c.check(frame(Kind::Rows, q++, 9, 10, 4, flag::kFinal | flag::kDraft));
      bool ok = c.check(frame(Kind::Rows, q++, 9, start, 1, flag::kFinal)).empty();
      expect(ok == (start >= 11 && start <= 14), "checker: after a draft batch [10,14) a step at " +
                                                     std::to_string(start) + (ok ? " passed" : " failed"));
    }
  }
  {
    Checker c = fresh();
    uint32_t q = 1;
    c.check(frame(Kind::Open, q++, 9, 0));
    c.check(frame(Kind::Rows, q++, 9, 0, 2, flag::kFinal));
    expect(!c.check(frame(Kind::Rows, q++, 9, 1, 1, flag::kFinal)).empty(), "checker: no rewind without DRAFT");
  }
  {
    Checker c = fresh();
    expect(!c.check(frame(Kind::Rows, 1, 9, 0, 11)).empty(), "checker: a frame above one fragment is caught");
    Checker c2 = fresh();
    Header h = frame(Kind::Open, 1, 9, 0);
    h.bytes = 50;
    c2.check(h);
    h = frame(Kind::Rows, 2, 9, 0, 3);
    h.bytes = 250;
    expect(!c2.check(h).empty(), "checker: ROWS bytes not rows x row_bytes is caught");
  }
  {
    Checker c = fresh();
    uint32_t q = 1;
    c.check(frame(Kind::Open, q++, 9, 0));
    expect(!c.check(frame(Kind::Open, q++, 9, 0)).empty(), "checker: a second OPEN of one session is caught");
    Checker c2 = fresh();
    q = 1;
    c2.check(frame(Kind::Open, q++, 9, 0));
    c2.check(frame(Kind::Close, q++, 9));
    expect(!c2.knows(9), "checker: CLOSE forgets the session");
    expect(!c2.check(frame(Kind::Rows, q++, 9, 0, 1, flag::kFinal)).empty(), "checker: ROWS after CLOSE is caught");
  }
}

// ---------------------------------------------------------------------------------------------------------------
std::string run(const std::string& cmd) {
  std::string out;
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return out;
  char buf[512];
  while (fgets(buf, sizeof(buf), p)) out += buf;
  pclose(p);
  return out;
}

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

void test_keys() {
  std::string dir = "/tmp/ragon-link-test-" + std::to_string(getpid());
  run("rm -rf " + dir + " && mkdir -p " + dir);
  bool keygen = run("command -v ssh-keygen").size() > 0;
  if (!keygen) {
    std::printf("keys: ssh-keygen not found, the OpenSSH file checks are skipped\n");
  } else {
    run("ssh-keygen -q -t ed25519 -N '' -C ragon-node -f " + dir + "/k");
    OwnKey k = load_own_key(dir + "/k");
    std::vector<Ed25519Key> pub = load_pinned_keys(dir + "/k.pub");
    expect(pub.size() == 1 && pub[0] == k.pub, "keys: the private file's key is the .pub file's key");
    expect(key_from_seed(k.seed).pub == k.pub, "keys: the seed derives the same public key");
    run("ssh-keygen -q -t ed25519 -N secret -C x -f " + dir + "/p");
    bool refused = false;
    try {
      load_own_key(dir + "/p");
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find("passphrase") != std::string::npos;
    }
    expect(refused, "keys: a passphrase-protected key is refused by name");
    run("ssh-keygen -q -t rsa -b 2048 -N '' -f " + dir + "/r");
    refused = false;
    try {
      load_own_key(dir + "/r");
    } catch (const std::exception&) {
      refused = true;
    }
    expect(refused, "keys: an RSA key is refused");
    std::string mixed = "# comment\n" + slurp(dir + "/r.pub") + slurp(dir + "/k.pub");
    expect(parse_pinned_keys(mixed).size() == 1, "keys: a pinned file keeps only its ssh-ed25519 lines");
  }
  bool none = false;
  try {
    parse_pinned_keys("# nothing\n");
  } catch (const std::exception&) {
    none = true;
  }
  expect(none, "keys: a pinned file without a key is refused");
  run("rm -rf " + dir);
}

void test_pinning_and_identity() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key(), rogue = random_key();
  {
    Link l1(config(m, 1, true, k1, {k0.pub}));
    Link l0(config(m, 0, false, rogue, {k1.pub}, l1.port()));
    expect(!l0.wait_up(Ms(800)), "pinning: a peer with an unpinned key never connects");
    std::string why = l1.stats().last_failure;
    expect(why.find("not pinned") != std::string::npos, "pinning: the listener says the key is not pinned: " + why);
  }
  {
    Link l1(config(m, 1, true, rogue, {k0.pub}));
    Link l0(config(m, 0, false, k0, {k1.pub}, l1.port()));
    expect(!l0.wait_up(Ms(800)), "pinning: a listener with an unpinned key is not trusted");
    std::string why = l0.stats().last_failure;
    expect(why.find("not pinned") != std::string::npos, "pinning: the dialer says the key is not pinned: " + why);
  }
  {
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
    c1.me.build = "other-build";
    Link l1(c1);
    Link l0(config(m, 0, false, k0, {k1.pub}, l1.port()));
    expect(!l0.wait_up(Ms(800)), "identity: different builds never connect");
    std::string why = l0.stats().last_failure;
    expect(why.find("pair_version_mismatch") != std::string::npos, "identity: the dialer names the mismatch: " + why);
  }
  {
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
    Link l1(c1);
    LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, l1.port());
    c0.me.stage = 1;  // two stage 1s
    Link l0(c0);
    expect(!l0.wait_up(Ms(800)), "identity: a stage dialing a listener that is not its next stage never connects");
  }
}

// ---------------------------------------------------------------------------------------------------------------
struct Pair {
  Model m;
  OwnKey k0 = random_key(), k1 = random_key();
  std::unique_ptr<Link> l1, l0;
  std::unique_ptr<Proxy> proxy;
  std::unique_ptr<StageNode> s1;
  std::unique_ptr<Front> front;
  Pair(Model model, FrontConfig fc, Us stage_compute, bool with_proxy, uint64_t window = 64ull << 20) : m(model) {
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
    c1.window = window;
    l1 = std::make_unique<Link>(c1);
    if (with_proxy) proxy = std::make_unique<Proxy>(l1->port());
    LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, with_proxy ? proxy->port() : l1->port());
    c0.window = window;
    l0 = std::make_unique<Link>(c0);
    s1 = std::make_unique<StageNode>(m, 1, *l1, nullptr, stage_compute);
    front = std::make_unique<Front>(m, *l0, *l0, fc);
    l0->wait_up(Ms(3000));
    l1->wait_up(Ms(3000));
  }
  ~Pair() {
    front.reset();
    s1.reset();
    l0.reset();
    l1.reset();
  }
};

void test_two_stages() {
  Model m;
  m.row_bytes = 32768;  // a GLM-5.3-Flash row
  FrontConfig fc;
  fc.chunk_rows = 16;
  Pair p(m, fc, Us(0), false);
  expect(p.l0->epoch() != 0, "two stages: the pair connects over TLS");
  auto prompt = prompt_of(100, 1);
  auto ref = reference(m, prompt, 60);
  Result r = p.front->generate(prompt, 60);
  expect(r.code == Code::kNone && r.tokens == ref, "two stages: tokens equal one process alone (" +
                                                       std::string(code_name(r.code)) + " " + r.why + ")");
  LinkStats s = p.l0->stats();
  expect(s.tcp_bytes_sent >= 100ull * 32768, "two stages: the prompt's rows crossed the wire (" +
                                                  std::to_string(s.tcp_bytes_sent) + " bytes)");
}

void test_drafts() {
  Model m;
  m.row_bytes = 32768;
  FrontConfig fc;
  fc.chunk_rows = 32;
  fc.draft = 4;
  Pair p(m, fc, Us(0), false);
  for (uint32_t seed = 1; seed <= 3; ++seed) {
    auto prompt = prompt_of(40, seed);
    auto ref = reference(m, prompt, 120);
    Result r = p.front->generate(prompt, 120);
    expect(r.code == Code::kNone && r.tokens == ref,
           "drafts: four-row steps give the same tokens as one process without drafts (seed " + std::to_string(seed) +
               ", " + r.why + ")");
  }
  expect(p.front->accepted() > 0 && p.front->accepted() < p.front->drafted(),
         "drafts: some drafts were kept and some dropped (" + std::to_string(p.front->accepted()) + " of " +
             std::to_string(p.front->drafted()) + ")");
}

void test_three_stages() {
  Model m;
  m.row_bytes = 8192;
  m.stages = 3;
  OwnKey k[3] = {random_key(), random_key(), random_key()};
  std::vector<Ed25519Key> pins = {k[0].pub, k[1].pub, k[2].pub};
  Link in1(config(m, 1, true, k[1], pins)), in2(config(m, 2, true, k[2], pins)), in0(config(m, 0, true, k[0], pins));
  Link out0(config(m, 0, false, k[0], pins, in1.port())), out1(config(m, 1, false, k[1], pins, in2.port())),
      out2(config(m, 2, false, k[2], pins, in0.port()));
  StageNode s1(m, 1, in1, &out1, Us(0)), s2(m, 2, in2, &out2, Us(0));
  for (uint32_t draft : {1u, 4u}) {
    FrontConfig fc;
    fc.chunk_rows = 8;
    fc.draft = draft;
    Front front(m, out0, in0, fc);
    for (Link* l : {&in0, &in1, &in2, &out0, &out1, &out2}) l->wait_up(Ms(3000));
    auto prompt = prompt_of(30, 7);
    auto ref = reference(m, prompt, 50);
    Result r = front.generate(prompt, 50);
    expect(r.code == Code::kNone && r.tokens == ref, "three stages (ring 0->1->2->0, draft " + std::to_string(draft) +
                                                         "): tokens equal one process alone (" + r.why + ")");
  }
}

// One conversation runs while the proxy breaks the encrypted stream; it must end with a prefix of the right
// tokens and advisor_peer_lost, quickly; then the pair reconnects by itself and the next conversation is exact.
void fault_case(const char* name, std::function<void(Proxy&)> inject, std::function<void(Proxy&)> heal) {
  Model m;
  m.row_bytes = 4096;
  FrontConfig fc;
  fc.chunk_rows = 8;
  fc.decode_deadline = Ms(2000);
  fc.compute_per_row = Us(1000);
  Pair p(m, fc, Us(1000), true);
  auto prompt = prompt_of(24, 3);
  auto ref = reference(m, prompt, 400);
  Result r;
  std::thread t([&] { r = p.front->generate(prompt, 400); });
  std::this_thread::sleep_for(Ms(150));
  auto t0 = Clock::now();
  inject(*p.proxy);
  t.join();
  double fail_ms = since_ms(t0);
  heal(*p.proxy);
  std::string tag = std::string("fault ") + name + ": ";
  expect(r.code == Code::kPeerLost, tag + "the conversation fails as advisor_peer_lost (got " + code_name(r.code) +
                                        ", " + r.why + ")");
  expect(is_prefix(r.tokens, ref), tag + "every token delivered before the failure is right");
  expect(r.tokens.size() < ref.size(), tag + "the fault landed mid-conversation");
  expect(fail_ms < 2500, tag + "the failure shows within 2.5 s (" + std::to_string(int(fail_ms)) + " ms)");
  bool up = false;
  auto t1 = Clock::now();
  while (since_ms(t1) < 5000 && !up) {
    up = p.l0->epoch() != 0 && p.l1->epoch() != 0 && p.l0->epoch() == p.l1->epoch();
    if (!up) std::this_thread::sleep_for(Ms(10));
  }
  expect(up, tag + "the pair reconnects by itself");
  Result again = p.front->generate(prompt, 60);
  expect(again.code == Code::kNone && again.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + 60),
         tag + "the next conversation is exact (" + again.why + ")");
}

void test_faults() {
  auto none = [](Proxy&) {};
  fault_case("flipped byte", [](Proxy& x) { x.inject(Proxy::Fault::kCorrupt); }, none);
  fault_case("dropped bytes", [](Proxy& x) { x.inject(Proxy::Fault::kDrop); }, none);
  fault_case("swapped segments", [](Proxy& x) { x.inject(Proxy::Fault::kSwap); }, none);
  fault_case("cut connection", [](Proxy& x) { x.kill(); }, none);
  fault_case("stall (black hole)", [](Proxy& x) { x.stall(true); },
             [](Proxy& x) {
               x.kill();
               x.stall(false);
             });
}

void test_not_connected() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, 1);  // nothing listens on port 1
  Link l0(c0);
  Front front(m, l0, l0, FrontConfig{});
  auto t0 = Clock::now();
  Result r = front.generate(prompt_of(4, 1), 4);
  expect(r.code == Code::kPeerLost && since_ms(t0) < 50, "no peer: a conversation fails at once, never waits");
}

void test_ping_pong() {
  Model m;
  m.row_bytes = 32768;
  FrontConfig fc;
  fc.chunk_rows = 8;
  fc.compute_per_row = Us(4000);
  Pair p(m, fc, Us(4000), false);
  auto pa = prompt_of(4, 11), pb = prompt_of(4, 12);
  auto ra = reference(m, pa, 40), rb = reference(m, pb, 40);
  auto t0 = Clock::now();
  Result one = p.front->generate(pa, 40);
  double single = since_ms(t0);
  Result a, b;
  t0 = Clock::now();
  std::thread ta([&] { a = p.front->generate(pa, 40); });
  std::thread tb([&] { b = p.front->generate(pb, 40); });
  ta.join();
  tb.join();
  double both = since_ms(t0);
  expect(one.tokens == ra && a.tokens == ra && b.tokens == rb, "ping-pong: interleaved conversations stay exact");
  // Sequential would take 2x; filling each box's wait with the other conversation keeps it near 1x.
  expect(both < 1.5 * single, "ping-pong: two conversations take " + std::to_string(int(both)) + " ms against " +
                                  std::to_string(int(single)) + " ms for one");
  std::printf("ping-pong: one conversation %.0f ms, two at once %.0f ms (%.2fx)\n", single, both, both / single);
}

void test_back_pressure() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
  LinkConfig c0 = config(m, 0, false, k0, {k1.pub});
  for (LinkConfig* c : {&c0, &c1}) {
    c->window = 1u << 20;
    c->max_message = 512u << 10;
    c->fragment_bytes = 64u << 10;
  }
  Link l1(c1);
  c0.port = l1.port();
  Link l0(c0);
  l0.wait_up(Ms(3000));
  l1.wait_up(Ms(3000));
  uint32_t e = l0.epoch();
  Header open;
  open.kind = Kind::Open;
  for (uint32_t s : {1u, 2u}) {
    open.session = s;
    l0.send(e, open, {}, Ms(100));
  }
  auto rows_msg = [&](uint32_t session, uint64_t step, uint32_t rows) {
    Header h;
    h.kind = Kind::Rows;
    h.session = session;
    h.step = step;
    h.rows = rows;
    std::vector<uint8_t> p(size_t(rows) * m.row_bytes);
    for (size_t i = 0; i < p.size(); ++i) p[i] = uint8_t((step * 131 + i) % 251);
    return std::make_pair(h, p);
  };
  auto [h1, p1] = rows_msg(1, 0, 16);
  auto [h2, p2] = rows_msg(1, 16, 16);
  auto [h3, p3] = rows_msg(1, 32, 16);
  expect(l0.send(e, h1, p1, Ms(100)) == Code::kNone && l0.send(e, h2, p2, Ms(100)) == Code::kNone,
         "back-pressure: two 512 KiB chunks fill the 1 MiB window");
  auto t0 = Clock::now();
  expect(l0.send(e, h3, p3, Ms(300)) == Code::kWindowFull && since_ms(t0) >= 290,
         "back-pressure: the third waits its whole wait and reports window_full");
  auto [hb, pb] = rows_msg(2, 0, 1);
  expect(l0.send(e, hb, pb, Ms(100)) == Code::kNone, "back-pressure: another conversation still sends");
  // The stage takes messages: the window opens and the third chunk goes.
  std::thread taker([&] {
    std::this_thread::sleep_for(Ms(200));
    Event ev;
    int rows_seen = 0;
    uint64_t next_step = 0;
    bool intact = true, b_seen = false;
    auto t = Clock::now();
    while (since_ms(t) < 5000 && rows_seen < 3) {
      if (!l1.next(&ev, Ms(100)) || ev.type != Event::Type::kMessage) continue;
      if (ev.msg.h.kind != Kind::Rows) continue;
      if (ev.msg.h.session == 2) {
        b_seen = true;
        continue;
      }
      auto [hx, px] = rows_msg(1, next_step, 16);
      intact = intact && ev.msg.h.step == next_step && ev.msg.payload == px;
      next_step += 16;
      ++rows_seen;
    }
    expect(rows_seen == 3 && intact, "back-pressure: the three chunks arrive whole and in order");
    expect(b_seen, "back-pressure: the other conversation's row arrived");
  });
  auto t1 = Clock::now();
  expect(l0.send(e, h3, p3, Ms(3000)) == Code::kNone, "back-pressure: the third chunk goes once the stage takes one");
  expect(since_ms(t1) >= 150, "back-pressure: it went only after the stage took a chunk");
  taker.join();
}

// One full prefill chunk (1,024 GLM-5.3-Flash rows, 32 MiB) over plain loopback with the default heartbeat: the
// I/O thread caps each write turn at 4 MiB, and must come straight back for the rest rather than sleep until the
// next PING (500 ms per 4 MiB, about 4 s for the chunk). 69-207 ms measured; the bound is 1 s so a loaded host passes.
void test_big_chunk() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
  LinkConfig c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = Ms(500);
  c0.dead_after = c1.dead_after = Ms(3000);
  Link l1(c1);
  c0.port = l1.port();
  Link l0(c0);
  l0.wait_up(Ms(3000));
  l1.wait_up(Ms(3000));
  uint32_t e = l0.epoch();
  Header h;
  h.kind = Kind::Open;
  h.session = 1;
  l0.send(e, h, {}, Ms(100));
  h.kind = Kind::Rows;
  h.rows = 1024;
  h.flags = flag::kFinal;
  std::vector<uint8_t> chunk(1024u * m.row_bytes);
  for (size_t i = 0; i < chunk.size(); ++i) chunk[i] = uint8_t(i * 7 % 253);
  auto t0 = Clock::now();
  l0.send(e, h, chunk, Ms(1000));
  Event ev;
  double ms = -1;
  bool intact = false;
  while (since_ms(t0) < 5000 && ms < 0) {
    if (!l1.next(&ev, Ms(50)) || ev.type != Event::Type::kMessage || ev.msg.h.kind != Kind::Rows) continue;
    ms = since_ms(t0);
    intact = ev.msg.payload == chunk && ev.msg.h.rows == 1024 && ev.msg.h.step == 0;
  }
  std::printf("loopback: a 32 MiB prefill chunk arrived after %.0f ms\n", ms);
  expect(ms >= 0 && intact, "big chunk: 1,024 rows arrive whole");
  expect(ms >= 0 && ms < 1000, "big chunk: 32 MiB crosses loopback in under 1 s");
}

void test_decode_overtakes_prefill() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
  c1.dead_after = Ms(5000);
  Link l1(c1);
  Proxy proxy(l1.port());
  proxy.rate(4e6);  // a 4 MB/s link: an 8 MiB prefill chunk takes about 2 s
  LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, proxy.port());
  c0.dead_after = Ms(5000);
  Link l0(c0);
  l0.wait_up(Ms(3000));
  l1.wait_up(Ms(3000));
  uint32_t e = l0.epoch();
  Header h;
  h.kind = Kind::Open;
  for (uint32_t s : {1u, 2u}) {
    h.session = s;
    l0.send(e, h, {}, Ms(100));
  }
  h.kind = Kind::Rows;
  h.session = 1;
  h.rows = 256;
  l0.send(e, h, std::vector<uint8_t>(256u * m.row_bytes), Ms(100));
  std::this_thread::sleep_for(Ms(100));
  auto t0 = Clock::now();
  h.session = 2;
  h.rows = 1;
  h.flags = flag::kFinal;
  l0.send(e, h, std::vector<uint8_t>(m.row_bytes), Ms(100));
  double row_ms = -1, chunk_ms = -1;
  Event ev;
  while (since_ms(t0) < 8000 && (row_ms < 0 || chunk_ms < 0)) {
    if (!l1.next(&ev, Ms(50)) || ev.type != Event::Type::kMessage || ev.msg.h.kind != Kind::Rows) continue;
    (ev.msg.h.session == 2 ? row_ms : chunk_ms) = since_ms(t0);
  }
  std::printf("slow link: decode row after %.0f ms, the 8 MiB chunk queued before it after %.0f ms\n", row_ms,
              chunk_ms);
  expect(row_ms >= 0 && chunk_ms >= 0 && row_ms < chunk_ms, "slow link: the decode row overtakes the prefill chunk");
  // About 130 ms measured (one fragment and the proxy's 64 KiB buffer at 4 MB/s); 790 ms without the kernel bound.
  expect(row_ms >= 0 && row_ms < 400, "slow link: the decode row waits under 0.4 s behind an 8 MiB chunk");
}


CheckResult link_result(double goodput, double p99_1, double p99_4, bool lost = false) {
  CheckResult r;
  r.goodput_MBps = goodput;
  r.step1_ms.assign(100, p99_1);
  r.step4_ms.assign(100, p99_4);
  r.lost = lost;
  r.lost_why = lost ? "link down" : "";
  return r;
}

void test_verdict() {
  struct Case {
    CheckResult r;
    Verdict want;
    const char* what;
  };
  Case cases[] = {
      {link_result(4.9, 1, 1), Verdict::kRefused, "4.9 MB/s"},
      {link_result(5.0, 1, 1), Verdict::kUsable, "5.0 MB/s"},
      {link_result(50, 81, 81), Verdict::kRefused, "33 KB step p99 81 ms"},
      {link_result(50, 80, 80), Verdict::kUsable, "33 KB step p99 80 ms"},
      {link_result(150, 1, 1, true), Verdict::kRefused, "a lost step"},
      {link_result(150, 1, 2.4), Verdict::kGood, "150 MB/s, 131 KB step p99 2.4 ms"},
      {link_result(150, 1, 3.0), Verdict::kUsable, "150 MB/s, 131 KB step p99 3.0 ms"},
      {link_result(99, 1, 1), Verdict::kUsable, "99 MB/s"},
      {link_result(150, 1, 1), Verdict::kGood, "150 MB/s"},
      {CheckResult{}, Verdict::kRefused, "no samples"},
  };
  for (const Case& c : cases) {
    Judgement j = judge(c.r);
    expect(j.verdict == c.want, std::string("verdict for ") + c.what + ": " + verdict_name(j.verdict) + " (" +
                                    j.reason + "), want " + verdict_name(c.want));
  }
  // The whole check over TLS through a throttled proxy: a 20 MB/s link is usable, a 2 MB/s link refused.
  for (auto [rate, want] : {std::pair{20e6, Verdict::kUsable}, std::pair{2e6, Verdict::kRefused}}) {
    Model m;
    m.row_bytes = 32768;
    OwnKey k0 = random_key(), k1 = random_key();
    Link l1(config(m, 1, true, k1, {k0.pub}));
    StageNode stage(m, 1, l1, nullptr, Us(0));
    Proxy proxy(l1.port());
    proxy.rate(rate);
    Link l0(config(m, 0, false, k0, {k1.pub}, proxy.port()));
    expect(l0.wait_up(Ms(3000)), "check: connected through the proxy");
    CheckConfig cfg;
    cfg.steps = 30;
    cfg.seconds = 1;
    cfg.chunk_rows = 16;
    CheckResult r = measure(l0, m.row_bytes, cfg);
    Judgement j = judge(r);
    std::printf("check at %.0f MB/s: %s (%s); goodput %.1f MB/s, 33 KB step p50 %.1f ms p99 %.1f ms\n", rate / 1e6,
                verdict_name(j.verdict), j.reason.c_str(), r.goodput_MBps, percentile(r.step1_ms, 0.5),
                percentile(r.step1_ms, 0.99));
    expect(!r.lost, "check: no step lost through the throttled proxy (" + r.lost_why + ")");
    expect(r.step1_ms.size() == 30 && r.step4_ms.size() == 30, "check: every step measured");
    expect(j.verdict == want, std::string("check at ") + std::to_string(int(rate / 1e6)) + " MB/s: " +
                                  verdict_name(j.verdict) + ", want " + verdict_name(want));
  }
}


// A pair of links with a 16 KiB window per session (the largest message too): stage 0 dials stage 1.
struct SmallPair {
  Model m;
  OwnKey k0 = random_key(), k1 = random_key();
  std::unique_ptr<Link> l1, l0;
  SmallPair() {
    m.row_bytes = 4096;
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
    LinkConfig c0 = config(m, 0, false, k0, {k1.pub});
    for (LinkConfig* c : {&c0, &c1}) c->window = c->max_message = 16u << 10;
    l1 = std::make_unique<Link>(c1);
    c0.port = l1->port();
    l0 = std::make_unique<Link>(c0);
    l0->wait_up(Ms(3000));
    l1->wait_up(Ms(3000));
  }
  // The next message on `l`, skipping UP and DOWN events; false after `wait`.
  static bool message(Link& l, Event* ev, Ms wait) {
    auto t = Clock::now();
    while (since_ms(t) < wait.count()) {
      if (l.next(ev, Ms(50)) && ev->type == Event::Type::kMessage) return true;
    }
    return false;
  }
};

Header open_header(uint32_t session) {
  Header h;
  h.kind = Kind::Open;
  h.session = session;
  return h;
}

// Taking a message allocates nothing: the credit it returns is kept in the session's entry, made when its first frame
// arrived, so a stage whose heap is exhausted still takes its messages and the sender's window still opens.
void test_next_no_alloc() {
  SmallPair p;
  const uint32_t e = p.l0->epoch();
  expect(p.l0->send(e, open_header(7), std::vector<uint8_t>(5000, 7), Ms(1000)) == Code::kNone,
         "next without allocation: a 5,000-byte OPEN is sent");
  // Wait for the message to be queued at stage 1 before taking it with every allocation failing.
  auto t = Clock::now();
  Event ev;
  bool took = false, threw = false;
  while (since_ms(t) < 3000 && !took && !threw) {
    t_fail_all = true;
    try {
      took = p.l1->next(&ev, Ms(50)) && ev.type == Event::Type::kMessage;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    t_fail_all = false;
  }
  expect(!threw && took && ev.msg.h.session == 7 && ev.msg.payload.size() == 5000,
         std::string("next without allocation: stage 1 takes the OPEN with every allocation failing (") +
             (threw ? "next() threw bad_alloc" : took ? "taken" : "nothing taken") + ")");
  // The 5,000 bytes came back as credit: a message the size of the whole window goes on the same session.
  Header rows;
  rows.kind = Kind::Rows;
  rows.session = 7;
  rows.rows = 4;
  expect(p.l0->send(e, rows, std::vector<uint8_t>(4 * p.m.row_bytes, 1), Ms(2000)) == Code::kNone,
         "next without allocation: the credit returns and a 16 KiB ROWS fills the window");
  expect(SmallPair::message(*p.l1, &ev, Ms(3000)) && ev.msg.h.kind == Kind::Rows && ev.msg.h.session == 7,
         "next without allocation: the ROWS arrives");
}

// A send whose queue entry cannot be allocated answers kOom: it queues nothing and charges nothing to the window.
void test_send_oom() {
  SmallPair p;
  const uint32_t e = p.l0->epoch();
  Code c = Code::kNone;
  bool threw = false;
  std::vector<uint8_t> half(8192, 9);
  t_fail_all = true;
  try {
    c = p.l0->send(e, open_header(9), std::move(half), Ms(100));
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  t_fail_all = false;
  expect(!threw && c == Code::kOom, std::string("send oom: a send with every allocation failing answers kOom (") +
                                        (threw ? "threw bad_alloc" : code_name(c)) + ")");
  expect(p.l0->send(e, open_header(9), std::vector<uint8_t>(16u << 10, 3), Ms(500)) == Code::kNone,
         "send oom: the failed send charged nothing, a 16 KiB OPEN on the same session goes at once");
  Event ev;
  expect(SmallPair::message(*p.l1, &ev, Ms(3000)) && ev.msg.h.session == 9 && ev.msg.payload.size() == (16u << 10),
         "send oom: stage 1 receives the 16 KiB OPEN and not the failed one");
}

// An allocation that fails on the I/O thread (here a message's assembly) ends the connection with kOom; the process
// lives, the pair reconnects, and the next message is delivered.
void test_io_oom() {
  SmallPair p;
  const uint32_t e = p.l0->epoch();
  std::vector<uint8_t> payload(12345, 4);  // made before the fault is armed: only stage 1's assembly is that size
  g_fail_bytes = 12345;
  expect(p.l0->send(e, open_header(11), std::move(payload), Ms(1000)) == Code::kNone,
         "io oom: a 12,345-byte OPEN is sent");
  Event ev;
  bool down = false, up = false;
  Code why = Code::kNone;
  auto t = Clock::now();
  while (since_ms(t) < 5000 && !up) {
    if (!p.l1->next(&ev, Ms(50))) continue;
    if (ev.type == Event::Type::kDown && !down) {
      down = true;
      why = ev.code;
    }
    if (ev.type == Event::Type::kUp && down) up = true;
  }
  g_fail_bytes = 0;
  expect(down && why == Code::kOom && p.l1->stats().last_failure.find("out of memory") != std::string::npos,
         std::string("io oom: stage 1 drops the connection with oom (") + (down ? code_name(why) : "no drop") + ", " +
             p.l1->stats().last_failure + ")");
  expect(up, "io oom: the pair reconnects");
  p.l0->wait_up(Ms(3000));
  const uint32_t e2 = p.l0->epoch();
  expect(e2 != 0 && e2 != e, "io oom: stage 0 is on a new connection");
  expect(p.l0->send(e2, open_header(12), std::vector<uint8_t>(100, 5), Ms(1000)) == Code::kNone &&
             SmallPair::message(*p.l1, &ev, Ms(3000)) && ev.msg.h.session == 12 && ev.msg.payload.size() == 100,
         "io oom: the next message is delivered on the new connection");
}

// The same fault, but every allocation on the I/O thread fails from then on for 300 ms: the reason in words and the
// event queue cannot grow, and stage 1 still gets its DOWN (oom) so it can free the connection's conversations; a new
// connection that arrives meanwhile is closed, and once memory is back the pair reconnects and delivers.
void test_io_oom_sustained() {
  SmallPair p;
  const uint32_t e = p.l0->epoch();
  std::vector<uint8_t> payload(12345, 6);
  g_sticky = true;
  g_fail_bytes = 12345;
  expect(p.l0->send(e, open_header(13), std::move(payload), Ms(1000)) == Code::kNone,
         "io oom sustained: a 12,345-byte OPEN is sent");
  Event ev;
  bool down = false;
  Code why = Code::kNone;
  uint32_t down_epoch = 0;
  auto t = Clock::now();
  while (since_ms(t) < 3000 && !down) {
    if (p.l1->next(&ev, Ms(50)) && ev.type == Event::Type::kDown) {
      down = true;
      why = ev.code;
      down_epoch = ev.epoch;
    }
  }
  std::this_thread::sleep_for(Ms(300));
  g_sticky = false;
  g_fail_bytes = 0;
  expect(down && why == Code::kOom && down_epoch != 0,
         std::string("io oom sustained: stage 1 gets its DOWN (") + (down ? code_name(why) : "none") + ", epoch " +
             std::to_string(down_epoch) + ") with the I/O thread out of memory");
  bool up = false;
  t = Clock::now();
  while (since_ms(t) < 5000 && !up) up = p.l1->next(&ev, Ms(50)) && ev.type == Event::Type::kUp;
  expect(up, "io oom sustained: the pair reconnects once memory is back");
  p.l0->wait_up(Ms(3000));
  const uint32_t e2 = p.l0->epoch();
  expect(e2 != 0 && e2 != e && p.l0->send(e2, open_header(14), std::vector<uint8_t>(100, 5), Ms(1000)) == Code::kNone &&
             SmallPair::message(*p.l1, &ev, Ms(3000)) && ev.msg.h.session == 14,
         "io oom sustained: the next message is delivered on the new connection");
}

}  // namespace

int main(int argc, char** argv) {
  std::string only = argc > 1 ? argv[1] : "";
  struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {
      {"frames", test_frames},
      {"checker", test_checker},
      {"keys", test_keys},
      {"pinning", test_pinning_and_identity},
      {"two_stages", test_two_stages},
      {"drafts", test_drafts},
      {"three_stages", test_three_stages},
      {"not_connected", test_not_connected},
      {"faults", test_faults},
      {"ping_pong", test_ping_pong},
      {"back_pressure", test_back_pressure},
      {"overtake", test_decode_overtakes_prefill},
      {"big_chunk", test_big_chunk},
      {"verdict", test_verdict},
      {"next_no_alloc", test_next_no_alloc},
      {"send_oom", test_send_oom},
      {"io_oom", test_io_oom},
      {"io_oom_sustained", test_io_oom_sustained},
  };
  for (const Case& c : cases) {
    if (!only.empty() && only != c.name) continue;
    auto t0 = Clock::now();
    int before = failures;
    c.fn();
    std::printf("%-14s %s (%.0f ms)\n", c.name, failures == before ? "ok" : "FAILED", since_ms(t0));
  }
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("all link checks passed\n");
  return 0;
}
