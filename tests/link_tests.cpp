// The stage link (docs/stage-link.md) without a model or a GPU: the receive check against lost, repeated and
// reordered frames; keys and pinning; two and three stand-in stages over real TLS on loopback, with and without
// drafts, against one process computing alone; faults injected into the encrypted byte stream by a proxy (a flipped
// byte, dropped bytes, swapped segments, a stall, a cut connection): a conversation ends with the right tokens or a
// clean error, never a wrong token, and the pair reconnects by itself; two conversations filling each other's gaps;
// OPENs written and delivered in the order of their numbers; what a bad frame costs the connection;
// back-pressure per conversation; a decode row overtaking a prefill chunk on a slow link; the link check's verdict.
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/stat.h>
#include <signal.h>
#include <openssl/ssl.h>
#include <sys/socket.h>
#include <unistd.h>
#ifdef __linux__
#include <malloc.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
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
#include "link/socket.hpp"
#include "link/standin.hpp"
#include "temp_dir.hpp"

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
static thread_local int t_fail_nth = 0;  // the n-th allocation on this thread from now on fails, once
void* operator new(std::size_t n) {
  if (t_fail_nth > 0 && --t_fail_nth == 0) throw std::bad_alloc();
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

// A name with two addresses on every machine: while g_first and g_second are set, "two-addresses" is the one, then the
// other, whatever /etc/hosts holds. Each is looked up by the system's own getaddrinfo, and freeaddrinfo frees the joined
// list one entry at a time. While g_no_ipv6 is set the system has no IPv6.
static const char *g_first = nullptr, *g_second = nullptr;
static bool g_no_ipv6 = false;
extern "C" int getaddrinfo(const char* host, const char* port, const addrinfo* hints, addrinfo** res) {
  static const auto real = reinterpret_cast<int (*)(const char*, const char*, const addrinfo*, addrinfo**)>(
      dlsym(RTLD_NEXT, "getaddrinfo"));
  if (!host || std::strcmp(host, "two-addresses") != 0 || !g_first) return real(host, port, hints, res);
  addrinfo *first = nullptr, *second = nullptr;
  int rc = real(g_first, port, hints, &first);
  if (rc == 0) rc = real(g_second, port, hints, &second);
  if (rc != 0) {
    if (first) freeaddrinfo(first);
    return rc;
  }
  *res = first;
  while (first->ai_next) first = first->ai_next;
  first->ai_next = second;
  return 0;
}
extern "C" int socket(int family, int type, int protocol) noexcept(noexcept(::socket(0, 0, 0))) {
  static const auto real = reinterpret_cast<int (*)(int, int, int)>(dlsym(RTLD_NEXT, "socket"));
  if (g_no_ipv6 && family == AF_INET6) {
    errno = EAFNOSUPPORT;
    return -1;
  }
  return real(family, type, protocol);
}
#ifdef __linux__
// What the system says to the next binds, in order (0: what it says by itself), and how many there were; and, while
// g_keeps_reuse is set, a system that does not take SO_REUSEADDR back.
static std::deque<int> g_binds;
static int g_bound = 0;
static bool g_keeps_reuse = false;
extern "C" int bind(int fd, const sockaddr* a, socklen_t size) noexcept {
  ++g_bound;
  if (!g_binds.empty()) {
    const int why = g_binds.front();
    g_binds.pop_front();
    if (why) return errno = why, -1;
  }
  return int(syscall(SYS_bind, fd, a, size));
}
extern "C" int setsockopt(int fd, int level, int name, const void* value, socklen_t size) noexcept {
  if (g_keeps_reuse && level == SOL_SOCKET && name == SO_REUSEADDR && *static_cast<const int*>(value) == 0)
    return errno = ENOBUFS, -1;
  return int(syscall(SYS_setsockopt, fd, level, name, value, size));
}
#endif

struct LinkHeld {
  size_t received = 0, out = 0, assembling = 0;
  uint64_t waiting = 0;
  bool empty() const { return received == 0 && out == 0 && assembling == 0 && waiting == 0; }
};

template <typename Tag>
struct LinkAccess {
  static inline auto read = +[](const Link&) -> size_t { return 0; };
};
template <typename Tag, auto member>
struct RevealMapSize {
  static inline const bool set = (LinkAccess<Tag>::read = +[](const Link& l) { return (l.*member).size(); }, true);
};
struct TagReceived {};
struct TagOut {};
struct TagAssembling {};
template struct RevealMapSize<TagReceived, &Link::received_>;
template struct RevealMapSize<TagOut, &Link::out_>;
template struct RevealMapSize<TagAssembling, &Link::assembling_>;

struct LinkLockAndWaiting {
  static inline std::mutex Link::* mu = nullptr;
  static inline uint64_t Link::* waiting = nullptr;
};
template <std::mutex Link::* mu_m, uint64_t Link::* wait_m>
struct RevealLockAndWaiting {
  static inline const bool set = (LinkLockAndWaiting::mu = mu_m, LinkLockAndWaiting::waiting = wait_m, true);
};
template struct RevealLockAndWaiting<&Link::mu_, &Link::waiting_>;

LinkHeld held_in(Link& l) {
  std::lock_guard lk(l.*LinkLockAndWaiting::mu);
  return {LinkAccess<TagReceived>::read(l), LinkAccess<TagOut>::read(l), LinkAccess<TagAssembling>::read(l),
          l.*LinkLockAndWaiting::waiting};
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
    fd_ = net::open(AF_INET, SOCK_STREAM, 0);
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
  void late(Ms by) { late_ = by.count(); }  // a busy machine: this thread runs that much later after each wait
  void hold_at(uint64_t bytes) { hold_at_ = bytes; }  // the link stands still once it has carried so many
  uint64_t carried() const { return carried_; }  // bytes sent on towards the target
  void kill() {
    std::lock_guard lk(mu_);
    for (int fd : socks_) shutdown(fd, SHUT_RDWR);
  }

 private:
  void accept_loop() {
    while (!stop_) {
      pollfd p{fd_, POLLIN, 0};
      if (poll(&p, 1, 50) != 1) continue;
      int a = net::accept(fd_);
      if (a < 0) continue;
      int b = net::open(AF_INET, SOCK_STREAM, 0);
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
    net::block_sigpipe();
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
          if (send(to, chunk.data(), chunk.size(), 0) < 0) break;
          chunk = std::move(held);
          held.clear();
        }
        if (double r = rate_; r > 0) std::this_thread::sleep_for(std::chrono::duration<double>(double(n) / r));
        if (Ms by(late_); by.count() > 0) std::this_thread::sleep_for(by);
        while (carried_ >= hold_at_ && !stop_) std::this_thread::sleep_for(Ms(1));
        carried_ += chunk.size();  // before they go: whoever has them finds them counted
      }
      if (send(to, chunk.data(), chunk.size(), 0) < 0) break;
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
  std::atomic<Ms::rep> late_{0};
  std::atomic<uint64_t> hold_at_{UINT64_MAX};
  std::atomic<uint64_t> carried_{0};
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
  auto fresh = [](Inbound in = Inbound::kRequests) { return Checker(5, 100, 1000, 3000, in); };
  // The frames in order, numbered from 1; every one but the last must pass. What the last one answers.
  auto last = [&](std::vector<Header> frames, Inbound in = Inbound::kRequests) {
    Checker c = fresh(in);
    std::string bad;
    for (size_t i = 0; i < frames.size(); ++i) {
      frames[i].seq = uint32_t(i + 1);
      bad = c.check(frames[i]);
      if (i + 1 < frames.size()) expect(bad.empty(), "checker: a frame before the one tested was refused: " + bad);
    }
    return bad;
  };
  {
    Checker c = fresh();
    expect(c.check(frame(Kind::Ping, 1)).empty(), "checker: frame 1 after HELLO");
    expect(!c.check(frame(Kind::Ping, 3)).empty(), "checker: a lost frame (2 missing) is caught");
    Checker c2 = fresh();
    c2.check(frame(Kind::Ping, 1));
    expect(!c2.check(frame(Kind::Ping, 1)).empty(), "checker: a repeated frame is caught");
    Header h = frame(Kind::Ping, 1);
    h.epoch = 6;
    expect(!last({h}).empty(), "checker: a frame of another connection is caught");
    h = frame(Kind::Ping, 1);
    h.ver = 2;
    expect(!last({h}).empty(), "checker: another wire version is caught");
    expect(!last({frame(Kind(23), 0, 9)}).empty(), "checker: an unknown kind is caught");
    expect(!last({frame(Kind::Open, 0, 9, 0, 0, 1u << 7)}).empty(), "checker: an unknown flag is caught");
    expect(!last({frame(Kind::Open, 0, 0)}).empty(), "checker: a session frame for session 0 is caught");
    expect(!last({frame(Kind::Hello, 0)}).empty(), "checker: a second HELLO is caught");
    expect(!last({frame(Kind::Ping, 0, 0, 0, 0, flag::kMore)}).empty(), "checker: a fragmented PING is caught");
  }
  const uint32_t more = flag::kMore;
  // The shape of a ROWS chunk: rows, bytes and consecutive steps inside it, single-fragment chunks too.
  expect(last({frame(Kind::Rows, 0, 9, 0, 8, more), frame(Kind::Rows, 0, 9, 8, 2)}).empty(),
         "checker: a fragment that continues at 8 passes");
  const Header sibling = frame(Kind::Open, 0, 7);
  const Header edge = frame(Kind::Rows, 0, 9, UINT64_MAX - 1, 1);
  const Header over = frame(Kind::Rows, 0, 9, UINT64_MAX, 1);
  expect(last({sibling, edge}).empty(), "checker: the largest representable ROWS end is valid");
  expect(last({sibling, over}) == "ROWS past the largest position", "checker: single ROWS end checked");
  Header first = edge;
  first.flags = more;
  expect(last({sibling, first, over}) == "ROWS past the largest position", "checker: final ROWS end checked");
  for (uint64_t at : {0ull, 7ull, 9ull}) {
    expect(!last({frame(Kind::Rows, 0, 9, 0, 8, more), frame(Kind::Rows, 0, 9, at, 2)}).empty(),
           "checker: a fragment at " + std::to_string(at) + " where 8 was due is caught");
  }
  expect(!last({frame(Kind::Rows, 0, 9, UINT64_MAX - 3, 8, more)}).empty(),
         "checker: a chunk whose next fragment is past the largest position is caught");
  expect(!last({frame(Kind::Rows, 0, 9, 0, 0)}).empty(), "checker: ROWS without rows is caught");
  expect(!last({frame(Kind::Rows, 0, 9, 0, 11)}).empty(), "checker: a frame above one fragment is caught");
  {
    Header h = frame(Kind::Rows, 0, 9, 0, 3);
    h.bytes = 250;
    expect(!last({h}).empty(), "checker: ROWS bytes not rows x row_bytes is caught");
    h.rows = 0x80000000u;  // x 100 wraps to 0 in 32 bits
    h.bytes = 0;
    expect(!last({h}).empty(), "checker: ROWS rows whose bytes wrap in 32 bits is caught");
  }
  // One message's fragments agree; the rule holds for every kind, answers too.
  auto part = [](Kind k, uint64_t step, uint32_t rows, uint32_t flags, uint32_t bytes) {
    Header h = frame(k, 0, 9, step, rows, flags);
    h.bytes = bytes;
    return h;
  };
  const uint32_t res = flag::kResume;
  expect(last({part(Kind::Open, 8, 0, res | more, 1000), part(Kind::Open, 8, 0, res, 5)}).empty(),
         "checker: an OPEN of two fragments passes");
  expect(!last({part(Kind::Open, 8, 0, res | more, 1000), part(Kind::Open, 8, 0, 0, 5)}).empty(),
         "checker: flags changed inside a message is caught");
  expect(!last({part(Kind::Open, 8, 0, res | more, 1000), part(Kind::Open, 16, 0, res, 5)}).empty(),
         "checker: an OPEN's step changed inside the message is caught");
  expect(!last({part(Kind::Open, 0, 3, more, 1000), part(Kind::Open, 0, 0, 0, 5)}).empty(),
         "checker: an OPEN's rows changed inside the message is caught");
  expect(!last({part(Kind::Open, 0, 0, more, 1000), frame(Kind::Rows, 0, 9, 0, 1)}).empty(),
         "checker: another kind inside a message is caught");
  expect(!last({part(Kind::Error, 0, 0, more, 1000), frame(Kind::Ack, 0, 9)}, Inbound::kAnswers).empty(),
         "checker: another kind inside an answer is caught");
  expect(last({part(Kind::Open, 0, 0, more, 1000), part(Kind::Open, 0, 0, more, 1000), part(Kind::Open, 0, 0, 0, 1000)})
             .empty(),
         "checker: a message of exactly the largest size passes");
  for (Kind k : {Kind::Open, Kind::Error}) {
    expect(!last({part(k, 0, 0, more, 1000), part(k, 0, 0, more, 1000), part(k, 0, 0, more, 1000), part(k, 0, 0, 0, 1)},
                 k == Kind::Open ? Inbound::kRequests : Inbound::kAnswers)
                .empty(),
           std::string("checker: an ") + kind_name(k) + " above the largest message is caught");
  }
  {
    Checker c = fresh();
    c.check(frame(Kind::Rows, 1, 9, 0, 8, more));
    expect(c.check(frame(Kind::Rows, 2, 10, 5, 1)).empty() && c.check(frame(Kind::Rows, 3, 9, 8, 1)).empty() &&
               c.open_messages() == 0,
           "checker: another session's message between two fragments passes, and nothing is kept after the last");
  }
  // Direction: requests reach stages 1..N-1, answers stage 0; with N > 2 a dialer receives neither.
  const Kind requests[] = {Kind::Open, Kind::Rows, Kind::Cancel, Kind::Close};
  const Kind answers[] = {Kind::Ack, Kind::Token, Kind::Error};
  for (Inbound in : {Inbound::kRequests, Inbound::kAnswers, Inbound::kNothing}) {
    for (Kind k : requests) {
      expect(last({frame(k, 0, 9, 0, k == Kind::Rows ? 1 : 0)}, in).empty() == (in == Inbound::kRequests),
             std::string("checker: direction of ") + kind_name(k));
    }
    for (Kind k : answers) {
      expect(last({frame(k, 0, 9)}, in).empty() == (in == Inbound::kAnswers),
             std::string("checker: direction of ") + kind_name(k));
    }
    expect(last({frame(Kind::Credit, 0, 9)}, in).empty(), "checker: CREDIT goes both ways");
  }
  expect(inbound(false, 0, 2) == Inbound::kAnswers && inbound(true, 1, 2) == Inbound::kRequests &&
             inbound(true, 0, 3) == Inbound::kAnswers && inbound(true, 1, 3) == Inbound::kRequests &&
             inbound(true, 2, 3) == Inbound::kRequests && inbound(false, 0, 3) == Inbound::kAnswers &&
             inbound(false, 1, 3) == Inbound::kAnswers && inbound(false, 2, 3) == Inbound::kNothing,
         "checker: each stage's side of its connections");
  // What needs a session's state is the stage's to judge: the check passes it.
  expect(last({frame(Kind::Rows, 0, 9, 4, 1, flag::kFinal)}).empty(), "checker: ROWS never opened passes to the stage");
  expect(last({frame(Kind::Open, 0, 9), frame(Kind::Open, 0, 9)}).empty(), "checker: a repeated OPEN passes to the stage");
  expect(last({frame(Kind::Open, 0, 9), frame(Kind::Rows, 0, 9, 0, 2), frame(Kind::Rows, 0, 9, 7, 1)}).empty(),
         "checker: a gap between two chunks passes to the stage");
  expect(last({frame(Kind::Open, 0, 9), frame(Kind::Close, 0, 9), frame(Kind::Rows, 0, 9, 0, 1)}).empty(),
         "checker: ROWS after CLOSE passes to the stage");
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
  const std::string dir = make_temp_dir("ragon-link-test");
  bool keygen = run("command -v ssh-keygen").size() > 0;
  if (!keygen) {
    std::printf("keys: ssh-keygen not found, the OpenSSH file checks are skipped\n");
  } else {
    run("ssh-keygen -q -t ed25519 -N '' -C ragon-node -f '" + dir + "/k'");
    OwnKey k = load_own_key(dir + "/k");
    std::vector<Ed25519Key> pub = load_pinned_keys(dir + "/k.pub");
    expect(pub.size() == 1 && pub[0] == k.pub, "keys: the private file's key is the .pub file's key");
    expect(key_from_seed(k.seed).pub == k.pub, "keys: the seed derives the same public key");
    run("ssh-keygen -q -t ed25519 -N secret -C x -f '" + dir + "/p'");
    bool refused = false;
    try {
      load_own_key(dir + "/p");
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find("passphrase") != std::string::npos;
    }
    expect(refused, "keys: a passphrase-protected key is refused by name");
    run("ssh-keygen -q -t rsa -b 2048 -N '' -f '" + dir + "/r'");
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
  std::filesystem::remove_all(dir);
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
#ifdef __linux__  // Link::stats reads acknowledged TCP bytes from Linux TCP_INFO.
  LinkStats s = p.l0->stats();
  expect(s.tcp_bytes_sent >= 100ull * 32768, "two stages: the prompt's rows crossed the wire (" +
                                                  std::to_string(s.tcp_bytes_sent) + " bytes)");
#endif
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
  Link out1(config(m, 1, false, k[1], pins, in2.port())),
      out2(config(m, 2, false, k[2], pins, in0.port()));
  StageNode s1(m, 1, in1, &out1, Us(0)), s2(m, 2, in2, &out2, Us(0));
  expect(out1.wait_up(Ms(3000)) && out2.wait_up(Ms(3000)), "three stages: downstream links ready");
  const auto middle_epoch = out1.epoch(), return_epoch = out2.epoch();
  for (uint32_t draft : {1u, 4u}) {
    Link out0(config(m, 0, false, k[0], pins, in1.port()));
    FrontConfig fc;
    fc.chunk_rows = 8;
    fc.chunk_deadline = Ms(3000);
    fc.draft = draft;
    Front front(m, out0, in0, fc);
    for (Link* l : {&in0, &in1, &in2, &out0, &out1, &out2}) l->wait_up(Ms(3000));
    auto prompt = prompt_of(30, 7);
    auto ref = reference(m, prompt, 50);
    Result r = front.generate(prompt, 50);
    expect(r.code == Code::kNone && r.tokens == ref, "three stages (ring 0->1->2->0, draft " + std::to_string(draft) +
                                                         "): tokens equal one process alone (" + r.why + ")");
    expect(out1.epoch() == middle_epoch && out2.epoch() == return_epoch,
           "three stages: first conversation on the new upstream dialer keeps both downstream epochs");
  }

  out1.stop();
  Link out0(config(m, 0, false, k[0], pins, in1.port()));
  FrontConfig fc;
  fc.chunk_deadline = Ms(3000);
  Front front(m, out0, in0, fc);
  expect(out0.wait_up(Ms(3000)) && in0.epoch() == return_epoch, "three stages: front connected before refusal");
  auto failure = front.generate({7}, 1);
  expect(failure.code == Code::kPeerLost && failure.why != "no answer within the deadline" &&
             failure.why != "the pair is not connected",
         "three stages: a failed downstream admission reaches the front");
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

int open_sockets() {
  int n = 0;
  struct stat st;
  for (int fd = 0; fd < 1024; ++fd) n += fstat(fd, &st) == 0 && S_ISSOCK(st.st_mode);
  return n;
}

// Another program's listener on one address; port 0: any free port.
int holder(const char* address, uint16_t* port) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICHOST;
  if (getaddrinfo(address, std::to_string(*port).c_str(), &hints, &res) != 0) return -1;
  int fd = socket(res->ai_family, SOCK_STREAM, 0);
  if (fd >= 0 && (bind(fd, res->ai_addr, res->ai_addrlen) != 0 || listen(fd, 8) != 0)) {
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  sockaddr_storage ss{};
  socklen_t len = sizeof(ss);
  if (fd >= 0 && getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &len) == 0)
    *port = ntohs(ss.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                           : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
  return fd;
}

// A port held from before a load: no program gets it, with SO_REUSEADDR or without, and whoever dials it is refused at once
// until it listens. So it is for a first start, and for one after a program whose last connections still linger on the
// port. On macOS another program can get it until it listens (link/port.hpp), and then the start is refused.
void test_held_port() {
  const auto address = [](uint16_t port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port);
    return a;
  };
  const auto taken_by = [&](uint16_t port, int reuse) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    const auto a = address(port);
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    const bool taken = bind(fd, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0;
    close(fd);
    return taken;
  };
  const auto dial = [&](uint16_t port) {  // the connection, or -1 with errno
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    const auto a = address(port);
    if (connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0) return fd;
    const int why = errno;
    close(fd);
    errno = why;
    return -1;
  };
  const auto refused = [](uint16_t port, const std::string& why) {
    return why.starts_with("cannot listen on 127.0.0.1 port " + std::to_string(port) + ": ") &&
           why.ends_with("; end the program that has this port, or choose another port with --port");
  };
  const int before = open_sockets();
  uint16_t port = 0;
  for (int start = 0; start < 3; ++start) {
    const std::string what = "held port, start " + std::to_string(start) + ": ";
    HeldPort held("127.0.0.1", port, "--port", Addresses::first);
    expect(held.port() != 0 && (start == 0 || held.port() == port), what + "it has the port");
    port = held.port();
    const auto dialled = std::chrono::steady_clock::now();
    expect(dial(port) == -1 && errno == ECONNREFUSED, what + "a caller is refused");
    expect(std::chrono::steady_clock::now() - dialled < Ms(1000), what + "a caller is refused at once");
#ifndef __APPLE__
    expect(!taken_by(port, 0) && !taken_by(port, 1), what + "no other program gets it");
    std::string why;
    try {
      HeldPort second("127.0.0.1", port, "--port", Addresses::first);
    } catch (const std::exception& e) {
      why = e.what();
    }
    expect(refused(port, why), what + "a second start is refused with what to do: " + why);
#endif
    const int fd = int(held.listen(8)), near = dial(port), far = accept(fd, nullptr, nullptr);
    expect(near >= 0 && far >= 0, what + "a caller is served once it listens");
    close(far);  // the server's side first, so that this connection lingers on its port
    char byte;
    (void)!read(near, &byte, 1);
    close(near);
    close(fd);
  }
#ifdef __APPLE__
  for (const bool any : {false, true}) {
    uint16_t lost = 0;
    if (!any) close(holder("127.0.0.1", &lost));
    HeldPort held("127.0.0.1", lost, "--port", Addresses::first);
    lost = held.port();
    const int other = holder("127.0.0.1", &lost);
    expect(other >= 0, "held port: another program takes it before it listens");
    std::string why;
    try {
      close(int(held.listen(8)));
    } catch (const std::exception& e) {
      why = e.what();
    }
    expect(refused(lost, why) && why.find(std::strerror(EADDRINUSE)) != std::string::npos,
           "held port: a port lost before it listens is refused with what to do: " + why);
    close(other);
  }
#endif
  expect(open_sockets() == before, "held port: no socket stays open");
  const auto wrong = [](const char* text) {
    try {
      port_number("--port", text);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what()).starts_with("--port: ");
    }
    return false;
  };
  for (const char* text : {"", "0", "-1", "+80", " 80", "80 ", "80x", "x", "65536", "70000", "4294967376"})
    expect(wrong(text), std::string("port number: \"") + text + "\" is refused");
  expect(port_number("--port", "1") == 1 && port_number("--port", "65535") == 65535, "port number: 1 and 65535");
}

#ifdef __linux__
// SO_REUSEADDR lets another program take the port of a program that does not listen yet, so the hold sets it only for a port
// that is said to be in use, and is no hold when the system does not take it back.
void test_held_port_reuse() {
  const int before = open_sockets();
  const auto held = [](std::deque<int> says, bool keeps_reuse, std::string* why) {
    g_binds = std::move(says), g_bound = 0, g_keeps_reuse = keeps_reuse;
    bool had = true;
    try {
      HeldPort port("127.0.0.1", 0, "--port", Addresses::first);
    } catch (const std::exception& e) {
      had = false;
      *why = e.what();
    }
    g_binds.clear(), g_keeps_reuse = false;
    return had;
  };
  std::string why;
  for (const int error : {EACCES, EADDRNOTAVAIL, ENOBUFS}) {
    const std::string reason = std::strerror(error);
    expect(!held({error}, false, &why) && g_bound == 1 && why.find(reason) != std::string::npos,
           "held port: \"" + reason + "\" is no reason to try again: " + why);
  }
  expect(held({EADDRINUSE}, false, &why) && g_bound == 2, "held port: one in use is tried again, with reuse: " + why);
  expect(!held({EADDRINUSE}, true, &why) && why.find(std::strerror(ENOBUFS)) != std::string::npos,
         "held port: one that others can still take is refused: " + why);
  expect(open_sockets() == before, "held port: no socket stays open after a refusal");
}
#endif

// A server told to listen on a name has the port on the first address, whoever has it on the others; and on no other
// address when the first is taken.
void test_held_first_address() {
  for (const bool first_taken : {false, true}) {
    uint16_t port = 0;
    const int other = holder("127.0.0.1", &port);
    g_first = first_taken ? "127.0.0.1" : "::1", g_second = first_taken ? "::1" : "127.0.0.1";
    std::string why;
    sockaddr_storage at{};
    try {
      HeldPort held("two-addresses", port, "--port", Addresses::first);
      socklen_t size = sizeof(at);
      getsockname(int(held.socket()), reinterpret_cast<sockaddr*>(&at), &size);
    } catch (const std::exception& e) {
      why = e.what();
    }
    g_first = g_second = nullptr;
    close(other);
    if (first_taken)
      expect(why.starts_with("cannot listen on 127.0.0.1 port "), "first address: it is taken: " + why);
    else
      expect(at.ss_family == AF_INET6, "first address: another program has the port on the second: " + why);
  }
}

// A stage told to listen on a name: the port in use on any address of the name is refused with that address, because a
// peer may dial it and reach the port's other holder. An address this machine does not have is passed over.
void test_listen_in_use() {
  Model m;
  m.row_bytes = 4096;
  const OwnKey k0 = random_key(), k1 = random_key();
  auto listens = [&](const char* host, uint16_t port, std::string* why, int fail_nth = 0) -> std::unique_ptr<Link> {
    LinkConfig c = config(m, 1, true, k1, {k0.pub}, port);
    c.host = host;
    try {
      t_fail_nth = fail_nth;
      auto link = std::make_unique<Link>(c);
      t_fail_nth = 0;
      return link;
    } catch (const std::exception& e) {
      t_fail_nth = 0;
      *why = e.what();
      return nullptr;
    }
  };
  uint16_t any = 0;
  const int v6 = holder("::1", &any);
  if (v6 >= 0) close(v6);
  const std::string a = "127.0.0.1", b = v6 >= 0 ? "::1" : "127.0.0.2";  // macOS has no 127.0.0.2, but ::1
  // A port free on both, then held on one.
  auto held = [&](const std::string& address, uint16_t* port) {
    for (int i = 0; i < 100; ++i) {
      *port = 0;
      const int fd = holder(address.c_str(), port), other = holder((address == a ? b : a).c_str(), port);
      if (other >= 0) close(other);
      if (fd >= 0 && other >= 0) return fd;
      if (fd >= 0) close(fd);
    }
    return -1;
  };
  auto refuses = [&](const char* host, const std::string& address, uint16_t port, const std::string& what) {
    const int before = open_sockets();
    std::string why;
    auto link = listens(host, port, &why);
    expect(!link, "listen: " + what + " is refused");
    expect((address.empty() || why.find(" " + address + " ") != std::string::npos) &&
               why.find("port " + std::to_string(port)) != std::string::npos &&
               why.find(std::strerror(EADDRINUSE)) != std::string::npos,
           "listen: " + what + ": the refusal names " + address + ", the port and the reason: " + why);
    link.reset();
    expect(open_sockets() == before, "listen: " + what + ": no socket stays open");
  };
  auto reached = [&](std::unique_ptr<Link> l1, const std::string& what, const std::string& why) {
    expect(l1 != nullptr, "listen: " + what + " starts: " + why);
    if (!l1) return;
    Link l0(config(m, 0, false, k0, {k1.pub}, l1->port()));
    expect(l0.wait_up(Ms(5000)), "listen: " + what + ": a peer reaches it");
  };
  auto starts = [&](const char* host, const std::string& what) {
    std::string why;
    auto l1 = listens(host, 0, &why);
    reached(std::move(l1), what, why);
  };
  for (const auto& [first, second] : {std::pair(a, b), std::pair(b, a)}) {
    g_first = first.c_str(), g_second = second.c_str();
    for (const auto& address : {first, second}) {
      const std::string what = first + " then " + second + ", " + address + " in use";
      uint16_t port = 0;
      const int fd = held(address, &port);
      expect(fd >= 0, "listen: " + what + ": a port to hold");
      if (fd < 0) continue;
      refuses("two-addresses", address, port, what);
      // Without memory at any point: the refusal or std::bad_alloc, and no socket stays open.
      int left_open = 0, n = 0;
      std::string why = std::bad_alloc().what();
      while (why == std::bad_alloc().what() && n < 1000) {
        const int before = open_sockets();
        (void)listens("two-addresses", port, &why, ++n);
        left_open += open_sockets() - before;
      }
      expect(n > 1 && n < 1000 && left_open == 0, "listen: " + what + ", no memory: " + std::to_string(left_open) +
                                                      " sockets stay open over " + std::to_string(n) + " places");
      close(fd);
    }
  }
  // "" is every address: 0.0.0.0 and [::] do not refuse each other, and a holder of all of IPv4 is seen.
  starts("", "every address");
  {
    uint16_t port = 0;
    const int fd = holder("0.0.0.0", &port);
    refuses("", "", port, "every address, 0.0.0.0 in use");  // named as 0.0.0.0, or as :: where that is tried first
    close(fd);
  }
  {
    std::string why;
    auto one = listens("localhost", 0, &why);  // one address or two, as the machine has it
    expect(one != nullptr, "listen: a stage on localhost starts: " + why);
    if (one) expect(!listens("localhost", one->port(), &why), "listen: a second stage on localhost is refused");
  }
  g_first = a.c_str(), g_second = b.c_str();
  starts("two-addresses", "a port the system picks");
  g_second = a.c_str();
  starts("two-addresses", "the same address twice");
  {
    // A port let go may be given to another program, and the stage then rightly refuses it: once more, on another port.
    std::unique_ptr<Link> own;
    std::string why;
    bool lost = true;
    for (int round = 0; round < 10 && lost; ++round) {
      uint16_t port = 0;
      close(held(a, &port));
      const int thief = round == 0 ? holder(a.c_str(), &port) : -1;  // the first port goes to one
      expect(round > 0 || thief >= 0, "listen: another program takes the port");
      own = listens("two-addresses", port, &why);
      const int probe = own ? -1 : holder(a.c_str(), &port);
      lost = !own && probe < 0;
      if (probe >= 0) close(probe);
      if (thief >= 0) close(thief);
    }
    reached(std::move(own), "the same address twice with a port of its own", why);
  }
  const char* nobody = "192.0.2.1";  // an address set aside for documentation: no machine has it
  g_first = nobody;
  starts("two-addresses", "an address the machine does not have, first");
  g_first = a.c_str(), g_second = nobody;
  starts("two-addresses", "an address the machine does not have, last");
  g_first = "::1", g_second = a.c_str(), g_no_ipv6 = true;
  starts("two-addresses", "a machine without IPv6");
  g_no_ipv6 = false;
  g_first = g_second = nobody;
  std::string why;
  expect(!listens("two-addresses", 0, &why) && why.find(nobody) != std::string::npos,
         "listen: a name with no address of this machine is refused: " + why);
  g_first = g_second = nullptr;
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
  constexpr int kPrompt = 4, kNew = 40;
  Pair p(m, fc, Us(12000), false);  // a busy second stage
  auto pa = prompt_of(kPrompt, 11), pb = prompt_of(kPrompt, 12);
  auto ra = reference(m, pa, kNew), rb = reference(m, pb, kNew);
  // Each row waits 4 ms on each box, and a conversation's next row needs the answer to the one before. One after the
  // other, two conversations take at least twice this, on any machine and under any load; less proves that one fills the
  // other's waits. Load only makes a turn slower, so a slow turn is no fault and is tried again.
  const double least = (kPrompt + kNew - 1) * 2 * 4.0;
  double both = 0;
  for (int turn = 0; turn < 5 && (turn == 0 || both >= 2 * least); ++turn) {
    Result a, b;
    auto t0 = Clock::now();
    std::thread ta([&] { a = p.front->generate(pa, kNew); });
    std::thread tb([&] { b = p.front->generate(pb, kNew); });
    ta.join();
    tb.join();
    both = since_ms(t0);
    expect(a.tokens == ra && b.tokens == rb, "ping-pong: interleaved conversations stay exact");
    std::printf("ping-pong: two conversations at once %.0f ms; one after the other at least %.0f ms\n", both, 2 * least);
  }
  auto t0 = Clock::now();
  Result one = p.front->generate(pa, kNew);
  double single = since_ms(t0);
  expect(one.tokens == ra, "ping-pong: a conversation alone is exact");
  expect(single >= least, "ping-pong: a conversation alone waits for every row on both boxes (" +
                              std::to_string(int(single)) + " ms)");
  expect(both < 2 * least, "ping-pong: two conversations take " + std::to_string(int(both)) + " ms, one after the other at least " +
                               std::to_string(int(2 * least)));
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

// What stage 1 of the next test received before the first ROWS of conversation 2, counted where the headers are read (one
// thread; a header is read again until its frame is whole).
std::atomic<uint64_t> g_before_row{0};
std::atomic<uint32_t> g_last_seq{UINT32_MAX};
std::atomic<bool> g_row_seen{false};
bool counts_before_row(const uint8_t* bytes, Header* h) {
  if (!decode(bytes, h)) return false;
  if (h->kind == Kind::Rows && h->session == 2) g_row_seen = true;
  if (!g_row_seen && g_last_seq.exchange(h->seq) != h->seq) g_before_row += kHeaderBytes + h->bytes;
  return true;
}

void test_decode_overtakes_prefill() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
  c1.dead_after = Ms(60000);  // the link stands still below, for as long as a busy machine takes
  Link l1(c1, SSL_write, counts_before_row);
  Proxy proxy(l1.port());
  proxy.rate(4e6);  // a 4 MB/s link: an 8 MiB prefill chunk takes about 2 s
  LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, proxy.port());
  c0.dead_after = c1.dead_after;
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
  // The link stands still 0.1 s into the chunk, until the row is handed over: what is ahead of the row then depends on
  // the sender alone, however late this thread runs.
  const uint64_t stop = proxy.carried() + 400'000;
  proxy.hold_at(stop);
  auto t0 = Clock::now();
  l0.send(e, h, std::vector<uint8_t>(256u * m.row_bytes), Ms(100));
  while (proxy.carried() < stop && since_ms(t0) < 60000) std::this_thread::sleep_for(Ms(5));
  const uint64_t carried = proxy.carried();
  proxy.late(Ms(12));  // until the row is there, a quarter of the rate: time says nothing about the order on the wire
  t0 = Clock::now();
  h.session = 2;
  h.rows = 1;
  h.flags = flag::kFinal;
  l0.send(e, h, std::vector<uint8_t>(m.row_bytes), Ms(100));
  proxy.hold_at(UINT64_MAX);
  double row_ms = -1, chunk_ms = -1;
  Event ev;
  while (since_ms(t0) < 60000 && (row_ms < 0 || chunk_ms < 0)) {
    if (!l1.next(&ev, Ms(50)) || ev.type != Event::Type::kMessage || ev.msg.h.kind != Kind::Rows) continue;
    (ev.msg.h.session == 2 ? row_ms : chunk_ms) = since_ms(t0);
    proxy.late(Ms(0));
  }
  const double ahead = double(int64_t(g_before_row - carried));
  std::printf("slow link: decode row after %.0f ms and %.0f KB, the 8 MiB chunk queued before it after %.0f ms\n", row_ms,
              ahead / 1e3, chunk_ms);
  expect(row_ms >= 0 && chunk_ms >= 0 && row_ms < chunk_ms, "slow link: the decode row overtakes the prefill chunk");
#ifdef __linux__  // Link::adopt_locked sets TCP_NOTSENT_LOWAT on Linux.
  // One fragment and the buffers up to the proxy, about 0.13 s of this link; about 0.8 s of it without the kernel bound.
  expect(row_ms >= 0 && ahead < 0.4 * 4e6, "slow link: the decode row waits behind under 0.4 s of the link's bytes, not " +
                                               std::to_string(ahead / 4e6) + " s");
#endif
}


}  // namespace

// The link check itself (src/link/check.cpp) on the throttled link's own time: the bytes it carried over its rate. What
// it reports is then what a link of that rate gives, however late a busy machine runs its threads. This copy takes the
// place of the library's.
static std::atomic<const Proxy*> g_link{nullptr};
static double g_link_rate = 0;
static Clock::time_point g_link_since;
static Clock::duration link_time() {
  double s = double(g_link.load()->carried()) / g_link_rate;
  if (since_ms(g_link_since) > 120e3) s += 3600;  // nothing comes any more: the check's own deadlines name it
  return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}
#define now() time_point(link_time())
#include "link/check.cpp"
#undef now

namespace {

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
  // The whole check over TLS through a throttled proxy: a 20 MB/s link is usable, also where the machine lets under
  // 5 MB a second of it through and once runs nothing of it for 0.7 s, and a 2 MB/s link refused.
  struct Throttled {
    double rate;
    Ms late, still;
    Verdict want;
  };
  for (auto [rate, late, still, want] :
       {Throttled{20e6, Ms(0), Ms(0), Verdict::kUsable}, Throttled{20e6, Ms(4), Ms(700), Verdict::kUsable},
        Throttled{2e6, Ms(0), Ms(0), Verdict::kRefused}}) {
    Model m;
    m.row_bytes = 32768;
    OwnKey k0 = random_key(), k1 = random_key();
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub});
    // How long a machine may leave the proxy or the other stage unscheduled says nothing about the link. The rule for
    // a silent peer has its own case: "stall (black hole)" in test_faults.
    c1.dead_after = Ms(60000);
    Link l1(c1);
    StageNode stage(m, 1, l1, nullptr, Us(0));
    Proxy proxy(l1.port());
    proxy.rate(rate);
    LinkConfig c0 = config(m, 0, false, k0, {k1.pub}, proxy.port());
    c0.dead_after = c1.dead_after;
    Link l0(c0);
    expect(l0.wait_up(Ms(3000)), "check: connected through the proxy");
    proxy.late(late);
    g_link_rate = rate;
    g_link_since = Clock::now();
    g_link = &proxy;
    const auto t0 = Clock::now();
    std::future<void> stands;
    if (still.count() > 0) {
      const uint64_t stop = proxy.carried() + 2'000'000;  // among the steps
      proxy.hold_at(stop);
      stands = std::async(std::launch::async, [&proxy, stop, still = still] {
        while (proxy.carried() < stop && since_ms(g_link_since) < 60000) std::this_thread::sleep_for(Ms(1));
        std::this_thread::sleep_for(still);
        proxy.hold_at(UINT64_MAX);
      });
    }
    CheckConfig cfg;
    cfg.steps = 30;
    cfg.seconds = 1;
    cfg.chunk_rows = 16;
    cfg.idle_seconds = 1.2;  // two PINGs
    CheckResult r = measure(l0, m.row_bytes, cfg);
    if (stands.valid()) stands.get();
    Judgement j = judge(r);
    std::printf("check at %.0f MB/s: %s (%s); goodput %.1f MB/s, 33 KB step p50 %.1f ms p99 %.1f ms; took %.0f ms\n",
                rate / 1e6, verdict_name(j.verdict), j.reason.c_str(), r.goodput_MBps, percentile(r.step1_ms, 0.5),
                percentile(r.step1_ms, 0.99), since_ms(t0));
    expect(r.goodput_MBps > 0.95 * rate / 1e6 && r.goodput_MBps < 1.01 * rate / 1e6,
           "check: goodput " + std::to_string(r.goodput_MBps) + " MB/s of a link's " + std::to_string(rate / 1e6));
    expect(!r.lost, "check: no step lost through the throttled proxy (" + r.lost_why +
                        "; stage 1: " + l1.stats().last_failure + ")");
    expect(r.step1_ms.size() == 30 && r.step4_ms.size() == 30, "check: every step measured");
    expect(!r.ping_idle_ms.empty() && !r.ping_load_ms.empty(), "check: a round trip on the idle and on the full link");
    expect(late.count() > 0 || percentile(r.ping_idle_ms, 0.5) < percentile(r.ping_load_ms, 0.5),
           "check: a PING on a full link waits behind the rows");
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

Header of_kind(Kind kind, uint32_t flags = 0, uint32_t rows = 0) {
  Header h;
  h.kind = kind;
  h.flags = flags;
  h.rows = rows;
  return h;
}

Header open_header(uint32_t session) {
  Header h;
  h.kind = Kind::Open;
  h.session = session;
  return h;
}

void test_rows_end_epoch() {
  // A local decoder moves the fixture's origin to the arithmetic boundary. Both peers send ordinary small chunks.
  auto near_end = [](const uint8_t* bytes, Header* h) {
    if (!decode(bytes, h)) return false;
    if (h->kind == Kind::Rows && h->session == 2) h->step += UINT64_MAX - 1;
    return true;
  };
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  auto c1 = config(m, 1, true, k1, {k0.pub});
  c1.fragment_bytes = m.row_bytes;
  Link receiver(c1, SSL_write, near_end);
  for (uint32_t count : {1u, 2u}) {
    auto c0 = config(m, 0, false, k0, {k1.pub}, receiver.port());
    c0.fragment_bytes = m.row_bytes;
    Link sender(c0);
    expect(sender.wait_up(Ms(3000)), "ROWS end: connected");
    auto epoch = sender.epoch();
    Event e;
    for (uint32_t id : {1u, 2u}) {
      expect(sender.send(epoch, open_header(id), {}, Ms(100)) == Code::kNone &&
                 SmallPair::message(receiver, &e, Ms(2000)) && e.epoch == epoch && e.msg.h.session == id,
             "ROWS end: both conversations admitted to the stage");
    }
    Header rows;
    rows.kind = Kind::Rows;
    rows.session = 2;
    rows.step = 2 - count;
    rows.rows = count;
    expect(sender.send(epoch, rows, std::vector<uint8_t>(size_t(count) * m.row_bytes), Ms(100)) == Code::kNone,
           "ROWS end: chunk queued");
    bool down = receiver.next(&e, Ms(2000)) && e.type == Event::Type::kDown && e.epoch == epoch &&
                e.code == Code::kProtocol && e.why.find("largest position") != std::string::npos;
    expect(down, "ROWS end: first event is the epoch protocol error (" + std::to_string(count) + " fragments)");
  }
}

void test_standin_positions() {
  SmallPair pair;
  StageNode stage(pair.m, 1, *pair.l1, nullptr, Us(0));
  const uint32_t epoch = pair.l0->epoch();
  for (uint32_t id : {1u, 2u, 3u}) {
    expect(pair.l0->send(epoch, open_header(id), {}, Ms(100)) == Code::kNone, "positions: session opened");
  }
  auto rows = [&](uint32_t id, uint64_t step, uint32_t n, uint32_t flags, Kind answer) {
    Header h;
    h.kind = Kind::Rows;
    h.session = id;
    h.step = step;
    h.rows = n;
    h.flags = flags;
    Event e;
    const auto rc = pair.l0->send(epoch, h, std::vector<uint8_t>(size_t(n) * pair.m.row_bytes), Ms(500));
    if (rc != Code::kNone || !SmallPair::message(*pair.l0, &e, Ms(2000))) return false;
    if (e.msg.h.session != id || e.msg.h.kind != answer || e.epoch != epoch) return false;
    if (answer != Kind::Error) return true;
    uint32_t code = 0;
    if (e.msg.payload.size() != sizeof(code)) return false;
    std::memcpy(&code, e.msg.payload.data(), sizeof(code));
    return code == uint32_t(Code::kProtocol);
  };
  expect(rows(1, 0, 1, 0, Kind::Ack) && rows(2, 0, 1, 0, Kind::Ack), "positions: both sessions processed one row");
  expect(rows(1, 2, 1, 0, Kind::Error) && stage.rows_done() == 2, "positions: skipped row rejected before compute");
  expect(rows(2, 1, 3, flag::kDraft, Kind::Ack) && rows(2, 2, 1, 0, Kind::Ack),
         "positions: sibling rolls back two draft rows on the same connection");
  expect(rows(3, 0, 3, flag::kDraft, Kind::Ack) && rows(3, 0, 1, 0, Kind::Error),
         "positions: at least the first draft row must survive");
  expect(rows(2, 3, 1, 0, Kind::Ack), "positions: sibling continues at its committed end");
  Header resume = open_header(4);
  resume.flags = flag::kResume;
  resume.step = 6;
  expect(pair.l0->send(epoch, resume, {}, Ms(100)) == Code::kNone &&
             rows(4, 3, 1, 0, Kind::Ack) && rows(4, 4, 1, 0, Kind::Ack) && rows(4, 3, 1, 0, Kind::Error),
         "positions: RESUME may shorten its prefix only on the first chunk");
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
  // The number is spent with the failed OPEN; the session's window is not: a 16 KiB message on it goes at once.
  expect(p.l0->send(e, open_header(9), {}, Ms(100)) == Code::kProtocol, "send oom: the failed OPEN's number is spent");
  Header rows;
  rows.kind = Kind::Rows;
  rows.session = 9;
  rows.rows = 4;
  expect(p.l0->send(e, rows, std::vector<uint8_t>(16u << 10, 3), Ms(500)) == Code::kNone,
         "send oom: the failed send charged nothing, 16 KiB on the same session goes at once");
  Event ev;
  expect(SmallPair::message(*p.l1, &ev, Ms(3000)) && ev.msg.h.session == 9 && ev.msg.payload.size() == (16u << 10),
         "send oom: stage 1 receives the 16 KiB and not the failed OPEN");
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

// One end of a connection by hand, frame by frame: it reads the other end's frames when the test asks (so the test
// can stop its writer) and sends any frame, also those a Link refuses to send.
class RawPeer {
 public:
  ~RawPeer() {
    if (ssl_) SSL_free(ssl_);
    if (fd_ >= 0) close(fd_);
    if (listen_ >= 0) close(listen_);
  }
  // `mine`: the HELLO's payload, empty: the one its config names.
  RawPeer(LinkConfig cfg, bool listening, std::string mine = {})
      : cfg_(cfg), tls_(cfg.key, cfg.pinned, listening), hello_(std::move(mine)) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int fd = net::open(AF_INET, SOCK_STREAM, 0);
    if (listening) {
      bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a));
      listen(fd, 1);
      socklen_t len = sizeof(a);
      getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
      port_ = ntohs(a.sin_port);
      listen_ = fd;
      return;
    }
    a.sin_port = htons(cfg.port);
    fd_ = fd;
    if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) return;
    timeouts();
    std::string why;
    ssl_ = tls_.handshake(fd_, &why);
    Header h;
    h.kind = Kind::Hello;
    h.epoch = epoch = 77;
    std::vector<uint8_t> p;
    up_ = ssl_ && put(h, hello()) && get(&h, &p) && h.kind == Kind::HelloAck;
    theirs.assign(p.begin(), p.end());
  }
  // The listening end takes the connection.
  bool take() {
    pollfd p{listen_, POLLIN, 0};
    if (poll(&p, 1, 3000) != 1) return false;
    fd_ = net::accept(listen_);
    timeouts();
    std::string why;
    ssl_ = tls_.handshake(fd_, &why);
    Header h;
    std::vector<uint8_t> pl;
    if (!ssl_ || !get(&h, &pl) || h.kind != Kind::Hello) return false;
    theirs.assign(pl.begin(), pl.end());
    epoch = h.epoch;
    h.kind = Kind::HelloAck;
    return up_ = put(h, hello());
  }
  bool up() const { return up_; }
  uint16_t port() const { return port_; }
  bool put(Header h, const std::vector<uint8_t>& p) {
    h.epoch = epoch;
    h.seq = seq_++;
    h.bytes = uint32_t(p.size());
    std::vector<uint8_t> b(kHeaderBytes);
    encode(h, b.data());
    b.insert(b.end(), p.begin(), p.end());
    return write_all(b);
  }
  // `n` frames of `bytes` zeros, as fast as TLS takes them; `fresh`: each on the session after the one before it.
  bool put_many(Header h, int n, uint32_t bytes = 0, bool fresh = false) {
    h.epoch = epoch;
    h.bytes = bytes;
    const size_t each = kHeaderBytes + bytes;
    for (std::vector<uint8_t> b; n > 0;) {
      const int now = std::min(n, 4096);
      b.assign(now * each, 0);
      for (int i = 0; i < now; ++i, h.session += fresh) h.seq = seq_++, encode(h, b.data() + i * each);
      if (!write_all(b)) return false;
      n -= now;
    }
    return true;
  }
  bool get(Header* h, std::vector<uint8_t>* p) {
    uint8_t head[kHeaderBytes];
    if (!read(head, sizeof(head)) || !decode(head, h)) return false;
    p->resize(h->bytes);
    return read(p->data(), p->size());
  }
  bool read(uint8_t* p, size_t n) {
    const NoPipe quiet;  // a read answers the other end's key update
    while (n) {
      int got = SSL_read(ssl_, p, int(n));
      if (got <= 0) return false;
      p += got;
      n -= size_t(got);
    }
    return true;
  }
  // A TLS record that no key opens: the other end's next read of the connection is an error, not its end.
  bool spoil() {
    const uint8_t record[5 + 32] = {0x17, 3, 3, 0, 32};
    const NoPipe quiet;
    return write(fd_, record, sizeof(record)) == ssize_t(sizeof(record));
  }
  uint32_t epoch = 0;
  std::string theirs;  // the payload of the other end's HELLO, HELLO_ACK or refusal

 private:
  // Once the link closed the socket a write to it raises SIGPIPE. It is taken back on this thread alone: a link's own
  // thread that does not block it still ends the test.
  struct NoPipe {
    NoPipe() {
      sigemptyset(&pipe_);
      sigaddset(&pipe_, SIGPIPE);
      pthread_sigmask(SIG_BLOCK, &pipe_, &was_);
    }
    ~NoPipe() {
      sigset_t due;
      int took = 0;
      if (sigpending(&due) == 0 && sigismember(&due, SIGPIPE)) sigwait(&pipe_, &took);
      pthread_sigmask(SIG_SETMASK, &was_, nullptr);
    }
    sigset_t pipe_, was_;
  };
  bool write_all(const std::vector<uint8_t>& b) {
    const NoPipe quiet;
    for (size_t at = 0; at < b.size();) {  // a write takes one TLS record
      const int wrote = SSL_write(ssl_, b.data() + at, int(b.size() - at));
      if (wrote <= 0) return false;
      at += size_t(wrote);
    }
    return true;
  }
  void timeouts() {
    timeval tv{3, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
  std::vector<uint8_t> hello() const {
    if (!hello_.empty()) return std::vector<uint8_t>(hello_.begin(), hello_.end());
    std::string j = "{\"build\":\"" + cfg_.me.build + "\",\"manifest\":\"" + cfg_.me.manifest +
                    "\",\"row_bytes\":" + std::to_string(cfg_.me.row_bytes) + ",\"stage\":" + std::to_string(cfg_.me.stage) +
                    ",\"stages\":" + std::to_string(cfg_.me.stages) + ",\"fragment_bytes\":" +
                    std::to_string(cfg_.fragment_bytes) + ",\"max_message\":" + std::to_string(cfg_.max_message) +
                    ",\"window\":" + std::to_string(cfg_.window) + "}";
    return std::vector<uint8_t>(j.begin(), j.end());
  }
  LinkConfig cfg_;
  Tls tls_;
  std::string hello_;
  int listen_ = -1, fd_ = -1;
  uint16_t port_ = 0;
  SSL* ssl_ = nullptr;
  uint32_t seq_ = 0;
  bool up_ = false;
};

// OPENs cross in the order of their numbers although the writer prefers the message with the fewest bytes left: a
// one-fragment OPEN queued behind one of ten fragments starts after the last byte of the long one, also while that
// one's last fragment is partly written, and a decode row of an open conversation still passes between its fragments.
void test_open_order() {
  for (uint32_t flags : {0u, uint32_t(flag::kResume)}) {
    const std::string name = flags ? "open order, RESUME: " : "open order, fresh: ";
    Model m;
    m.row_bytes = 4096;
    OwnKey k0 = random_key(), k1 = random_key();
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
    for (LinkConfig* c : {&c0, &c1}) {
      c->fragment_bytes = 64u << 10;
      c->window = c->max_message = 1u << 20;
      c->ping_every = c->dead_after = Ms(20000);  // one PING, at the start
    }
    RawPeer p(c1, true);
    c0.port = p.port();
    std::mutex mu;
    std::condition_variable cv;
    unsigned paused = 0, released = 0;
    auto pause = [&](unsigned point) {
      std::unique_lock lock(mu);
      paused = point;
      cv.notify_all();
      cv.wait(lock, [&] { return released >= point; });
    };
    auto reached = [&](unsigned point) {
      std::unique_lock lock(mu);
      return cv.wait_for(lock, Ms(3000), [&] { return paused == point; });
    };
    auto resume = [&](unsigned point) {
      std::lock_guard lock(mu);
      released = point;
      cv.notify_all();
    };
    bool first = true;
    Link l0(c0, [&](SSL* ssl, const void* bytes, int size) {
      Header frame;
      if (size >= int(kHeaderBytes) && decode(static_cast<const uint8_t*>(bytes), &frame) &&
          frame.kind == Kind::Open && frame.session == 2) {
        if (first) {
          first = false;
          pause(1);
        }
        if (!(frame.flags & flag::kMore)) {
          // Deliver the header and exactly one payload byte. Hold the remainder until the peer reads that byte.
          int n = SSL_write(ssl, bytes, int(kHeaderBytes + 1));
          if (n > 0) pause(2);
          return n;
        }
      }
      return SSL_write(ssl, bytes, size);
    });
    if (!p.take() || !l0.wait_up(Ms(3000))) {
      expect(false, name + "the connection comes up");
      return;
    }
    const uint32_t e = l0.epoch();
    Header h;
    std::vector<uint8_t> pl;
    l0.send(e, open_header(1), {}, Ms(100));  // the sibling
    bool sibling = false, ping = false;
    while (!(sibling && ping) && p.get(&h, &pl)) (h.kind == Kind::Open ? sibling : ping) = true;
    Header big = open_header(2), small = open_header(3);
    big.flags = small.flags = flags;
    expect(l0.send(e, big, std::vector<uint8_t>(10u * (64u << 10), 2), Ms(100)) == Code::kNone &&
               reached(1), name + "the first fragment is at the writer");
    expect(l0.send(e, small, std::vector<uint8_t>(100, 3), Ms(100)) == Code::kNone,
           name + "the later OPEN is queued");
    Header row;
    row.kind = Kind::Rows;
    row.session = 1;
    row.rows = 1;
    row.flags = flag::kFinal;
    l0.send(e, row, std::vector<uint8_t>(m.row_bytes), Ms(100));
    resume(1);
    unsigned fragments = 0;
    bool row_seen = false, final_seen = false, small_seen = false, small_after_end = false;
    for (unsigned i = 0; i < 12; ++i) {
      uint8_t head[kHeaderBytes];
      if (!p.read(head, sizeof(head)) || !decode(head, &h)) break;
      if (h.bytes > c0.fragment_bytes) break;
      pl.resize(h.bytes);
      if (h.kind == Kind::Open && h.session == 2) {
        ++fragments;
        if (!(h.flags & flag::kMore)) {
          bool prefix = !pl.empty() && p.read(pl.data(), 1) && pl.front() == 2;
          expect(prefix && reached(2) && !small_seen && fragments == 10,
                 name + "peer received the final header and one byte while the writer holds its suffix");
          resume(2);
          if (!prefix || !p.read(pl.data() + 1, pl.size() - 1)) break;
          final_seen = std::all_of(pl.begin(), pl.end(), [](uint8_t v) { return v == 2; });
          continue;
        }
      }
      if (!p.read(pl.data(), pl.size())) break;
      if (h.kind == Kind::Rows && h.session == 1) row_seen = fragments > 0 && !final_seen;
      if (h.kind == Kind::Open && h.session == 3) {
        small_seen = true;
        small_after_end = final_seen && i == 11;
      }
    }
    resume(2);
    expect(final_seen && small_after_end, name + "the later OPEN follows the complete final payload");
    expect(row_seen, name + "the sibling row crosses between OPEN fragments");
    expect(l0.epoch() == e, name + "the connection stays");
  }
}

// open() numbers and queues in one step: OPENs from several threads arrive in increasing order. A number is spent
// once: not after an OPEN that could not be queued, nor below the last. Used up, the connection is drained and the next
// one starts at 1.
void test_open_numbers() {
  SmallPair p;
  const uint32_t e = p.l0->epoch();
  std::vector<std::thread> threads;
  std::atomic<int> sent{0};
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 50; ++i) {
        uint32_t id = 0;
        Header h;
        h.kind = Kind::Open;
        sent += p.l0->open(e, h, std::vector<uint8_t>(size_t(t * 5000), 1), &id) == Code::kNone && id != 0;
      }
    });
  }
  for (auto& t : threads) t.join();
  Event ev;
  uint32_t last = 0;
  int got = 0;
  bool rising = true;
  while (got < 200 && SmallPair::message(*p.l1, &ev, Ms(3000))) {
    rising = rising && ev.msg.h.session > last;
    last = ev.msg.h.session;
    ++got;
  }
  expect(sent == 200 && got == 200 && rising && last == 200, "open numbers: 200 OPENs of four threads arrive in order");
  uint32_t id = 0;
  std::vector<uint8_t> payload(100, 1);
  Header h;
  h.kind = Kind::Open;
  t_fail_all = true;
  const Code oom = p.l0->open(e, h, std::move(payload), &id);
  t_fail_all = false;
  expect(oom == Code::kOom && id == 201, "open numbers: an OPEN that cannot be queued answers oom and spends its number");
  expect(p.l0->send(e, open_header(201), {}, Ms(100)) == Code::kProtocol &&
             p.l0->send(e, open_header(7), {}, Ms(100)) == Code::kProtocol,
         "open numbers: a spent number and one below the last are refused");
  expect(p.l0->open(e, h, {}, &id) == Code::kNone && id == 202 && SmallPair::message(*p.l1, &ev, Ms(3000)) &&
             ev.msg.h.session == 202,
         "open numbers: the next OPEN has the next number and nothing else was sent");
  expect(p.l0->send(e, open_header(UINT32_MAX), {}, Ms(100)) == Code::kNone, "open numbers: the largest number is valid");
  expect(p.l0->open(e, h, {}, &id) == Code::kPeerLost && id == 0, "open numbers: used up, open() gives none");
  auto t = Clock::now();
  while (since_ms(t) < 3000 && (p.l0->epoch() == e || p.l0->epoch() == 0)) std::this_thread::sleep_for(Ms(5));
  const uint32_t e2 = p.l0->epoch();
  expect(e2 != e && e2 != 0 && p.l0->open(e2, h, {}, &id) == Code::kNone && id == 1,
         "open numbers: the next connection starts them again");
}

// What a bad frame costs, on a live connection with a sibling conversation: what the link can judge from the bytes
// ends the connection; what needs a session's state reaches the stage and the connection stays.
void test_violation_scope() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  for (LinkConfig* c : {&c0, &c1}) {
    c->fragment_bytes = 8192;
    c->window = c->max_message = 16384;
    c->ping_every = c->dead_after = Ms(20000);
  }
  Link l1(c1);
  c0.port = l1.port();
  struct Frame {
    Kind kind;
    uint32_t session;
    uint64_t step;
    uint32_t rows, flags, bytes;
  };
  const uint32_t more = flag::kMore;
  struct Case {
    const char* what;
    std::vector<Frame> frames;
    bool ends;
  };
  const std::vector<Case> cases = {
      {"a gap between a chunk's fragments", {{Kind::Rows, 1, 0, 1, more, 4096}, {Kind::Rows, 1, 2, 1, 0, 4096}}, true},
      {"ROWS without rows", {{Kind::Rows, 1, 0, 0, 0, 0}}, true},
      {"ROWS bytes that are not its rows", {{Kind::Rows, 1, 0, 2, 0, 4096}}, true},
      {"another kind inside a message", {{Kind::Open, 2, 0, 0, more, 10}, {Kind::Close, 2, 0, 0, 0, 0}}, true},
      {"flags changed inside a message", {{Kind::Open, 2, 0, 0, more, 10}, {Kind::Open, 2, 0, 0, flag::kResume, 10}}, true},
      {"a message above the largest", {{Kind::Open, 2, 0, 0, more, 8192}, {Kind::Open, 2, 0, 0, more, 8192},
                                       {Kind::Open, 2, 0, 0, 0, 1}}, true},
      {"a TOKEN to stage 1", {{Kind::Token, 1, 0, 0, 0, 0}}, true},
      {"an ACK to stage 1", {{Kind::Ack, 1, 0, 0, 0, 0}}, true},
      {"an ERROR to stage 1", {{Kind::Error, 1, 0, 0, 0, 4}}, true},
      {"an OPEN of session 0", {{Kind::Open, 0, 0, 0, 0, 0}}, true},
      {"an unknown flag", {{Kind::Open, 2, 0, 0, 1u << 9, 0}}, true},
      {"a second HELLO", {{Kind::Hello, 0, 0, 0, 0, 0}}, true},
      {"a gap between two chunks", {{Kind::Rows, 1, 0, 1, 0, 4096}, {Kind::Rows, 1, 5, 1, 0, 4096}}, false},
      {"ROWS never opened", {{Kind::Rows, 9, 0, 1, 0, 4096}}, false},
      {"a repeated OPEN", {{Kind::Open, 1, 0, 0, 0, 0}}, false},
  };
  for (const Case& c : cases) {
    RawPeer p(c0, false);
    expect(p.up(), std::string("violation, ") + c.what + ": connected");
    if (!p.up()) continue;
    Header h = open_header(1);
    p.put(h, {});
    for (const Frame& f : c.frames) {
      h = Header{};
      h.kind = f.kind;
      h.session = f.session;
      h.step = f.step;
      h.rows = f.rows;
      h.flags = f.flags;
      p.put(h, std::vector<uint8_t>(f.bytes));
    }
    if (!c.ends) {
      h = Header{};
      h.kind = Kind::Close;
      h.session = 1;  // the sibling's own next message still arrives
      p.put(h, {});
    }
    // Events up to the connection's end, or the sibling's CLOSE.
    Event ev;
    bool closed = false, down = false;
    int messages = 0;
    std::string why;
    auto t = Clock::now();
    while (since_ms(t) < 3000 && !closed && !down) {
      if (!l1.next(&ev, Ms(50))) continue;
      if (ev.epoch != p.epoch) continue;
      if (ev.type == Event::Type::kDown) {
        down = ev.code == Code::kProtocol;
        why = ev.why;
        if (!down) break;
      }
      if (ev.type == Event::Type::kMessage) {
        ++messages;
        closed = ev.msg.h.kind == Kind::Close && ev.msg.h.session == 1;
      }
    }
    if (c.ends) {
      expect(down && !closed, std::string("violation, ") + c.what + ": ends the connection with a protocol error");
    } else {
      expect(closed && !down && messages == int(c.frames.size()) + 2 && l1.epoch() == p.epoch,
             std::string("violation, ") + c.what + ": reaches the stage, the connection and the sibling stay (" +
                 std::to_string(messages) + " messages " + why + ")");
    }
    // The next connection has the same number: this one's end must be seen first.
    t = Clock::now();
    if (!c.ends) {
      h = Header{};
      h.kind = Kind::Bye;
      p.put(h, {});
    }
    while (since_ms(t) < 3000 && l1.epoch() != 0) std::this_thread::sleep_for(Ms(2));
    while (l1.next(&ev, Ms(0))) {
    }
  }
}

// The HELLO on the wire, byte for byte, and what a reader takes for one: a stage of an earlier build is at the other end.
void test_hello() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  for (LinkConfig* c : {&c0, &c1}) {
    c->me.build = "quoted\"build";
    c->me.manifest = "m\n\xc3\xa9";
    c->me.stages = 2;
    c->fragment_bytes = 8192;
    c->max_message = 16384;
    c->window = 32768;
    c->ping_every = c->dead_after = Ms(20000);
  }
  const std::string head = "{\"build\":\"quoted\\\"build\",\"fragment_bytes\":8192,\"manifest\":\"m\\n\xc3\xa9\","
                           "\"max_message\":16384,\"row_bytes\":4096,\"stage\":";
  const std::string of0 = head + "0,\"stages\":2,\"window\":32768}", of1 = head + "1,\"stages\":2,\"window\":32768}";
  {
    RawPeer p(c1, true, of1);
    LinkConfig c = c0;
    c.port = p.port();
    Link l0(c);
    const bool taken = p.take();
    expect(taken && p.theirs == of0, "hello: the dialer's bytes: " + p.theirs);
    expect(l0.wait_up(Ms(3000)), "hello: the dialer takes the same form");
  }
  Link l1(c1);
  c0.port = l1.port();
  const std::string open = of0.substr(0, of0.size() - 1);
  int refused = 0;
  std::string taken;
  for (const char* name : {"build", "fragment_bytes", "manifest", "max_message", "row_bytes", "stage", "stages", "window"}) {
    const std::string other = name == std::string("build") || name == std::string("manifest") ? "7" : "\"7\"";
    for (const std::string& value : {std::string("null"), std::string("true"), std::string("-1"), other, std::string("[1]"), std::string("{\"a\":1}")}) {
      const RawPeer p(c0, false, open + ",\"" + name + "\":" + value + "}");
      ++refused;
      if (p.up() || p.theirs.find("unreadable HELLO") == std::string::npos) taken += std::string(" ") + name + ":" + value;
    }
  }
  expect(taken.empty(), "hello: " + std::to_string(refused) + " HELLOs whose member comes again with a wrong type, refused; taken:" + taken);
  // Taken, each by a link of its own: the last value counts, and members no reader knows do not.
  for (const std::string& text : {of0, "{\"window\":null,\"build\":[1]," + of0.substr(1), "{\"window\":5," + of0.substr(1),
                                  open + ",\"more\":{\"window\":null,\"build\":7},\"list\":[{\"stage\":\"x\"}]}"}) {
    Link l(c1);
    LinkConfig c = c0;
    c.port = l.port();
    const RawPeer p(c, false, text);
    expect(p.up() && p.theirs == of1 && l.wait_up(Ms(3000)), "hello: taken, answered by the same bytes: " + text);
  }
}

// A session may have exactly its window on the way to the stage; one byte range more ends the connection.
void test_window_overrun() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  for (LinkConfig* c : {&c0, &c1}) {
    c->fragment_bytes = 8192;
    c->window = c->max_message = 16384;
    c->ping_every = c->dead_after = Ms(20000);
  }
  Link l1(c1);
  c0.port = l1.port();
  RawPeer p(c0, false);
  expect(p.up() && l1.wait_up(Ms(3000)), "window overrun: connected");
  if (!p.up()) return;
  // The PONG comes back once the link has taken every frame before the PING. Nothing reads the link's messages here.
  const auto taken = [&] {
    Header h;
    h.kind = Kind::Ping;
    std::vector<uint8_t> b;
    if (!p.put(h, {})) return false;
    do {
      if (!p.get(&h, &b)) return false;
    } while (h.kind != Kind::Pong);
    return true;
  };
  p.put(open_header(1), {});
  p.put(open_header(2), {});
  Header h;
  h.kind = Kind::Rows;
  h.session = 1;
  h.rows = 2;
  p.put(h, std::vector<uint8_t>(8192));
  h.step = 2;
  p.put(h, std::vector<uint8_t>(8192));
  h.session = 2;  // another session has a window of its own
  h.step = 0;
  p.put(h, std::vector<uint8_t>(8192));
  expect(taken() && l1.epoch() == p.epoch, "window overrun: a full window and another session's bytes are taken");
  h.session = 1;
  h.step = 4;
  h.rows = 1;
  p.put(h, std::vector<uint8_t>(4096));
  const bool still = taken();
  expect(!still && l1.epoch() == 0 && l1.stats().last_failure == "the peer overran its session window",
         "window overrun: one row more ends the connection (" + l1.stats().last_failure + ")");
}

#ifdef __linux__
// A peer that sends PINGs and never reads: the PONGs that TLS does not take any more must not pile up in this process.
// Either the connection ends, or the second million costs no memory (4 MiB for what else moves).
void test_pings_without_reading() {
  Model m;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);
  Link l1(c1);
  c0.port = l1.port();
  RawPeer p(c0, false);
  expect(p.up() && l1.wait_up(Ms(3000)), "unread pongs: connected");
  if (!p.up()) return;
  constexpr int kPings = 1000000;
  Header ping;
  ping.kind = Kind::Ping;
  size_t held[2] = {};
  for (size_t& now : held) {
    const uint64_t until = l1.stats().frames_received + kPings;
    bool on = p.put_many(ping, kPings);
    for (const auto t = Clock::now(); on && l1.stats().frames_received < until; std::this_thread::sleep_for(Ms(1)))
      on = l1.epoch() == p.epoch && since_ms(t) < 20000;
    if (!on) {
      expect(l1.epoch() != p.epoch, "unread pongs: every PING is taken, or the connection ends");
      std::printf("  the connection ended (%s)\n", l1.stats().last_failure.c_str());
      return;
    }
    now = mallinfo2().uordblks;
  }
  const double grown = (double(held[1]) - double(held[0])) / (1 << 20);
  std::printf("  in use after %d PINGs: %.1f MiB, after twice as many: %.1f MiB\n", kPings, double(held[0]) / (1 << 20),
              double(held[1]) / (1 << 20));
  expect(grown < 4, "unread pongs: PINGs cost no memory, " + std::to_string(grown) + " MiB for a million");
}
#endif

#ifdef __linux__
size_t in_use() {
  const auto m = mallinfo2();
  return m.uordblks + m.hblkhd;
}

// A paired peer that opens ever new sessions. 128 of them are in the link at once in every case, which an honest peer
// never has; then `frames` more come. Whatever part of the link keeps something for each, the connection ends with the
// reason and the memory in use stays below `most` MiB.
struct Flood {
  const char* name;
  Header h;
  uint32_t bytes;
  bool taken;     // a stage takes the messages, and the peer waits for that: 128 are not yet taken at the most
  bool answered;  // and refuses each by an ERROR, as the stage server does with one OPEN too many
  int frames;
  double most;
};

void flood(const Flood& f) {
  const std::string name = std::string("flood, ") + f.name + ": ";
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);
  Link l1(c1);
  c0.port = l1.port();
  RawPeer p(c0, false);
  expect(p.up() && l1.wait_up(Ms(3000)), name + "connected");
  if (!p.up()) return;
  std::atomic<bool> done{false};
  std::atomic<int> took{0};
  std::thread stage;
  if (f.taken) stage = std::thread([&] {
    Event e;
    while (!done) {
      if (!l1.next(&e, Ms(5)) || e.type != Event::Type::kMessage) continue;
      Header no;
      no.kind = Kind::Error;
      no.session = e.msg.h.session;
      if (f.answered) l1.send(e.epoch, no, std::vector<uint8_t>(60), Ms(0));
      ++took;
    }
  });
  const size_t before = in_use();
  size_t peak = before;
  Header h = f.h;
  h.session = 1;
  int sent = 0;
  const uint64_t had = l1.stats().frames_received;
  const auto up = [&] { return l1.epoch() == p.epoch; };
  const auto put = [&](int n) {
    const bool went = p.put_many(h, n, f.bytes, true);
    h.session += uint32_t(n), sent += n;
    for (const auto t = Clock::now(); went && up() && since_ms(t) < 20000; std::this_thread::yield())
      if (f.taken ? took >= sent : l1.stats().frames_received >= had + uint64_t(sent)) return true;
    return false;
  };
  expect(put(128), name + "128 sessions are taken (" + l1.stats().last_failure + ")");
  peak = std::max(peak, in_use());
  while (sent < f.frames && put(sent < 8192 ? 16 : 128))  // in small steps up to the limit, or its memory is not seen
    if (sent <= 8192 || sent % 8192 == 0) peak = std::max(peak, in_use());
  for (const auto t = Clock::now(); up() && sent < f.frames && since_ms(t) < 3000;) std::this_thread::sleep_for(Ms(1));
  const bool ended = !up();
  const std::string why = l1.stats().last_failure;
  done = true;
  if (stage.joinable()) stage.join();
  const double grown = double(peak - before) / (1 << 20);
  std::printf("  %s: %.1f MiB more in use after %d sessions, %s%s\n", f.name, grown, sent,
              ended ? "the connection ended: " : "the connection lives", ended ? why.c_str() : "");
  expect(grown < f.most, name + std::to_string(grown) + " MiB more in use");
  expect(ended && why == "the peer has more than 256 sessions in the link", name + "the connection ends (" + why + ")");
}

void test_sessions_begun() {
  flood({"messages begun and never ended", of_kind(Kind::Rows, flag::kMore, 1), 4096, false, false, 1 << 15, 8});
}
void test_sessions_refused() { flood({"refused OPENs, unread", of_kind(Kind::Open), 0, true, true, 1 << 18, 8}); }
void test_sessions_credit() { flood({"unread credit", of_kind(Kind::Cancel), 1, true, false, 1 << 20, 8}); }
void test_sessions_empty() { flood({"messages without bytes", of_kind(Kind::Close), 0, false, false, 1 << 18, 8}); }

// One session needs no second one to fill the link: a message without bytes is in no window. Each message counts for
// 1 KiB beside its bytes, and 1 GiB of both is the most. What the stage takes makes room again.
void test_messages_waiting() {
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);
  Link l1(c1);
  c0.port = l1.port();
  RawPeer p(c0, false);
  expect(p.up() && l1.wait_up(Ms(3000)), "waiting: connected");
  if (!p.up()) return;
  const auto taken = [&](Header h, int n) {
    const uint64_t until = l1.stats().frames_received + uint64_t(n);
    bool on = p.put_many(h, n);
    for (const auto t = Clock::now(); on && l1.stats().frames_received < until; std::this_thread::sleep_for(Ms(1)))
      on = l1.epoch() == p.epoch && since_ms(t) < 60000;
    return on;
  };
  const size_t before = in_use();
  Header rows = of_kind(Kind::Rows, 0, 64);
  for (rows.session = 1; rows.session <= 2; ++rows.session)
    for (uint32_t i = 0; i < 128; ++i) {  // one message of 32 MiB each
      rows.step = i * 64;
      rows.flags = i < 127 ? uint32_t(flag::kMore) : 0;
      p.put(rows, std::vector<uint8_t>(256u << 10));
    }
  Header close = of_kind(Kind::Close);
  close.session = 1;
  constexpr int kFit = (1 << 20) - 2 * (32 << 10) - 2;
  expect(taken(close, kFit), "waiting: 1 GiB is taken (" + l1.stats().last_failure + ")");
  Event e;
  int took = 0;
  while (took < 1002 && SmallPair::message(l1, &e, Ms(1000))) ++took;  // the two long ones and 1,000 without bytes
  expect(took == 1002 && taken(close, 1000 + 2 * (32 << 10) + 2),
         "waiting: what the stage took makes room (" + l1.stats().last_failure + ")");
  const bool more = taken(close, 1);
  const double full = double(in_use() - before) / (1 << 20);
  for (int i = 0; more && i < 2; ++i) taken(close, 1 << 20);
  const std::string why = l1.stats().last_failure;
  std::printf("  %.1f MiB more in use at the limit, %.1f MiB at the end (%s)\n", full,
              (double(in_use()) - double(before)) / (1 << 20), why.c_str());
  expect(l1.epoch() == 0 && why == "the peer has more than 1 GiB of messages waiting in the link",
         "waiting: one message more ends the connection (" + why + ")");
}
#endif

// The most an honest driver has in the link: four conversations, each with its whole window under way, all given up
// while the stage is busy, and the four after them. Nothing of it is read before all is sent.
void test_sessions_honest() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);  // a sanitizer's build is slow
  Link l1(c1);
  c0.port = l1.port();
  Link l0(c0);
  expect(l0.wait_up(Ms(3000)) && l1.wait_up(Ms(3000)), "honest: connected");
  const uint32_t epoch = l0.epoch();
  uint64_t frames = 0;
  for (int round = 0; round < 2; ++round) {
    uint32_t ids[4];
    for (uint32_t& id : ids) {
      expect(l0.open(epoch, of_kind(Kind::Open), {1}, &id) == Code::kNone, "honest: an OPEN is queued");
      for (uint32_t i = 0; i < 2; ++i) {
        Header h = of_kind(Kind::Rows, 0, i ? 1023 : 1024);  // the OPEN's byte is in the window too
        h.session = id;
        h.step = i * 1024;
        expect(l0.send(epoch, h, std::vector<uint8_t>(size_t(h.rows) * m.row_bytes), Ms(0)) == Code::kNone,
               "honest: a chunk of 32 MiB is queued");
      }
    }
    for (uint32_t id : ids) {
      Header h = of_kind(Kind::Cancel);
      h.session = id;
      expect(l0.send(epoch, h, {}, Ms(0)) == Code::kNone, "honest: a CANCEL is queued");
    }
    frames += 4 * (1 + 2 * 128 + 1);
  }
  for (const auto t = Clock::now(); l1.stats().frames_received < frames && l1.epoch() && since_ms(t) < 30000;)
    std::this_thread::sleep_for(Ms(1));
  expect(l1.stats().frames_received >= frames, "honest: eight conversations wait in the link, nothing of them read");
  Event e;
  int got = 0;
  while (got < 32 && SmallPair::message(l1, &e, Ms(3000))) ++got;
  expect(got == 32 && l0.epoch() == epoch && l1.epoch() == epoch,
         "honest: all " + std::to_string(got) + " messages arrive, the connection stays (" + l1.stats().last_failure + ")");
}

// Four at a time and more one after the other than the link holds: a finished conversation leaves nothing in it.
void test_sessions_churn() {
  Model m;
  m.row_bytes = 4096;
  FrontConfig fc;
  fc.chunk_rows = 16;
  fc.decode_deadline = Ms(20000);
  Pair p(m, fc, Us(0), false);
  std::atomic<int> wrong{0};
  std::vector<std::thread> asking;
  for (uint32_t i = 0; i < 4; ++i)
    asking.emplace_back([&, i] {
      const auto prompt = prompt_of(40 + i, i);
      const auto want = reference(m, prompt, 3);
      for (int k = 0; k < 150; ++k) {
        const Result r = p.front->generate(prompt, 3);
        if (r.code != Code::kNone || r.tokens != want) ++wrong;
      }
    });
  for (auto& t : asking) t.join();
  expect(wrong == 0 && p.l1->stats().connections == 1, "churn: " + std::to_string(wrong) + " of 600 answers are wrong, " +
                                                           std::to_string(p.l1->stats().connections) + " connections");
}

// Every way a session or connection ends leaves the session and waiting-byte counts at zero, even after thousands of
// conversations: finished, cancelled (crossing an empty or non-empty reply), refused, epoch aborted, and connection lost
// with partial fragments, unread messages, due credit and unread replies.
void test_sessions_ways_out() {
  Model m;
  m.row_bytes = 4096;
  const auto calm = [](Link& l) {
    for (const auto t = Clock::now(); !held_in(l).empty() && since_ms(t) < 5000;) std::this_thread::sleep_for(Ms(1));
    return held_in(l).empty();
  };
  {
    FrontConfig fc;
    fc.chunk_rows = 16;
    fc.decode_deadline = Ms(20000);
    Pair p(m, fc, Us(0), false);
    std::atomic<int> wrong{0};
    std::vector<std::thread> asking;
    for (uint32_t i = 0; i < 4; ++i)
      asking.emplace_back([&, i] {
        const auto prompt = prompt_of(32 + i, 10 + i);
        const auto want = reference(m, prompt, 3);
        for (int k = 0; k < 600; ++k) {
          const Result r = p.front->generate(prompt, 3);
          if (r.code != Code::kNone || r.tokens != want) ++wrong;
        }
      });
    for (auto& t : asking) t.join();
    expect(wrong == 0 && p.l1->stats().connections == 1, "ways out, 2400 finished: one connection, exact answers");
    expect(calm(*p.l0) && calm(*p.l1), "ways out, 2400 finished: zero sessions and zero waiting bytes on both ends");
  }

  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);
  c0.reconnect_min = Ms(10);
  c0.reconnect_max = Ms(50);
  Link l1(c1);
  c0.port = l1.port();

  // Lost connection with begun fragments, unread complete messages, due credit, and unread replies in out_.
  {
    RawPeer bad(c0, false);
    expect(bad.up() && l1.wait_up(Ms(3000)), "ways out, lost peer: connected");
    for (uint32_t s = 1; s <= 8; ++s) {
      Header part = of_kind(Kind::Rows, flag::kMore, 1);
      part.session = s;
      bad.put(part, std::vector<uint8_t>(m.row_bytes, 1));
    }
    for (uint32_t s = 9; s <= 16; ++s) {
      Header open = of_kind(Kind::Open);
      open.session = s;
      bad.put(open, std::vector<uint8_t>(48, 2));
    }
    for (const auto t = Clock::now(); held_in(l1).received < 16 && since_ms(t) < 3000;) std::this_thread::sleep_for(Ms(1));
    Event e;
    for (int i = 0; i < 4 && SmallPair::message(l1, &e, Ms(1000)); ++i) {
      Header err = of_kind(Kind::Error);
      err.session = e.msg.h.session;
      l1.send(e.epoch, err, std::vector<uint8_t>(60, 5), Ms(0));
    }
  }
  for (const auto t = Clock::now(); l1.epoch() != 0 && since_ms(t) < 5000;) std::this_thread::sleep_for(Ms(1));
  expect(l1.epoch() == 0 && held_in(l1).empty(), "ways out, lost peer: drop clears received, out, assembling and waiting");

  // Reconnect with a real peer link, abort an active epoch with unread messages, reconnect again, then churn 3,200
  // mixed-exit sessions (finished, cancelled crossing 0-byte ACK or 16-byte TOKEN, refused OPEN) on one connection.
  Link l0(c0);
  expect(l0.wait_up(Ms(5000)) && l1.wait_up(Ms(5000)), "ways out, epoch abort: reconnected");
  const uint32_t aborted = l1.epoch();
  for (int i = 0; i < 12; ++i) {
    uint32_t id = 0;
    expect(l0.open(l0.epoch(), of_kind(Kind::Open), std::vector<uint8_t>(64, 3), &id) == Code::kNone, "ways out: queued");
  }
  for (const auto t = Clock::now(); held_in(l1).received < 12 && since_ms(t) < 3000;) std::this_thread::sleep_for(Ms(1));
  l1.abort_epoch(aborted);
  for (const auto t = Clock::now(); (l0.epoch() == 0 || l0.epoch() == aborted || l1.epoch() != l0.epoch()) && since_ms(t) < 5000;)
    std::this_thread::sleep_for(Ms(1));
  const uint32_t epoch = l1.epoch();
  expect(epoch != 0 && epoch != aborted, "ways out, epoch abort: new epoch up");
  // Drain events from earlier epochs on both unowned links before starting the new connection's churn.
  for (Link* l : {&l0, &l1}) {
    Event stale;
    while (l->next(&stale, Ms(0)))
      if (stale.type == Event::Type::kUp && stale.epoch == epoch) break;
  }
  expect(held_in(l0).empty() && held_in(l1).empty(), "ways out, epoch abort: counts start at zero on the new epoch");

  std::atomic<bool> serve{true};
  std::atomic<int> taken1{0};
  std::thread stage1([&] {
    Event e;
    while (serve) {
      if (!l1.next(&e, Ms(5), epoch) || e.type != Event::Type::kMessage) continue;
      ++taken1;
      const uint32_t id = e.msg.h.session;
      if (e.msg.h.kind == Kind::Open && id % 3 == 0) {
        Header err = of_kind(Kind::Error);
        err.session = id;
        l1.send(e.epoch, err, std::vector<uint8_t>(60, 7), Ms(5000));
      } else if (e.msg.h.kind == Kind::Rows) {
        const bool empty_ack = id % 6 == 1;
        Header ans = of_kind(empty_ack ? Kind::Ack : Kind::Token, 0, empty_ack ? 0 : 1);
        ans.session = id;
        l1.send(e.epoch, ans, std::vector<uint8_t>(empty_ack ? 0 : kPickBytes, 4), Ms(5000));
      }
    }
  });

  constexpr int kRounds = 200, kBatch = 16;  // 3,200 mixed-exit sessions on one connection
  int finished = 0, cancelled = 0, refused = 0;
  for (int r = 0; r < kRounds; ++r) {
    for (int i = 0; i < kBatch; ++i) {
      uint32_t id = 0;
      expect(l0.open(epoch, of_kind(Kind::Open), std::vector<uint8_t>(48, 1), &id) == Code::kNone, "ways out: open");
      if (id % 3 != 0) {
        Header rows = of_kind(Kind::Rows, 0, 1);
        rows.session = id;
        expect(l0.send(epoch, rows, std::vector<uint8_t>(m.row_bytes, 2), Ms(5000)) == Code::kNone, "ways out: rows");
        if (id % 3 == 1) {
          Header cancel = of_kind(Kind::Cancel);
          cancel.session = id;
          expect(l0.send(epoch, cancel, {}, Ms(5000)) == Code::kNone, "ways out: cancel");
          ++cancelled;
        }
      }
    }
    for (int got = 0; got < kBatch;) {
      Event e;
      if (!l0.next(&e, Ms(5000), epoch)) break;
      if (e.type != Event::Type::kMessage) continue;
      ++got;
      const uint32_t id = e.msg.h.session;
      if (id % 3 == 0) {
        Header cancel = of_kind(Kind::Cancel);
        cancel.session = id;
        expect(e.msg.h.kind == Kind::Error && l0.send(epoch, cancel, {}, Ms(5000)) == Code::kNone, "ways out: refused");
        ++refused;
      } else if (id % 3 == 2) {
        Header close = of_kind(Kind::Close);
        close.session = id;
        expect(e.msg.h.kind == Kind::Token && l0.send(epoch, close, {}, Ms(5000)) == Code::kNone, "ways out: close");
        ++finished;
      }
    }
  }
  const int want_taken1 = 2 * refused + 3 * (cancelled + finished);
  for (const auto t = Clock::now(); taken1.load() < want_taken1 && since_ms(t) < 10000;)
    std::this_thread::sleep_for(Ms(1));
  serve = false;
  stage1.join();
  expect(finished + cancelled + refused == kRounds * kBatch && taken1.load() == want_taken1 && calm(l0) && calm(l1),
         "ways out, 3200 mixed sessions: all counts return to zero on both ends");
  expect(l0.epoch() == epoch && l1.epoch() == epoch && held_in(l0).empty() && held_in(l1).empty(),
         "ways out, 3200 mixed sessions: same connection, received=0 out=0 assembling=0 waiting=0");

  // Because zero sessions leaked, all 256 session slots still fit unread on this connection, and the 257th ends it.
  for (size_t i = 0; i < kMostSessions; ++i) {
    uint32_t id = 0;
    expect(l0.open(epoch, of_kind(Kind::Open), {1}, &id) == Code::kNone, "ways out: probe open");
  }
  for (const auto t = Clock::now(); held_in(l1).received < kMostSessions && l1.epoch() == epoch && since_ms(t) < 5000;)
    std::this_thread::sleep_for(Ms(1));
  expect(l1.epoch() == epoch && held_in(l1).received == kMostSessions &&
             held_in(l1).waiting == kMostSessions * (1 + kMessageCost),
         "ways out: full 256-session budget fits after 3200 mixed sessions (" + l1.stats().last_failure + ")");
  uint32_t extra = 0;
  expect(l0.open(epoch, of_kind(Kind::Open), {1}, &extra) == Code::kNone, "ways out: 257th open queued");
  for (const auto t = Clock::now(); l1.epoch() == epoch && since_ms(t) < 5000;) std::this_thread::sleep_for(Ms(1));
  const std::string why = l1.stats().last_failure;
  l0.stop();
  for (const auto t = Clock::now(); l1.epoch() != 0 && since_ms(t) < 5000;) std::this_thread::sleep_for(Ms(1));
  expect(why == "the peer has more than 256 sessions in the link" && held_in(l1).empty(),
         "ways out: 257th session ends the connection and clears counts (" + why + ")");
}

// One session sending a single max_message (64 MiB) ROWS message beside seven small conversations stays far below 1 GiB.
void test_messages_honest_large() {
  Model m;
  m.row_bytes = 32768;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c0.ping_every = c1.ping_every = c0.dead_after = c1.dead_after = Ms(20000);
  Link l1(c1);
  c0.port = l1.port();
  Link l0(c0);
  expect(l0.wait_up(Ms(3000)) && l1.wait_up(Ms(3000)), "large honest: connected");
  const uint32_t epoch = l0.epoch();
  uint32_t big_id = 0;
  expect(l0.open(epoch, of_kind(Kind::Open), {}, &big_id) == Code::kNone, "large honest: empty OPEN leaves 64 MiB window");
  Header big = of_kind(Kind::Rows, 0, 2048);  // 2,048 x 32 KiB = 64 MiB = cfg_.max_message
  big.session = big_id;
  expect(l0.send(epoch, big, std::vector<uint8_t>(64ull << 20, 9), Ms(0)) == Code::kNone, "large honest: 64 MiB ROWS queued");
  Header close = of_kind(Kind::Close);
  close.session = big_id;
  expect(l0.send(epoch, close, {}, Ms(0)) == Code::kNone, "large honest: CLOSE queued");
  for (int i = 0; i < 7; ++i) {
    uint32_t id = 0;
    expect(l0.open(epoch, of_kind(Kind::Open), std::vector<uint8_t>(64, 1), &id) == Code::kNone, "large honest: small OPEN");
    Header small = of_kind(Kind::Rows, 0, 1);
    small.session = id;
    expect(l0.send(epoch, small, std::vector<uint8_t>(m.row_bytes, 2), Ms(0)) == Code::kNone, "large honest: small ROWS");
    Header end = of_kind(i % 2 ? Kind::Close : Kind::Cancel);
    end.session = id;
    expect(l0.send(epoch, end, {}, Ms(0)) == Code::kNone, "large honest: small end");
  }
  const uint64_t want_waiting = (64ull << 20) + 7 * (64 + uint64_t(m.row_bytes)) + 24 * kMessageCost;
  for (const auto t = Clock::now(); held_in(l1).waiting < want_waiting && l1.epoch() == epoch && since_ms(t) < 30000;)
    std::this_thread::sleep_for(Ms(1));
  const LinkHeld peak = held_in(l1);
  expect(l1.epoch() == epoch && peak.received == 8 && peak.waiting == want_waiting && peak.waiting < kMostWaiting,
         "large honest: 64 MiB message beside 7 small conversations waits intact");
  Event e;
  int got = 0;
  size_t largest = 0;
  while (got < 24 && SmallPair::message(l1, &e, Ms(5000))) {
    largest = std::max(largest, e.msg.payload.size());
    ++got;
  }
  for (const auto t = Clock::now(); (!held_in(l0).empty() || !held_in(l1).empty()) && since_ms(t) < 5000;)
    std::this_thread::sleep_for(Ms(1));
  expect(got == 24 && largest == (64ull << 20) && l0.epoch() == epoch && l1.epoch() == epoch &&
             held_in(l0).empty() && held_in(l1).empty(),
         "large honest: all 24 messages read and counts return to zero");
}

// A peer that reads again after its socket was full keeps the connection. While it was full up to 8 of its PINGs each get
// their answer; of more the first 7 and the newest do. The link's own PINGs wait by the same rule.
void test_times_while_full() {
  for (const uint64_t pings : {5, 8, 100}) {
    const std::string name = "full socket, " + std::to_string(pings) + " PINGs: ";
    Model m;
    OwnKey k0 = random_key(), k1 = random_key();
    LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
    c1.ping_every = Ms(0);  // one own PING per I/O turn, even when no write can advance
    c1.dead_after = Ms(20000);
    std::atomic<bool> release{false};
    std::atomic<unsigned> retries{0};
    Link l1(c1, [&](SSL* ssl, const void* bytes, int size) {
      Header frame;
      const bool whole = size >= int(kHeaderBytes) && decode(static_cast<const uint8_t*>(bytes), &frame);
      // Nobody reads yet: in 100 ms the PINGs of the turns before the marker fill the socket, and the marker stays behind.
      if (whole && frame.kind == Kind::Ping && retries == 0) return size;
      if (release || !whole || frame.kind != Kind::Error || frame.session != 1) return SSL_write(ssl, bytes, size);
      // The socket BIO refuses this marker until the reader releases it. Reads and the link's timers still run.
      BIO* bio = SSL_get_wbio(ssl);
      auto previous = BIO_get_callback_ex(bio);
      BIO_set_callback_ex(bio, [](BIO* b, int op, const char*, size_t, int, long, int ret, size_t*) -> long {
        if (op != BIO_CB_WRITE) return ret;
        BIO_set_retry_write(b);
        return -1;
      });
      const int n = SSL_write(ssl, bytes, size);
      BIO_set_callback_ex(bio, previous);
      if (SSL_get_error(ssl, n) == SSL_ERROR_WANT_WRITE) ++retries;
      return n;
    });
    c0.port = l1.port();
    RawPeer peer(c0, false);
    expect(peer.up() && l1.wait_up(Ms(3000)), name + "connected");
    if (!peer.up()) return;
    Header marker;
    marker.kind = Kind::Error;
    marker.session = 1;
    expect(l1.send(peer.epoch, marker, {}, Ms(0)) == Code::kNone, name + "first marker queued");
    for (auto t = Clock::now(); retries < 12 && since_ms(t) < 3000;) std::this_thread::yield();
    expect(retries >= 12, name + "writer retried the same marker for twelve turns");
    const auto received = l1.stats().frames_received;
    Header ping;
    ping.kind = Kind::Ping;
    for (uint64_t i = 1; i <= pings; ++i) {
      ping.step = i;
      expect(peer.put(ping, {}), name + "PING sent");
    }
    for (auto t = Clock::now(); l1.stats().frames_received < received + pings && since_ms(t) < 3000;)
      std::this_thread::sleep_for(Ms(1));
    expect(l1.stats().frames_received == received + pings, name + "all PINGs received behind the marker");
    marker.session = 2;
    expect(l1.send(peer.epoch, marker, {}, Ms(0)) == Code::kNone, name + "last marker queued");
    release = true;
    bool first = false, last = false;
    size_t own = 0;
    std::vector<uint64_t> answered, want;
    Header h;
    std::vector<uint8_t> payload;
    for (auto t = Clock::now(); !last && since_ms(t) < 3000 && peer.get(&h, &payload);) {
      if (h.kind == Kind::Error && h.session == 1) first = true;
      if (h.kind == Kind::Error && h.session == 2) last = true;
      if (first && h.kind == Kind::Pong) answered.push_back(h.step);
      if (first && h.kind == Kind::Ping) ++own;
    }
    for (uint64_t i = 1; i <= std::min<uint64_t>(pings, 8); ++i) want.push_back(i);
    want.back() = pings;
    expect(first && last, name + "both markers delivered");
    expect(answered == want, name + "first replies and latest reply delivered in order");
    expect(own == 8, name + std::to_string(own) + " own PINGs delivered between markers");
    expect(l1.epoch() == peer.epoch && l1.stats().connections == 1, name + "connection stayed up");
  }
}

// A new connection that breaks while the last one's sessions are still being closed is dropped, and the one after it
// stays: the broken one's TLS error is not taken for its end.
void test_broken_candidate() {
  struct Closing : EpochOwner {
    std::promise<void> entered, resume;
    std::shared_future<void> resumed = resume.get_future().share();
    int calls = 0;
    void release_epoch(uint32_t) override {
      if (calls++ == 0) entered.set_value();
      resumed.wait();
    }
  } closing;
  Model m;
  m.row_bytes = 4096;
  OwnKey k0 = random_key(), k1 = random_key();
  LinkConfig c1 = config(m, 1, true, k1, {k0.pub}), c0 = config(m, 0, false, k0, {k1.pub});
  c1.ping_every = c1.dead_after = Ms(20000);
  Link l1(c1);
  l1.attach(closing);
  c0.port = l1.port();
  const auto pending = [&](uint32_t epoch) {
    const auto t = Clock::now();
    while (l1.stats().pending != epoch && since_ms(t) < 3000) std::this_thread::sleep_for(Ms(1));
    return l1.stats().pending == epoch;
  };
  {
    RawPeer first(c0, false);
    expect(first.up() && l1.wait_up(Ms(3000)), "broken candidate: connected");
  }
  const bool held = closing.entered.get_future().wait_for(std::chrono::seconds(3)) == std::future_status::ready;
  RawPeer second(c0, false);
  expect(held && second.up() && pending(second.epoch), "broken candidate: a new connection waits for the old one's sessions");
  expect(second.spoil() && pending(0) && l1.stats().connections == 1, "broken candidate: dropped once its bytes are no TLS");
  closing.resume.set_value();
  RawPeer third(c0, false);
  Header h;
  std::vector<uint8_t> b;
  const bool stays = third.up() && third.get(&h, &b) && h.kind == Kind::Ping && l1.epoch() == third.epoch;
  expect(stays && l1.stats().connections == 2,
         "broken candidate: the next connection stays (" + l1.stats().last_failure + ")");
  l1.detach(closing);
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
      {"standin_positions", test_standin_positions},
      {"rows_end_epoch", test_rows_end_epoch},
      {"held_port", test_held_port},
#ifdef __linux__
      {"held_port_reuse", test_held_port_reuse},
#endif
      {"held_first_address", test_held_first_address},
      {"listen_in_use", test_listen_in_use},
      {"not_connected", test_not_connected},
      {"faults", test_faults},
      {"ping_pong", test_ping_pong},
      {"back_pressure", test_back_pressure},
      {"overtake", test_decode_overtakes_prefill},
      {"big_chunk", test_big_chunk},
      {"verdict", test_verdict},
      {"next_no_alloc", test_next_no_alloc},
      {"send_oom", test_send_oom},
      {"open_order", test_open_order},
      {"open_numbers", test_open_numbers},
      {"violations", test_violation_scope},
      {"hello", test_hello},
      {"window_overrun", test_window_overrun},
#ifdef __linux__
      {"pings_unread", test_pings_without_reading},
      {"sessions_begun", test_sessions_begun},
      {"sessions_refused", test_sessions_refused},
      {"sessions_credit", test_sessions_credit},
      {"sessions_empty", test_sessions_empty},
      {"messages_waiting", test_messages_waiting},
#endif
      {"sessions_honest", test_sessions_honest},
      {"sessions_churn", test_sessions_churn},
      {"sessions_ways_out", test_sessions_ways_out},
      {"messages_honest_large", test_messages_honest_large},
      {"times_while_full", test_times_while_full},
      {"broken_candidate", test_broken_candidate},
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
