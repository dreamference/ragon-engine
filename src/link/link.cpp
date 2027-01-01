#include "link/link.hpp"

#ifdef __linux__
#include <linux/tcp.h>
#elif !defined(_WIN32)
#include <netinet/tcp.h>
#else
#include <mstcpip.h>
#endif

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace ragon::link {
namespace {

using Clock = std::chrono::steady_clock;

// Made at start-up, so ending a connection for want of memory needs none.
const std::string kOomWhy = "out of memory on the link's I/O thread";

uint64_t now_ns() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

void tune(net::Socket fd, Ms handshake) {
  net::option(fd, IPPROTO_TCP, TCP_NODELAY, 1);
  net::option(fd, SOL_SOCKET, SO_KEEPALIVE, 1);
  net::timeouts(fd, handshake);
}

bool openssl_takes([[maybe_unused]] net::Socket fd, [[maybe_unused]] std::string* why) {
#ifdef _WIN32
  if (fd > static_cast<net::Socket>(INT_MAX)) {
    *why = "socket handle exceeds the OpenSSL socket BIO range";
    return false;
  }
#endif
  return true;
}

bool write_all(SSL* ssl, const uint8_t* p, size_t n) {
  while (n > 0) {
    int w = SSL_write(ssl, p, int(std::min<size_t>(n, 1 << 30)));
    if (w <= 0) return false;
    p += w;
    n -= size_t(w);
  }
  return true;
}

bool read_all(SSL* ssl, uint8_t* p, size_t n) {
  while (n > 0) {
    int r = SSL_read(ssl, p, int(std::min<size_t>(n, 1 << 30)));
    if (r <= 0) return false;
    p += r;
    n -= size_t(r);
  }
  return true;
}

// The peer's HELLO, read event by event: a parsed JSON object allocates in its noexcept destructor, so one failed
// allocation there would end the process instead of the handshake. Members it does not know are ignored; of a member
// that comes twice the last value counts, so one of the wrong type is refused also after a right one.
struct HelloReader : nlohmann::json_sax<nlohmann::json> {
  Identity peer;
  uint64_t row_bytes = 0, stage = 0, stages = 0, window = 0, fragment = 0, message = 0, cable = 0;
  bool read(const std::string& text) {
    return nlohmann::json::sax_parse(text, this) && (seen_ & 0xff) == 0xff && row_bytes <= UINT32_MAX &&
           stage <= UINT32_MAX && stages <= UINT32_MAX;
  }

  bool null() override { return true; }
  bool boolean(bool) override { return true; }
  bool number_integer(number_integer_t) override { return true; }
  bool number_float(number_float_t, const string_t&) override { return true; }
  bool binary(binary_t&) override { return true; }
  bool number_unsigned(number_unsigned_t v) override {
    uint64_t* const to[] = {&row_bytes, &stage, &stages, &window, &fragment, &message, &cable};
    if (depth_ == 1 && member_ >= 2 && member_ < 9) *to[member_ - 2] = v, seen_ |= 1u << member_;
    return true;
  }
  bool string(string_t& v) override {
    if (depth_ == 1 && member_ < 2) (member_ ? peer.manifest : peer.build) = v, seen_ |= 1u << member_;
    return true;
  }
  bool key(string_t& k) override {
    static constexpr const char* names[] = {"build", "manifest", "row_bytes", "stage",
                                            "stages", "window", "fragment_bytes", "max_message", "cable"};
    if (depth_ != 1) return true;
    for (member_ = 0; member_ < 9 && k != names[member_]; ++member_) {}
    seen_ &= ~(1u << member_);  // until its value turns out to be of the right type
    return true;
  }
  bool start_object(std::size_t) override { return ++depth_, true; }
  bool end_object() override { return --depth_, true; }
  bool start_array(std::size_t) override { return depth_ += 2, true; }  // a top-level array's items are no members
  bool end_array() override { return depth_ -= 2, true; }
  bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override { return false; }

 private:
  int depth_ = 0;
  unsigned member_ = 9, seen_ = 0;  // seen_: one bit a member of the right type; the last, cable, may be missing
};

// HELLO payloads are small; anything larger is not a stage.
constexpr uint32_t kMaxHelloBytes = 16u << 10;

bool send_blocking(SSL* ssl, Header h, const std::string& payload) {
  h.bytes = uint32_t(payload.size());
  uint8_t head[kHeaderBytes];
  encode(h, head);
  return write_all(ssl, head, sizeof(head)) &&
         write_all(ssl, reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
}

bool recv_blocking(SSL* ssl, Header* h, std::string* payload, std::string* why) {
  uint8_t head[kHeaderBytes];
  if (!read_all(ssl, head, sizeof(head))) {
    *why = "no HELLO answer: " + tls_error();
    return false;
  }
  if (!decode(head, h)) {
    *why = "not a stage link (bad magic)";
    return false;
  }
  if (h->bytes > kMaxHelloBytes) {
    *why = "HELLO of " + std::to_string(h->bytes) + " bytes";
    return false;
  }
  payload->resize(h->bytes);
  if (!read_all(ssl, reinterpret_cast<uint8_t*>(payload->data()), h->bytes)) {
    *why = "HELLO cut short: " + tls_error();
    return false;
  }
  return true;
}

// The questions a neighbor may ask on the listening port (docs/stage-link.md section 1). A line that does not start as a
// frame does is one.
constexpr std::string_view kFrameStart = "GLMS", kAskRecord = "advisor-record\n", kAskProbe = "advisor-probe ";
constexpr size_t kMaxQuestion = 64, kMaxRecord = 16384, kMaxProbe = 64u << 20;
constexpr size_t kMaxAskers = 16;       // connections that ask or are answered; the next one waits in the backlog
constexpr Ms kAskTime{5000};            // from the connection to the end of its question; and an answer's longest pause

// Whether the call that returned `rc` only waits for the socket, and for what.
bool waits(SSL* ssl, int rc, short* event) {
  const int err = SSL_get_error(ssl, rc);
  *event = err == SSL_ERROR_WANT_WRITE ? POLLOUT : POLLIN;
  return err == SSL_ERROR_WANT_WRITE || err == SSL_ERROR_WANT_READ;
}

std::string error_text(Code code, const std::string& text) {
  std::string p(4, '\0');
  uint32_t c = uint32_t(code);
  std::memcpy(p.data(), &c, 4);
  return p + text;
}

}  // namespace

void EventSignal::notify() {
  std::lock_guard lock(mu_);
  pending_ = true;
  cv_.notify_one();
}

void EventSignal::wait(Ms timeout) {
  std::unique_lock lock(mu_);
  cv_.wait_for(lock, timeout, [&] { return pending_; });
  pending_ = false;
}

Link::Link(LinkConfig cfg) : Link(std::move(cfg), SSL_write) {}

Link::Link(LinkConfig cfg, Write write, Decode decode_header)
    : cfg_(std::move(cfg)), write_(std::move(write)), decode_header_(decode_header) {
  if (cfg_.me.row_bytes || !cfg_.advisor_ready) check_identity(cfg_.me);
  if (cfg_.window < cfg_.max_message) throw std::invalid_argument("the window must hold the largest message");
  if (cfg_.me.stages < 2 || cfg_.me.stage >= cfg_.me.stages) throw std::invalid_argument("stage out of range");
  const bool serves = cfg_.listen && (!cfg_.advisor_record.empty() || cfg_.advisor_ready || !cfg_.advisor_peers.empty());
  auto pinned = cfg_.pinned;
  if (serves) pinned.insert(pinned.end(), cfg_.advisor_peers.begin(), cfg_.advisor_peers.end());
  tls_ = std::make_unique<Tls>(cfg_.key, std::move(pinned), cfg_.listen);
  std::random_device rd;
  next_epoch_ = (rd() & 0x7fffffffu) | 1u;  // a restarted dialer never reuses its last connection's number
  if (cfg_.listen) {
    if (!cfg_.held) cfg_.held = std::make_shared<HeldPort>(cfg_.host, cfg_.port, "--listen", Addresses::every);
    port_ = cfg_.held->port();
    listen_fd_ = static_cast<net::Socket>(cfg_.held->listen(8));
  } else {
    port_ = cfg_.port;
  }
  try {
    lifecycle_ = std::thread([this] { lifecycle_loop(); });
    if (cfg_.cable) cable_thread_ = std::thread([this] { cable_loop(); });
    io_ = std::thread([this] { io_loop(); });
    helper_ = std::thread([this, serves] { serves ? service_loop() : cfg_.listen ? acceptor_loop() : connector_loop(); });
  } catch (...) {
    stop();
    throw;
  }
}

Link::~Link() { stop(); }

void Link::check_identity(const Identity& me) const {
  if (me.row_bytes == 0 || cfg_.fragment_bytes < me.row_bytes) {
    throw std::invalid_argument("a fragment must hold at least one row");
  }
}

void Link::identify(Identity me) {
  check_identity(me);
  cfg_.me = std::move(me);
}

bool Link::stopped() const {
  std::lock_guard lk(mu_);
  return stopping_;
}

void Link::stop() {
  std::lock_guard join(stop_mu_);
  {
    std::lock_guard lk(mu_);
    if (stopping_) return;
    stopping_ = true;
    if (handshake_fd_ != net::invalid) net::interrupt(handshake_fd_);
    incoming_.reset();
  }
  cv_.notify_all();
  wake();
  if (io_.joinable()) io_.join();
  if (helper_.joinable()) helper_.join();
  if (cable_thread_.joinable()) cable_thread_.join();
  {
    std::lock_guard lk(mu_);
    io_finished_ = true;
  }
  cv_.notify_all();
  if (lifecycle_.joinable()) lifecycle_.join();
  std::lock_guard lk(mu_);
  asked_.clear();
  answers_.clear();  // their sockets close now, not with the Link
  if (listen_fd_ != net::invalid) net::close(listen_fd_);
  listen_fd_ = net::invalid;
}

void Link::wake() { wake_.notify(); }

void Link::close_conn(Conn& c) {
  if (c.ssl) SSL_free(c.ssl);
  if (c.fd != net::invalid) net::close(c.fd);
  c.ssl = nullptr;
  c.fd = net::invalid;
}

Link::Conn::~Conn() { Link::close_conn(*this); }

Link::Conn::Conn(Conn&& other) noexcept { *this = std::move(other); }

Link::Conn& Link::Conn::operator=(Conn&& other) noexcept {
  Link::close_conn(*this);
  fd = std::exchange(other.fd, net::invalid);
  ssl = std::exchange(other.ssl, nullptr);
  epoch = other.epoch;
  peer = std::move(other.peer);
  peer_key = other.peer_key;
  peer_window = other.peer_window;
  peer_cable = other.peer_cable;
  return *this;
}

void Link::attach(EpochOwner& owner) {
  std::lock_guard registration(owners_mu_);
  std::lock_guard lk(mu_);
  owners_.push_back(&owner);
  ++owner_count_;
}

void Link::detach(EpochOwner& owner) {
  std::lock_guard registration(owners_mu_);
  std::lock_guard lk(mu_);
  owners_.erase(std::find(owners_.begin(), owners_.end(), &owner));
  --owner_count_;
}

void Link::abort_epoch(uint32_t epoch, Code reason) {
  std::lock_guard lk(mu_);
  if (!epoch || epoch != epoch_ || drain_epoch_) return;
  drain_epoch_ = epoch;
  drain_reason_ = reason;
  cv_.notify_all();
  wake();
}

void Link::lifecycle_loop() {
  std::unique_lock lk(mu_);
  for (;;) {
    cv_.wait(lk, [&] { return draining_ || io_finished_; });
    if (!draining_) return;
    const auto epoch = draining_;
    lk.unlock();
    {
      std::lock_guard registration(owners_mu_);
      for (auto* owner : owners_) owner->release_epoch(epoch);
    }
    lk.lock();
    draining_ = 0;
    ++releases_;
    cv_.notify_all();
    wake();
  }
}

uint32_t Link::epoch() const {
  std::lock_guard lk(mu_);
  return drain_epoch_ ? 0 : epoch_;
}

void Link::cancel_wait_up(std::atomic<bool>& cancel) {
  std::lock_guard lk(mu_);
  cancel = true;
  cv_.notify_all();
}

bool Link::wait_up(Ms wait, uint64_t* seen, const std::atomic<bool>* cancel) {
  std::unique_lock lk(mu_);
  ++up_waiters_;
  cv_.wait_for(lk, wait, [&] {
    return (cancel && *cancel) || stopping_ || (epoch_ && !drain_epoch_) || (seen && *seen != connections_);
  });
  --up_waiters_;
  if (seen) *seen = connections_;
  return epoch_ && !drain_epoch_;
}

LinkStats Link::stats() const {
  std::lock_guard lk(mu_);
  LinkStats s;
  s.epoch = epoch_;
  s.connections = connections_;
  s.releases = releases_;
  s.blocked_sends = blocked_sends_;
  s.pending = incoming_ ? incoming_->epoch : 0;
  s.last_failure = last_failure_;
  s.ping_rtt_ms.assign(rtt_ms_.begin(), rtt_ms_.end());
  s.frames_sent = frames_sent_;
  s.frames_received = frames_received_;
  s.cable = cable_use_;
  s.cable_why = cable_why_;
  s.cable_bytes_sent = cable_sent_;
  s.cable_bytes_received = cable_received_;
#ifdef __linux__
  if (conn_fd_ != net::invalid) {
    tcp_info ti{};
    net::Length len = sizeof(ti);
    if (getsockopt(conn_fd_, IPPROTO_TCP, TCP_INFO, &ti, &len) == 0) {
      s.tcp_bytes_sent = ti.tcpi_bytes_acked;
      s.tcp_bytes_received = ti.tcpi_bytes_received;
    }
  }
#elif defined(__APPLE__)
  if (conn_fd_ != net::invalid) {
    tcp_connection_info ti{};
    net::Length len = sizeof(ti);
    if (getsockopt(conn_fd_, IPPROTO_TCP, TCP_CONNECTION_INFO, &ti, &len) == 0) {
      s.tcp_bytes_sent = ti.tcpi_txbytes - ti.tcpi_txretransmitbytes;  // Darwin counts a byte again when it repeats it
      s.tcp_bytes_received = ti.tcpi_rxbytes;
    }
  }
#elif defined(_WIN32)
  if (conn_fd_ != net::invalid) {
    DWORD version = 0, size = 0;
    TCP_INFO_v0 ti{};
    if (WSAIoctl(conn_fd_, SIO_TCP_INFO, &version, sizeof(version), &ti, sizeof(ti), &size, nullptr, nullptr) == 0) {
      s.tcp_bytes_sent = ti.BytesOut - ti.BytesRetrans;  // as on a Mac
      s.tcp_bytes_received = ti.BytesIn;
    }
  }
#endif
  return s;
}

Code Link::send(uint32_t epoch, Header h, std::vector<uint8_t> payload, Ms wait) {
  if (is_link_kind(h.kind)) throw std::invalid_argument("send() carries session messages only");
  if (h.session == 0) throw std::invalid_argument("session 0 is the link's own");
  if (payload.size() > cfg_.max_message) throw std::invalid_argument("message above the largest allowed");
  if (h.kind == Kind::Rows && (h.rows == 0 || uint64_t(h.rows) * cfg_.me.row_bytes != payload.size())) {
    throw std::invalid_argument("ROWS payload is not rows x row_bytes");
  }
  if (h.flags & flag::kMore) throw std::invalid_argument("MORE is the link's own flag");
  h.bytes = uint32_t(payload.size());
  std::unique_lock lk(mu_);
  auto deadline = Clock::now() + wait;
  for (;;) {
    if (stopping_) return Code::kStopped;
    if (epoch_ == 0 || epoch != epoch_ || drain_epoch_ == epoch_) return Code::kPeerLost;
    if (h.kind == Kind::Open && open_epoch_ == epoch_ && h.session <= epoch_open_) return Code::kProtocol;
    auto it = out_.find(h.session);
    uint64_t outstanding = it == out_.end() ? 0 : it->second.outstanding;
    if (outstanding + payload.size() <= peer_window_) break;
    if (Clock::now() >= deadline) return Code::kWindowFull;
    ++blocked_sends_;
    cv_.wait_until(lk, deadline);
    --blocked_sends_;
  }
  if (h.kind == Kind::Open) {
    epoch_open_ = h.session;  // spent even when it cannot be queued: a number names one OPEN
    open_epoch_ = epoch_;
    last_open_ = std::max(last_open_, h.session);
  }
  const Code c = enqueue_locked(h, std::move(payload));
  lk.unlock();
  if (c == Code::kNone) wake();
  return c;
}

// The bytes count against the window only once the message is queued: an allocation that fails (the session's entry,
// the queue's block) queues nothing, charges nothing and answers kOom, so no credit is held for bytes never sent.
Code Link::enqueue_locked(Header h, std::vector<uint8_t> payload) {
  try {
    auto [it, fresh] = out_.try_emplace(h.session);
    try {
      it->second.q.push_back(OutMsg{h, std::move(payload), 0});
    } catch (const std::bad_alloc&) {
      if (fresh) out_.erase(it);
      throw;
    }
    it->second.outstanding += h.bytes;
    if (h.kind == Kind::Open) it->second.opening = true;
  } catch (const std::bad_alloc&) {
    return Code::kOom;
  }
  return Code::kNone;
}

Code Link::number_locked(uint32_t epoch, uint32_t* session) {
  *session = 0;
  if (stopping_) return Code::kStopped;
  if (!epoch || epoch != epoch_ || drain_epoch_ == epoch_) return Code::kPeerLost;
  if (last_open_ == UINT32_MAX) {
    drain_epoch_ = epoch_;
    drain_reason_ = Code::kPeerLost;
    cv_.notify_all();
    wake();
    return Code::kPeerLost;
  }
  *session = ++last_open_;
  return Code::kNone;
}

Code Link::reserve_mailbox(uint32_t epoch, uint32_t* session) {
  std::lock_guard lk(mu_);
  return number_locked(epoch, session);
}

Code Link::open(uint32_t epoch, Header h, std::vector<uint8_t> payload, uint32_t* session) {
  *session = 0;
  if (h.kind != Kind::Open) throw std::invalid_argument("open() carries an OPEN only");
  if (payload.size() > cfg_.max_message) throw std::invalid_argument("message above the largest allowed");
  if (h.flags & flag::kMore) throw std::invalid_argument("MORE is the link's own flag");
  h.bytes = uint32_t(payload.size());
  Code c = Code::kPeerLost;
  {
    std::lock_guard lk(mu_);
    c = number_locked(epoch, session);
    if (c != Code::kNone) return c;
    h.session = *session;
    epoch_open_ = h.session;
    open_epoch_ = epoch_;
    c = enqueue_locked(h, std::move(payload));
  }
  wake();
  return c;
}

void Link::notify_on_event(std::shared_ptr<EventSignal> signal) {
  std::lock_guard lock(mu_);
  event_signal_ = std::move(signal);
}

bool Link::next(Event* e, Ms wait, uint32_t expected_epoch) {
  std::unique_lock lk(mu_);
  auto lost = [&] { return expected_epoch && (expected_epoch != epoch_ || expected_epoch == drain_epoch_); };
  cv_.wait_for(lk, wait, [&] { return stopping_ || lost() || !events_.empty(); });
  if (lost() || events_.empty()) return false;
  *e = std::move(events_.front());
  events_.pop_front();
  if (e->type == Event::Type::kMessage && e->epoch == epoch_ && epoch_ != 0) {
    // The stage took the message: its bytes leave the window and go back to the sender as credit. The frames that
    // brought them made the session's entry, so this moves bytes within it and allocates nothing: a message is
    // either still queued or delivered with its credit due, never half accounted.
    const uint64_t n = e->msg.payload.size();
    auto it = received_.find(e->msg.h.session);
    // None for a message left over from an earlier connection that the peer gave the same number.
    if (it != received_.end() && it->second.messages > 0 && it->second.held >= n) {
      it->second.held -= n;
      it->second.due += n;
      waiting_ -= n + kMessageCost;
      if (--it->second.messages == 0 && it->second.due == 0) received_.erase(it);
      if (n > 0) wake();
    }
  }
  return true;
}

SSL* Link::handshake(net::Socket fd, std::string* why) {
  return openssl_takes(fd, why) ? tls_->handshake(static_cast<int>(fd), why) : nullptr;
}

std::optional<Link::Conn> Link::dial(std::string* why) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  std::string port = std::to_string(cfg_.port);
  int rc = getaddrinfo(cfg_.host.c_str(), port.c_str(), &hints, &res);
  if (rc != 0) {
    *why = "resolve " + cfg_.host + ": " + net::address_error(rc);
    return std::nullopt;
  }
  std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(res, freeaddrinfo);
  Conn c;
  *why = "no address";
  for (addrinfo* a = res; a && c.fd == net::invalid; a = a->ai_next) {
    auto fd = net::open(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd == net::invalid) continue;
    c.fd = fd;
    if (!net::nonblocking(fd, true)) {
      close_conn(c);
      continue;
    }
    bool ok = connect(fd, a->ai_addr, a->ai_addrlen) == 0;
    if (!ok) {
      if (net::connecting()) ok = net::connected(fd, cfg_.handshake_timeout, why);
      else *why = "connect: " + net::message();
    }
    if (!ok || !net::nonblocking(fd, false)) close_conn(c);
  }
  if (c.fd == net::invalid) return std::nullopt;
  if (!validate(c, true, why)) return std::nullopt;
  return c;
}

std::string Link::identity_mismatch(const Identity& peer, uint64_t peer_window) const {
  const Identity& me = cfg_.me;
  uint32_t want = cfg_.listen ? (me.stage + me.stages - 1) % me.stages : (me.stage + 1) % me.stages;
  if (peer.build != me.build) return "engine build " + peer.build + " against " + me.build;
  if (peer.manifest != me.manifest) return "model manifest " + peer.manifest + " against " + me.manifest;
  if (peer.row_bytes != me.row_bytes) return "row bytes " + std::to_string(peer.row_bytes);
  if (peer.stages != me.stages) return std::to_string(peer.stages) + " stages against " + std::to_string(me.stages);
  if (peer.stage != want) return "stage " + std::to_string(peer.stage) + " where " + std::to_string(want) + " belongs";
  if (peer_window < cfg_.max_message) return "the peer's window is below the largest message";
  return {};
}

bool Link::validate(Conn& c, bool dialer, std::string* why) {
  {
    std::lock_guard lk(mu_);
    if (stopping_ || incoming_) return false;
    handshake_fd_ = c.fd;
  }
  struct Handshake {
    Link& link;
    ~Handshake() {
      std::lock_guard lk(link.mu_);
      link.handshake_fd_ = net::invalid;
    }
  } borrowed{*this};
  tune(c.fd, cfg_.handshake_timeout);
  c.ssl = handshake(c.fd, why);
  return c.ssl && hello_exchange(c, dialer, why);
}

std::string Link::own_hello() const {
  const auto text = [](const std::string& s) { return nlohmann::json(s).dump(); };
  const auto field = [](const char* name, uint64_t v) { return std::string(",\"") + name + "\":" + std::to_string(v); };
  // The members in name order, as every released stage writes them.
  return "{\"build\":" + text(cfg_.me.build) + (cfg_.cable ? field("cable", 1) : "") +
         field("fragment_bytes", cfg_.fragment_bytes) +
         ",\"manifest\":" + text(cfg_.me.manifest) + field("max_message", cfg_.max_message) +
         field("row_bytes", cfg_.me.row_bytes) + field("stage", cfg_.me.stage) + field("stages", cfg_.me.stages) +
         field("window", cfg_.window) + "}";
}

bool Link::read_hello(Conn& c, const std::string& text, std::string* err) const {
  HelloReader hello;
  if (!hello.read(text)) {
    *err = "unreadable HELLO";
    return false;
  }
  if (hello.fragment != cfg_.fragment_bytes || hello.message != cfg_.max_message) {
    *err = "fragment or message size differs";
    return false;
  }
  c.peer = std::move(hello.peer);
  c.peer.row_bytes = uint32_t(hello.row_bytes);
  c.peer.stage = uint32_t(hello.stage);
  c.peer.stages = uint32_t(hello.stages);
  c.peer_window = hello.window;
  c.peer_cable = hello.cable == 1;
  *err = identity_mismatch(c.peer, c.peer_window);
  return err->empty();
}

bool Link::hello_exchange(Conn& c, bool dialer, std::string* why) {
  Header h;
  std::string payload;
  if (dialer) {
    {
      std::lock_guard lk(mu_);
      c.epoch = next_epoch_;
      next_epoch_ = next_epoch_ == 0x7fffffffu ? 1u : next_epoch_ + 1;
    }
    Header hello;
    hello.kind = Kind::Hello;
    hello.epoch = c.epoch;
    if (!send_blocking(c.ssl, hello, own_hello())) {
      *why = "HELLO not sent: " + tls_error();
      return false;
    }
    if (!recv_blocking(c.ssl, &h, &payload, why)) return false;
    if (h.kind == Kind::Error && payload.size() >= 4) {
      *why = std::string(code_name(Code::kVersionMismatch)) + " (the peer says: " + payload.substr(4) + ")";
      return false;
    }
    if (h.kind != Kind::HelloAck || h.epoch != c.epoch || h.ver != kWireVersion) {
      *why = std::string(code_name(Code::kVersionMismatch)) + ": wire version " + std::to_string(h.ver);
      return false;
    }
    std::string err;
    if (!read_hello(c, payload, &err)) {
      *why = std::string(code_name(Code::kVersionMismatch)) + ": " + err;
      return false;
    }
    c.peer_key = peer_key(c.ssl);
    return true;
  }
  return recv_blocking(c.ssl, &h, &payload, why) && answer_hello(c, h, payload, why);
}

// The listening side's half. Both frames it may send fit in a new connection's send buffer.
bool Link::answer_hello(Conn& c, const Header& h, const std::string& payload, std::string* why) {
  std::string err;
  if (h.kind != Kind::Hello || h.seq != 0 || h.epoch == 0) {
    err = "the first frame is not HELLO";
  } else if (h.ver != kWireVersion) {
    err = "wire version " + std::to_string(h.ver) + " against " + std::to_string(kWireVersion);
  } else {
    read_hello(c, payload, &err);
  }
  if (!err.empty()) {
    Header e;
    e.kind = Kind::Error;
    e.epoch = h.epoch;
    send_blocking(c.ssl, e, error_text(Code::kVersionMismatch, err));
    *why = std::string(code_name(Code::kVersionMismatch)) + ": " + err;
    return false;
  }
  c.epoch = h.epoch;
  Header ack;
  ack.kind = Kind::HelloAck;
  ack.epoch = c.epoch;
  if (!send_blocking(c.ssl, ack, own_hello())) {
    *why = "HELLO_ACK not sent: " + tls_error();
    return false;
  }
  c.peer_key = peer_key(c.ssl);
  return true;
}

void Link::connector_loop() {
  net::block_sigpipe();
  Ms backoff = cfg_.reconnect_min;
  std::unique_lock lk(mu_);
  while (!stopping_) {
    cv_.wait(lk, [&] { return stopping_ || (epoch_ == 0 && !incoming_); });
    if (stopping_) break;
    lk.unlock();
    std::string why;
    std::optional<Conn> c;
    try {
      c = dial(&why);
    } catch (const std::bad_alloc&) {
      why = "out of memory";  // fits a string's own storage
    }
    lk.lock();
    if (c) {
      if (stopping_) break;
      offer_locked(std::move(*c));
      cv_.wait(lk, [&] { return stopping_ || !incoming_; });
      if (epoch_) {
        backoff = cfg_.reconnect_min;
        continue;
      }
    } else {
      last_failure_ = std::move(why);
    }
    cv_.wait_for(lk, backoff, [&] { return stopping_; });
    backoff = std::min(backoff * 2, cfg_.reconnect_max);
  }
}

void Link::acceptor_loop() {
  net::block_sigpipe();
  for (;;) {
    {
      std::lock_guard lk(mu_);
      if (stopping_) return;
    }
    net::Poll p{listen_fd_, POLLIN, 0};
    if (net::poll(&p, 1, 100) != 1) continue;
    auto fd = net::accept(listen_fd_);
    if (fd == net::invalid) continue;
    Conn c;
    c.fd = fd;
    try {
      std::string why;
      if (!validate(c, false, &why)) {
        if (!why.empty()) refused(why);
        continue;
      }
      std::lock_guard lk(mu_);
      offer_locked(std::move(c));
    } catch (const std::bad_alloc&) {
      // Only this candidate owns the socket. The active epoch stays usable.
    }
  }
}

void Link::refused(const std::string& why) {
  std::lock_guard lk(mu_);
  last_failure_ = "refused a connection: " + why;
}

struct Link::Asker {
  Conn c;
  std::string said;
  short wants = POLLIN;
  bool secured = false;  // the TLS handshake is done
  Clock::time_point until = Clock::now() + kAskTime;
};

// The acceptor of a port that also answers questions. No call in it waits for one client, so none holds up another, and
// each has kAskTime in all, however it spreads its bytes. The answers are the I/O thread's to write.
void Link::service_loop() {
  net::block_sigpipe();
  std::list<Asker> askers;
  for (;;) {
    bool room = false;
    {
      std::lock_guard lk(mu_);
      if (stopping_) return;
      room = askers.size() + answering_ < kMaxAskers;
    }
    net::Poll fds[1 + kMaxAskers] = {{listen_fd_, short(room ? POLLIN : 0), 0}};
    int n = 1;
    for (const Asker& a : askers) fds[n++] = {a.c.fd, a.wants, 0};
    if (net::poll(fds, n, 100) < 0) continue;
    n = 1;
    for (auto a = askers.begin(); a != askers.end();) {
      const bool event = fds[n++].revents != 0;
      bool stays = Clock::now() < a->until;
      try {
        if (stays && event) stays = hear(*a);
      } catch (const std::bad_alloc&) {
        stays = false;  // as in acceptor_loop()
      }
      a = stays ? std::next(a) : askers.erase(a);
    }
    if (!room || !fds[0].revents) continue;
    const auto fd = net::accept(listen_fd_);
    if (fd == net::invalid) continue;
    Conn c;
    c.fd = fd;
    try {
      std::string why;
      tune(fd, cfg_.handshake_timeout);
      if (!net::nonblocking(fd, true)) continue;
      if (openssl_takes(fd, &why)) c.ssl = tls_->session(static_cast<int>(fd), &why);
      if (c.ssl) askers.emplace_back().c = std::move(c);
      else refused(why);
    } catch (const std::bad_alloc&) {
    }
  }
}

// Reads what is there; false once the client is refused or handed on. It reads no byte past the HELLO or the line, so the
// link's I/O thread finds the frames after a HELLO.
bool Link::hear(Asker& a) {
  ERR_clear_error();
  if (!a.secured) {
    const int rc = SSL_accept(a.c.ssl);
    if (rc != 1) {
      if (waits(a.c.ssl, rc, &a.wants)) return true;
      refused(Tls::refusal(a.c.ssl));
      return false;
    }
    a.secured = true;
  }
  for (;;) {
    const size_t have = a.said.size();
    size_t want = have + 1;
    if (a.said.starts_with(kFrameStart)) {
      want = kHeaderBytes;
      if (have >= kHeaderBytes) {
        Header h;
        decode(reinterpret_cast<const uint8_t*>(a.said.data()), &h);
        if (h.bytes > kMaxHelloBytes) return false;
        want += h.bytes;
      }
      if (have == want) {
        take_hello(a);
        return false;
      }
    }
    a.said.resize(want);
    const int n = SSL_read(a.c.ssl, a.said.data() + have, int(want - have));
    a.said.resize(have + size_t(std::max(n, 0)));
    if (n <= 0) return waits(a.c.ssl, n, &a.wants);
    if (kFrameStart.starts_with(a.said) || a.said.starts_with(kFrameStart)) continue;
    if (a.said.back() == '\n') {
      answer(a);
      return false;
    }
    if (a.said.size() == kMaxQuestion) return false;
  }
}

// Closed without a reply while there is no stage to join, and for a neighbor that may only ask: the dialer tries again.
void Link::take_hello(Asker& a) {
  const Ed25519Key key = peer_key(a.c.ssl);
  if (std::find(cfg_.pinned.begin(), cfg_.pinned.end(), key) == cfg_.pinned.end()) return;
  if (cfg_.advisor_ready && !cfg_.advisor_ready()) return;
  {
    std::lock_guard lk(mu_);
    if (stopping_ || incoming_) return;
  }
  Header h;
  decode(reinterpret_cast<const uint8_t*>(a.said.data()), &h);
  std::string why;
  if (!answer_hello(a.c, h, a.said.substr(kHeaderBytes), &why)) return refused(why);
  std::lock_guard lk(mu_);
  offer_locked(std::move(a.c));
}

std::string Link::record() const {
  std::string bytes(kMaxRecord + 1, '\0');
  std::ifstream file(cfg_.advisor_record, std::ios::binary);
  file.read(bytes.data(), std::streamsize(bytes.size()));
  bytes.resize(size_t(file.gcount()));
  return bytes.empty() || bytes.size() > kMaxRecord ? "not ready\n" : bytes;
}

void Link::answer(Asker& a) {
  std::list<Answer> one(1);
  Answer& reply = one.front();
  std::string_view said = a.said;
  if (said == kAskRecord) {
    reply.bytes = record();
    reply.left = reply.bytes.size();
  } else if (said.starts_with(kAskProbe)) {
    said.remove_prefix(kAskProbe.size());
    const char* const end = said.data() + said.size() - 1;  // the LF
    const auto [stop, error] = std::from_chars(said.data(), end, reply.left);
    if (error != std::errc() || stop != end || said.front() == '0' || reply.left > kMaxProbe) return;
    reply.probe = true;
    reply.bytes.resize(std::min<size_t>(reply.left, cfg_.fragment_bytes));
  } else {
    return;
  }
  reply.wants = POLLOUT;
#ifdef TCP_NOTSENT_LOWAT
  // As for the link's own connection (adopt_locked): the kernel says "writable" only while less than this waits unsent.
  net::option(a.c.fd, IPPROTO_TCP, TCP_NOTSENT_LOWAT, int(cfg_.fragment_bytes));
#endif
  {
    std::lock_guard lk(mu_);
    if (stopping_ || (reply.probe && probing_)) return;
    probing_ = probing_ || reply.probe;
    ++answering_;
    reply.c = std::move(a.c);
    reply.until = Clock::now() + kAskTime;
    asked_.splice(asked_.end(), one);
  }
  wake();
}

void Link::end_answer(std::list<Answer>::iterator a) {
  {
    std::lock_guard lk(mu_);
    --answering_;
    if (a->probe && a->left) probing_ = false;
  }
  answers_.erase(a);
}

// Ends every answer whose last write is kAskTime ago, whether its client or the link's own frames held it up. The I/O
// thread calls it once a turn: a link that always has something to write must not keep the socket of a stalled client.
void Link::expire_answers() {
  const auto now = Clock::now();
  for (auto a = answers_.begin(); a != answers_.end();) {
    const auto it = a++;
    if (now >= it->until) end_answer(it);
  }
}

// At most one write, of at most one fragment, for the answer that has waited longest. The I/O thread calls it only when
// the link itself has nothing to write and looks at the link again before the next call: a frame queued meanwhile waits
// for this one write.
void Link::write_answer() {
  const auto a = std::find_if(answers_.begin(), answers_.end(), [](const Answer& x) { return x.writable; });
  if (a == answers_.end()) return;
  a->writable = false;
  answers_.splice(answers_.end(), answers_, a);
  if (a->left) {
    const size_t at = a->bytes.size() - std::min(a->bytes.size(), a->left);
    const size_t take = std::min<size_t>(a->bytes.size() - at, cfg_.fragment_bytes);
    const int n = write_(a->c.ssl, a->bytes.data() + at, int(take));
    if (n <= 0) {
      if (!waits(a->c.ssl, n, &a->wants)) end_answer(a);
      return;
    }
    a->wants = POLLOUT;
    a->until = Clock::now() + kAskTime;
    a->left -= size_t(n);
    if (a->left) return;
    if (a->probe) {  // before the client can see the end: its next probe is not the second one
      std::lock_guard lk(mu_);
      probing_ = false;
    }
  }
  const int rc = SSL_shutdown(a->c.ssl);
  if (rc < 0 && waits(a->c.ssl, rc, &a->wants)) return;
  // A close with unread bytes resets the connection, and the client may lose the end of its answer.
  char rest[1024];
  for (int i = 0; i < 64 && recv(a->c.fd, rest, sizeof(rest), 0) > 0; ++i) {}
  end_answer(a);
}

// The I/O thread's sleep: until the connection, a caller, or (when the link has nothing to write) an answer can go on.
void Link::wait_io(short conn_events, int timeout, bool idle) {
  net::Poll fds[3 + kMaxAskers] = {{wake_.reader(), POLLIN, 0}};
  int n = 1;
  if (conn_.fd != net::invalid) fds[n++] = {conn_.fd, conn_events, 0};
  if (cable_at_ == CableAt::kInUse) fds[n++] = {lane_->cable->ready(), POLLIN, 0};
  const int first = n;
  if (idle)
    for (const Answer& a : answers_) fds[n++] = {a.c.fd, a.wants, 0};
  if (net::poll(fds, n, timeout) <= 0) return;
  if (fds[0].revents) wake_.drain();
  if (idle) {
    n = first;
    for (Answer& a : answers_) a.writable = fds[n++].revents != 0;
  }
}

void Link::offer_locked(Conn c) {
  if (stopping_ || incoming_) return;
  if (!net::nonblocking(c.fd, true)) {
    last_failure_ = "could not set the stage socket nonblocking";
    return;
  }
  pending_deadline_ = Clock::now() + Ms(5000);
  incoming_.emplace(std::move(c));
  wake();
}

void Link::check_pending_locked() {
  if (!incoming_) return;
  if (epoch_) drop_locked(Code::kPeerLost, "replaced by a new connection from the peer");
  auto& candidate = *incoming_;
  net::Poll p{candidate.fd, POLLIN, 0};
#ifdef POLLRDHUP
  p.events |= POLLRDHUP;
#endif
  net::poll(&p, 1, 0);
  bool dead = p.revents & (POLLERR | POLLHUP | POLLNVAL);
#ifdef POLLRDHUP
  dead = dead || (p.revents & POLLRDHUP);
#endif
  if (!dead && (p.revents & POLLIN)) {
    uint8_t byte;
    const auto n = SSL_peek(candidate.ssl, &byte, 1);
    if (n <= 0) {
      const auto err = SSL_get_error(candidate.ssl, n);
      dead = err != SSL_ERROR_WANT_READ && err != SSL_ERROR_WANT_WRITE;
    }
  }
  if (dead || Clock::now() >= pending_deadline_) {
    incoming_.reset();
  } else if (!draining_) {
    Conn c = std::move(candidate);
    incoming_.reset();
    cv_.notify_all();  // also when allocating the checker's state fails
    adopt_locked(std::move(c));
  }
  cv_.notify_all();
}

void Link::drop_oom() {
  std::lock_guard lk(mu_);
  if (conn_.fd != net::invalid || epoch_ != 0) {
    drop_locked(Code::kOom, kOomWhy);
    return;
  }
  try {  // no connection to end (a new one failed before it was adopted): only the reason, best effort
    last_failure_ = kOomWhy;
  } catch (const std::bad_alloc&) {
  }
}

void Link::drop_locked(Code code, const std::string& why) {
  cable_end_locked({});
  close_conn(conn_);
  checker_.reset();
  wbuf_.clear();
  woff_ = 0;
  rbuf_.clear();
  roff_ = 0;
  assembling_.clear();
  ctrl_.clear();
  Event& e = reserved_down_.front();
  draining_ = epoch_;
  e.type = Event::Type::kDown;
  e.epoch = epoch_;
  e.code = drain_epoch_ == epoch_ ? drain_reason_ : code;
  epoch_ = 0;
  conn_fd_ = net::invalid;
  peer_window_ = 0;
  out_.clear();
  received_.clear();
  waiting_ = 0;
  try {
    e.why = why;
    last_failure_ = why;
  } catch (const std::bad_alloc&) {
  }
  if (owner_count_) {
    // Model owners get DOWN on the lifecycle thread. Discard stale messages even with no request pumping next().
    events_.clear();
    reserved_down_.clear();
  } else {
    events_.splice(events_.end(), reserved_down_);
  }
  if (event_signal_) event_signal_->notify();
  cv_.notify_all();
}

void Link::drop(Code code, const std::string& why) {
  std::lock_guard lk(mu_);
  drop_locked(code, why);
}

void Link::adopt_locked(Conn c) {
  net::timeouts(c.fd, Ms(0));
#ifdef __linux__
  // The kernel takes a write only while less than one fragment waits unsent: bytes in the kernel are past the
  // scheduler, and a decode row queued now would wait behind all of them (4 MiB of socket buffer is 0.8 s on a
  // 5 MB/s Wi-Fi link). tests/link_tests.cpp "overtake" measures it.
  int lowat = int(cfg_.fragment_bytes);
  setsockopt(c.fd, IPPROTO_TCP, TCP_NOTSENT_LOWAT, &lowat, sizeof(lowat));
#endif
  // Everything the connection needs is allocated before any state changes: out of memory the new connection is
  // closed and the link stays as it was (down), and the peer dials again.
  std::unique_ptr<Checker> checker;
  try {
    checker = std::make_unique<Checker>(c.epoch, cfg_.me.row_bytes, cfg_.fragment_bytes, cfg_.max_message,
                                        inbound(cfg_.listen, cfg_.me.stage, cfg_.me.stages));
    Event e;
    e.type = Event::Type::kUp;
    e.epoch = c.epoch;
    e.why = fingerprint(c.peer_key);
    reserved_down_.emplace_back();
    events_.push_back(std::move(e));
  } catch (const std::bad_alloc&) {
    reserved_down_.clear();
    throw;
  }
  checker_ = std::move(checker);
  send_seq_ = 1;
  last_rx_ = Clock::now();
  next_ping_ = last_rx_;
  epoch_ = c.epoch;
  conn_fd_ = c.fd;
  peer_window_ = c.peer_window;
  ++connections_;
  rbuf_.clear();
  roff_ = 0;
  wbuf_.clear();
  woff_ = 0;
  assembling_.clear();
  ctrl_.clear();
  conn_ = std::move(c);
  if (cfg_.cable) cable_begin_locked();
  if (event_signal_) event_signal_->notify();
  cv_.notify_all();
}

bool Link::fill_write_buffer() {
  Header h;
  size_t take = 0;
  std::string cable_why;
  std::unique_lock lk(mu_, std::defer_lock);
  if (!ctrl_.empty()) {
    h = ctrl_.front().h;
    const std::string& text = ctrl_.front().text;
    take = text.size();
    wbuf_.resize(kHeaderBytes + take);
    std::copy(text.begin(), text.end(), wbuf_.begin() + kHeaderBytes);
    ctrl_.pop_front();
  } else if (taken_slots_ != told_slots_) {
    h.kind = Kind::Cable;
    h.rows = uint32_t(CableSays::kTaken);
    h.step = told_slots_ = taken_slots_;
    wbuf_.resize(kHeaderBytes);
  } else {
    lk.lock();
    auto due = std::find_if(received_.begin(), received_.end(), [](const auto& kv) { return kv.second.due > 0; });
    if (due != received_.end()) {
      h.kind = Kind::Credit;
      h.session = due->first;
      h.step = due->second.due;
      wbuf_.resize(kHeaderBytes);
      due->second.due = 0;
      if (due->second.messages == 0) received_.erase(due);
    } else {
      // The session whose head message has the fewest bytes left goes first: a decode row overtakes a prefill chunk.
      // Except that OPENs go in the order of their numbers, which is the order they were queued in: a later one starts
      // only after the last byte of the one before it (this buffer is refilled only once written in full), so the peer
      // completes them in that order and a number below the last one it saw is never a new conversation.
      bool opening = false;  // an earlier OPEN is still to be written
      auto best = out_.end();
      size_t best_left = SIZE_MAX;
      for (auto it = out_.begin(); it != out_.end(); ++it) {
        if (it->second.q.empty()) continue;
        const OutMsg& m = it->second.q.front();
        const bool held = (opening && m.h.kind == Kind::Open) ||
                          (cable_at_ == CableAt::kInUse && m.h.kind == Kind::Rows && cable_full());
        opening = opening || it->second.opening;
        if (held) continue;
        size_t left = m.payload.size() - m.off;
        if (left < best_left) {
          best_left = left;
          best = it;
        }
      }
      if (best == out_.end()) return false;
      OutMsg& m = best->second.q.front();
      h = m.h;
      size_t total = m.payload.size();
      if (h.kind == Kind::Rows) {
        uint32_t row_bytes = cfg_.me.row_bytes;
        uint64_t per_fragment = std::max<uint64_t>(1, cfg_.fragment_bytes / row_bytes);
        uint64_t row0 = m.off / row_bytes;
        uint64_t rows = std::min<uint64_t>(m.h.rows - row0, per_fragment);
        take = size_t(rows * row_bytes);
        h.step = m.h.step + row0;
        h.rows = uint32_t(rows);
      } else {
        take = std::min<size_t>(total - m.off, cfg_.fragment_bytes);
      }
      if (m.off + take < total) h.flags |= flag::kMore;
      const uint8_t* const src = m.payload.data() + m.off;
      if (cable_at_ == CableAt::kInUse && h.kind == Kind::Rows) {
        const uint32_t slot = sent_slots_++ % kCableSlots;
        h.flags |= flag::kCable;
        std::memcpy(lane_->out.get() + size_t(slot) * cfg_.fragment_bytes, src, take);
        cable_sent_ += take;
        lane_->cable->write(slot, uint32_t(take), send_seq_, &cable_why);
        wbuf_.resize(kHeaderBytes);
      } else {
        wbuf_.resize(kHeaderBytes + take);
        if (take) std::memcpy(wbuf_.data() + kHeaderBytes, src, take);
      }
      m.off += take;
      if (m.off == total) {
        if (h.kind == Kind::Open) best->second.opening = false;
        best->second.q.pop_front();
      }
      if (best->second.q.empty() && best->second.outstanding == 0) out_.erase(best);
    }
    lk.unlock();
  }
  if (!cable_why.empty()) {
    cable_lost(cable_why);
    return false;
  }
  ++frames_sent_;
  h.bytes = uint32_t(take);
  h.epoch = conn_.epoch;
  h.seq = send_seq_++;
  encode(h, wbuf_.data());
  woff_ = 0;
  return true;
}

// A PING or PONG. A peer that does not read must not make them pile up, so above kTimesWaiting of a kind the newest
// takes the place of the last one waiting. The ones before it stay: each is a round trip of its own, the longest ones.
void Link::queue_time(Kind kind, uint64_t sent_ns) {
  const auto same = [&](const Control& c) { return c.h.kind == kind; };
  if (std::count_if(ctrl_.begin(), ctrl_.end(), same) >= kTimesWaiting) {
    std::find_if(ctrl_.rbegin(), ctrl_.rend(), same)->h.step = sent_ns;
    return;
  }
  Header h;
  h.kind = kind;
  h.step = sent_ns;
  ctrl_.push_back({h, {}});
}

void Link::handle_frame(const Header& h, const uint8_t* payload) {
  switch (h.kind) {
    case Kind::Ping:
      return queue_time(Kind::Pong, h.step);
    case Kind::Pong: {
      double ms = double(now_ns() - h.step) / 1e6;
      std::lock_guard lk(mu_);
      rtt_ms_.push_back(ms);
      if (rtt_ms_.size() > 4096) rtt_ms_.pop_front();
      return;
    }
    case Kind::Credit: {
      std::lock_guard lk(mu_);
      auto it = out_.find(h.session);
      if (it != out_.end()) {
        it->second.outstanding -= std::min(it->second.outstanding, h.step);
        if (it->second.q.empty() && it->second.outstanding == 0) out_.erase(it);
      }
      cv_.notify_all();
      return;
    }
    case Kind::Bye:
      drop(Code::kPeerLost, "the peer stopped");
      return;
    case Kind::Cable:
      cable_heard(h, payload);
      return;
    default:
      break;
  }
  std::lock_guard lk(mu_);
  // Before anything of the frame is kept. Nothing is refused by an answer: that would wait for the same peer to read.
  if (!received_.contains(h.session) && std::max(received_.size(), out_.size()) >= kMostSessions) {
    return drop_locked(Code::kProtocol, "the peer has more than " + std::to_string(kMostSessions) + " sessions in the link");
  }
  auto it = assembling_.find(h.session);
  const uint64_t more = h.bytes + (it == assembling_.end() ? kMessageCost : 0);
  if (more > kMostWaiting - waiting_) {
    return drop_locked(Code::kProtocol, "the peer has more than 1 GiB of messages waiting in the link");
  }
  Received& r = received_[h.session];
  if (h.bytes > cfg_.window - r.held) {
    return drop_locked(Code::kProtocol, "the peer overran its session window");
  }
  r.held += h.bytes;
  waiting_ += more;
  if (it == assembling_.end()) {
    ++r.messages;
    Message m;
    m.h = h;
    m.h.bytes = 0;
    m.h.rows = 0;
    it = assembling_.emplace(h.session, std::move(m)).first;
  }
  Message& m = it->second;
  m.payload.insert(m.payload.end(), payload, payload + h.bytes);
  m.h.bytes += h.bytes;
  m.h.rows = h.kind == Kind::Rows ? m.h.rows + h.rows : h.rows;
  if (h.flags & flag::kMore) return;
  m.h.flags = h.flags & ~flag::kCable;  // how it came is the link's own matter
  Event e;
  e.type = Event::Type::kMessage;
  e.epoch = conn_.epoch;
  e.msg = std::move(m);
  assembling_.erase(it);
  events_.push_back(std::move(e));
  if (event_signal_) event_signal_->notify();
  cv_.notify_all();
}

// Every whole frame that is here, as far as its bytes are: a header whose bytes are still on the cable keeps the frames
// after it waiting, so the order stays the one of TLS.
void Link::take_frames() {
  while (conn_.fd != net::invalid && rbuf_.size() - roff_ >= kHeaderBytes) {
    Header h;
    if (!decode_header_(rbuf_.data() + roff_, &h)) return drop(Code::kProtocol, "bad magic");
    if (h.bytes > cfg_.fragment_bytes) return drop(Code::kProtocol, "frame of " + std::to_string(h.bytes) + " bytes");
    const bool by_cable = h.kind == Kind::Rows && (h.flags & flag::kCable);
    const size_t here = kHeaderBytes + (by_cable ? 0 : h.bytes);
    if (rbuf_.size() - roff_ < here) return;
    if (by_cable) {
      if (cable_at_ != CableAt::kInUse) return drop(Code::kProtocol, "protocol error: ROWS by a cable not in use");
      if (arrivals_.empty()) cable_poll();
      if (conn_.fd == net::invalid) return;
      if (arrivals_.empty()) {
        if (!awaits_bytes_) awaits_bytes_ = Clock::now();
        return;
      }
      awaits_bytes_.reset();
    }
    std::string bad = checker_->check(h);
    if (bad.empty() && by_cable && (arrivals_.front().seq != h.seq || arrivals_.front().bytes != h.bytes)) {
      bad = "the cable brought other bytes than the frame's";
    }
    if (!bad.empty()) return drop(Code::kProtocol, "protocol error: " + bad);
    ++frames_received_;
    const uint8_t* payload = rbuf_.data() + roff_ + kHeaderBytes;
    if (by_cable) payload = lane_->in.get() + size_t(taken_slots_ % kCableSlots) * cfg_.fragment_bytes;
    handle_frame(h, payload);
    if (conn_.fd == net::invalid) return;
    roff_ += here;
    if (!by_cable) continue;
    cable_received_ += h.bytes;
    ++taken_slots_;
    arrivals_.erase(arrivals_.begin());
    if (tells_slots()) return;
  }
}

// ---- The direct cable (docs/stage-link.md section 8). All but cable_loop() runs on the I/O thread.

void Link::cable_loop() {
  std::unique_lock lk(mu_);
  for (;;) {
    cv_.wait(lk, [&] { return stopping_ || cable_work_; });
    if (stopping_) return;
    CableJob job = std::move(*cable_work_);
    cable_work_.reset();
    lk.unlock();
    try {
      if (!job.lane) {
        auto lane = std::make_unique<Lane>();
        const size_t bytes = size_t(kCableSlots) * cfg_.fragment_bytes;
        for (auto* pages : {&lane->out, &lane->in}) {
          pages->reset(static_cast<uint8_t*>(::operator new(bytes, std::align_val_t(4096))));
          std::memset(pages->get(), 0, bytes);  // what is opened to the peer holds nothing of ours
        }
        lane->cable = cfg_.cable->open({lane->out.get(), lane->in.get(), cfg_.fragment_bytes, kCableSlots}, &job.why);
        if (lane->cable) job.lane = std::move(lane);
      }
      if (job.lane && job.peer && !job.lane->cable->join(*job.peer, &job.why)) job.lane.reset();
    } catch (const std::bad_alloc&) {
      job.lane.reset();
      job.why = "out of memory";  // fits a string's own storage
    }
    lk.lock();
    if (job.turn == cable_turn_) cable_done_ = std::move(job);
    wake();
  }
}

void Link::cable_job_locked(std::unique_ptr<Lane> lane, std::optional<CableEnd> peer) {
  cable_work_ = CableJob{cable_turn_, std::move(lane), peer, {}};
  cv_.notify_all();
}

// A new connection: the dialer opens its card and offers it, the listener waits for that.
void Link::cable_begin_locked() {
  if (!conn_.peer_cable) {
    cable_why_ = "the other end has no direct cable set up";
    return;
  }
  if (!cable_fault_.empty()) {
    cable_say(CableSays::kRefuse, cable_fault_);
    cable_why_ = cable_fault_;
    return;
  }
  cable_use_ = LinkStats::CableUse::kAgreeing;
  cable_why_ = "not agreed yet";
  cable_at_ = cfg_.listen ? CableAt::kAwaitsOffer : CableAt::kOpening;
  cable_until_ = Clock::now() + cfg_.cable_wait;
  if (!cfg_.listen) cable_job_locked(nullptr, std::nullopt);
}

// Ends the keys, and whatever the cable's thread still does for this connection is for nobody. A lane that is in its
// open() or join() is that thread's, at the dialer as at the listener, and its key ends when the thread's work for this
// connection returns: nothing may take the queue from under the call.
void Link::cable_end_locked(std::string why) {
  if (!cfg_.cable) return;
  ++cable_turn_;
  cable_at_ = CableAt::kOff;
  lane_.reset();
  cable_work_.reset();
  cable_done_.reset();
  arrivals_.clear();
  sent_slots_ = written_slots_ = returned_slots_ = taken_slots_ = told_slots_ = 0;
  awaits_bytes_.reset();
  cable_use_ = LinkStats::CableUse::kOff;
  cable_why_ = std::move(why);
}

void Link::cable_say(CableSays what, std::string text) {
  Header h;
  h.kind = Kind::Cable;
  h.rows = uint32_t(what);
  ctrl_.push_back({h, std::move(text)});
}

void Link::cable_refuse(std::string why) {
  cable_say(CableSays::kRefuse, why);
  std::lock_guard lk(mu_);
  cable_end_locked(std::move(why));
}

// The running answers fail with the connection, once: what was on the cable is gone, and the next connection is TLS's.
void Link::cable_lost(const std::string& why) {
  cable_fault_ = "the direct cable failed: " + why;
  drop(Code::kPeerLost, cable_fault_);
}

void Link::cable_in_use() {
  cable_at_ = CableAt::kInUse;
  std::lock_guard lk(mu_);
  cable_use_ = LinkStats::CableUse::kInUse;
  cable_why_.clear();
}

// What the cable's thread has done; and the dialer's patience, which is the only clock of the agreement: the listener
// writes only after GO, so a dialer that refuses may close its memory at once.
void Link::cable_answered() {
  std::optional<CableJob> done;
  {
    std::lock_guard lk(mu_);
    done.swap(cable_done_);
  }
  if (done && !done->lane) return cable_refuse(std::move(done->why));
  if (done) {
    lane_ = std::move(done->lane);
    if (cable_at_ == CableAt::kJoining) {
      cable_say(CableSays::kGo);
      cable_in_use();
    } else {
      cable_say(cfg_.listen ? CableSays::kAccept : CableSays::kOffer, cable_text(lane_->cable->end()));
      cable_at_ = cfg_.listen ? CableAt::kAccepted : CableAt::kOffered;
    }
  }
  if (cable_agreeing() && Clock::now() >= cable_until_) {
    cable_refuse("the direct cable was not agreed within " + std::to_string(cfg_.cable_wait.count()) + " ms");
  }
}

void Link::cable_heard(const Header& h, const uint8_t* payload) {
  const std::string_view text(reinterpret_cast<const char*>(payload), h.bytes);
  const CableSays says = CableSays(h.rows);
  const bool off = conn_.peer_cable && cfg_.cable && cable_at_ == CableAt::kOff;
  CableEnd end;
  switch (says) {
    case CableSays::kOffer:
      if (off) return;  // as for the next two: it crossed our refusal
      if (cable_at_ != CableAt::kAwaitsOffer || !read_cable_text(text, &end)) break;
      {
        cable_at_ = CableAt::kOpening;
        std::lock_guard lk(mu_);
        cable_job_locked(nullptr, end);
      }
      return;
    case CableSays::kAccept:
      if (off) return;
      if (cable_at_ != CableAt::kOffered || cfg_.listen || !read_cable_text(text, &end)) break;
      {
        cable_at_ = CableAt::kJoining;
        std::lock_guard lk(mu_);
        cable_job_locked(std::move(lane_), end);
      }
      return;
    case CableSays::kRefuse:
      if (off) return;
      if (cable_at_ == CableAt::kOff || cable_at_ == CableAt::kInUse) break;
      {
        std::string why = "the other end: " + std::string(text.substr(0, 400));
        std::lock_guard lk(mu_);
        cable_end_locked(std::move(why));
      }
      return;
    case CableSays::kGo:
      if (cable_at_ != CableAt::kAccepted) break;
      return cable_in_use();
    case CableSays::kTaken:
      if (cable_at_ != CableAt::kInUse || h.step <= returned_slots_ || h.step > sent_slots_) break;
      returned_slots_ = h.step;
      return;
  }
  drop(Code::kProtocol, "protocol error: CABLE " + std::to_string(h.rows) + " out of turn");
}

// Whether something new came; the connection is gone when the cable failed.
bool Link::cable_poll() {
  const size_t came = arrivals_.size();
  const uint64_t written = written_slots_;
  std::string why;
  if (!lane_->cable->poll(&arrivals_, &written_slots_, &why)) {
    cable_lost(why);
    return true;
  }
  // A slot is written again only after we reported it read, so more unread writes than slots are no honest peer's.
  if (arrivals_.size() > kCableSlots) {
    drop(Code::kProtocol, "protocol error: more writes by the cable than slots");
    return true;
  }
  return arrivals_.size() != came || written_slots_ != written;
}

void Link::io_loop() {
  net::block_sigpipe();
  constexpr size_t kReadChunk = 256u << 10;
  for (;;) {
    // An allocation that fails on this thread (the read buffer, a frame's assembly, its event, a PING, a CREDIT, a
    // new connection's state) ends the connection, never the process: every conversation on it fails as on any lost
    // connection and the peer reconnects. A 64 MiB message is assembled here, the largest allocation on a request's path.
    try {
      // What an ended connection left in this thread's TLS error queue (its reason could not be worded for want of
      // memory, a candidate died unread) would make SSL_get_error() take the next connection's "nothing to read yet"
      // for its end (13 of 120 fault sweeps on a busy x86_64 machine). Once a turn is enough: an error ends the
      // connection, and the turn with it.
      ERR_clear_error();
      {
        std::unique_lock lk(mu_);
        if (stopping_) break;
        if (drain_epoch_ != 0) {
          if (conn_.fd != net::invalid && epoch_ == drain_epoch_) {
            drop_locked(drain_reason_, drain_reason_ == Code::kProtocol ? "invalid session transition" : "epoch aborted");
          }
          drain_epoch_ = 0;
          if (last_open_ == UINT32_MAX) last_open_ = 0;
        }
        check_pending_locked();
        answers_.splice(answers_.end(), asked_);
      }
      expire_answers();
      if (conn_.fd == net::invalid) {
        write_answer();
        wait_io(0, 200, true);
        continue;
      }
      if (cfg_.cable) {
        cable_answered();
        if (cable_at_ == CableAt::kInUse) {
          cable_poll();
          take_frames();
        }
        if (awaits_bytes_ && Clock::now() - *awaits_bytes_ > cfg_.dead_after) {
          cable_lost("a frame's bytes did not come within " + std::to_string(cfg_.dead_after.count()) + " ms");
        }
        if (conn_.fd == net::invalid) continue;
      }
      bool want_out = false;
      // Read what is there, then write: each side is capped per turn (4 MiB, 0.04 s at 1 GB/s) so a steady stream one
      // way never starves the PONGs and credits the other way.
      constexpr size_t kTurnBytes = 4u << 20;
      size_t turn = 0;
      while (conn_.fd != net::invalid && turn < kTurnBytes && !tells_slots() && !holds_back()) {
        if (roff_ == rbuf_.size()) {
          rbuf_.clear();
          roff_ = 0;
        } else if (roff_ > (1u << 20)) {
          rbuf_.erase(rbuf_.begin(), rbuf_.begin() + long(roff_));
          roff_ = 0;
        }
        size_t have = rbuf_.size();
        rbuf_.resize(have + kReadChunk);
        int n = SSL_read(conn_.ssl, rbuf_.data() + have, int(kReadChunk));
        rbuf_.resize(have + size_t(std::max(n, 0)));
        if (n <= 0) {
          int err = SSL_get_error(conn_.ssl, n);
          if (err == SSL_ERROR_WANT_READ) break;
          if (err == SSL_ERROR_WANT_WRITE) {
            want_out = true;
            break;
          }
          drop(Code::kPeerLost, err == SSL_ERROR_ZERO_RETURN ? "the peer closed the connection"
                                                             : "connection lost: " + tls_error() + " (" +
                                                                   net::message() + ")");
          break;
        }
        last_rx_ = Clock::now();
        turn += size_t(n);
        take_frames();
      }
      // A turn that stopped at the cap leaves work poll() cannot see (bytes TLS already decrypted, or a write the
      // socket would take): the next turn starts at once.
      bool capped = turn >= kTurnBytes || tells_slots();
      turn = 0;
      bool idle = false;
      while (conn_.fd != net::invalid && turn < kTurnBytes) {
        if (woff_ == wbuf_.size()) {
          wbuf_.clear();
          woff_ = 0;
          if (!fill_write_buffer()) {
            idle = true;
            break;
          }
        }
        int n = write_(conn_.ssl, wbuf_.data() + woff_, int(wbuf_.size() - woff_));
        if (n > 0) {
          woff_ += size_t(n);
          turn += size_t(n);
          continue;
        }
        int err = SSL_get_error(conn_.ssl, n);
        if (err == SSL_ERROR_WANT_WRITE) {
          want_out = true;
          break;
        }
        if (err == SSL_ERROR_WANT_READ) break;
        drop(Code::kPeerLost, "connection lost on write: " + tls_error() + " (" + net::message() + ")");
      }
      capped = (capped && !tells_slots()) || turn >= kTurnBytes;
      if (conn_.fd == net::invalid) continue;
      if (idle) write_answer();
      auto now = Clock::now();
      if (now - last_rx_ > cfg_.dead_after) {
        drop(Code::kPeerLost, "nothing received for " + std::to_string(cfg_.dead_after.count()) + " ms");
        continue;
      }
      if (now >= next_ping_) {
        queue_time(Kind::Ping, now_ns());
        next_ping_ = now + cfg_.ping_every;
        continue;
      }
      auto until = std::min(next_ping_, last_rx_ + cfg_.dead_after);
      for (const Answer& a : answers_) until = std::min(until, a.until);
      if (cable_agreeing()) until = std::min(until, cable_until_);
      if (cable_at_ == CableAt::kInUse) {
        if (awaits_bytes_) until = std::min(until, *awaits_bytes_ + cfg_.dead_after);
        std::string why;
        if (!lane_->cable->arm(awaits_bytes_ || written_slots_ < returned_slots_, &why)) cable_lost(why);
        else if (cable_poll()) capped = true;
        if (conn_.fd == net::invalid) continue;
      }
      int timeout = capped || until <= now ? 0 : int(std::chrono::duration_cast<Ms>(until - now).count()) + 1;
      // While the socket does not take the report that tells_slots() waits for, nothing is read: no wake for it either.
      const bool reads = !holds_back() && !(want_out && tells_slots());
      wait_io(short((reads ? POLLIN : 0) | (want_out ? POLLOUT : 0)), timeout, idle);
    } catch (const std::bad_alloc&) {
      drop_oom();
    }
  }
  // Stopping: say BYE when no frame is half written, so the peer ends at once instead of after dead_after.
  if (conn_.fd != net::invalid) {
    if (woff_ == wbuf_.size()) {
      Header bye;
      bye.kind = Kind::Bye;
      bye.epoch = conn_.epoch;
      bye.seq = send_seq_++;
      uint8_t head[kHeaderBytes];
      encode(bye, head);
      SSL_write(conn_.ssl, head, sizeof(head));
      SSL_shutdown(conn_.ssl);
    }
    std::lock_guard lk(mu_);
    drop_locked(Code::kStopped, "stopped");
  }
}

}  // namespace ragon::link
