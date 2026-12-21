#include "link/link.hpp"

#ifdef __linux__
#include <linux/tcp.h>
#elif !defined(_WIN32)
#include <netinet/tcp.h>
#endif

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <random>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace ragon::link {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t now_ns() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

void tune(net::Socket fd, Ms handshake) {
  net::option(fd, IPPROTO_TCP, TCP_NODELAY, 1);
  net::option(fd, SOL_SOCKET, SO_KEEPALIVE, 1);
  net::timeouts(fd, handshake);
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

Link::Link(LinkConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.me.row_bytes == 0 || cfg_.fragment_bytes < cfg_.me.row_bytes) {
    throw std::invalid_argument("a fragment must hold at least one row");
  }
  if (cfg_.window < cfg_.max_message) throw std::invalid_argument("the window must hold the largest message");
  if (cfg_.me.stages < 2 || cfg_.me.stage >= cfg_.me.stages) throw std::invalid_argument("stage out of range");
  tls_ = std::make_unique<Tls>(cfg_.key, cfg_.pinned, cfg_.listen);
  std::random_device rd;
  next_epoch_ = (rd() & 0x7fffffffu) | 1u;  // a restarted dialer never reuses its last connection's number
  if (cfg_.listen) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    std::string port = std::to_string(cfg_.port);
    int rc = getaddrinfo(cfg_.host.empty() ? nullptr : cfg_.host.c_str(), port.c_str(), &hints, &res);
    if (rc != 0) throw std::runtime_error("listen address: " + net::address_error(rc));
    std::string why = "no address";
    for (addrinfo* a = res; a && listen_fd_ == net::invalid; a = a->ai_next) {
      auto fd = net::open(a->ai_family, a->ai_socktype, a->ai_protocol);
      if (fd == net::invalid) continue;
#ifdef _WIN32
      net::option(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
      net::option(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
      if (bind(fd, a->ai_addr, a->ai_addrlen) == 0 && listen(fd, 8) == 0) {
        listen_fd_ = fd;
      } else {
        why = net::message();
        net::close(fd);
      }
    }
    freeaddrinfo(res);
    if (listen_fd_ == net::invalid) throw std::runtime_error("cannot listen on port " + port + ": " + why);
    sockaddr_storage ss{};
    net::Length len = sizeof(ss);
    getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&ss), &len);
    port_ = ntohs(ss.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                           : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
  } else {
    port_ = cfg_.port;
  }
  io_ = std::thread([this] { io_loop(); });
  helper_ = std::thread([this] { cfg_.listen ? acceptor_loop() : connector_loop(); });
}

Link::~Link() { stop(); }

void Link::stop() {
  {
    std::lock_guard lk(mu_);
    if (stopping_) return;
    stopping_ = true;
  }
  cv_.notify_all();
  wake();
  if (io_.joinable()) io_.join();
  if (helper_.joinable()) helper_.join();
  if (incoming_) close_conn(*incoming_);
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

uint32_t Link::epoch() const {
  std::lock_guard lk(mu_);
  return epoch_;
}

bool Link::wait_up(Ms wait) {
  std::unique_lock lk(mu_);
  cv_.wait_for(lk, wait, [&] { return stopping_ || epoch_ != 0; });
  return epoch_ != 0;
}

LinkStats Link::stats() const {
  std::lock_guard lk(mu_);
  LinkStats s;
  s.epoch = epoch_;
  s.connections = connections_;
  s.last_failure = last_failure_;
  s.ping_rtt_ms.assign(rtt_ms_.begin(), rtt_ms_.end());
  s.frames_sent = frames_sent_;
  s.frames_received = frames_received_;
#ifdef __linux__
  if (conn_fd_ != net::invalid) {
    tcp_info ti{};
    net::Length len = sizeof(ti);
    if (getsockopt(conn_fd_, IPPROTO_TCP, TCP_INFO, &ti, &len) == 0) {
      s.tcp_bytes_sent = ti.tcpi_bytes_acked;
      s.tcp_bytes_received = ti.tcpi_bytes_received;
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
    if (epoch_ == 0 || epoch != epoch_) return Code::kPeerLost;
    auto it = out_.find(h.session);
    uint64_t outstanding = it == out_.end() ? 0 : it->second.outstanding;
    if (outstanding + payload.size() <= peer_window_) break;
    if (cv_.wait_until(lk, deadline) == std::cv_status::timeout && Clock::now() >= deadline) {
      return Code::kWindowFull;
    }
  }
  OutSession& s = out_[h.session];
  s.outstanding += payload.size();
  s.q.push_back(OutMsg{h, std::move(payload), 0});
  lk.unlock();
  wake();
  return Code::kNone;
}

void Link::notify_on_event(std::shared_ptr<EventSignal> signal) {
  std::lock_guard lock(mu_);
  event_signal_ = std::move(signal);
}

bool Link::next(Event* e, Ms wait) {
  std::unique_lock lk(mu_);
  cv_.wait_for(lk, wait, [&] { return stopping_ || !events_.empty(); });
  if (events_.empty()) return false;
  *e = std::move(events_.front());
  events_.pop_front();
  if (e->type == Event::Type::kMessage && e->epoch == epoch_ && epoch_ != 0) {
    // The stage took the message: its bytes leave the window and go back to the sender as credit.
    uint64_t n = e->msg.payload.size();
    auto it = held_.find(e->msg.h.session);
    if (it != held_.end()) {
      it->second -= std::min(it->second, n);
      if (it->second == 0) held_.erase(it);
    }
    if (n > 0) {
      credit_due_[e->msg.h.session] += n;
      lk.unlock();
      wake();
    }
  }
  return true;
}

SSL* Link::handshake(net::Socket fd, std::string* why) {
#ifdef _WIN32
  if (fd > static_cast<net::Socket>(INT_MAX)) {
    *why = "socket handle exceeds the OpenSSL socket BIO range";
    return nullptr;
  }
#endif
  return tls_->handshake(static_cast<int>(fd), why);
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
  Conn c;
  *why = "no address";
  for (addrinfo* a = res; a && c.fd == net::invalid; a = a->ai_next) {
    auto fd = net::open(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd == net::invalid) continue;
    if (!net::nonblocking(fd, true)) {
      net::close(fd);
      continue;
    }
    bool ok = connect(fd, a->ai_addr, a->ai_addrlen) == 0;
    if (!ok) {
      if (net::connecting()) ok = net::connected(fd, cfg_.handshake_timeout, why);
      else *why = "connect: " + net::message();
    }
    if (ok && net::nonblocking(fd, false)) {
      c.fd = fd;
    } else {
      net::close(fd);
    }
  }
  freeaddrinfo(res);
  if (c.fd == net::invalid) return std::nullopt;
  tune(c.fd, cfg_.handshake_timeout);
  c.ssl = handshake(c.fd, why);
  if (!c.ssl || !hello_exchange(c, true, why)) {
    close_conn(c);
    return std::nullopt;
  }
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

bool Link::hello_exchange(Conn& c, bool dialer, std::string* why) {
  auto mine = [&]() {
    nlohmann::json j = {{"build", cfg_.me.build},       {"manifest", cfg_.me.manifest},
                        {"row_bytes", cfg_.me.row_bytes}, {"stage", cfg_.me.stage},
                        {"stages", cfg_.me.stages},       {"fragment_bytes", cfg_.fragment_bytes},
                        {"max_message", cfg_.max_message}, {"window", cfg_.window}};
    return j.dump();
  };
  auto parse = [&](const std::string& text, std::string* err) -> bool {
    try {
      auto j = nlohmann::json::parse(text);
      c.peer.build = j.at("build").get<std::string>();
      c.peer.manifest = j.at("manifest").get<std::string>();
      c.peer.row_bytes = j.at("row_bytes").get<uint32_t>();
      c.peer.stage = j.at("stage").get<uint32_t>();
      c.peer.stages = j.at("stages").get<uint32_t>();
      c.peer_window = j.at("window").get<uint64_t>();
      if (j.at("fragment_bytes").get<uint32_t>() != cfg_.fragment_bytes ||
          j.at("max_message").get<uint64_t>() != cfg_.max_message) {
        *err = "fragment or message size differs";
        return false;
      }
    } catch (const std::exception& e) {
      *err = std::string("unreadable HELLO: ") + e.what();
      return false;
    }
    *err = identity_mismatch(c.peer, c.peer_window);
    return err->empty();
  };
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
    if (!send_blocking(c.ssl, hello, mine())) {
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
    if (!parse(payload, &err)) {
      *why = std::string(code_name(Code::kVersionMismatch)) + ": " + err;
      return false;
    }
  } else {
    if (!recv_blocking(c.ssl, &h, &payload, why)) return false;
    std::string err;
    if (h.kind != Kind::Hello || h.seq != 0 || h.epoch == 0) {
      err = "the first frame is not HELLO";
    } else if (h.ver != kWireVersion) {
      err = "wire version " + std::to_string(h.ver) + " against " + std::to_string(kWireVersion);
    } else {
      parse(payload, &err);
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
    if (!send_blocking(c.ssl, ack, mine())) {
      *why = "HELLO_ACK not sent: " + tls_error();
      return false;
    }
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
    std::optional<Conn> c = dial(&why);
    lk.lock();
    if (c) {
      if (stopping_) {
        close_conn(*c);
        break;
      }
      incoming_ = std::move(*c);
      backoff = cfg_.reconnect_min;
      wake();
      cv_.wait(lk, [&] { return stopping_ || !incoming_; });  // adopted: epoch_ is set in the same step
      continue;
    }
    last_failure_ = why;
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
    tune(fd, cfg_.handshake_timeout);
    Conn c;
    c.fd = fd;
    std::string why;
    c.ssl = handshake(fd, &why);
    if (!c.ssl || !hello_exchange(c, false, &why)) {
      close_conn(c);
      std::lock_guard lk(mu_);
      last_failure_ = "refused a connection: " + why;
      continue;
    }
    std::lock_guard lk(mu_);
    if (incoming_) close_conn(*incoming_);
    incoming_ = std::move(c);
    wake();
  }
}

void Link::drop_locked(Code code, const std::string& why) {
  close_conn(conn_);
  checker_.reset();
  wbuf_.clear();
  woff_ = 0;
  rbuf_.clear();
  roff_ = 0;
  assembling_.clear();
  ctrl_.clear();
  Event e;
  e.type = Event::Type::kDown;
  e.epoch = epoch_;
  e.code = code;
  e.why = why;
  epoch_ = 0;
  conn_fd_ = net::invalid;
  peer_window_ = 0;
  out_.clear();  // queued messages of the dead connection's conversations are dropped with them
  credit_due_.clear();
  held_.clear();
  last_failure_ = why;
  events_.push_back(std::move(e));
  if (event_signal_) event_signal_->notify();
  cv_.notify_all();
}

void Link::drop(Code code, const std::string& why) {
  std::lock_guard lk(mu_);
  drop_locked(code, why);
}

void Link::adopt_locked(Conn c) {
  if (!net::nonblocking(c.fd, true)) {
    close_conn(c);
    last_failure_ = "could not set the stage socket nonblocking";
    return;
  }
  net::timeouts(c.fd, Ms(0));
#ifdef __linux__
  // The kernel takes a write only while less than one fragment waits unsent: bytes in the kernel are past the
  // scheduler, and a decode row queued now would wait behind all of them (4 MiB of socket buffer is 0.8 s on a
  // 5 MB/s Wi-Fi link). tests/link_tests.cpp "overtake" measures it.
  int lowat = int(cfg_.fragment_bytes);
  setsockopt(c.fd, IPPROTO_TCP, TCP_NOTSENT_LOWAT, &lowat, sizeof(lowat));
#endif
  checker_ = std::make_unique<Checker>(c.epoch, cfg_.me.row_bytes, cfg_.fragment_bytes, cfg_.max_message);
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
  Event e;
  e.type = Event::Type::kUp;
  e.epoch = c.epoch;
  e.why = fingerprint(c.peer_key);
  events_.push_back(std::move(e));
  if (event_signal_) event_signal_->notify();
  conn_ = std::move(c);
  cv_.notify_all();
}

bool Link::fill_write_buffer() {
  Header h;
  size_t take = 0;
  const uint8_t* src = nullptr;
  std::unique_lock lk(mu_, std::defer_lock);
  if (!ctrl_.empty()) {
    h = ctrl_.front();
    ctrl_.pop_front();
  } else {
    lk.lock();
    if (!credit_due_.empty()) {
      auto it = credit_due_.begin();
      h.kind = Kind::Credit;
      h.session = it->first;
      h.step = it->second;
      credit_due_.erase(it);
    } else {
      // The session whose head message has the fewest bytes left goes first: a decode row overtakes a prefill chunk.
      auto best = out_.end();
      size_t best_left = SIZE_MAX;
      for (auto it = out_.begin(); it != out_.end(); ++it) {
        if (it->second.q.empty()) continue;
        const OutMsg& m = it->second.q.front();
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
      h.bytes = uint32_t(take);
      wbuf_.resize(kHeaderBytes + take);
      if (take) std::memcpy(wbuf_.data() + kHeaderBytes, m.payload.data() + m.off, take);
      src = wbuf_.data();
      m.off += take;
      if (m.off == total) best->second.q.pop_front();
      if (best->second.q.empty() && best->second.outstanding == 0) out_.erase(best);
    }
    lk.unlock();
  }
  ++frames_sent_;
  if (!src) {
    h.bytes = 0;
    wbuf_.resize(kHeaderBytes);
  }
  h.epoch = conn_.epoch;
  h.seq = send_seq_++;
  encode(h, wbuf_.data());
  woff_ = 0;
  return true;
}

void Link::handle_frame(const Header& h, const uint8_t* payload) {
  switch (h.kind) {
    case Kind::Ping: {
      Header pong;
      pong.kind = Kind::Pong;
      pong.step = h.step;
      ctrl_.push_back(pong);
      return;
    }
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
    default:
      break;
  }
  std::lock_guard lk(mu_);
  uint64_t& held = held_[h.session];
  held += h.bytes;
  if (held > cfg_.window) {
    drop_locked(Code::kProtocol, "the peer overran session " + std::to_string(h.session) + "'s window");
    return;
  }
  auto it = assembling_.find(h.session);
  if (it == assembling_.end()) {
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
  m.h.flags = h.flags;
  Event e;
  e.type = Event::Type::kMessage;
  e.epoch = conn_.epoch;
  e.msg = std::move(m);
  assembling_.erase(it);
  events_.push_back(std::move(e));
  if (event_signal_) event_signal_->notify();
  cv_.notify_all();
}

void Link::io_loop() {
  net::block_sigpipe();
  constexpr size_t kReadChunk = 256u << 10;
  for (;;) {
    {
      std::unique_lock lk(mu_);
      if (stopping_) break;
      if (incoming_) {
        // The listener's peer came back on a new connection: the old one is dead even if no error showed yet.
        if (conn_.fd != net::invalid) drop_locked(Code::kPeerLost, "replaced by a new connection from the peer");
        adopt_locked(std::move(*incoming_));
        incoming_.reset();
        continue;
      }
    }
    if (conn_.fd == net::invalid) {
      net::Poll p{wake_.reader(), POLLIN, 0};
      net::poll(&p, 1, 200);
      wake_.drain();
      continue;
    }
    bool want_out = false;
    // Read what is there, then write: each side is capped per turn (4 MiB, 0.04 s at 1 GB/s) so a steady stream one
    // way never starves the PONGs and credits the other way.
    constexpr size_t kTurnBytes = 4u << 20;
    size_t turn = 0;
    while (conn_.fd != net::invalid && turn < kTurnBytes) {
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
      while (conn_.fd != net::invalid && rbuf_.size() - roff_ >= kHeaderBytes) {
        Header h;
        if (!decode(rbuf_.data() + roff_, &h)) {
          drop(Code::kProtocol, "bad magic");
          break;
        }
        if (h.bytes > cfg_.fragment_bytes) {
          drop(Code::kProtocol, "frame of " + std::to_string(h.bytes) + " bytes");
          break;
        }
        if (rbuf_.size() - roff_ < kHeaderBytes + h.bytes) break;
        std::string bad = checker_->check(h);
        if (!bad.empty()) {
          drop(Code::kProtocol, "protocol error: " + bad);
          break;
        }
        ++frames_received_;
        handle_frame(h, rbuf_.data() + roff_ + kHeaderBytes);
        if (conn_.fd == net::invalid) break;
        roff_ += kHeaderBytes + h.bytes;
      }
    }
    // A turn that stopped at the cap leaves work poll() cannot see (bytes TLS already decrypted, or a write the
    // socket would take): the next turn starts at once.
    bool capped = turn >= kTurnBytes;
    turn = 0;
    while (conn_.fd != net::invalid && turn < kTurnBytes) {
      if (woff_ == wbuf_.size()) {
        wbuf_.clear();
        woff_ = 0;
        if (!fill_write_buffer()) break;
      }
      int n = SSL_write(conn_.ssl, wbuf_.data() + woff_, int(wbuf_.size() - woff_));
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
    capped = capped || turn >= kTurnBytes;
    if (conn_.fd == net::invalid) continue;
    auto now = Clock::now();
    if (now - last_rx_ > cfg_.dead_after) {
      drop(Code::kPeerLost, "nothing received for " + std::to_string(cfg_.dead_after.count()) + " ms");
      continue;
    }
    if (now >= next_ping_) {
      Header ping;
      ping.kind = Kind::Ping;
      ping.step = now_ns();
      ctrl_.push_back(ping);
      next_ping_ = now + cfg_.ping_every;
      continue;
    }
    auto until = std::min(next_ping_, last_rx_ + cfg_.dead_after);
    int timeout = capped ? 0 : int(std::chrono::duration_cast<Ms>(until - now).count()) + 1;
    net::Poll fds[2] = {{conn_.fd, short(POLLIN | (want_out ? POLLOUT : 0)), 0}, {wake_.reader(), POLLIN, 0}};
    net::poll(fds, 2, timeout);
    if (fds[1].revents) {
      wake_.drain();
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
