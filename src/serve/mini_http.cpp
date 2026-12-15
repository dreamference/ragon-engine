// mini_http: the built-in HTTP/1.1 front behind serve/mini_http.hpp (its header states the contract).
#include "serve/mini_http.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static const sock_t kNoSocket = INVALID_SOCKET;
static void close_socket(sock_t s) { closesocket(s); }
static void shutdown_socket(sock_t s) { ::shutdown(s, SD_BOTH); }
static int poll_one(sock_t s, int timeout_ms) {
  WSAPOLLFD p{};
  p.fd = s;
  p.events = POLLRDNORM;
  return WSAPoll(&p, 1, timeout_ms);
}
static const int kSendFlags = 0;
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static const sock_t kNoSocket = -1;
static void close_socket(sock_t s) { ::close(s); }
static void shutdown_socket(sock_t s) { ::shutdown(s, SHUT_RDWR); }
static int poll_one(sock_t s, int timeout_ms) {
  pollfd p{};
  p.fd = s;
  p.events = POLLIN;
  return ::poll(&p, 1, timeout_ms);
}
#ifdef MSG_NOSIGNAL
static const int kSendFlags = MSG_NOSIGNAL;
#else
static const int kSendFlags = 0;  // SIGPIPE is ignored (HTTPServer's constructor)
#endif
#endif

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace folly {

void EventBase::runInEventBaseThread(std::function<void()> fn) {
  {
    std::lock_guard<std::mutex> l(mu_);
    tasks_.push_back(std::move(fn));
  }
  cv_.notify_one();
}

bool EventBase::tryRunAfterDelay(std::function<void()> fn, uint32_t ms) {
  {
    std::lock_guard<std::mutex> l(mu_);
    timers_.emplace(std::chrono::steady_clock::now() + std::chrono::milliseconds(ms), std::move(fn));
  }
  cv_.notify_one();
  return true;
}

bool EventBase::run_one(std::chrono::milliseconds wait) {
  std::function<void()> fn;
  {
    std::unique_lock<std::mutex> l(mu_);
    const auto until = std::chrono::steady_clock::now() + wait;
    for (;;) {
      if (!tasks_.empty()) {
        fn = std::move(tasks_.front());
        tasks_.pop_front();
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      if (!timers_.empty() && timers_.begin()->first <= now) {
        fn = std::move(timers_.begin()->second);
        timers_.erase(timers_.begin());
        break;
      }
      if (now >= until) return false;
      auto next = until;
      if (!timers_.empty()) next = std::min(next, timers_.begin()->first);
      cv_.wait_until(l, next);
    }
  }
  fn();
  return true;
}

void EventBase::clear() {
  std::deque<std::function<void()>> tasks;
  std::multimap<std::chrono::steady_clock::time_point, std::function<void()>> timers;
  {
    std::lock_guard<std::mutex> l(mu_);
    tasks.swap(tasks_);
    timers.swap(timers_);
  }
  // The closures (and what they hold) are released here, outside the lock.
}

namespace {
thread_local EventBase* t_evb = nullptr;
std::mutex g_pool_mu;
std::vector<EventBase*> g_pool;  // free event bases; never freed (posts may still arrive for them)

EventBase* acquire_evb() {
  EventBase* e = nullptr;
  {
    std::lock_guard<std::mutex> l(g_pool_mu);
    if (!g_pool.empty()) {
      e = g_pool.back();
      g_pool.pop_back();
    }
  }
  if (!e) e = new EventBase();
  e->clear();
  return e;
}

void release_evb(EventBase* e) {
  e->clear();
  std::lock_guard<std::mutex> l(g_pool_mu);
  g_pool.push_back(e);
}
}  // namespace

EventBaseManager* EventBaseManager::get() {
  static EventBaseManager m;
  return &m;
}

EventBase* EventBaseManager::getEventBase() { return t_evb; }

}  // namespace folly

namespace proxygen {

namespace {
bool iequals(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
  return true;
}

std::string trim(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
  return s.substr(b, e - b);
}

std::atomic<bool> g_signalled{false};
void on_shutdown_signal(int) { g_signalled.store(true); }

constexpr size_t kMaxHead = 1u << 20;     // request line and headers
constexpr size_t kMaxBody = 256u << 20;   // main.cpp refuses above 64 MiB itself (413); beyond this: close
constexpr int kDisconnectCheckMs = 100;  // how often an open response looks for a peer that closed
}  // namespace

void HTTPHeaders::add(const std::string& name, const std::string& value) { h_.emplace_back(name, value); }

std::string HTTPHeaders::getSingleOrEmpty(const std::string& name) const {
  for (const auto& [k, v] : h_)
    if (iequals(k, name)) return v;
  return "";
}

// One accepted socket, driven by its own thread.
class Connection {
 public:
  explicit Connection(sock_t s) : s_(s) {}
  ~Connection() { close_socket(s_); }

  bool send_all(const char* p, size_t n) {
    while (n > 0) {
      const int chunk = static_cast<int>(std::min<size_t>(n, 1u << 20));
      const auto w = ::send(s_, p, chunk, kSendFlags);
      if (w <= 0) return false;
      p += w;
      n -= static_cast<size_t>(w);
    }
    return true;
  }

  // Reads more bytes into the buffer, waiting up to timeout_ms. False on timeout, error or the peer's close.
  bool fill(int timeout_ms) {
    const int r = poll_one(s_, timeout_ms);
    if (r <= 0) return false;
    char buf[65536];
    const auto n = ::recv(s_, buf, sizeof buf, 0);
    if (n <= 0) return false;
    in_.append(buf, static_cast<size_t>(n));
    return true;
  }

  // Whether the peer has closed (or the socket failed): readable with nothing to read. Bytes already sent (a next
  // request) are left in place.
  bool peer_closed() {
    if (poll_one(s_, 0) <= 0) return false;
    char c;
    const auto n = ::recv(s_, &c, 1, MSG_PEEK);
    return n <= 0;
  }

  std::string in_;  // bytes read and not yet consumed

 private:
  sock_t s_;
};

bool ResponseHandler::send_raw(const std::string& bytes) {
  if (failed_) return false;
  if (!conn_->send_all(bytes.data(), bytes.size())) failed_ = true;
  return !failed_;
}

void ResponseHandler::write(int status, const std::string& reason,
                            const std::vector<std::pair<std::string, std::string>>& headers, bool has_status,
                            const std::string& body, bool eom) {
  if (eom_ || failed_) return;
  std::string out;
  if (!headers_sent_) {
    if (!has_status) {
      status = 200;
    }
    out = std::string(http10_ ? "HTTP/1.0 " : "HTTP/1.1 ") + std::to_string(status) + " " +
          (has_status ? reason : std::string("OK")) + "\r\n";
    for (const auto& [k, v] : headers) out += k + ": " + v + "\r\n";
    if (eom) {
      out += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    } else if (!http10_) {
      chunked_ = true;
      out += "Transfer-Encoding: chunked\r\n";
    } else {
      close_ = true;  // HTTP/1.0 stream: the close ends it
    }
    if (close_ || http10_) out += "Connection: close\r\n";
    out += "\r\n";
    headers_sent_ = true;
    if (eom) {
      out += body;
      eom_ = true;
      send_raw(out);
      return;
    }
  }
  if (!body.empty()) {
    if (chunked_) {
      char len[32];
      std::snprintf(len, sizeof len, "%zx\r\n", body.size());
      out += len;
      out += body;
      out += "\r\n";
    } else {
      out += body;
    }
  }
  if (eom) {
    if (chunked_) out += "0\r\n\r\n";
    eom_ = true;
  }
  if (!out.empty()) send_raw(out);
}

namespace {

enum class ReadResult { kRequest, kClosed, kBad };

// Reads one request's head off the connection. HTTP/1.1; its body follows (read_body).
ReadResult read_head(Connection& c, HTTPMessage& msg, bool& keep_alive, int idle_ms) {
  size_t end;
  while ((end = c.in_.find("\r\n\r\n")) == std::string::npos) {
    if (c.in_.size() > kMaxHead) return ReadResult::kBad;
    if (!c.fill(idle_ms)) return ReadResult::kClosed;
  }
  const std::string head = c.in_.substr(0, end);
  c.in_.erase(0, end + 4);
  size_t line_end = head.find("\r\n");
  const std::string line = head.substr(0, line_end);
  const size_t sp1 = line.find(' '), sp2 = line.rfind(' ');
  if (sp1 == std::string::npos || sp2 == sp1) return ReadResult::kBad;
  msg.method_ = line.substr(0, sp1);
  const std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::string version = line.substr(sp2 + 1);
  msg.http10_ = version == "HTTP/1.0";
  const size_t q = target.find('?');
  msg.path_ = target.substr(0, q);
  msg.query_ = q == std::string::npos ? "" : target.substr(q + 1);
  size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
  while (pos < head.size()) {
    size_t e = head.find("\r\n", pos);
    if (e == std::string::npos) e = head.size();
    const std::string h = head.substr(pos, e - pos);
    const size_t colon = h.find(':');
    if (colon != std::string::npos) msg.headers_.add(trim(h.substr(0, colon)), trim(h.substr(colon + 1)));
    pos = e + 2;
  }
  const std::string conn = msg.headers_.getSingleOrEmpty("Connection");
  keep_alive = msg.http10_ ? iequals(conn, "keep-alive") : !iequals(conn, "close");
  return ReadResult::kRequest;
}

// Reads the body of the request whose head is msg: Content-Length or chunked, none without either.
ReadResult read_body(Connection& c, const HTTPMessage& msg, std::string& body, int idle_ms) {
  body.clear();
  const std::string te = msg.headers_.getSingleOrEmpty("Transfer-Encoding");
  const std::string cl = msg.headers_.getSingleOrEmpty("Content-Length");
  const bool chunked = !te.empty() && te.find("chunked") != std::string::npos;
  if (!chunked && cl.empty()) return ReadResult::kRequest;
  if (iequals(msg.headers_.getSingleOrEmpty("Expect"), "100-continue")) {
    const std::string cont = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!c.send_all(cont.data(), cont.size())) return ReadResult::kClosed;
  }
  if (!chunked) {
    size_t n = 0;
    try {
      n = static_cast<size_t>(std::stoull(cl));
    } catch (const std::exception&) {
      return ReadResult::kBad;
    }
    if (n > kMaxBody) return ReadResult::kBad;
    while (c.in_.size() < n)
      if (!c.fill(idle_ms)) return ReadResult::kClosed;
    body = c.in_.substr(0, n);
    c.in_.erase(0, n);
    return ReadResult::kRequest;
  }
  for (;;) {  // chunked: size line, data, CRLF ... 0, trailers, CRLF
    size_t le;
    while ((le = c.in_.find("\r\n")) == std::string::npos)
      if (!c.fill(idle_ms)) return ReadResult::kClosed;
    size_t n = 0;
    try {
      n = static_cast<size_t>(std::stoull(c.in_.substr(0, le), nullptr, 16));
    } catch (const std::exception&) {
      return ReadResult::kBad;
    }
    c.in_.erase(0, le + 2);
    if (n == 0) {
      size_t te_end;
      while ((te_end = c.in_.find("\r\n")) == std::string::npos)
        if (!c.fill(idle_ms)) return ReadResult::kClosed;
      while (te_end != 0) {  // skip trailer lines up to the empty one
        c.in_.erase(0, te_end + 2);
        while ((te_end = c.in_.find("\r\n")) == std::string::npos)
          if (!c.fill(idle_ms)) return ReadResult::kClosed;
      }
      c.in_.erase(0, 2);
      return ReadResult::kRequest;
    }
    if (body.size() + n > kMaxBody) return ReadResult::kBad;
    while (c.in_.size() < n + 2)
      if (!c.fill(idle_ms)) return ReadResult::kClosed;
    body.append(c.in_, 0, n);
    c.in_.erase(0, n + 2);
  }
}

// Removes a served connection from the server's live list when its thread ends; declared after the Connection, so it
// runs before the socket is closed (start()'s shutdown never reaches a closed or reused socket).
struct LiveEntry {
  std::mutex& mu;
  std::vector<intptr_t>& live;
  sock_t s;
  ~LiveEntry() {
    std::lock_guard<std::mutex> l(mu);
    live.erase(std::find(live.begin(), live.end(), static_cast<intptr_t>(s)));
  }
};

void serve_connection(sock_t s, RequestHandlerFactory* factory, int idle_ms, std::mutex* live_mu,
                      std::vector<intptr_t>* live, const std::atomic<bool>* closing) {
  Connection c(s);
  LiveEntry entry{*live_mu, *live, s};
  folly::EventBase* evb = folly::acquire_evb();
  folly::t_evb = evb;
  while (!closing->load()) {
    HTTPMessage msg;
    bool keep_alive = true;
    const std::string bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    const ReadResult rr = read_head(c, msg, keep_alive, idle_ms);
    if (rr == ReadResult::kBad) {
      c.send_all(bad.data(), bad.size());
      break;
    }
    if (rr != ReadResult::kRequest) break;
    ResponseHandler resp(&c, msg.http10_);
    if (!keep_alive) resp.set_close(true);
    RequestHandler* h = factory->onRequest(nullptr, &msg);
    if (!h) break;
    h->setResponseHandler(&resp);
    // As proxygen: the handler has the request from its head on, while its body is still arriving; a body that
    // cannot be read ends it with onError.
    h->onRequest(std::make_unique<HTTPMessage>(msg));
    std::string body;
    const ReadResult rb = read_body(c, msg, body, idle_ms);
    if (rb != ReadResult::kRequest) {
      // The 400 is written before the terminal callback, so the request stays open until its answer is out.
      if (rb == ReadResult::kBad) c.send_all(bad.data(), bad.size());
      h->onError(rb == ReadResult::kBad ? kErrorRead : kErrorEOF);
      break;
    }
    if (!body.empty()) h->onBody(std::make_unique<folly::IOBuf>(std::move(body)));
    h->onEOM();
    // The response is open until its EOM is written, the client goes or the server shuts down; closures run one at a
    // time meanwhile. Shutdown is checked on its own: the socket's shutdown fails only writes, and a response whose
    // producer is quiet writes nothing, while peer_closed() sees the next request's bytes still queued after it.
    auto last_check = std::chrono::steady_clock::now();
    bool ok = true;
    for (;;) {
      if (resp.eom_sent() && !resp.failed()) {
        h->requestComplete();
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      if (resp.failed() || closing->load() ||
          (now - last_check >= std::chrono::milliseconds(kDisconnectCheckMs) &&
           (last_check = now, c.peer_closed()))) {
        h->onError(resp.failed() ? kErrorWrite : kErrorEOF);
        ok = false;
        break;
      }
      evb->run_one(std::chrono::milliseconds(kDisconnectCheckMs));
    }
    if (!ok || resp.wants_close()) break;
  }
  folly::t_evb = nullptr;
  folly::release_evb(evb);
}

}  // namespace

HTTPServer::HTTPServer(HTTPServerOptions options) : options_(std::move(options)) {
#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
#else
  std::signal(SIGPIPE, SIG_IGN);
#endif
}

HTTPServer::~HTTPServer() {
  for (intptr_t l : listeners_) close_socket(static_cast<sock_t>(l));
}

void HTTPServer::bind(std::vector<IPConfig>& addresses) {
  for (const auto& a : addresses) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port = std::to_string(a.address.port());
    const char* host = a.address.host().empty() ? nullptr : a.address.host().c_str();
    if (getaddrinfo(host, port.c_str(), &hints, &res) != 0 || !res)
      throw std::runtime_error("cannot resolve " + a.address.host() + ":" + port);
    sock_t s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == kNoSocket) {
      freeaddrinfo(res);
      throw std::runtime_error("socket() failed");
    }
    int one = 1;
#ifdef _WIN32
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof one);
#else
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
    if (::bind(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0 || ::listen(s, 128) != 0) {
      freeaddrinfo(res);
      close_socket(s);
      throw std::runtime_error("cannot bind " + a.address.host() + ":" + port);
    }
    freeaddrinfo(res);
    sockaddr_storage ss{};
    socklen_t len = sizeof ss;
    if (getsockname(s, reinterpret_cast<sockaddr*>(&ss), &len) == 0) {
      if (ss.ss_family == AF_INET) port_ = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
      if (ss.ss_family == AF_INET6) port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
    }
    listeners_.push_back(static_cast<intptr_t>(s));
  }
}

void HTTPServer::start() {
  for (int sig : options_.shutdownOn) std::signal(sig, on_shutdown_signal);
  RequestHandlerFactory* factory = options_.handlerFactories.empty() ? nullptr : options_.handlerFactories.front().get();
  if (!factory) throw std::runtime_error("no handler factory");
  for (auto& f : options_.handlerFactories) f->onServerStart(nullptr);
  const int idle_ms = static_cast<int>(std::max<long long>(1000, options_.idleTimeout.count()));
  // Every connection thread is joined: the finished ones at each turn of the accept loop, the rest at shutdown.
  struct Worker {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::vector<Worker> workers;
  const auto join = [&workers](bool all) {
    for (auto it = workers.begin(); it != workers.end();) {
      if (!all && !it->done->load()) {
        ++it;
        continue;
      }
      it->thread.join();
      it = workers.erase(it);
    }
  };
  while (!stop_.load() && !g_signalled.load()) {
    join(false);
    for (intptr_t l : listeners_) {
      const sock_t ls = static_cast<sock_t>(l);
      if (poll_one(ls, listeners_.size() == 1 ? 250 : 50) <= 0) continue;
      sock_t s = ::accept(ls, nullptr, nullptr);
      if (s == kNoSocket) continue;
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
      {
        std::lock_guard<std::mutex> g(live_mu_);
        live_.push_back(static_cast<intptr_t>(s));
      }
      auto done = std::make_shared<std::atomic<bool>>(false);
      workers.push_back({std::thread([this, s, factory, idle_ms, done] {
                           serve_connection(s, factory, idle_ms, &live_mu_, &live_, &closing_);
                           done->store(true);
                         }),
                         done});
    }
  }
  // Shutdown: every open connection's reads and writes fail at once (an idle keep-alive, an upload, a streamed
  // response), an open response ends at its next check (closing_), its handler gets its terminal callback, and its
  // thread ends; join all of them.
  closing_.store(true);
  {
    std::lock_guard<std::mutex> g(live_mu_);
    for (intptr_t c : live_) shutdown_socket(static_cast<sock_t>(c));
  }
  join(true);
  for (auto& f : options_.handlerFactories) f->onServerStop();
}

void HTTPServer::stop() { stop_.store(true); }

}  // namespace proxygen
