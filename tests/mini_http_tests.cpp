// mini_http_tests: the built-in HTTP front (serve/mini_http.hpp) without a model. A toy handler with ragon-serve's
// shapes: a Content-Length answer, a stream written from another thread through the event base, keep-alive reuse,
// a chunked request body with Expect: 100-continue, and a client that goes away while its response is open
// (onError, never requestComplete).
#include "serve/serve_held.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static void close_sock(sock_t s) { ::close(s); }
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>

using proxygen::ResponseBuilder;

static std::atomic<int> g_fail_nth{0};  // the n-th allocation from now on fails, on any thread, once
void* operator new(std::size_t n) {
  if (g_fail_nth > 0 && --g_fail_nth == 0) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

// What became of each request, by its name (its X-Probe): one that ends late is not taken for another one's end.
struct Request {
  int opened = 0, completed = 0, errors = 0;
  int turns = 0;  // g_turns at its onError
};
std::mutex g_mu;
std::map<std::string, Request> g_requests;
std::atomic<int> g_turns{0};  // of 50 ms, counted by Turns
Request request(const std::string& name) {
  std::lock_guard<std::mutex> l(g_mu);
  return g_requests[name];
}
void count(const std::string& name, int Request::*what) {
  std::lock_guard<std::mutex> l(g_mu);
  ++(g_requests[name].*what);
}

class Toy : public proxygen::RequestHandler {
 public:
  void onRequest(std::unique_ptr<proxygen::HTTPMessage> m) noexcept override {
    path_ = m->getPath();
    method_ = m->getMethodString();
    probe_ = m->getHeaders().getSingleOrEmpty("x-probe");
    evb_ = folly::EventBaseManager::get()->getEventBase();
  }
  void onBody(std::unique_ptr<folly::IOBuf> b) noexcept override { body_.append(std::move(b)); }
  void onEOM() noexcept override {
    count(probe_, &Request::opened);
    if (path_ == "/hello") {
      ResponseBuilder(downstream_).status(200, "OK").header("Content-Type", "text/plain").body("hi " + probe_).sendWithEOM();
    } else if (path_ == "/echo") {
      std::string text;
      if (auto buf = body_.move()) text = buf->moveToFbString().toStdString();
      ResponseBuilder(downstream_).status(200, "OK").body(method_ + ":" + text).sendWithEOM();
    } else if (path_ == "/stream" || path_ == "/hold") {
      ResponseBuilder(downstream_).status(200, "OK").header("Content-Type", "text/event-stream").send();
      auto alive = alive_;
      const bool hold = path_ == "/hold";
      folly::EventBase* evb = evb_;
      proxygen::ResponseHandler** d = &live_;
      live_ = downstream_;
      std::thread([evb, alive, hold, d] {  // the "engine thread": posts its writes
        for (int i = 0; i < (hold ? 40 : 5); ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(hold ? 50 : 5));
          evb->runInEventBaseThread([alive, i, d] {
            if (!alive->load()) return;  // a closure after the handler is gone does nothing
            ResponseBuilder(*d).body("data: " + std::to_string(i) + "\n\n").send();
          });
        }
        if (!hold)
          evb->runInEventBaseThread([alive, d] {
            if (alive->load()) ResponseBuilder(*d).body("data: [DONE]\n\n").sendWithEOM();
          });
      }).detach();
    } else if (path_ == "/silent") {
      // writes nothing, as a request in a long prefill
    } else {
      ResponseBuilder(downstream_).status(404, "Not Found").body("no").sendWithEOM();
    }
  }
  void onUpgrade(proxygen::UpgradeProtocol) noexcept override {}
  void requestComplete() noexcept override {
    // As on a busy machine: the client has its answer and is two requests further before this thread runs again.
    while (probe_ == "late" && !request("hold").opened) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    count(probe_, &Request::completed);
    alive_->store(false);
    delete this;
  }
  void onError(proxygen::ProxygenError) noexcept override {
    {
      std::lock_guard<std::mutex> l(g_mu);
      g_requests[probe_].turns = g_turns;
    }
    count(probe_, &Request::errors);
    alive_->store(false);
    delete this;
  }

 private:
  std::string path_, method_, probe_;
  folly::IOBufQueue body_{folly::IOBufQueue::cacheChainLength()};
  folly::EventBase* evb_ = nullptr;
  std::shared_ptr<std::atomic<bool>> alive_ = std::make_shared<std::atomic<bool>>(true);
  proxygen::ResponseHandler* live_ = nullptr;
};

class ToyFactory : public proxygen::RequestHandlerFactory {
 public:
  void onServerStart(folly::EventBase*) noexcept override {}
  void onServerStop() noexcept override {}
  proxygen::RequestHandler* onRequest(proxygen::RequestHandler*, proxygen::HTTPMessage*) noexcept override {
    return new Toy();
  }
};

sock_t dial(uint16_t port) {
  sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    std::printf("FAIL connect\n");
    std::exit(1);
  }
  return s;
}

void put(sock_t s, const std::string& b) { ::send(s, b.data(), static_cast<int>(b.size()), 0); }

// Reads until `until` appears in what was read (or the peer closes).
std::string get_until(sock_t s, const std::string& until, std::string& buf) {
  for (;;) {
    const size_t p = buf.find(until);
    if (p != std::string::npos) {
      std::string out = buf.substr(0, p + until.size());
      buf.erase(0, p + until.size());
      return out;
    }
    char tmp[4096];
    const auto n = ::recv(s, tmp, sizeof tmp, 0);
    if (n <= 0) {
      std::string out;
      out.swap(buf);
      return out;
    }
    buf.append(tmp, static_cast<size_t>(n));
  }
}

int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

// Waits for what the server does by itself, however late a busy machine lets it. The limit only names a server that
// never does it.
constexpr std::chrono::seconds kNever{60};
template <class Predicate>
bool eventually(Predicate done) {
  const auto until = std::chrono::steady_clock::now() + kNever;
  while (!done()) {
    if (std::chrono::steady_clock::now() >= until) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}
bool completes(const std::string& name) {
  return eventually([&] { return request(name).completed == 1; }) && request(name).errors == 0;
}
bool fails(const std::string& name) {
  return eventually([&] { return request(name).errors == 1; }) && request(name).completed == 0;
}
// Counts the turns of 50 ms of a thread of its own in g_turns, after `first`: a clock that a busy machine holds up as
// well as the server.
class Turns {
 public:
  explicit Turns(std::function<void()> first = [] {}) {
    g_turns = 0;
    thread_ = std::thread([this, first = std::move(first)] {
      for (first(); !over_; ++g_turns) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    });
  }
  ~Turns() {
    over_ = true;
    thread_.join();
  }

 private:
  std::atomic<bool> over_{false};
  std::thread thread_;
};
// The client of the request goes away. The thread that closes the socket counts, and the server notes the count in
// onError, so a delay of the test's main thread changes nothing.
int turns_to_error(const std::string& name, sock_t s, bool* failed) {
  {
    const Turns clock([s] { close_sock(s); });
    *failed = fails(name);
  }
  const int turns = request(name).turns;
  std::printf("     disconnect seen after %d turns of 50 ms\n", turns);
  return turns;
}

// A start on a held port, with each of its allocations failing in turn: the caller gets the error, whichever thread it
// comes from, and the socket is closed. The last start fails in `serving` itself, when nothing is left to fail before.
void test_failed_starts() {
  using ragon::link::HeldPort;
  const auto lowest_free = [] {  // of the descriptors: one more that stays open moves it
    const auto s = ::socket(AF_INET, SOCK_STREAM, 0);
    close_sock(s);
    return s;
  };
  bool served = false, closed = true, told = true;
  int n = 0;
  while (!served && ++n < 1000) {
    [[maybe_unused]] const auto before = lowest_free();
    std::string why;
    {
      HeldPort held("127.0.0.1", 0, "--port", ragon::link::Addresses::first);
      proxygen::HTTPServerOptions options;
      options.handlerFactories = proxygen::RequestHandlerChain().addThen<ToyFactory>().build();
      g_fail_nth = n;
      try {
        ragon::serve::serve_held(held, "127.0.0.1", std::move(options), [&] {
          g_fail_nth = 0;
          served = true;
          throw std::runtime_error("served");
        });
      } catch (const std::exception& e) {
        g_fail_nth = 0;
        why = e.what();
      }
    }
    told = told && !why.empty();
#ifndef _WIN32  // where a closed socket's number is not the next one's
    closed = closed && lowest_free() == before;
#endif
  }
  std::printf("     %d starts, each failing at another allocation\n", n - 1);
  check(served && n > 3, "every allocation of a start has failed once");
  check(told, "a start that fails throws to its caller");
  check(closed, "a start that fails leaves no socket open");
}

}  // namespace

int main() {
  test_failed_starts();
  proxygen::HTTPServerOptions options;
  options.shutdownOn = {};
  options.handlerFactories = proxygen::RequestHandlerChain().addThen<ToyFactory>().build();
  std::vector<proxygen::HTTPServer::IPConfig> ips = {
      {folly::SocketAddress("127.0.0.1", 0, true), proxygen::HTTPServer::Protocol::HTTP}};
  proxygen::HTTPServer server(std::move(options));
  server.bind(ips);
  const uint16_t port = server.port();
  std::thread t([&] { server.start(); });

  {  // Content-Length answer, then a second request on the same connection (keep-alive)
    sock_t s = dial(port);
    std::string buf;
    put(s, "GET /hello?x=1 HTTP/1.1\r\nHost: a\r\nX-Probe: one\r\n\r\n");
    std::string r = get_until(s, "hi one", buf);
    check(r.find("HTTP/1.1 200 OK\r\n") == 0 && r.find("Content-Length: 6\r\n") != std::string::npos,
          "content-length response, path without query, header case-insensitive");
    put(s, "GET /hello HTTP/1.1\r\nHost: a\r\nx-probe: two\r\n\r\n");
    r = get_until(s, "hi two", buf);
    check(r.find("HTTP/1.1 200 OK") == 0, "second request on a kept-alive connection");
    close_sock(s);
    check(completes("one") && completes("two"), "requestComplete after each EOM");
  }
  {  // a stream written from another thread: chunked, in order, ended by the zero chunk
    sock_t s = dial(port);
    std::string buf;
    put(s, "GET /stream HTTP/1.1\r\nHost: a\r\nX-Probe: stream\r\n\r\n");
    const std::string r = get_until(s, "0\r\n\r\n", buf);
    bool order = r.find("Transfer-Encoding: chunked") != std::string::npos;
    size_t at = 0;
    for (int i = 0; i < 5 && order; ++i) {
      const size_t p = r.find("data: " + std::to_string(i) + "\n\n", at);
      order = p != std::string::npos;
      at = p;
    }
    check(order && r.find("data: [DONE]") != std::string::npos, "chunked stream from the engine thread, in order");
    close_sock(s);
    check(completes("stream"), "stream completes");
  }
  {  // chunked request body behind Expect: 100-continue; its requestComplete comes while /hold is open
    sock_t s = dial(port);
    std::string buf;
    put(s,
        "POST /echo HTTP/1.1\r\nHost: a\r\nX-Probe: late\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n");
    const std::string cont = get_until(s, "\r\n\r\n", buf);
    check(cont.find("100 Continue") != std::string::npos, "100 Continue");
    put(s, "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
    const std::string r = get_until(s, "POST:hello world", buf);
    check(r.find("Content-Length: 16") != std::string::npos, "chunked request body");
    close_sock(s);
  }
  {  // Content-Length body, Connection: close
    sock_t s = dial(port);
    std::string buf;
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nX-Probe: close\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd");
    const std::string r = get_until(s, "\x01never", buf);  // until the server closes
    check(r.find("POST:abcd") != std::string::npos && r.find("Connection: close") != std::string::npos,
          "content-length body, connection closed after the response");
    close_sock(s);
  }
  {  // the client goes away while its response is open: onError, not requestComplete
    sock_t s = dial(port);
    std::string buf;
    put(s, "GET /hold HTTP/1.1\r\nHost: a\r\nX-Probe: hold\r\n\r\n");
    get_until(s, "data: 0", buf);
    bool failed = false;
    const int turns = turns_to_error("hold", s, &failed);
    check(failed, "disconnect during a stream calls onError once");
    check(turns < 20, "disconnect during a stream seen within 20 turns");
  }
  {  // a disconnect while nothing is written (a long prefill)
    sock_t s = dial(port);
    put(s, "GET /silent HTTP/1.1\r\nHost: a\r\nX-Probe: silent\r\n\r\n");
    check(eventually([] { return request("silent").opened == 1; }), "a request that is answered later is open");
    bool failed = false;
    const int turns = turns_to_error("silent", s, &failed);
    check(failed, "disconnect before the first event calls onError");
    check(turns < 40, "disconnect before the first event seen within 40 turns");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(2500));  // the hold threads' late posts land on pooled bases
  {  // a stop with clients connected: an open response ends with onError before start() returns, an idle connection is let go
    sock_t open = dial(port), idle = dial(port);
    std::string buf;
    put(open, "GET /silent HTTP/1.1\r\nHost: a\r\nX-Probe: open\r\n\r\n");
    put(idle, "GET /hello HTTP/1.1\r\nHost: a\r\nX-Probe: idle\r\n\r\n");
    get_until(idle, "hi idle", buf);
    check(completes("idle") && eventually([] { return request("open").opened == 1; }),
          "one response is open and one connection idle before the stop");
    // Neither client reads, writes or goes until the server has returned, and the server gives an idle one 30 minutes:
    // a stop that waits for them does not end, and one that gives them a time first is seen by the turns.
    std::atomic<bool> stopped{false};
    std::thread watch([&] {
      if (eventually([&] { return stopped.load(); })) return;
      std::printf("FAIL a stop does not wait for the clients: it has not ended\n");
      std::fflush(stdout);
      std::_Exit(1);
    });
    int turns = 0;
    {
      const Turns clock;
      server.stop();
      t.join();
      turns = g_turns;
    }
    const Request at_return = request("open");
    stopped = true;
    watch.join();
    check(at_return.errors == 1 && at_return.completed == 0, "a stop ends the open response once, before it returns");
    std::printf("     stopped after %d turns of 50 ms\n", turns);
    check(turns < 20, "a stop does not wait for the clients: under 20 turns");
    close_sock(open);
    close_sock(idle);
    check(completes("late") && completes("close"), "the chunked request and the one that closes complete once each");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
