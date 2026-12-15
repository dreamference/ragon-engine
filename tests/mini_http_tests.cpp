// mini_http_tests: the built-in HTTP front (serve/mini_http.hpp) without a model. A toy handler with ragon-serve's
// shapes: a Content-Length answer, a stream written from another thread through the event base, keep-alive reuse,
// a chunked request body with Expect: 100-continue, and a client that goes away while its response is open
// (onError, never requestComplete).
#include "serve/mini_http.hpp"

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
#ifdef __linux__
#include <dirent.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

using proxygen::ResponseBuilder;

namespace {

std::atomic<int> g_completed{0}, g_errors{0}, g_started{0};
// /order: the client sets g_got_400 once it has read its 400; the handler's onError records whether it had by then.
std::atomic<bool> g_got_400{false};
std::atomic<int> g_order{0};  // 1: onError came after the 400 was out, 2: before

class Toy : public proxygen::RequestHandler {
 public:
  void onRequest(std::unique_ptr<proxygen::HTTPMessage> m) noexcept override {
    path_ = m->getPath();
    method_ = m->getMethodString();
    probe_ = m->getHeaders().getSingleOrEmpty("x-probe");
    evb_ = folly::EventBaseManager::get()->getEventBase();
    g_started++;
  }
  void onBody(std::unique_ptr<folly::IOBuf> b) noexcept override { body_.append(std::move(b)); }
  void onEOM() noexcept override {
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
    g_completed++;
    alive_->store(false);
    delete this;
  }
  void onError(proxygen::ProxygenError) noexcept override {
    if (path_ == "/order") {  // a terminal callback before the 400 is written would wait here in vain
      const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!g_got_400.load() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      g_order = g_got_400.load() ? 1 : 2;
    }
    g_errors++;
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

// The process's threads (Linux; -1 elsewhere): a server's connection threads must all be gone once start() returns.
int thread_count() {
#ifdef __linux__
  DIR* d = opendir("/proc/self/task");
  if (!d) return -1;
  int n = 0;
  while (dirent* e = readdir(d)) n += e->d_name[0] != '.';
  closedir(d);
  return n;
#else
  return -1;
#endif
}

bool wait_for(const std::atomic<int>& v, int want, int ms) {
  for (int i = 0; i < ms / 10; ++i) {
    if (v.load() >= want) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return v.load() >= want;
}

}  // namespace

int main() {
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
    check(wait_for(g_completed, 2, 2000), "requestComplete after each EOM");
  }
  {  // a stream written from another thread: chunked, in order, ended by the zero chunk
    sock_t s = dial(port);
    std::string buf;
    put(s, "GET /stream HTTP/1.1\r\nHost: a\r\n\r\n");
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
    check(wait_for(g_completed, 3, 2000), "stream completes");
  }
  {  // chunked request body behind Expect: 100-continue
    sock_t s = dial(port);
    std::string buf;
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n");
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
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd");
    const std::string r = get_until(s, "\x01never", buf);  // until the server closes
    check(r.find("POST:abcd") != std::string::npos && r.find("Connection: close") != std::string::npos,
          "content-length body, connection closed after the response");
    close_sock(s);
  }
  {  // a body still arriving: the handler has the request from its head on, then the body and the answer
    const int before = g_started.load();
    sock_t s = dial(port);
    std::string buf;
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\n\r\nab");
    check(wait_for(g_started, before + 1, 2000), "onRequest once the head is read, before the body is complete");
    put(s, "cd");
    const std::string r = get_until(s, "POST:abcd", buf);
    check(r.find("POST:abcd") != std::string::npos, "the body that arrived later is delivered whole");
    close_sock(s);
  }
  {  // the client goes away during its upload: onError, the handler is released
    const int before_err = g_errors.load(), before_start = g_started.load();
    sock_t s = dial(port);
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: 100\r\n\r\nabc");
    check(wait_for(g_started, before_start + 1, 2000), "the upload's request has started");
    close_sock(s);
    check(wait_for(g_errors, before_err + 1, 2000), "a client leaving during its upload calls onError");
  }
  {  // a malformed body: onError, then 400
    const int before_err = g_errors.load();
    sock_t s = dial(port);
    std::string buf;
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n");
    const std::string r = get_until(s, "\r\n\r\n", buf);
    check(r.find("400 Bad Request") != std::string::npos, "a malformed chunk answers 400");
    check(wait_for(g_errors, before_err + 1, 2000), "and calls onError");
    close_sock(s);
  }
  {  // a malformed body: the 400 is written first, then the terminal callback (the request is open until then)
    sock_t s = dial(port);
    std::string buf;
    put(s, "POST /order HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n");
    const std::string r = get_until(s, "\r\n\r\n", buf);
    g_got_400 = r.find("400 Bad Request") != std::string::npos;
    check(wait_for(g_order, 1, 3000) && g_order.load() == 1, "onError after the 400 was written, not before");
    close_sock(s);
  }
  {  // shutdown with an upload open: start() returns only after the handler's terminal callback
    proxygen::HTTPServerOptions o2;
    o2.shutdownOn = {};
    o2.handlerFactories = proxygen::RequestHandlerChain().addThen<ToyFactory>().build();
    proxygen::HTTPServer server2(std::move(o2));
    server2.bind(ips);
    std::thread t2([&] { server2.start(); });
    const int before_err = g_errors.load(), before_start = g_started.load();
    sock_t s = dial(server2.port());
    put(s, "POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: 100\r\n\r\nabc");
    check(wait_for(g_started, before_start + 1, 2000), "the upload's request has started");
    const auto t0 = std::chrono::steady_clock::now();
    server2.stop();
    t2.join();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(g_errors.load() == before_err + 1, "the open upload's onError ran before start() returned");
    check(ms < 2000, "shutdown with an open upload ends within 2 s");
    close_sock(s);
  }
  {  // shutdown with an open, quiet response and the next request already queued behind it: the response ends with
     // onError and start() returns (the queued bytes keep peer_closed() false, so only the shutdown signal ends it)
    proxygen::HTTPServerOptions o3;
    o3.shutdownOn = {};
    o3.handlerFactories = proxygen::RequestHandlerChain().addThen<ToyFactory>().build();
    proxygen::HTTPServer server3(std::move(o3));
    server3.bind(ips);
    std::atomic<int> returned{0};
    std::thread t3([&] {
      server3.start();
      returned = 1;
    });
    const int before_err = g_errors.load(), before_done = g_completed.load(), before_start = g_started.load();
    sock_t s = dial(server3.port());
    put(s, "GET /silent HTTP/1.1\r\nHost: a\r\n\r\n");
    check(wait_for(g_started, before_start + 1, 2000), "the quiet response is open");
    // Sent once the first head is read, so these bytes stay in the socket (not in the connection's read buffer).
    put(s, "GET /hello HTTP/1.1\r\nHost: a\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // past a few peer checks: the connection stays open
    check(g_errors.load() == before_err, "a queued next request does not end the open response");
    const auto t0 = std::chrono::steady_clock::now();
    server3.stop();
    if (!wait_for(returned, 1, 3000)) {  // start() would wait for the response's producer forever: stop here
      check(false, "shutdown ends an open, quiet response with a request queued behind it");
      std::printf("FAILED (%d failures)\n", failures);
      std::fflush(stdout);
      std::_Exit(1);
    }
    t3.join();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(g_errors.load() == before_err + 1 && g_completed.load() == before_done && g_started.load() == before_start + 1,
          "shutdown ends an open, quiet response with onError once; the queued request is not started");
    check(ms < 2000, "shutdown with an open, quiet response ends within 2 s");
    close_sock(s);
  }
  {  // the client goes away while its response is open: onError, not requestComplete
    const int before_err = g_errors.load(), before_done = g_completed.load();
    sock_t s = dial(port);
    std::string buf;
    put(s, "GET /hold HTTP/1.1\r\nHost: a\r\n\r\n");
    get_until(s, "data: 0", buf);
    const auto t0 = std::chrono::steady_clock::now();
    close_sock(s);
    const bool err = wait_for(g_errors, before_err + 1, 2000);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(err && g_completed.load() == before_done, "disconnect during a stream calls onError once");
    std::printf("     disconnect seen after %lld ms\n", static_cast<long long>(ms));
    check(ms < 1000, "disconnect seen within 1 s");
  }
  {  // a disconnect while nothing is written (a long prefill)
    const int before_err = g_errors.load();
    sock_t s = dial(port);
    put(s, "GET /silent HTTP/1.1\r\nHost: a\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    close_sock(s);
    check(wait_for(g_errors, before_err + 1, 2000), "disconnect before the first event calls onError");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(2500));  // the hold threads' late posts land on pooled bases
  server.stop();
  t.join();
  {  // shutdown racing the last connection's own end: the request completes and its connection closes while the server
     // stops; start() returns only once that connection's thread has ended, so the server can go at once
    const int base = thread_count();
    bool threads_ok = true;
    for (int i = 0; i < 50; ++i) {
      proxygen::HTTPServerOptions o;
      o.shutdownOn = {};
      o.handlerFactories = proxygen::RequestHandlerChain().addThen<ToyFactory>().build();
      auto srv = std::make_unique<proxygen::HTTPServer>(std::move(o));
      srv->bind(ips);
      std::thread ts([&srv] { srv->start(); });
      const int done = g_completed.load();
      sock_t s = dial(srv->port());
      put(s, "GET /hello HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n");
      wait_for(g_completed, done + 1, 2000);  // the connection is ending now
      srv->stop();
      ts.join();
      srv.reset();
      close_sock(s);
      // join() returns when the thread has exited, a moment before the kernel drops its /proc entry: allow 500 ms.
      if (base > 0) {
        int n = thread_count();
        for (int k = 0; k < 50 && n != base; ++k) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          n = thread_count();
        }
        if (n != base) threads_ok = false;
      }
    }
    check(threads_ok, "no connection thread outlives start() (50 shutdowns racing a connection's end)");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
