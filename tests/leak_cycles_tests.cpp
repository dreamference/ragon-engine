// leak_cycles_tests: the HTTP front's part of the leak test (docs/memory-tracking.md) without a model. Cycles of
// requests that complete, streams that complete, streams the client drops after the first event and requests the
// client drops before any; after the first cycle (the warm-up: the event-base pool fills) every later cycle must end
// where the first ended: no handler alive, the same threads and the same open handles. Under RAGON_SANITIZE the leak
// check at exit covers the heap as well.
#include "serve/mini_http.hpp"
#include "serve/process_stats.hpp"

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
#include <string>
#include <thread>
#include <vector>

using proxygen::ResponseBuilder;

namespace {

std::atomic<int> g_live{0}, g_streams{0};  // handlers alive; stream writer threads alive

class Handler : public proxygen::RequestHandler {
 public:
  Handler() { ++g_live; }
  ~Handler() override { --g_live; }
  void onRequest(std::unique_ptr<proxygen::HTTPMessage> m) noexcept override {
    path_ = m->getPath();
    evb_ = folly::EventBaseManager::get()->getEventBase();
  }
  void onBody(std::unique_ptr<folly::IOBuf>) noexcept override {}
  void onEOM() noexcept override {
    if (path_ == "/hello") {
      ResponseBuilder(downstream_).status(200, "OK").body(std::string(4096, 'x')).sendWithEOM();
    } else if (path_ == "/stream") {
      ResponseBuilder(downstream_).status(200, "OK").header("Content-Type", "text/event-stream").send();
      auto alive = alive_;
      folly::EventBase* evb = evb_;
      proxygen::ResponseHandler** d = &live_;
      live_ = downstream_;
      ++g_streams;
      std::thread([evb, alive, d] {  // the "engine thread": 10 events, then the end, posted to the connection
        for (int i = 0; i < 10; ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          evb->runInEventBaseThread([alive, i, d] {
            if (alive->load()) ResponseBuilder(*d).body("data: " + std::to_string(i) + "\n\n").send();
          });
        }
        evb->runInEventBaseThread([alive, d] {
          if (alive->load()) ResponseBuilder(*d).body("data: [DONE]\n\n").sendWithEOM();
        });
        --g_streams;
      }).detach();
    }  // "/silent": nothing written, as a request in a long prefill
  }
  void onUpgrade(proxygen::UpgradeProtocol) noexcept override {}
  void requestComplete() noexcept override {
    alive_->store(false);
    delete this;
  }
  void onError(proxygen::ProxygenError) noexcept override {
    alive_->store(false);
    delete this;
  }

 private:
  std::string path_;
  folly::EventBase* evb_ = nullptr;
  std::shared_ptr<std::atomic<bool>> alive_ = std::make_shared<std::atomic<bool>>(true);
  proxygen::ResponseHandler* live_ = nullptr;
};

class Factory : public proxygen::RequestHandlerFactory {
 public:
  void onServerStart(folly::EventBase*) noexcept override {}
  void onServerStop() noexcept override {}
  proxygen::RequestHandler* onRequest(proxygen::RequestHandler*, proxygen::HTTPMessage*) noexcept override {
    return new Handler();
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

// Reads until `until` appears (or the peer closes).
void read_until(sock_t s, const std::string& until) {
  std::string buf;
  char tmp[4096];
  while (buf.find(until) == std::string::npos) {
    const auto n = ::recv(s, tmp, sizeof tmp, 0);
    if (n <= 0) return;
    buf.append(tmp, static_cast<size_t>(n));
  }
}

void cycle(uint16_t port) {
  std::vector<std::thread> clients;
  for (int k = 0; k < 4; ++k)
    clients.emplace_back([port, k] {
      for (int i = 0; i < 5; ++i) {
        sock_t s = dial(port);
        if (k == 0) {  // completes, twice on one connection
          put(s, "GET /hello HTTP/1.1\r\nHost: a\r\n\r\n");
          read_until(s, std::string(4096, 'x'));
          put(s, "GET /hello HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n");
          read_until(s, "\x01never");
        } else if (k == 1) {  // a stream to its end
          put(s, "GET /stream HTTP/1.1\r\nHost: a\r\n\r\n");
          read_until(s, "0\r\n\r\n");
        } else if (k == 2) {  // a stream the client drops after its first event
          put(s, "GET /stream HTTP/1.1\r\nHost: a\r\n\r\n");
          read_until(s, "data: 0");
        } else {  // dropped before anything is written
          put(s, "GET /silent HTTP/1.1\r\nHost: a\r\n\r\n");
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        close_sock(s);
      }
    });
  for (std::thread& t : clients) t.join();
}

// Waits up to 5 s for every handler and stream thread to end and the thread count to come back to `threads`.
ragon::serve::ProcessStats settle(int threads) {
  ragon::serve::ProcessStats ps;
  for (int i = 0; i < 500; ++i) {
    ps = ragon::serve::process_stats();
    if (g_live.load() == 0 && g_streams.load() == 0 && (threads < 0 || ps.threads <= threads)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // a detached thread's exit lands after its last line
  return ragon::serve::process_stats();
}

int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

}  // namespace

int main() {
  proxygen::HTTPServerOptions options;
  options.shutdownOn = {};
  options.handlerFactories = proxygen::RequestHandlerChain().addThen<Factory>().build();
  std::vector<proxygen::HTTPServer::IPConfig> ips = {
      {folly::SocketAddress("127.0.0.1", 0, true), proxygen::HTTPServer::Protocol::HTTP}};
  proxygen::HTTPServer server(std::move(options));
  server.bind(ips);
  const uint16_t port = server.port();
  std::thread t([&] { server.start(); });

  const ragon::serve::ProcessStats before = settle(-1);
  cycle(port);  // the warm-up
  const ragon::serve::ProcessStats base = settle(before.threads);
  std::printf("     warm-up: %d threads, %d handles, %lld bytes resident\n", base.threads, base.handles,
              static_cast<long long>(base.resident_bytes));
  bool handlers = true, threads = true, fds = true;
  for (int c = 0; c < 5; ++c) {
    cycle(port);
    const ragon::serve::ProcessStats now = settle(base.threads);
    std::printf("     cycle %d: %d handlers, %d threads, %d handles, %lld bytes resident\n", c + 1, g_live.load(),
                now.threads, now.handles, static_cast<long long>(now.resident_bytes));
    handlers = handlers && g_live.load() == 0;
    threads = threads && now.threads <= base.threads;
    fds = fds && now.handles <= base.handles;
  }
  check(handlers, "every handler released, aborted streams included");
  check(threads, "no thread left behind after warm-up");
  check(fds, "no handle left open after warm-up");
  server.stop();
  t.join();
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
