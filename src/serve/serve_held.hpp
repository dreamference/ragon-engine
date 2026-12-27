// The HTTP front of ragon-serve, proxygen's or the built-in one, on the port that was held during the model load.
#pragma once

#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if RAGON_MINI_HTTP
#include "serve/mini_http.hpp"
#else
#include <folly/io/async/AsyncServerSocket.h>
#include <proxygen/httpserver/HTTPServer.h>
#endif

#include "link/port.hpp"

namespace ragon::serve {

// Serves until the server is stopped. `serving` is called once it listens: whoever waits for the line that it prints
// goes on with it. A start that fails throws here, with what to do when the port is the reason: thrown in the server's
// thread it would end the process with a crash trace.
inline void serve_held(link::HeldPort& held, const std::string& host, proxygen::HTTPServerOptions options,
                       const std::function<void()>& serving) {
  std::vector<proxygen::HTTPServer::IPConfig> addresses = {
      {folly::SocketAddress(host, held.port(), true), proxygen::HTTPServer::Protocol::HTTP}};
#if RAGON_MINI_HTTP
  options.useExistingSocket(held.socket());
  held.release();  // the socket is the options' from here on, then the server's
#else  // proxygen's overload for a number takes the socket and may throw after that: nobody could tell who closes it
  folly::AsyncServerSocket::UniquePtr listener(new folly::AsyncServerSocket);
  listener->useExistingSocket(folly::NetworkSocket::fromFd(static_cast<int>(held.socket())));
  held.release();  // the listener's from here on: it closes it if anything below throws
  options.useExistingSocket(std::move(listener));
#endif
  proxygen::HTTPServer server(std::move(options));
  std::exception_ptr refused, failed;
  try {
    server.bind(addresses);
  } catch (const std::exception&) {
    refused = std::current_exception();
  }
  if (!refused) {
    std::thread([&] {
      bool serves = false;
      try {
        server.start([&] { serving(), serves = true; }, [&](std::exception_ptr why) { refused = why; });
      } catch (...) {
        if (serves) throw;  // its connections still use what the caller would take down
        failed = std::current_exception();
        server.stop();  // proxygen's ends the process when it is destroyed as it was left
      }
    }).join();
  }
  if (failed) std::rethrow_exception(failed);
  if (refused) try {
      std::rethrow_exception(refused);
    } catch (const std::exception& e) {
      throw std::runtime_error(held.refusal(e.what()));
    }
}

}  // namespace ragon::serve
