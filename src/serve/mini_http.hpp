// mini_http: the part of proxygen's and folly's API that ragon-serve (serve/main.cpp) uses, over a small built-in
// HTTP/1.1 server, for builds without proxygen (the HIP engine on Windows). main.cpp includes this header instead of
// the proxygen and folly headers when RAGON_MINI_HTTP is set and is otherwise unchanged: its routes, serialisation,
// streaming, keep-alives and cancellation are the same code on both fronts.
//
// The contract main.cpp relies on, kept here:
// - Each connection has one thread, which is the "event base" of the request on it: the handler's callbacks
//   (onRequest, onBody, onEOM, requestComplete, onError) and every closure posted with runInEventBaseThread or
//   tryRunAfterDelay run on it, one at a time, posted closures in post order.
// - requestComplete() is called once the response's EOM has been written, after the callback or closure that wrote it
//   has returned (never from inside sendWithEOM, since Handler::finish deletes the handler); onError() instead when the
//   client goes away first (a failed write, or the peer closing the connection, checked every 100 ms while a response
//   is open, so a disconnect during a long prefill cancels it). Exactly one of the two, once.
// - Headers are written with the first send; a response whose first write carries its EOM gets a Content-Length, any
//   other is chunked (HTTP/1.1) or close-delimited (HTTP/1.0). Keep-alive connections are reused; idle ones close after
//   HTTPServerOptions::idleTimeout.
// - A stop (stop() or a signal of shutdownOn) ends every open response as if its client had gone: onError() on its own
//   thread. The thread that accepts connections sees a stop within 250 ms and then shuts their sockets, which an open
//   response checks every 100 ms: about 350 ms at most, and longer only while its onEOM() still works on the request.
//   start() returns once every handler is done, so the caller may destroy what they use. No handler is made after a stop.
// - An event base outlives its connection (they are pooled and reused), so a closure the engine thread posts after the
//   client left runs on a later connection's thread or is dropped; main.cpp's closures do nothing once their exchange's
//   downstream is null, which it is by then.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace folly {

struct fbstring {
  std::string s;
  std::string toStdString() const { return s; }
};

class IOBuf {
 public:
  explicit IOBuf(std::string data) : data_(std::move(data)) {}
  static std::unique_ptr<IOBuf> copyBuffer(const std::string& s) { return std::make_unique<IOBuf>(s); }
  size_t computeChainDataLength() const { return data_.size(); }
  fbstring moveToFbString() { return fbstring{std::move(data_)}; }
  std::string& data() { return data_; }

 private:
  std::string data_;
};

class IOBufQueue {
 public:
  struct Options {};
  static Options cacheChainLength() { return {}; }
  explicit IOBufQueue(Options = {}) {}
  void append(std::unique_ptr<IOBuf> buf) {
    if (buf) data_ += buf->data();
  }
  size_t chainLength() const { return data_.size(); }
  // folly: null when the queue is empty.
  std::unique_ptr<IOBuf> move() {
    if (data_.empty()) return nullptr;
    auto out = std::make_unique<IOBuf>(std::move(data_));
    data_.clear();
    return out;
  }

 private:
  std::string data_;
};

// A serial executor: closures run on the thread that drives it (the connection's), in post order; timers when due.
class EventBase {
 public:
  void runInEventBaseThread(std::function<void()> fn);
  void runInEventBaseThreadAlwaysEnqueue(std::function<void()> fn) { runInEventBaseThread(std::move(fn)); }  // it always does
  bool tryRunAfterDelay(std::function<void()> fn, uint32_t ms);
  // The driving side (mini_http.cpp): runs one ready closure or due timer, or waits up to `wait` for one. Returns
  // whether it ran one.
  bool run_one(std::chrono::milliseconds wait);
  // Drops every pending closure and timer (an event base going back to the pool, or out of it).
  void clear();

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> tasks_;
  std::multimap<std::chrono::steady_clock::time_point, std::function<void()>> timers_;
};

class EventBaseManager {
 public:
  static EventBaseManager* get();
  // The calling thread's event base (a connection thread's), null elsewhere.
  EventBase* getEventBase();
};

class SocketAddress {
 public:
  SocketAddress() = default;
  SocketAddress(std::string host, uint16_t port, bool /*allowNameLookup*/ = false) : host_(std::move(host)), port_(port) {}
  const std::string& host() const { return host_; }
  uint16_t port() const { return port_; }

 private:
  std::string host_;
  uint16_t port_ = 0;
};

struct Init {
  Init(int*, char***, bool = true) {}
};

}  // namespace folly

namespace proxygen {

class HTTPHeaders {
 public:
  void add(const std::string& name, const std::string& value);
  // The first value of a header, case-insensitively; empty when absent.
  std::string getSingleOrEmpty(const std::string& name) const;
  size_t getNumberOfValues(const std::string& name) const;  // how many headers have this name, in any case
  const std::vector<std::pair<std::string, std::string>>& all() const { return h_; }

 private:
  std::vector<std::pair<std::string, std::string>> h_;
};

class HTTPMessage {
 public:
  const std::string& getMethodString() const { return method_; }
  const std::string& getPath() const { return path_; }  // without the query string, as proxygen's
  const std::string& getQueryString() const { return query_; }
  const HTTPHeaders& getHeaders() const { return headers_; }
  HTTPHeaders& getHeaders() { return headers_; }
  bool http10() const { return http10_; }

  std::string method_, path_, query_;
  bool http10_ = false;
  HTTPHeaders headers_;
};

enum class UpgradeProtocol { TCP };
enum ProxygenError { kErrorNone = 0, kErrorRead, kErrorWrite, kErrorTimeout, kErrorEOF };

class Connection;  // mini_http.cpp

// The response side of one request; writes go straight to the connection's socket (its thread only).
class ResponseHandler {
 public:
  explicit ResponseHandler(Connection* c, bool http10) : conn_(c), http10_(http10) {}
  void write(int status, const std::string& reason, const std::vector<std::pair<std::string, std::string>>& headers,
             bool has_status, const std::string& body, bool eom);
  bool eom_sent() const { return eom_; }
  bool failed() const { return failed_; }
  bool wants_close() const { return close_; }
  void set_close(bool c) { close_ = c; }

 private:
  bool send_raw(const std::string& bytes);
  Connection* conn_;
  bool http10_;
  bool headers_sent_ = false, chunked_ = false, eom_ = false, failed_ = false, close_ = false;
};

class RequestHandler {
 public:
  virtual ~RequestHandler() = default;
  virtual void setResponseHandler(ResponseHandler* handler) noexcept { downstream_ = handler; }
  virtual void onRequest(std::unique_ptr<HTTPMessage> headers) noexcept = 0;
  virtual void onBody(std::unique_ptr<folly::IOBuf> body) noexcept = 0;
  virtual void onEOM() noexcept = 0;
  virtual void onUpgrade(UpgradeProtocol) noexcept = 0;
  virtual void requestComplete() noexcept = 0;
  virtual void onError(ProxygenError) noexcept = 0;

 protected:
  ResponseHandler* downstream_ = nullptr;
};

class RequestHandlerFactory {
 public:
  virtual ~RequestHandlerFactory() = default;
  virtual void onServerStart(folly::EventBase*) noexcept = 0;
  virtual void onServerStop() noexcept = 0;
  virtual RequestHandler* onRequest(RequestHandler*, HTTPMessage*) noexcept = 0;
};

class RequestHandlerChain {
 public:
  template <typename T, typename... Args>
  RequestHandlerChain& addThen(Args&&... args) {
    chain_.push_back(std::make_unique<T>(std::forward<Args>(args)...));
    return *this;
  }
  std::vector<std::unique_ptr<RequestHandlerFactory>> build() { return std::move(chain_); }

 private:
  std::vector<std::unique_ptr<RequestHandlerFactory>> chain_;
};

class ResponseBuilder {
 public:
  explicit ResponseBuilder(ResponseHandler* d) : d_(d) {}
  ResponseBuilder& status(int code, const std::string& reason) {
    code_ = code;
    reason_ = reason;
    has_status_ = true;
    return *this;
  }
  ResponseBuilder& header(const std::string& name, const std::string& value) {
    headers_.emplace_back(name, value);
    return *this;
  }
  ResponseBuilder& body(std::string b) {
    body_ += b;
    return *this;
  }
  ResponseBuilder& body(std::unique_ptr<folly::IOBuf> b) {
    if (b) body_ += b->data();
    return *this;
  }
  ResponseBuilder& closeConnection() {
    close_ = true;
    return *this;
  }
  void send() { flush(false); }
  void sendWithEOM() { flush(true); }

 private:
  void flush(bool eom) {
    if (!d_) return;
    if (close_) d_->set_close(true);
    d_->write(code_, reason_, headers_, has_status_, body_, eom);
  }
  ResponseHandler* d_;
  int code_ = 200;
  std::string reason_ = "OK";
  bool has_status_ = false, close_ = false;
  std::vector<std::pair<std::string, std::string>> headers_;
  std::string body_;
};

// An open socket, closed with it.
class OwnedSocket {
 public:
  explicit OwnedSocket(intptr_t socket) noexcept : socket_(socket) {}
  OwnedSocket(OwnedSocket&& other) noexcept : socket_(std::exchange(other.socket_, -1)) {}
  OwnedSocket& operator=(OwnedSocket&&) = delete;
  ~OwnedSocket();
  intptr_t get() const { return socket_; }

 private:
  intptr_t socket_;
};

struct HTTPServerOptions {
  size_t threads = 0;  // unused: one thread per connection
  std::chrono::milliseconds idleTimeout{std::chrono::minutes(30)};
  std::vector<int> shutdownOn;
  bool enableContentCompression = false;
  std::vector<std::unique_ptr<RequestHandlerFactory>> handlerFactories;
  // Bound sockets for the first addresses of bind(), which listens on them. A socket is the options' once this returns.
  std::vector<OwnedSocket> existingSockets;
  void useExistingSocket(intptr_t socket) { existingSockets.emplace_back(socket); }
};

class HTTPServer {
 public:
  enum class Protocol { HTTP };
  struct IPConfig {
    folly::SocketAddress address;
    Protocol protocol = Protocol::HTTP;
  };
  explicit HTTPServer(HTTPServerOptions options);
  // Listens on each address (throws std::runtime_error on failure); port 0 picks a free port (port()).
  void bind(std::vector<IPConfig>& addresses);
  void bind(std::vector<IPConfig>&& addresses) { bind(addresses); }
  // Accepts until stop() or a signal of options.shutdownOn; each connection on its own thread. Then ends the open
  // responses (above). onSuccess is called once it accepts, onError instead when it cannot start (thrown without one).
  void start(std::function<void()> onSuccess = nullptr, std::function<void(std::exception_ptr)> onError = nullptr);
  void stop();
  uint16_t port() const { return port_; }

 private:
  HTTPServerOptions options_;
  std::vector<OwnedSocket> listeners_;
  uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
};

}  // namespace proxygen
