// request_span_tests VECTORS: the request span (serve/request_span.hpp) with a fake model, without a GPU.
//
// Everywhere: the traceparent vectors, and the outcome each way a request ends gives. Where the writer's endpoint is a
// Unix socket also: a handler over the built-in HTTP front that ends its response as ragon-serve does (stream, error
// in the stream, refusal, client gone), a writer that reads what arrives, and the sender without a writer and with a
// writer that does not read. tests/server/tiny_request_span.py runs the same cases on ragon-serve itself.
#include "serve/request_span.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "serve/mini_http.hpp"
#endif

using nlohmann::json;
using ragon::serve::RequestSpan;
using ragon::serve::SpanRecords;
using ragon::serve::SpanSender;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

bool id_of(const json& v, size_t digits) {
  return v.is_string() && v.get<std::string>().size() == digits &&
         v.get<std::string>().find_first_not_of("0123456789abcdef") == std::string::npos &&
         v.get<std::string>().find_first_not_of('0') != std::string::npos;
}

// Telemetry schema version 1, a span: every field it has is registered, of its type and in its table.
bool in_schema(const json& r) {
  static const std::set<std::string> outcomes{"ok", "error", "cancelled", "disconnected", "refused", "timeout"};
  static const std::set<std::string> kinds{"invalid_request",    "not_authorized", "unavailable",
                                           "resource_exhausted", "upstream_error", "internal"};
  for (const char* k : {"schema_version", "ts", "component", "operation", "trace_id", "span_id", "outcome", "duration_ns"})
    if (!r.contains(k)) return false;
  for (const auto& [k, v] : r.items()) {
    const bool ok = k == "schema_version"                                 ? v == 1
                    : k == "ts" || k == "duration_ns" || k == "count"     ? v.is_number_unsigned()
                    : k == "component"                                    ? v == "engine"
                    : k == "operation"                                    ? v == "engine.request"
                    : k == "trace_id"                                     ? id_of(v, 32)
                    : k == "span_id" || k == "parent_span_id"             ? id_of(v, 16)
                    : k == "outcome"                                      ? outcomes.count(v.get<std::string>()) > 0
                    : k == "error_kind" ? kinds.count(v.get<std::string>()) > 0 && r["outcome"] != "ok"
                                        : false;
    if (!ok) return false;
  }
  return true;
}

// The one record of a span that ended this way: "outcome/error_kind", or what is wrong with it.
template <typename F>
std::string ended(F&& how) {
  std::vector<std::string> out;
  RequestSpan span([&](const std::string& r) { out.push_back(r); }, std::nullopt);
  how(span);
  if (out.size() != 1) return std::to_string(out.size()) + " records";
  const json r = json::parse(out[0]);
  return !in_schema(r) ? "outside the schema: " + out[0]
                       : r["outcome"].get<std::string>() + "/" + r.value("error_kind", std::string("-"));
}

void test_traceparent(const json& vectors) {
  for (const json& c : vectors["traceparent"]) {
    const auto got = ragon::serve::parse_traceparent(c["input"].get<std::string>());
    const json& want = c["expected"];
    check(want.is_null() ? !got
                         : got && got->trace_id == want[0].get<std::string>() &&
                               got->span_id == want[1].get<std::string>() &&
                               got->sampled == bool(want[2].get<int>() & 1),
          "traceparent: " + c["name"].get<std::string>());
  }
}

void test_outcomes() {
  auto is = [](const std::string& got, const std::string& want, const char* what) {
    check(got == want, std::string(what) + ": " + got);
  };
  is(ended([](RequestSpan& s) { s.admitted(); s.close(true); }), "ok/-", "delivered");
  is(ended([](RequestSpan& s) { s.admitted(); s.close(false); }), "cancelled/-", "the client left");
  is(ended([](RequestSpan& s) { s.close(true); }), "refused/invalid_request", "answered before the scheduler");
  is(ended([](RequestSpan& s) { s.failed("host_memory_low"); s.close(true); }), "refused/resource_exhausted", "503");
  is(ended([](RequestSpan& s) { s.admitted(); s.failed("context_length_exceeded"); s.close(true); }),
     "refused/invalid_request", "a prompt over the context");
  is(ended([](RequestSpan& s) { s.admitted(); s.failed("server_error"); s.close(true); }), "error/internal", "an error");
  is(ended([](RequestSpan& s) { s.admitted(); s.failed("kv_pool_exhausted"); s.close(true); }),
     "error/resource_exhausted", "the page pool is full");
  is(ended([](RequestSpan& s) { s.admitted(); s.failed("server_error"); s.failed("host_memory_low"); s.close(false); }),
     "error/internal", "the first failure stays");
  is(ended([](RequestSpan& s) { s.admitted(); s.close(true); s.close(false); s.failed("server_error"); s.close(true); }),
     "ok/-", "closed again");
}

void test_context() {
  std::vector<json> out;
  const SpanRecords keep = [&](const std::string& r) { out.push_back(json::parse(r)); };
  const auto parent = ragon::serve::parse_traceparent("00-1234567890abcdef1234567890abcdef-1234567890abcdef-01");
  for (int i = 0; i < 2; ++i) {
    RequestSpan span(keep, i ? parent : std::nullopt);
    span.output_tokens(7);
    span.close(true);
  }
  if (out.size() != 2) return check(false, "two closed spans are two records");
  check(!out[0].contains("parent_span_id") && out[0]["trace_id"] != out[1]["trace_id"], "a root span has no parent");
  check(out[1]["trace_id"] == parent->trace_id && out[1]["parent_span_id"] == parent->span_id &&
            out[1]["span_id"] != parent->span_id && out[1]["count"] == 7,
        "a child span continues the caller's trace");
}

#ifndef _WIN32

constexpr auto kTick = std::chrono::milliseconds(10);

// The telemetry writer's side of the endpoint: accepts, reads frames, keeps the raw bytes.
class Writer {
 public:
  Writer(const std::string& path, bool reads = true) : path_(path), reads_(reads) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    ::unlink(path.c_str());
    if (::bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(fd_, 8) != 0) {
      std::printf("FAIL cannot listen on %s\n", path.c_str());
      std::exit(1);
    }
    thread_ = std::thread([this] { run(); });
  }
  ~Writer() {
    stop_ = true;
    thread_.join();
    ::close(fd_);
    ::unlink(path_.c_str());
  }
  void read_now() { reads_ = true; }
  int connections() const { return connections_; }

  // Every frame so far, once there are `n` of them or `ms` have passed.
  std::vector<json> frames(size_t n, int ms = 5000) {
    for (int i = 0; i < ms / 10; ++i) {
      {
        std::lock_guard<std::mutex> l(mu_);
        if (frames_.size() >= n) return frames_;
      }
      std::this_thread::sleep_for(kTick);
    }
    std::lock_guard<std::mutex> l(mu_);
    return frames_;
  }
  std::string raw() {
    std::lock_guard<std::mutex> l(mu_);
    return raw_;
  }

 private:
  void run() {
    struct Peer {
      int fd;
      std::string in;
    };
    std::vector<Peer> peers;
    while (!stop_) {
      if (!reads_) {
        std::this_thread::sleep_for(kTick);
        continue;
      }
      std::vector<pollfd> ps{{fd_, POLLIN, 0}};
      for (const Peer& p : peers) ps.push_back({p.fd, POLLIN, 0});
      if (::poll(ps.data(), ps.size(), 10) <= 0) continue;
      for (size_t i = peers.size(); i-- > 0;) {
        if (!ps[i + 1].revents) continue;
        char buf[65536];
        const ssize_t n = ::recv(peers[i].fd, buf, sizeof buf, 0);
        if (n <= 0) {
          ::close(peers[i].fd);
          peers.erase(peers.begin() + long(i));
          continue;
        }
        std::string& in = peers[i].in;
        in.append(buf, size_t(n));
        std::lock_guard<std::mutex> l(mu_);
        raw_.append(buf, size_t(n));
        while (in.size() >= 4) {
          size_t len = 0;
          for (int b = 0; b < 4; ++b) len = len << 8 | static_cast<unsigned char>(in[size_t(b)]);
          if (in.size() < 4 + len) break;
          frames_.push_back(json::parse(in.substr(4, len)));
          in.erase(0, 4 + len);
        }
      }
      if (ps[0].revents) {
        peers.push_back({::accept(fd_, nullptr, nullptr), ""});
        ++connections_;
      }
    }
    for (const Peer& p : peers) ::close(p.fd);
  }

  std::string path_;
  int fd_ = -1;
  std::atomic<bool> reads_, stop_{false};
  std::atomic<int> connections_{0};
  std::mutex mu_;
  std::vector<json> frames_;
  std::string raw_;
  std::thread thread_;
};

// A handler with a fake model behind it: it says the request's body back in two events from another thread, as the
// engine's thread does, and ends as the path asks.
class Fake : public proxygen::RequestHandler {
 public:
  explicit Fake(const SpanRecords& spans) : spans_(spans) {}
  void onRequest(std::unique_ptr<proxygen::HTTPMessage> m) noexcept override {
    path_ = m->getPath();
    ex_->downstream = downstream_;
    ex_->evb = folly::EventBaseManager::get()->getEventBase();
  }
  void onBody(std::unique_ptr<folly::IOBuf> b) noexcept override { body_ += b->data(); }
  void onEOM() noexcept override {
    using proxygen::ResponseBuilder;
    if (spans_) ex_->span.emplace(spans_, std::nullopt);
    if (path_ == "/refuse") {
      ResponseBuilder(downstream_).status(400, "Bad Request").body(body_).sendWithEOM();
      return;
    }
    ResponseBuilder(downstream_).status(200, "OK").send();
    if (ex_->span) ex_->span->admitted();
    std::thread([ex = ex_, path = path_, body = body_] {
      auto post = [&](std::function<void(proxygen::ResponseHandler*)> fn) {
        ex->evb->runInEventBaseThread([ex, fn] {
          if (ex->downstream) fn(ex->downstream);
        });
      };
      for (int i = 0; i < 2; ++i)
        post([body](proxygen::ResponseHandler* d) { ResponseBuilder(d).body("data: " + body + "\n\n").send(); });
      if (path == "/error")
        post([ex, body](proxygen::ResponseHandler* d) {
          if (ex->span) ex->span->failed("server_error");
          ResponseBuilder(d).body("data: error " + body + "\n\n").sendWithEOM();
        });
      if (path == "/stream")
        post([ex](proxygen::ResponseHandler* d) {
          if (ex->span) ex->span->output_tokens(2);
          ResponseBuilder(d).body("data: [DONE]\n\n").sendWithEOM();
        });
    }).detach();  // "/hold": never ends its response
  }
  void onUpgrade(proxygen::UpgradeProtocol) noexcept override {}
  void requestComplete() noexcept override { finish(true); }
  void onError(proxygen::ProxygenError) noexcept override { finish(false); }

 private:
  struct Exchange {
    proxygen::ResponseHandler* downstream = nullptr;
    folly::EventBase* evb = nullptr;
    std::optional<RequestSpan> span;
  };
  void finish(bool delivered) {
    if (ex_->span) ex_->span->close(delivered);
    ex_->downstream = nullptr;
    delete this;
  }
  const SpanRecords& spans_;
  std::string path_, body_;
  std::shared_ptr<Exchange> ex_ = std::make_shared<Exchange>();
};

class FakeFactory : public proxygen::RequestHandlerFactory {
 public:
  explicit FakeFactory(const SpanRecords& spans) : spans_(spans) {}
  void onServerStart(folly::EventBase*) noexcept override {}
  void onServerStop() noexcept override {}
  proxygen::RequestHandler* onRequest(proxygen::RequestHandler*, proxygen::HTTPMessage*) noexcept override {
    return new Fake(spans_);
  }

 private:
  const SpanRecords& spans_;
};

// The response's bytes until the server closes, or until `until` was read and the client goes away.
std::string ask(uint16_t port, const std::string& path, const std::string& body, const std::string& until = "") {
  const int s = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) return "";
  const std::string r = "POST " + path + " HTTP/1.1\r\nHost: a\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\n\r\n" + body;
  ::send(s, r.data(), r.size(), 0);
  std::string in;
  char buf[4096];
  for (ssize_t n; (until.empty() || in.find(until) == std::string::npos) && (n = ::recv(s, buf, sizeof buf, 0)) > 0;)
    in.append(buf, size_t(n));
  ::close(s);
  return in;
}

void test_requests(const std::string& path, const json& vectors) {
  std::string said;
  for (const json& c : vectors["content"]) said += c["input"].get<std::string>() + " ";
  std::vector<std::string> answers[2];
  for (const bool on : {true, false}) {
    Writer writer(path);
    SpanRecords spans;
    if (on) spans = [to = std::make_shared<SpanSender>(path)](const std::string& r) { to->send(r); };
    proxygen::HTTPServerOptions options;
    options.handlerFactories = proxygen::RequestHandlerChain().addThen<FakeFactory>(spans).build();
    proxygen::HTTPServer server(std::move(options));
    server.bind({{folly::SocketAddress("127.0.0.1", 0), proxygen::HTTPServer::Protocol::HTTP}});
    std::thread t([&] { server.start(); });

    const std::vector<std::pair<std::string, std::string>> cases = {
        {"/stream", "ok/-"}, {"/error", "error/internal"}, {"/hold", "cancelled/-"}, {"/refuse", "refused/invalid_request"}};
    size_t n = 0;
    for (const auto& [route, want] : cases) {
      answers[on].push_back(ask(server.port(), route, said, route == "/hold" ? "data: " : ""));
      if (route == "/hold") answers[on].back() = "";  // cut where the client left
      if (!on) continue;
      const auto got = writer.frames(++n);
      const json last = got.empty() ? json::object() : got.back();
      check(got.size() == n && in_schema(last) &&
                last["outcome"].get<std::string>() + "/" + last.value("error_kind", std::string("-")) == want &&
                last.contains("count") == (route == "/stream"),
            route + " closes once: " + last.dump());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // a second record of any of them would be here
    check(writer.frames(0).size() == n, on ? "no span closed twice" : "off: no record");
    check(writer.connections() == int(on), on ? "one connection to the writer" : "off: no connection to the writer");
    for (const json& c : vectors["content"]) {
      const std::string text = c["input"].get<std::string>(), escaped = json(text).dump(), raw = writer.raw();
      check(raw.find(text) == std::string::npos && raw.find(escaped.substr(1, escaped.size() - 2)) == std::string::npos &&
                raw.find(text.substr(0, 14)) == std::string::npos,
            "no " + c["name"].get<std::string>() + " text in the records");
    }
    server.stop();
    t.join();
  }
  check(answers[0] == answers[1] && answers[0][0].find("[DONE]") != std::string::npos,
        "the responses are the same bytes with the span on and off");
}

double seconds(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

long count(const std::vector<json>& frames, const char* reason) {
  long n = 0;
  for (const json& f : frames)
    if (f.contains("dropped")) n += f["dropped"].value(reason, 0L);
  return n;
}

void test_sender(const std::string& path) {
  {  // no writer, then one
    SpanSender sender(path);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) sender.send("{\"n\":0}");
    check(seconds(t0) < 0.5, "sending without a writer does not wait");
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    Writer writer(path);
    sender.send("{\"n\":1}");
    auto got = writer.frames(2);
    check(got.size() == 2 && count(got, "unavailable") == 3 && got.back()["n"] == 1,
          "the writer is told of 3 records dropped before it ran");
  }
  {  // the writer is replaced: the next record goes to the new one
    SpanSender sender(path);
    {
      Writer writer(path);
      sender.send("{\"n\":2}");
      check(writer.frames(1).size() == 1, "a record reaches the first writer");
    }
    Writer writer(path);
    sender.send("{\"n\":3}");
    const auto got = writer.frames(1);
    check(got.size() == 1 && got[0] == json{{"n", 3}}, "the next record reaches the writer that replaced it");
  }
  {  // a writer that does not read: the queue is bounded, nothing waits, and every record is sent or counted
    Writer writer(path, false);
    auto sender = std::make_unique<SpanSender>(path);
    const std::string record = "{\"n\":\"" + std::string(400, 'x') + "\"}";
    const long total = 20000;
    const auto t0 = std::chrono::steady_clock::now();
    for (long i = 0; i < total; ++i) sender->send(record);
    check(seconds(t0) < 1, "20000 records to a writer that does not read take " + std::to_string(seconds(t0)) + " s");
    writer.read_now();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    sender->send(record);  // carries the last counts
    sender.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto got = writer.frames(0);
    long records = 0;
    for (const json& f : got) records += f.contains("n");
    const long full = count(got, "queue_full"), gone = count(got, "unavailable");
    check(full > 0 && records + full + gone == total + 1,
          std::to_string(records) + " sent + " + std::to_string(full) + " over the queue + " + std::to_string(gone) +
              " without a writer = " + std::to_string(total + 1));
  }
  for (const std::string& bad : {std::string(), std::string(300, 'a')}) {
    bool refused = false;
    try {
      SpanSender sender(bad);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "an endpoint of " + std::to_string(bad.size()) + " bytes is refused");
  }
}

#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ifstream in(argv[1]);
  const json vectors = json::parse(in);
  test_traceparent(vectors);
  test_outcomes();
  test_context();
#ifndef _WIN32
  char dir[] = "/tmp/ragon-span-XXXXXX";
  if (!::mkdtemp(dir)) return 2;
  const std::string path = std::string(dir) + "/engine.sock";
  test_requests(path, vectors);
  test_sender(path);
  ::rmdir(dir);
#endif
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
