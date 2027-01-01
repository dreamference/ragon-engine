// request_span_tests VECTORS: the request span (serve/request_span.hpp) with a fake model, without a GPU.
//
// Everywhere: the traceparent vectors, and the outcome each way a request ends gives. Where the writer's endpoint is a
// Unix socket also: a handler over the built-in HTTP front that ends its response as ragon-serve does (stream, error
// in the stream, refusal, client gone), a writer that reads what arrives, and the sender without a writer and with a
// writer that does not read. Also what a request without a span allocates, a failing allocation in every place a span
// has one, a stop with clients still connected and with handlers still at work, a send while the sender's lock is held,
// and the error of an admitted Responses request, on ragon-serve's own route: the text of generate_responses() in
// serve/main.cpp, which tests/route_text.py copies into this build.
// tests/server/tiny_request_span.py runs the same cases on ragon-serve itself.
#include "serve/exchange.hpp"
#include "serve/replies.hpp"
#include "serve/request_span.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "temp_dir.hpp"

// The finish-reason cases use the real HTTP writer on a local socket pair. Connection is private to this file.
#include "../src/serve/mini_http.cpp"
#endif

using nlohmann::json;
using ragon::serve::Exchange;
using ragon::serve::RequestSpan;
using ragon::serve::SpanRecords;
using ragon::serve::SpanSender;

#ifndef _WIN32
// The sender's lock, held by its thread for 400 ms when g_hold asks for it (linked with --wrap: every lock of this
// program comes here). The lock of the last send() on the main thread is the sender's.
static std::atomic<pthread_mutex_t*> g_lock{nullptr};
static std::atomic<bool> g_hold{false}, g_held{false};
static std::atomic<long> g_locks{0};  // locks taken by any thread
static thread_local bool t_main = false;
extern "C" {
int __real_pthread_mutex_lock(pthread_mutex_t*);
int __real_pthread_mutex_trylock(pthread_mutex_t*);
int __real_pthread_mutex_unlock(pthread_mutex_t*);
int __wrap_pthread_mutex_lock(pthread_mutex_t* m) {
  if (t_main) g_lock = m;
  ++g_locks;
  return __real_pthread_mutex_lock(m);
}
int __wrap_pthread_mutex_trylock(pthread_mutex_t* m) {
  if (t_main) g_lock = m;
  ++g_locks;
  return __real_pthread_mutex_trylock(m);
}
int __wrap_pthread_mutex_unlock(pthread_mutex_t* m) {
  if (!t_main && m == g_lock && g_hold.exchange(false)) {
    g_held = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
  }
  return __real_pthread_mutex_unlock(m);
}
}
#endif

// This thread's allocations: how many there were, and which one fails (counting down; negative: none).
static thread_local long t_allocations = 0, t_fails = -1;
#ifdef __GNUC__
#define KEEP_CALL __attribute__((noinline))  // inlined, GCC takes free() for the wrong half of a pair
#else
#define KEEP_CALL
#endif
KEEP_CALL void* operator new(size_t n) {
  ++t_allocations;
  if (t_fails >= 0 && t_fails-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
KEEP_CALL void operator delete(void* p) noexcept { std::free(p); }
KEEP_CALL void operator delete(void* p, size_t) noexcept { std::free(p); }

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
  RequestSpan span([&](std::string_view r) { out.emplace_back(r); }, std::nullopt);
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
  const SpanRecords keep = [&](std::string_view r) { out.push_back(json::parse(r)); };
  const auto parent = ragon::serve::parse_traceparent("00-1234567890abcdef1234567890abcdef-1234567890abcdef-01");
  for (int i = 0; i < 2; ++i) {
    RequestSpan span(keep, i ? parent : std::nullopt);
    span.admitted();
    span.output_tokens(7);
    span.close(true);
  }
  if (out.size() != 2) return check(false, "two closed spans are two records");
  check(!out[0].contains("parent_span_id") && out[0]["trace_id"] != out[1]["trace_id"], "a root span has no parent");
  check(out[1]["trace_id"] == parent->trace_id && out[1]["parent_span_id"] == parent->span_id &&
            out[1]["span_id"] != parent->span_id && out[1]["count"] == 7,
        "a child span continues the caller's trace");
}

void test_count() {
  auto counted = [](bool delivered, const char* error) {
    bool has = false;
    RequestSpan span([&](std::string_view r) { has = json::parse(r).contains("count"); }, std::nullopt);
    span.admitted();
    span.output_tokens(11);
    if (error) span.failed(error);
    span.close(delivered);
    return has;
  };
  check(counted(true, nullptr), "a delivered answer has its token count");
  check(!counted(false, nullptr), "an answer whose last write failed has no token count");
  check(!counted(true, "server_error"), "an error after the count has no token count");
}

void test_endpoint() {
  const std::string pipe = R"(\\.\pipe\)";
  for (const std::string& name : {pipe + "ragon-telemetry-0a1B-engine", pipe + "a", pipe + "a.b_c", pipe + std::string(247, 'a')})
    check(ragon::serve::local_pipe_name(name), "a pipe of this machine: " + name.substr(0, 40));
  const std::vector<std::string> bad = {
      "", "record.txt", R"(C:\record.txt)", "C:/record.txt", R"(\\server\pipe\a)", R"(\\server\share\a)", R"(\\.\C:\record.txt)",
      R"(\\.\PhysicalDrive0)", R"(\\.\pipe)", pipe, "//./pipe/a", R"(\\?\pipe\a)", pipe + R"(..\C:\record.txt)",
      pipe + "../C:/record.txt", pipe + "..", pipe + ".", pipe + R"(a\b)", pipe + "a/b", pipe + "a b", pipe + "a:b", pipe + "a\n",
      pipe + std::string("a\0b", 3), " " + pipe + "a", pipe + std::string(248, 'a')};
  for (const std::string& name : bad)
    check(!ragon::serve::local_pipe_name(name), "no pipe of this machine: " + json(name).dump().substr(0, 40));
#ifdef _WIN32
  for (const std::string& name : bad) {
    bool refused = false;
    try {
      SpanSender sender(name);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, "refused before it is opened: " + json(name).dump().substr(0, 40));
  }
#endif
}

// What a request without --telemetry has. Its own call: inlined, GCC warns of the span a plain exchange never reaches.
KEEP_CALL std::shared_ptr<Exchange> plain_exchange() { return std::make_shared<Exchange>(); }

// Without --telemetry: the exchange is as large as its own fields, and ending a response costs what the bare closures do.
void test_off_costs_nothing() {
  struct Bare {
    proxygen::ResponseHandler* downstream;
    folly::EventBase* evb;
    std::shared_ptr<std::atomic<bool>> cancelled;
    ragon::serve::Marks<std::chrono::steady_clock> marks;
    int seq;
  };
  check(sizeof(Exchange) == sizeof(Bare), "an exchange is " + std::to_string(sizeof(Exchange)) + " bytes");
  const auto ex = plain_exchange();
  folly::EventBase evb;
  ex->evb = &evb;
  const SpanRecords off;
  auto allocations = [&](auto&& end) {
    for (int i = 0; i < 64; ++i) end();
    evb.clear();  // the event base's own queue has grown by now
    const long before = t_allocations;
    for (int i = 0; i < 64; ++i) end();
    const long n = t_allocations - before;
    evb.clear();
    return n;
  };
  for (const char* last : {static_cast<const char*>(nullptr), "data: [DONE]\n\n"}) {
    // The one closure an end needs: the exchange and the last piece (its size decides whether std::function allocates).
    const long bare = allocations([&] {
      evb.runInEventBaseThread([ex, last] {
        if (ex->downstream) proxygen::ResponseBuilder(ex->downstream).body(last).sendWithEOM();
      });
    });
    const long n = allocations([&] {
      ragon::serve::open_span(*ex, off, [] { return true; });
      if (RequestSpan* span = ragon::serve::span_of(*ex)) span->output_tokens(1);
      ragon::serve::end_stream(ex, last);
    });
    check(n == bare, "off: 64 completions allocate " + std::to_string(n) + " times, " + std::to_string(bare) + " without spans");
  }
}

// Fails each allocation in turn, from the header to the record, until nothing fails: no failure gets out, there is at
// most one record, and a caller's trace is continued or there is no span, never a new trace in its place.
void test_failed_allocations() {
  proxygen::HTTPHeaders headers;
  headers.add("traceparent", "00-1234567890abcdef1234567890abcdef-1234567890abcdef-01");
  long failed = 0;
  for (long at = 0;; ++at) {
    int records = 0, others = 0;
    const SpanRecords keep = [&](std::string_view r) {
      const std::string copy(r);  // as the sender does; it may fail here too
      ++records;
      others += copy.find("1234567890abcdef1234567890abcdef") == copy.npos;
    };
    auto ex = std::make_shared<Exchange>();
    t_fails = at;
    ragon::serve::make_traced(ex, headers);
    ragon::serve::open_span(*ex, keep, [] { return std::string(40, 'k').size() == 40; });
    if (RequestSpan* span = ragon::serve::span_of(*ex)) {
      span->admitted();
      span->failed("server_error");
      span->output_tokens(1);
      span->close(true);
    }
    const bool all = t_fails >= 0;  // the one to fail was never reached
    t_fails = -1;
    if (records > 1 || others) check(false, "allocation " + std::to_string(at) + " failed: a wrong record");
    if (all) {
      check(records == 1 && failed >= 4, "a span survives each of its " + std::to_string(failed) + " allocations failing");
      return;
    }
    ++failed;
  }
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

}  // namespace

namespace ragon::serve {
using proxygen::ResponseBuilder;
#include "route_parts.hpp"

// What generate_responses() uses of ragon-serve's handler, with a model that reads two tokens and a scheduler that finds
// its page pool full for every job it is given, and says so from another thread as the engine's does.
class ResponsesRoute {
 public:
  ResponsesRoute(std::shared_ptr<Exchange> ex, const std::string& body, std::string finish = "", bool vision = false)
      : scheduler_{std::move(finish)}, ex_(std::move(ex)), downstream_(ex_->downstream) {
    ctx_.vision = vision;
    body_.append(folly::IOBuf::copyBuffer(body));
  }
#include "generate_responses.hpp"

 private:
  struct Job {
    Request req;
    std::vector<int> prompt;
    JobSink sink;
    std::shared_ptr<std::atomic<bool>> cancelled;
    int lora = 0;
  };
  struct Model {
    int max_context() const { return 64; }
    std::vector<int> encode(const std::string&) const { return {1, 2}; }
  };
  struct Scheduler {
    std::string finish;
    void submit(Job job) {
      if (!finish.empty()) {
        job.sink.text("Before the call.\n");
        job.sink.text("<tool_call><function=write><parameter=text>quotes </tool_call> and </function></tool_call> here");
        if (finish == "stop") job.sink.text("</parameter></function></tool_call>");
        job.sink.done(finish == "unfinished" ? "stop" : finish, 2, 8, 0, 0, "");
        return;
      }
      if (!job.req.image_urls.empty()) {
        // Return what arrived at the scheduler, so the HTTP test can inspect the prompt without a model.
        job.sink.text(json{{"prompt", job.req.prompt_text}, {"urls", job.req.image_urls}}.dump());
        job.sink.done("stop", 2, 1, 0, 0, "");
        return;
      }
      std::thread([sink = std::move(job.sink)] { sink.error("the pool is full", "kv_pool_exhausted"); }).detach();
    }
  };
  int resolve_adapter(Request&) { return 0; }
  void choose_drafter(Job&) {}
  void limit_thinking(Job&) {}
  bool attach_images(Job&) { return true; }
  std::string model_of(const Job&) { return "fake"; }

  Model model_;
  struct {
    const Model *tok, *engine;
    bool vision = false, repetition_completed = false, late_reminders = false;
    const char* unsupported_image_backend = nullptr;
    int keepalive_ms = 15000;
    RepetitionDetection repetition = kRepetitionDefault;
  } ctx_{&model_, &model_};
  Scheduler scheduler_;
  std::shared_ptr<Exchange> ex_;
  proxygen::ResponseHandler* downstream_;
  folly::IOBufQueue body_{folly::IOBufQueue::cacheChainLength()};
  std::string waiting_body_;
  bool too_large_ = false;
  RequestIdentity identity_;
};
}  // namespace ragon::serve

namespace {

// A tool group of Codex and a hosted tool, twice: the model is offered neither, and the log names each once.
int test_responses_dropped_tools() {
  std::FILE* log = std::tmpfile();
  int sockets[2];
  const int kept = ::dup(STDERR_FILENO);
  if (!log || kept < 0 || ::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
    throw std::system_error(errno, std::generic_category(), "the test's log and sockets");
  std::fflush(stderr);
  ::dup2(::fileno(log), STDERR_FILENO);
  {
    folly::EventBase event_base;
    proxygen::Connection connection(sockets[0]);
    for (int i = 0; i < 2; ++i) {
      proxygen::ResponseHandler downstream(&connection, true);
      auto ex = std::make_shared<Exchange>();
      ex->downstream = &downstream;
      ex->evb = &event_base;
      const std::string body = R"({"model":"fixture","input":"test","tools":[{"type":"web_search"},{"type":"namespace",
        "name":"multi_agent","tools":[{"type":"function","name":"spawn_agent"}]}]})";
      ragon::serve::ResponsesRoute(ex, body, "stop").generate_responses();
      while (event_base.run_one(std::chrono::milliseconds(0))) {}
      if (!downstream.eom_sent()) std::abort();
      event_base.clear();
    }
  }
  std::fflush(stderr);
  ::dup2(kept, STDERR_FILENO);
  ::close(kept);
  ::close(sockets[1]);
  std::rewind(log);
  std::string said;
  for (int c; (c = std::fgetc(log)) != EOF;) said += char(c);
  std::fclose(log);
  check(said == "responses: tools of these types are not offered to the model: \"namespace\", \"web_search\" (each is "
                "named once)\n", "the log names the tools the model is not offered once: " + said);
  return failures ? 1 : 0;
}

int test_responses_finish(const std::string& finish) {
  int sockets[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
    throw std::system_error(errno, std::generic_category(), "socketpair");
  std::string wire;
  {
    folly::EventBase event_base;
    proxygen::Connection connection(sockets[0]);
    proxygen::ResponseHandler downstream(&connection, true);
    auto ex = std::make_shared<Exchange>();
    ex->downstream = &downstream;
    ex->evb = &event_base;
    const std::string body = R"({"model":"fixture","input":"test","stream":true,"max_output_tokens":8,
      "reasoning":{"effort":"none"},"tools":[{"type":"function","name":"write","parameters":{"type":"object",
      "properties":{"text":{"type":"string"}}}}]})";
    ragon::serve::ResponsesRoute(ex, body, finish).generate_responses();
    while (event_base.run_one(std::chrono::milliseconds(0))) {}
    if (!downstream.eom_sent() || downstream.failed()) std::abort();
    event_base.clear();
  }
  char chunk[4096];
  ssize_t n;
  while ((n = ::read(sockets[1], chunk, sizeof chunk)) > 0) wire.append(chunk, size_t(n));
  ::close(sockets[1]);
  if (n < 0 || !wire.starts_with("HTTP/1.0 200 ")) std::abort();

  std::string terminal_event, text, arguments;
  json terminal;
  int completed_calls = 0, terminal_events = 0;
  for (size_t pos = 0; (pos = wire.find("\nevent: ", pos)) != std::string::npos;) {
    const size_t kind_start = pos + 8;
    const size_t kind_end = wire.find('\n', kind_start);
    const std::string kind = wire.substr(kind_start, kind_end - kind_start);
    const size_t data_start = kind_end + 7;
    const size_t data_end = wire.find('\n', data_start);
    const json data = json::parse(wire.substr(data_start, data_end - data_start));
    pos = data_end;
    if (kind == "response.output_text.delta") text += data.at("delta").get<std::string>();
    if (kind == "response.output_item.done" && data.at("item").at("type") == "function_call") {
      const auto& item = data.at("item");
      if (item.at("status") == "completed") ++completed_calls;
      arguments = item.at("arguments");
    }
    if (kind == "response.completed" || kind == "response.incomplete") {
      ++terminal_events;
      terminal_event = kind;
      terminal = data.at("response");
    }
  }
  if (terminal_events != 1 || !text.starts_with("Before the call.\n")) std::abort();

  if (finish != "stop") {  // cut at the limit, or stopped by the model itself
    const std::string reason = finish == "length" ? "max_output_tokens" : "malformed_tool_call";
    check(terminal_event == "response.incomplete", "expected response.incomplete, got " + terminal_event);
    check(terminal.at("status") == "incomplete" &&
              terminal.at("incomplete_details").at("reason") == reason &&
              terminal.at("usage").at("output_tokens") == 8,
          "last token carries the reason and usage");
    check(completed_calls == 0, "unfinished tool call is never completed");
    check(text == "Before the call.\n", "only prose survives, got: " + text);
  } else {
    check(terminal_event == "response.completed" && terminal.at("status") == "completed" &&
              !terminal.contains("incomplete_details"),
          "ordinary stop emits response.completed");
    check(completed_calls == 1 && text == "Before the call.\n" &&
              arguments == R"({"text":"quotes </tool_call> and </function></tool_call> here"})",
          "ordinary stop delivers the complete tool call, got: " + arguments);
  }
  return failures ? 1 : 0;
}

// What the handlers of one server are given.
struct Setup {
  SpanRecords spans;
  bool vision = false;
  bool no_memory = false;  // every allocation of the span's code fails
  std::atomic<int> open{0};  // handlers that wait for their response to end
};

// A handler with a fake model behind it, on the exchange and the span calls of ragon-serve: it says the request's body
// back in two events from another thread, as the engine's thread does, and ends as the path asks.
class Fake : public proxygen::RequestHandler {
 public:
  explicit Fake(Setup& setup) : setup_(setup) {}
  void onRequest(std::unique_ptr<proxygen::HTTPMessage> m) noexcept override {
    path_ = m->getPath();
    if (setup_.spans) telemetry([&] { ragon::serve::make_traced(ex_, m->getHeaders()); });
    ex_->downstream = downstream_;
    ex_->evb = folly::EventBaseManager::get()->getEventBase();
  }
  void onBody(std::unique_ptr<folly::IOBuf> b) noexcept override { body_ += b->data(); }
  void onEOM() noexcept override {
    using proxygen::ResponseBuilder;
    telemetry([&] { ragon::serve::open_span(*ex_, setup_.spans, [] { return false; }); });
    if (path_ == "/refuse") {
      ResponseBuilder(downstream_).status(400, "Bad Request").body(body_).sendWithEOM();
      return;
    }
    if (path_ == "/queued") {  // nothing written yet
      if (RequestSpan* span = ragon::serve::span_of(*ex_)) span->admitted();
      setup_.open++;
      return;
    }
    if (path_ == "/slow" || path_ == "/slow-answered") {  // onEOM() is still at work long after the stop
      if (RequestSpan* span = ragon::serve::span_of(*ex_)) span->admitted();
      if (path_ == "/slow-answered") ResponseBuilder(downstream_).status(200, "OK").body(body_).sendWithEOM();
      setup_.open++;
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
      return;
    }
    if (path_ == "/v1/responses") {  // admitted, then the page pool is full
      ragon::serve::ResponsesRoute(ex_, body_, "", setup_.vision).generate_responses();
      return;
    }
    ResponseBuilder(downstream_).status(200, "OK").send();
    if (RequestSpan* span = ragon::serve::span_of(*ex_)) span->admitted();
    std::thread([ex = ex_, path = path_, body = body_, &setup = setup_] {
      using ragon::serve::post;
      using ragon::serve::span_of;
      if (path == "/flood") {  // more than the sockets hold: the write waits for a client that does not read
        setup.open++;
        post(ex, [](proxygen::ResponseHandler* d) { ResponseBuilder(d).body(std::string(64 << 20, 'x')).send(); });
        return;
      }
      for (int i = 0; i < 2; ++i)
        post(ex, [body](proxygen::ResponseHandler* d) { ResponseBuilder(d).body("data: " + body + "\n\n").send(); });
      if (path == "/error") {
        if (RequestSpan* span = span_of(*ex)) span->failed("server_error");
        post(ex, [body](proxygen::ResponseHandler* d) { ResponseBuilder(d).body("data: error " + body + "\n\n").sendWithEOM(); });
      }
      if (path == "/stream" || path == "/late") {
        if (RequestSpan* span = span_of(*ex)) span->output_tokens(2);
        ragon::serve::end_stream(ex, "data: [DONE]\n\n");
      }
      if (path == "/hold") setup.open++;  // never ends its response
    }).detach();
  }
  void onUpgrade(proxygen::UpgradeProtocol) noexcept override {}
  void requestComplete() noexcept override { finish(true); }
  void onError(proxygen::ProxygenError) noexcept override { finish(false); }

 private:
  // no_memory: "/late" has memory for its span and none for its record, the others have none from the start.
  template <typename F>
  void telemetry(F&& call, bool last = false) {
    if (setup_.no_memory && (last || path_ != "/late")) t_fails = 0;
    call();
    t_fails = -1;
  }
  void finish(bool delivered) {
    if (RequestSpan* span = ragon::serve::span_of(*ex_)) telemetry([&] { span->close(delivered); }, true);
    ex_->downstream = nullptr;
    delete this;
  }
  Setup& setup_;
  std::string path_, body_;
  std::shared_ptr<Exchange> ex_ = std::make_shared<Exchange>();
};

class FakeFactory : public proxygen::RequestHandlerFactory {
 public:
  explicit FakeFactory(Setup& setup) : setup_(setup) {}
  void onServerStart(folly::EventBase*) noexcept override {}
  void onServerStop() noexcept override {}
  proxygen::RequestHandler* onRequest(proxygen::RequestHandler*, proxygen::HTTPMessage*) noexcept override {
    return new Fake(setup_);
  }

 private:
  Setup& setup_;
};

// The built-in HTTP front with the fake model behind it.
class FakeServer {
 public:
  explicit FakeServer(Setup& setup) : server_(options(setup)) {
    server_.bind({{folly::SocketAddress("127.0.0.1", 0), proxygen::HTTPServer::Protocol::HTTP}});
    thread_ = std::thread([this] { server_.start(); });
  }
  ~FakeServer() { stop(); }
  void stop() {
    server_.stop();
    if (thread_.joinable()) thread_.join();
  }
  uint16_t port() const { return server_.port(); }

 private:
  static proxygen::HTTPServerOptions options(Setup& setup) {
    proxygen::HTTPServerOptions o;
    o.handlerFactories = proxygen::RequestHandlerChain().addThen<FakeFactory>(setup).build();
    return o;
  }
  proxygen::HTTPServer server_;
  std::thread thread_;
};

// A client that has sent its request.
int asked(uint16_t port, const std::string& path, const std::string& body, const char* connection = "close") {
  const int s = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) return s;
  const std::string r = "POST " + path + " HTTP/1.1\r\nHost: a\r\nConnection: " + connection + "\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\n\r\n" + body;
  ::send(s, r.data(), r.size(), 0);
  return s;
}

// The response's bytes until the server closes, or until `until` was read and the client goes away.
std::string ask(uint16_t port, const std::string& path, const std::string& body, const std::string& until = "") {
  const int s = asked(port, path, body);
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
    Setup setup;
    if (on) setup.spans = [to = std::make_shared<SpanSender>(path)](std::string_view r) { to->send(r); };
    FakeServer server(setup);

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
  }
  check(answers[0] == answers[1] && answers[0][0].find("[DONE]") != std::string::npos,
        "the responses are the same bytes with the span on and off");
}

// The span's code gets no memory, at the start of a request or for its record: the answer is the same, without a record.
void test_answers_without_memory() {
  std::string answers[2];
  for (const bool broken : {false, true}) {
    std::atomic<int> records{0};
    Setup setup;
    setup.spans = [&](std::string_view r) {
      const std::string copy(r);
      ++records;
    };
    setup.no_memory = broken;
    FakeServer server(setup);
    for (const char* path : {"/stream", "/late"}) answers[broken] += ask(server.port(), path, "hello");
    server.stop();
    check(records == (broken ? 0 : 2), std::string(broken ? "no memory for a span: " : "with memory: ") +
                                           std::to_string(records) + " records of 2 requests");
  }
  check(answers[0] == answers[1] && answers[0].find("[DONE]") != std::string::npos,
        "a healthy answer is the same when its span gets no memory");
}

double seconds(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Ends the program with `what` when this still lives after a minute: names a wait that does not end, and is no limit for
// a machine that is slow.
class Ends {
 public:
  explicit Ends(std::string what) : thread_([this, what = std::move(what)] {
    std::unique_lock<std::mutex> l(mu_);
    if (cv_.wait_for(l, std::chrono::seconds(60), [this] { return over_; })) return;
    std::printf("FAIL %s: it has not ended\n", what.c_str());
    std::fflush(stdout);
    std::_Exit(1);
  }) {}
  ~Ends() {
    {
      std::lock_guard<std::mutex> l(mu_);
      over_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool over_ = false;
  std::thread thread_;
};

// A stop while clients are connected: one whose answer is running, one that waits in the queue, and one that does not
// read and blocks its write. Each is closed once before the server returns. No client reads or goes until then, and the
// server gives a client 30 minutes, so a stop that waited for them would not end. One that gives them time first is seen
// by the turns that go by while no record is being written: those of a thread that a busy machine holds up as well.
void test_stop(const std::string& path) {
  Writer writer(path);
  SpanSender sender(path);
  std::atomic<int> closed{0};
  std::mutex one;
  std::atomic<int> turns{0}, all_closed{0}, all_written{0};
  Setup setup;
  setup.spans = [&](std::string_view r) {
    if (++closed == 3) all_closed = turns.load();
    std::lock_guard<std::mutex> l(one);  // apart, so that none finds the sender's lock taken; slow, as on a busy machine
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    sender.send(r);
    all_written = turns.load();
  };
  std::vector<int> clients;
  int at_return = 0, waited = 0;
  {
    FakeServer server(setup);
    for (const char* route : {"/hold", "/queued", "/flood"}) clients.push_back(asked(server.port(), route, "hello"));
    for (int i = 0; i < 500 && setup.open < 3; ++i) std::this_thread::sleep_for(kTick);
    // The flood has made its 64 MiB and is writing them: that work is no part of the stop.
    for (int i = 0, n = 0; i < 6000 && n < 65536; ++i, ::ioctl(clients[2], FIONREAD, &n))
      std::this_thread::sleep_for(kTick);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // it fills the sockets
    check(setup.open == 3 && closed == 0, "three requests are open before the stop");
    {
      const Ends ends("a stop with the clients connected");
      std::atomic<bool> stopped{false};
      std::thread clock([&] {
        for (; !stopped; ++turns) std::this_thread::sleep_for(std::chrono::milliseconds(50));
      });
      const int from = turns;
      server.stop();
      waited = all_closed - from + turns - all_written;
      at_return = closed;
      stopped = true;
      clock.join();
    }
    sender.finish();
  }
  check(at_return == 3, "a stop with the clients connected closes " + std::to_string(at_return) + " of 3 spans before it returns");
  check(waited < 20, "a stop waits " + std::to_string(waited) + " turns of 50 ms, under 20, beside the records");
  auto got = writer.frames(3, 1000);
  long cancelled = 0;
  for (const json& f : got) cancelled += in_schema(f) && f["outcome"] == "cancelled";
  check(got.size() == 3 && cancelled == 3, "the writer has " + std::to_string(cancelled) + " cancelled spans in " +
                                               std::to_string(got.size()) + " frames");
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  for (const int s : clients) ::close(s);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  check(closed == 3, "none is closed again when its client leaves");
}

// A stop while two handlers are inside onEOM(), one with nothing answered and one whose client has the whole answer: the
// server returns once both are done, so neither uses what its caller destroys next, and both records arrive.
void test_stop_waits_for_handlers(const std::string& path) {
  Writer writer(path);
  SpanSender sender(path);
  std::atomic<int> closed{0};
  Setup setup;
  setup.spans = [&](std::string_view r) {
    if (closed++) std::this_thread::sleep_for(std::chrono::milliseconds(20));  // apart: neither finds the lock taken
    sender.send(r);
  };
  int at_return = 0;
  std::string answer;
  {
    FakeServer server(setup);
    const int waits = asked(server.port(), "/slow", "hello");
    answer = ask(server.port(), "/slow-answered", "hello", "\r\n\r\nhello");
    for (int i = 0; i < 100 && setup.open < 2; ++i) std::this_thread::sleep_for(kTick);
    server.stop();
    at_return = closed;
    sender.finish();
    ::close(waits);
    for (int i = 0; i < 300 && closed < 2; ++i) std::this_thread::sleep_for(kTick);  // they use `setup`
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  check(setup.open == 2 && answer.find("hello") != answer.npos, "two handlers are at work, one with its answer read");
  check(at_return == 2, "the server returned after " + std::to_string(at_return) + " of 2 handlers at work were done");
  std::multiset<std::string> outcomes;
  for (const json& f : writer.frames(2, 1000)) outcomes.insert(f.value("outcome", f.dump()));
  check(outcomes == std::multiset<std::string>{"cancelled", "ok"}, "both records arrive: " + json(outcomes).dump());
}

// Replay a growing history over HTTP. The scheduler reports the prompt it actually received.
void test_picture_history() {
  Setup setup;
  setup.vision = true;
  FakeServer server(setup);
  for (const auto [count, omitted] : {std::pair{64, 0}, {65, 16}, {66, 16}, {80, 16}, {81, 32}, {200, 144}}) {
    json input = json::array({{{"role", "user"}, {"content", "Inspect the screenshots."}}});
    std::vector<std::string> kept;
    std::string expected_parts;
    for (int i = 0; i < count; ++i) {
      const std::string url = "picture-" + std::to_string(i), label = "frame " + std::to_string(i) + ": ";
      json parts = json::array({{{"type", "input_text"}, {"text", label}}, {{"type", "input_image"}, {"image_url", url}}});
      input.push_back({{"type", "function_call_output"}, {"call_id", "view"}, {"output", parts}});
      expected_parts += label;
      if (i < omitted) expected_parts += "[older image omitted]";
      else {
        expected_parts += "<|vision_start|><|image_pad|><|vision_end|>";
        kept.push_back(url);
      }
      expected_parts += '\n';
    }
    const std::string notice = "Omitted " + std::to_string(omitted) + " older images from this request.";
    const bool compact = count == 200;
    input.push_back({{"role", "user"}, {"content", compact ? "Summarize the conversation." : "Continue."}});
    json body = {{"input", input}, {"reasoning", {{"effort", "none"}}},
                 {"client_metadata", {{"request_kind", compact ? "compaction" : "turn"}}}};
    const std::string raw = ask(server.port(), "/v1/responses", body.dump());
    const auto split = raw.find("\r\n\r\n");
    const auto out = split == raw.npos ? json() : json::parse(raw.substr(split + 4), nullptr, false);
    bool ok = raw.starts_with("HTTP/1.1 200 ") && out.contains("output") && !out["output"].empty();
    if (ok) {
      const auto& items = out["output"];
      const auto state = json::parse(items.back().at("content").at(0).at("text").get<std::string>(), nullptr, false);
      ok = state.contains("urls") && state["urls"] == kept && items.size() == 1;
      const std::string prompt = state.value("prompt", "");
      std::istringstream lines(expected_parts);
      size_t pos = 0;
      for (std::string part; std::getline(lines, part);) {
        const size_t found = prompt.find(part, pos);
        if (found == prompt.npos) { ok = false; break; }
        pos = found + part.size();
      }
      ok = ok && (omitted ? out.value("warning", "") == notice : !out.contains("warning"));
    }
    check(ok, std::to_string(count) + " pictures: ordered images, history text and response warning");
    if (compact) {
      body["stream"] = true;
      const std::string stream = ask(server.port(), "/v1/responses", body.dump());
      const std::string prefix = "event: response.completed\ndata: ";
      const auto at = stream.find(prefix);
      json completed;
      if (at != stream.npos) {
        const auto start = at + prefix.size();
        completed = json::parse(stream.substr(start, stream.find('\n', start) - start)).at("response");
      }
      check(completed.contains("warning") && completed["warning"] == notice && completed.at("output").size() == 1,
            "streamed compaction carries the warning on its completed response");
    }
  }
}

// The client stores every output item and sends it back: an answer's image notice must not pile up in the history.
void test_picture_replay() {
  Setup setup;
  setup.vision = true;
  FakeServer server(setup);
  json input = json::array({{{"role", "user"}, {"content", "Inspect the screenshots."}}});
  std::string prompt;
  for (int i = 0; i < 70; ++i) {
    input.push_back({{"type", "function_call_output"}, {"call_id", "view"},
                     {"output", json::array({{{"type", "input_image"}, {"image_url", "picture-" + std::to_string(i)}}})}});
    if (i < 63) continue;  // 64 pictures in the first request, one more in each later one
    const std::string raw = ask(server.port(), "/v1/responses", json{{"input", input}, {"reasoning", {{"effort", "none"}}}}.dump());
    const auto split = raw.find("\r\n\r\n");
    const auto out = split == raw.npos ? json() : json::parse(raw.substr(split + 4), nullptr, false);
    if (!out.contains("output") || out["output"].empty()) return check(false, std::to_string(i + 1) + " pictures are answered");
    json items = out["output"];
    prompt = json::parse(items.back()["content"][0]["text"].get<std::string>())["prompt"];
    items.back()["content"][0]["text"] = "Next.";  // the fake's answer is its own prompt
    for (const json& item : items) input.push_back(item);
  }
  size_t notices = 0;
  for (size_t at = 0; (at = prompt.find("older images from this request", at)) != prompt.npos; ++at) ++notices;
  check(notices == 0, "a replayed history holds no image notice (" + std::to_string(notices) + " after 6 requests above the limit)");
}

// An error after the request went to the scheduler, on the Responses route.
void test_responses_error(const std::string& path) {
  Writer writer(path);
  Setup setup;
  setup.spans = [to = std::make_shared<SpanSender>(path)](std::string_view r) { to->send(r); };
  FakeServer server(setup);
  const std::string streamed = ask(server.port(), "/v1/responses", R"({"input":"hello","stream":true})"),
                    whole = ask(server.port(), "/v1/responses", R"({"input":"hello"})");
  const size_t created = streamed.find("event: response.created\n"), failed = streamed.find("event: response.failed\n");
  check(created != streamed.npos && failed != streamed.npos && created < failed &&
            streamed.find(R"("status":"failed")", failed) != streamed.npos &&
            streamed.find(R"("error":{"code":"kv_pool_exhausted","message":"the pool is full"})", failed) != streamed.npos &&
            streamed.find(R"("sequence_number":1)", failed) != streamed.npos,
        "a streamed response ends in response.failed");
  check(whole.rfind("HTTP/1.1 500 ", 0) == 0 && whole.find(R"("code":"kv_pool_exhausted")") != whole.npos,
        "one that is not streamed is an HTTP error");
  const auto got = writer.frames(2, 1000);
  check(got.size() == 2, "two records of two failed responses");
  for (const json& r : got)
    check(in_schema(r) && r["outcome"] == "error" && r.value("error_kind", "") == "resource_exhausted" && !r.contains("count"),
          "a response that failed after its admission: " + r.dump());
}

// Without --telemetry, a request on an open connection takes no lock in the HTTP front: a lock there is one for all.
void test_off_takes_no_lock() {
  Setup setup;
  FakeServer server(setup);
  const int s = asked(server.port(), "/refuse", "hello", "keep-alive");
  auto answered = [&] {
    std::string in;
    char buf[4096];
    while (in.find("\r\n\r\nhello") == in.npos) {
      const ssize_t n = ::recv(s, buf, sizeof buf, 0);
      if (n <= 0) return false;
      in.append(buf, size_t(n));
    }
    return true;
  };
  bool all = answered();
  const std::string again = "POST /refuse HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\n\r\nhello";
  const long before = g_locks;
  for (int i = 0; i < 100 && all; ++i) all = ::send(s, again.data(), again.size(), 0) > 0 && answered();
  const long locks = g_locks - before;
  ::close(s);
  check(all && locks == 0, "off: 100 requests on one connection take " + std::to_string(locks) + " locks");
}

long count(const std::vector<json>& frames, const char* reason) {
  long n = 0;
  for (const json& f : frames)
    if (f.contains("dropped")) n += f["dropped"].value(reason, 0L);
  return n;
}

// Until the sender's new thread waits for a record: before that it may hold the lock, and a record sent then is dropped.
void started() { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }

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
    check(got.size() == 2 && count(got, "unavailable") + count(got, "queue_full") == 3 && got.back()["n"] == 1,
          "the writer is told of 3 records dropped before it ran");
  }
  {  // the writer is replaced: the next record goes to the new one
    SpanSender sender(path);
    started();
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
  {  // the sender's thread is stopped while it holds the lock: a request does not wait for it, and its record is counted
    Writer writer(path);
    SpanSender sender(path);
    started();
    t_main = true;
    g_hold = true;
    sender.send("{\"n\":5}");
    t_main = false;
    for (int i = 0; i < 500 && !g_held; ++i) std::this_thread::sleep_for(kTick);
    check(g_held, "the sender's thread holds its lock");
    const auto t0 = std::chrono::steady_clock::now();
    sender.send("{\"n\":6}");
    const double waited = seconds(t0);
    check(waited < 0.1, "a send while the lock is held took " + std::to_string(waited) + " s");
    sender.finish();
    const auto got = writer.frames(2);
    check(got.size() == 2 && count(got, "queue_full") == 1, "the record it could not queue is counted when the sender ends");
    sender.send("{\"n\":7}");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    check(writer.frames(0).size() == 2, "a record after the end is not sent");
  }
  {  // no memory for the record
    Writer writer(path);
    SpanSender sender(path);
    started();
    t_fails = 0;
    sender.send("{\"n\":\"a record longer than a string holds in itself\"}");
    t_fails = -1;
    sender.send("{\"n\":8}");
    const auto got = writer.frames(2);
    check(got.size() == 2 && count(got, "queue_full") == 1 && got.back()["n"] == 8, "a record there is no memory for is counted");
  }
  {  // a drop with no record after it
    Writer writer(path);
    SpanSender sender(path);
    t_fails = 0;
    sender.send("{\"n\":\"a record longer than a string holds in itself\"}");
    t_fails = -1;
    sender.finish();
    check(count(writer.frames(1, 1000), "queue_full") == 1, "the last drops are told when the sender ends");
  }
  {  // the end waits for the records still queued: the server's process ends soon after it
    Writer writer(path, false);
    SpanSender sender(path);
    const std::string record = "{\"n\":\"" + std::string(4000, 'x') + "\"}";
    for (int i = 0; i < 100; ++i) {  // more than the socket and the queue hold: the rest is counted
      sender.send(record);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::thread late([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      writer.read_now();
    });
    const auto t0 = std::chrono::steady_clock::now();
    sender.finish();
    const double waited = seconds(t0);
    late.join();
    check(waited > 0.1 && waited < 0.9, "the end waited " + std::to_string(waited) + " s for a writer that reads after 0.2 s");
    long records = 0;
    const auto got = writer.frames(100, 1000);
    for (const json& f : got) records += f.contains("n");
    check(records + count(got, "queue_full") + count(got, "unavailable") == 100 && records > 0,
          std::to_string(records) + " of 100 records arrive and the others are counted");
  }
  {  // a writer that takes no connection: each record waits a second for it, and the whole end has one second
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0), first = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    const bool full = ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && ::listen(fd, 0) == 0 &&
                      ::connect(first, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0;  // the one place in its queue
    auto sender = std::make_unique<SpanSender>(path);
    for (int i = 0; i < 6; ++i) {
      sender->send("{\"n\":9}");
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto t0 = std::chrono::steady_clock::now();
    sender->finish();
    const double once = seconds(t0);
    sender.reset();
    const double both = seconds(t0);
    check(full && once > 0.9 && both < 1.3, "with a stalled writer finish() took " + std::to_string(once) +
                                                " s, with the destructor " + std::to_string(both) + " s");
    ::close(first);
    ::close(fd);
    ::unlink(path.c_str());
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
#ifndef _WIN32
  if (std::string_view(argv[1]) == "length" || std::string_view(argv[1]) == "stop" ||
      std::string_view(argv[1]) == "unfinished")
    return test_responses_finish(argv[1]);
  if (std::string_view(argv[1]) == "dropped") return test_responses_dropped_tools();
  if (std::string(argv[1]) == "--picture-history") {
    test_picture_history();
    test_picture_replay();
    return failures ? 1 : 0;
  }
#endif
  std::ifstream in(argv[1]);
  const json vectors = json::parse(in);
  test_traceparent(vectors);
  test_outcomes();
  test_context();
  test_count();
  test_endpoint();
  test_off_costs_nothing();
  test_failed_allocations();
#ifndef _WIN32
  const std::string dir = make_temp_dir("ragon-span");
  const std::string path = dir + "/engine.sock";
  if (path.size() >= sizeof(sockaddr_un{}.sun_path)) {  // 108 bytes on Linux, 104 on macOS
    ::rmdir(dir.c_str());
    no_temp_dir("use the test socket", path, ENAMETOOLONG);
  }
  test_requests(path, vectors);
  test_answers_without_memory();
  test_off_takes_no_lock();
  test_responses_error(path);
  test_picture_history();
  test_picture_replay();
  test_stop(path);
  test_stop_waits_for_handlers(path);
  test_sender(path);
  ::rmdir(dir.c_str());
#endif
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
