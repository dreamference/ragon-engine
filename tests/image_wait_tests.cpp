// image_wait_tests: a request whose pictures wait for room is answered exactly once, on ragon-serve's own handler code and
// the built-in HTTP front, without a GPU.
//
// The handler's members that wait, answer and end, and its Responses route, are the text of src/serve/main.cpp, which
// tests/route_text.py copies into this build. The model is a fake that reads a prompt and says one word. The room itself
// is tested in tests/vision_input_tests.cpp.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "serve/exchange.hpp"
#include "serve/image_input.hpp"
#include "serve/replies.hpp"

namespace ragon::serve {
using proxygen::ResponseBuilder;
#include "handler_parts.hpp"

constexpr int kPad = 7;

struct Job {
  Request req;
  std::vector<int> prompt;
  std::vector<PromptImage> images;
  std::chrono::steady_clock::time_point received = std::chrono::steady_clock::now();
  JobSink sink;
  std::shared_ptr<std::atomic<bool>> cancelled;
  int lora = 0;
};

struct Model {
  int max_context() const { return 64; }
  mutable std::atomic<bool> read{false};  // a prompt was: its request is about to ask for room
  std::vector<int> encode(const std::string& text) const {  // one token, and one for each picture
    static const std::string pad = "<|image_pad|>";
    std::vector<int> out = {1};
    for (size_t at = 0; (at = text.find(pad, at)) != std::string::npos; at += pad.size()) out.push_back(kPad);
    read = true;
    return out;
  }
};

// The engine's thread: it reads a job's pictures, gives their room back, and then answers.
class Scheduler {
 public:
  ~Scheduler() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  void submit(Job job) {
    ++jobs;
    {
      std::lock_guard<std::mutex> l(mu_);
      queue_.push_back(std::move(job));
    }
    cv_.notify_one();
  }
  std::atomic<int> jobs{0};

 private:
  void run() {
    std::unique_lock<std::mutex> l(mu_);
    while (true) {
      cv_.wait(l, [this] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;
      Job job = std::move(queue_.front());
      queue_.pop_front();
      l.unlock();
      job.images.clear();
      job.sink.text("ready");
      job.sink.done("stop", int(job.prompt.size()), 1, 0, 0, "");
      l.lock();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> queue_;
  bool stop_ = false;
  std::thread thread_{[this] { run(); }};
};

struct Context {
  Context() { processor.min_pixels = 32 * 32; }  // a picture of 32 x 32 is one token
  Model model;
  const Model *tok = &model, *engine = &model;
  bool vision = true, repetition_completed = false;
  const char* unsupported_image_backend = nullptr;
  bool late_reminders = false;
  int image_pad = kPad, keepalive_ms = 0;
  RepetitionDetection repetition = kRepetitionDefault;
  ImageRegistry registry;
  ImageRegistry* images = &registry;
  ProcessorConfig processor;
  ImageRoom room{1};
  ImageRoom* image_room = &room;
  Scheduler scheduler;
  std::atomic<bool> waited{false};  // the last request that was read had to wait
};

class Handler : public proxygen::RequestHandler {
 public:
  explicit Handler(Context& ctx) : ctx_(ctx), scheduler_(ctx.scheduler) {}
  void onRequest(std::unique_ptr<proxygen::HTTPMessage>) noexcept override {
    ex_->downstream = downstream_;
    ex_->evb = folly::EventBaseManager::get()->getEventBase();
  }
  void onBody(std::unique_ptr<folly::IOBuf> body) noexcept override { body_.append(std::move(body)); }
  void onEOM() noexcept override {
    answer();
    ctx_.waited = image_hold_ != nullptr;
  }
  void onUpgrade(proxygen::UpgradeProtocol) noexcept override {}
  void requestComplete() noexcept override { finish(true); }
  void onError(proxygen::ProxygenError) noexcept override { finish(false); }

 private:
#include "image_wait.hpp"

#include "generate_responses.hpp"

  void route() { generate_responses(); }
  int resolve_adapter(Request&) { return 0; }
  void choose_drafter(Job&) {}
  void limit_thinking(Job&) {}
  std::string model_of(const Job&) { return "fake"; }

  Context& ctx_;
  Scheduler& scheduler_;
  RequestIdentity identity_;
  folly::IOBufQueue body_{folly::IOBufQueue::cacheChainLength()};
  bool too_large_ = false;
  std::shared_ptr<ImageRoom::Hold> image_hold_;
  std::string waiting_body_;
  std::optional<std::chrono::steady_clock::time_point> waits_since_;
  std::shared_ptr<Exchange> ex_ = std::make_shared<Exchange>();
};

class Factory : public proxygen::RequestHandlerFactory {
 public:
  explicit Factory(Context& ctx) : ctx_(ctx) {}
  void onServerStart(folly::EventBase*) noexcept override {}
  void onServerStop() noexcept override {}
  proxygen::RequestHandler* onRequest(proxygen::RequestHandler*, proxygen::HTTPMessage*) noexcept override { return new Handler(ctx_); }

 private:
  Context& ctx_;
};
}  // namespace ragon::serve

namespace {

using ragon::serve::Context;
using ragon::serve::ImageRoom;

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  failures += !ok;
}

// A PNG of 32 x 32, one colour; its first 44 characters are the header, with no pixels behind it.
const std::string kPicture = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAJ0lEQVR42u3NMQ0AAAwDoOqsfyFVsWMJGCA9FoFAIBAIBAKBQPAlGAvbOD0EMcdvAAAAAElFTkSuQmCC";
const std::string kBroken = kPicture.substr(0, 44);

class Server {
 public:
  Server() : server_(options(ctx)) {
    server_.bind({{folly::SocketAddress("127.0.0.1", 0), proxygen::HTTPServer::Protocol::HTTP}});
    thread_ = std::thread([this] { server_.start(); });
  }
  ~Server() {
    server_.stop();
    thread_.join();
  }

  // A client that has sent a request with one picture; -1 when it could not.
  int ask(const std::string& picture, bool stream) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(server_.port());
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    const std::string body = std::string(R"({"stream":)") + (stream ? "true" : "false") +
                             R"(,"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,)" +
                             picture + R"("}]}]})";
    const std::string r = "POST /v1/responses HTTP/1.1\r\nHost: a\r\nConnection: close\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && ::send(s, r.data(), r.size(), 0) == ssize_t(r.size())) return s;
    ::close(s);
    return -1;
  }

  Context ctx;

 private:
  static proxygen::HTTPServerOptions options(Context& ctx) {
    proxygen::HTTPServerOptions o;
    o.handlerFactories = proxygen::RequestHandlerChain().addThen<ragon::serve::Factory>(ctx).build();
    return o;
  }
  proxygen::HTTPServer server_;
  std::thread thread_;
};

// All that the server sends until it closes; a wait of 20 s without a byte ends it.
std::string rest(int s) {
  timeval limit{20, 0};
  ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
  std::string in;
  char buf[4096];
  for (ssize_t n; (n = ::recv(s, buf, sizeof buf, 0)) > 0;) in.append(buf, size_t(n));
  ::close(s);
  return in;
}

int count(const std::string& in, const std::string& what) {
  int n = 0;
  for (size_t at = 0; (at = in.find(what, at)) != std::string::npos; at += what.size()) ++n;
  return n;
}

// One complete answer and no error in it.
bool answered(const std::string& in, bool stream) {
  return in.rfind("HTTP/1.1 200", 0) == 0 && count(in, "HTTP/1.1 ") == 1 && count(in, "\"error\":{") == 0 &&
         count(in, stream ? "event: response.completed" : "\"status\":\"completed\"") >= 1 &&
         (!stream || (count(in, "event: response.completed") == 1 && in.size() >= 5 && in.compare(in.size() - 5, 5, "0\r\n\r\n") == 0));
}

// The whole room comes back, and is all there is: every request gave back what it had, once.
void expect_room_back(ImageRoom& room, const std::string& after) {
  std::atomic<bool> called{false};
  std::shared_ptr<ImageRoom::Hold> whole, more;
  bool has = room.enter(1, [&] { called = true; }, whole);
  for (int i = 0; i < 2000 && !has; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    has = called;
  }
  expect(has && !room.enter(1, [] {}, more), "the room is free once after " + after);
}

void pause() { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }

void test_one_at_a_time() {
  Server s;
  std::shared_ptr<ImageRoom::Hold> full;
  expect(s.ctx.room.enter(1, [] {}, full), "the room is taken");
  const int plain = s.ask(kPicture, false), stream = s.ask(kPicture, true);
  pause();
  char c;
  expect(s.ctx.scheduler.jobs == 0 && ::recv(plain, &c, 1, MSG_DONTWAIT) < 0 && ::recv(stream, &c, 1, MSG_DONTWAIT) < 0,
         "two requests wait, with no byte sent");
  full.reset();
  const std::string a = rest(plain), b = rest(stream);
  expect(answered(a, false), "the one that waited is answered: " + a.substr(0, 300));
  expect(answered(b, true), "and the stream: " + b.substr(0, 300));
  expect(s.ctx.scheduler.jobs == 2, "each ran once");
  expect_room_back(s.ctx.room, "requests that were served");

  expect(s.ctx.room.enter(1, [] {}, full), "the room is taken again");
  const int left = s.ask(kPicture, false);
  pause();
  ::close(left);
  pause();  // the server looks for a client that left every 100 ms
  const int broken = s.ask(kBroken, false), next = s.ask(kPicture, false);
  pause();
  full.reset();
  const std::string refused = rest(broken);
  expect(refused.rfind("HTTP/1.1 400", 0) == 0 && count(refused, "HTTP/1.1 ") == 1 && count(refused, "invalid_image") == 1,
         "a picture that breaks off is refused once, after its wait: " + refused.substr(0, 300));
  expect(answered(rest(next), false) && s.ctx.scheduler.jobs == 3, "the next one is served, the one that left never ran");
  expect_room_back(s.ctx.room, "a client that left and a refusal");
}

// Room is made at the moment a request asks for it. When follows the request before: later after one that found room,
// sooner after one that waited (tests/vision_input_tests.cpp does the same to the room itself). That takes free processors:
// without them nearly every request waits, and only that part is tested. A slow machine stops after 10 s.
void test_room_made_as_a_request_enters() {
  constexpr int kTurns = 3000;
  Server s;
  std::chrono::nanoseconds delay{0};
  int asked = 0, bad = 0, waited = 0;
  std::string sample;
  const auto over = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (int i = 0; i < kTurns && std::chrono::steady_clock::now() < over; ++i, ++asked) {
    std::shared_ptr<ImageRoom::Hold> full;
    bad += !s.ctx.room.enter(1, [] {}, full);
    s.ctx.model.read = false;
    const int client = s.ask(kPicture, i % 2);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!s.ctx.model.read && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    const auto at = std::chrono::steady_clock::now() + delay;
    while (std::chrono::steady_clock::now() < at) {
    }
    full.reset();
    const std::string in = rest(client);
    if (!answered(in, i % 2)) {
      ++bad;
      sample = in.substr(0, 400);
    }
    waited += s.ctx.waited;
    delay += std::chrono::nanoseconds(s.ctx.waited ? -200 : 200);
  }
  expect(bad == 0, std::to_string(bad) + " of " + std::to_string(asked) + " requests not answered as they should be " + sample);
  expect(s.ctx.scheduler.jobs == asked, "each ran once");
  expect(waited > 0, "some requests had to wait (" + std::to_string(waited) + ")");
  expect_room_back(s.ctx.room, "all of them");
}

// Requests enter while the engine's thread gives room back.
void test_many() {
  constexpr int kClients = 8, kTurns = 250;
  Server s;
  std::atomic<int> bad{0};
  std::mutex mu;
  std::string sample;
  std::vector<std::thread> clients;
  for (int c = 0; c < kClients; ++c)
    clients.emplace_back([&, c] {
      for (int i = 0; i < kTurns; ++i) {
        const std::string in = rest(s.ask(kPicture, (c + i) % 2));
        if (answered(in, (c + i) % 2)) continue;
        ++bad;
        std::lock_guard<std::mutex> l(mu);
        sample = in.substr(0, 400);
      }
    });
  for (std::thread& t : clients) t.join();
  expect(bad == 0, std::to_string(bad) + " of " + std::to_string(kClients * kTurns) + " requests not answered as they should be " + sample);
  expect(s.ctx.scheduler.jobs == kClients * kTurns, "each ran once");
  expect_room_back(s.ctx.room, "all of them");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_one_at_a_time();
  test_room_made_as_a_request_enters();
  test_many();
  std::printf(failures ? "IMAGE WAIT TESTS FAILED (%d)\n" : "all image wait tests passed\n", failures);
  return failures ? 1 : 0;
}
