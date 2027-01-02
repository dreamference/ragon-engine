// Service requests share the stage listener with v1 inference. Only the record and model are fixtures.
#include "link/socket.hpp"
#include "link/standin.hpp"

#include <openssl/ssl.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <functional>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace ragon::link;
using namespace std::chrono_literals;
using Json = nlohmann::json;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

OwnKey key(uint8_t n) {
  Ed25519Key seed{};
  seed.front() = n;
  return key_from_seed(seed);
}

const auto previous = key(1), middle = key(2), next = key(3), other = key(4);
const Json installed{{"half", 1}, {"build", "fixture-build"}, {"manifest", "fixture-manifest"},
                     {"split", "0-15/16-31/32-47"}, {"draft", 2}, {"weights", "w8"}};
std::string records() {
  auto last = installed;
  last["half"] = 2;
  return installed.dump() + "\n" + last.dump() + "\n";
}

constexpr uint32_t fragment = 4096;
constexpr size_t max_record = 16384, max_probe = 64u << 20;
namespace fs = std::filesystem;

LinkConfig config(bool listen, uint16_t port = 0, unsigned stages = 3) {
  LinkConfig c;
  c.listen = listen;
  c.host = "localhost";
  c.port = port;
  c.key = listen ? middle : previous;
  c.pinned = {listen ? previous.pub : middle.pub};
  c.me = {"fixture-engine", "fixture-model", 256, listen ? 1u : 0u, stages};
  c.fragment_bytes = fragment;
  c.handshake_timeout = 5s;
  c.dead_after = 15s;
  return c;
}

// On the old link run the very same wire assertions against its frame-only listener.
template<class Config>
void service(Config& c, const fs::path& path, std::function<bool()> ready) {
  if constexpr (requires { c.advisor_record = path; }) c.advisor_record = path;
  if constexpr (requires { c.advisor_ready = ready; }) c.advisor_ready = std::move(ready);
  if constexpr (requires { c.advisor_peers = c.pinned; }) c.advisor_peers = {next.pub};
}

net::Socket connect_socket(uint16_t port, int receive_buffer = 0) {
  addrinfo hints{}, *list = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  require(getaddrinfo("localhost", std::to_string(port).c_str(), &hints, &list) == 0, "resolve loopback");
  std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(list, freeaddrinfo);
  for (auto a = list; a; a = a->ai_next) {
    auto fd = net::open(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd == net::invalid) continue;
    if (receive_buffer) require(net::option(fd, SOL_SOCKET, SO_RCVBUF, receive_buffer), "set probe receive window");
    net::timeouts(fd, 3s);
    if (connect(fd, a->ai_addr, static_cast<net::Length>(a->ai_addrlen)) == 0) return fd;
    net::close(fd);
  }
  throw std::runtime_error("the loopback stage is not listening");
}

class Peer {
 public:
  Peer(uint16_t port, const OwnKey& own = previous, const Ed25519Key& trusted = middle.pub, int receive_buffer = 0)
      : tls_(own, {trusted}, false), fd_(connect_socket(port, receive_buffer)) {
    ssl_.reset(tls_.handshake(static_cast<int>(fd_), &why_));
  }
  ~Peer() {
    ssl_.reset();
    net::close(fd_);
  }
  bool send(std::string_view s) {
    return ssl_ && SSL_write(ssl_.get(), s.data(), static_cast<int>(s.size())) == static_cast<int>(s.size());
  }
  void timeout(Ms wait) { net::timeouts(fd_, wait); }
  std::string read(size_t n) {
    std::string s(n, '\0');
    size_t used = 0;
    while (ssl_ && used < n) {
      int got = SSL_read(ssl_.get(), s.data() + used, static_cast<int>(n - used));
      if (got <= 0) break;
      used += got;
    }
    s.resize(used);
    return s;
  }
  bool clean_end() {
    if (!ssl_) return false;
    char byte;
    int n = SSL_read(ssl_.get(), &byte, 1);
    return n == 0 && SSL_get_error(ssl_.get(), n) == SSL_ERROR_ZERO_RETURN;
  }
  bool closed_without_data() {
#ifdef _WIN32
    constexpr int reset = WSAECONNRESET;
#else
    constexpr int reset = ECONNRESET;
#endif
    if (!ssl_) return true;
    char byte;
    int n = SSL_read(ssl_.get(), &byte, 1);
    const int code = net::error();
    if (n > 0) return false;
    int err = SSL_get_error(ssl_.get(), n);
    // A close with our request unread resets the connection; in 2 of 200 runs Windows reported that and not the alert
    // before it. Any other error, such as a timeout, is no end.
    return err == SSL_ERROR_ZERO_RETURN || err == SSL_ERROR_SSL ||
           (err == SSL_ERROR_SYSCALL && (n == 0 || code == reset));
  }
  void finish_request() {
    if (ssl_) SSL_shutdown(ssl_.get());  // Send close_notify. The peer may still send its answer.
  }
  bool frame(Header h, std::string_view payload = {}) {
    h.bytes = static_cast<uint32_t>(payload.size());
    uint8_t bytes[kHeaderBytes];
    encode(h, bytes);
    std::string data(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    data += payload;
    return send(data);
  }
  std::optional<Header> header() {
    auto bytes = read(kHeaderBytes);
    Header h;
    if (bytes.size() != kHeaderBytes || !decode(reinterpret_cast<const uint8_t*>(bytes.data()), &h)) return {};
    return h;
  }
 private:
  Tls tls_;
  net::Socket fd_ = net::invalid;
  std::unique_ptr<SSL, decltype(&SSL_free)> ssl_{nullptr, SSL_free};
  std::string why_;
};

struct RecordFile {
  fs::path folder;
  RecordFile() {
    do {
      folder = fs::temp_directory_path() / ("stage-link-" + std::to_string(std::random_device{}()));
    } while (!fs::create_directory(folder));
    write(records());
  }
  ~RecordFile() { std::error_code ec; fs::remove_all(folder, ec); }
  fs::path path() const { return folder / "record"; }
  void write(std::string_view contents) const {
    std::ofstream out(path(), std::ios::binary);
    out << contents;
    out.close();
    require(out.good(), "could not write stage record fixture");
  }
};

struct Stage {
  RecordFile file;
  std::atomic<bool> ready{false};
  standin::Model model;
  LinkConfig cfg;
  Link listener;

  explicit Stage(unsigned stages = 3, Link::Write write = SSL_write, bool with_file = true)
      : cfg(config(true, 0, stages)), listener(listen_config(with_file), std::move(write)) {
    model.stages = stages;
    model.row_bytes = cfg.me.row_bytes;
  }
  LinkConfig listen_config(bool with_file) {
    service(cfg, with_file ? file.path() : fs::path{}, [this] { return ready.load(); });
    return cfg;
  }
};

void response(Peer& peer, const std::string& expected) {
  auto got = peer.read(expected.size());
  require(got == expected, "expected " + std::to_string(expected.size()) +
          " matching record bytes, got " + std::to_string(got.size()));
  require(peer.clean_end(), "missing close_notify or extra record bytes");
}

void record(uint16_t port, const OwnKey& own = previous, const std::string& expected = records()) {
  Peer peer(port, own);
  require(peer.send("advisor-record\n"), "pinned peer could not send advisor-record");
  response(peer, expected);
}

void record_loading() {
  Stage stage;
  record(stage.listener.port());  // No model worker exists.
  require(stage.listener.epoch() == 0, "reading the record adopted an inference epoch");
}

void record_ready() {
  Stage stage(2);
  standin::StageNode worker(stage.model, 1, stage.listener, nullptr, 0us);
  stage.ready = true;
  record(stage.listener.port());
}

void record_failed() {
  Stage stage;
  fs::remove(stage.file.path());
  record(stage.listener.port(), previous, "not ready\n");
  stage.file.write("");
  record(stage.listener.port(), previous, "not ready\n");
  stage.file.write(std::string(max_record + 1, 'x'));
  record(stage.listener.port(), previous, "not ready\n");
  stage.file.write(std::string(max_record, 'z'));  // Opaque bytes, including a file without LF.
  record(stage.listener.port(), previous, std::string(max_record, 'z'));
  stage.file.write(records());
  record(stage.listener.port());
}

void no_record_option() {
  Stage stage(3, SSL_write, false);
  record(stage.listener.port(), previous, "not ready\n");
}

void record_trust() {
  // A reset can take an answer away before the caller reads it, so what the listener wrote is counted as well.
  std::atomic<int> writes{0};
  auto counted = [&writes](SSL* ssl, const void* bytes, int size) {
    if (size > 0) ++writes;
    return SSL_write(ssl, bytes, size);
  };
  {
    Stage stage(3, counted);
    for (auto [own, trusted] : {std::pair{other, middle}, std::pair{previous, other}}) {
      for (auto request : {"advisor-record\n", "advisor-probe 1\n"}) {
        Peer peer(stage.listener.port(), own, trusted.pub);
        require(!peer.send(request) || peer.closed_without_data(), "unpinned connection returned application data");
      }
    }
  }  // The listener's thread has ended.
  require(writes == 0, "the listener wrote application data to an unpinned connection");
  Stage stage(3, counted);
  record(stage.listener.port());
  require(writes > 0, "the answer to a pinned peer was not counted");
}

Json identity(const LinkConfig& c) {
  return {{"build", c.me.build}, {"manifest", c.me.manifest}, {"row_bytes", c.me.row_bytes},
          {"stage", 0}, {"stages", c.me.stages}, {"fragment_bytes", c.fragment_bytes},
          {"max_message", c.max_message}, {"window", c.window}};
}

Header hello(uint16_t version) {
  Header h;
  h.ver = version;
  h.kind = Kind::Hello;
  h.epoch = 101;
  return h;
}

void loading_hello() {
  Stage stage;
  Peer peer(stage.listener.port());
  require(peer.frame(hello(1), identity(stage.cfg).dump()), "could not send a valid HELLO");
  require(peer.closed_without_data() && !stage.listener.epoch(), "loading stage accepted an inference HELLO");
  record(stage.listener.port());
}

void middle_neighbors() {
  Stage stage;
  stage.ready = true;
  record(stage.listener.port(), next);
  record(stage.listener.port(), previous);
  Peer peer(stage.listener.port(), next);
  require(peer.frame(hello(1), identity(stage.cfg).dump()), "next neighbor could not send HELLO");
  auto reply = peer.header();
  require(!reply || reply->kind != Kind::HelloAck, "control pin admitted previous-stage inference");
  require(stage.listener.epoch() == 0, "next neighbor replaced the inference connection");
}

void record_lines(std::string_view how) {
  Stage stage;
  {
    Peer peer(stage.listener.port());
    if (how == "slow") {
      require(peer.send("advisor-"), "could not send command prefix");
      // A caller that trickles input has the same five seconds as an idle one.
      std::this_thread::sleep_for(3s);
      require(peer.send("rec"), "valid prefix was refused before its deadline");
      peer.timeout(3s);  // 6 s from the start, sooner than a renewed five-second timer.
    } else {
      auto text = how == "long" ? std::string(65, 'a') : std::string("advisor-recor");
      require(peer.send(text), "could not send the bounded input fixture");
      if (how == "cut") peer.finish_request();
    }
    require(peer.closed_without_data(), "invalid or unfinished request did not end without a reply");
  }
  record(stage.listener.port());
}

void idle_asker() {
  Stage stage;
  Peer idle(stage.listener.port());
  idle.timeout(6s);
  const auto start = std::chrono::steady_clock::now();
  record(stage.listener.port());  // The idle caller cannot occupy the accept loop.
  require(idle.closed_without_data(), "idle connection still open after its deadline");
  require(std::chrono::steady_clock::now() - start < 7s, "idle deadline was renewed by another caller");
}

void probe_body(Peer& peer, size_t count) {
  for (size_t left = count; left;) {
    const auto n = std::min<size_t>(left, 64u << 10);
    require(peer.read(n) == std::string(n, '\0'), "probe returned the wrong number or contents of bytes");
    left -= n;
  }
  require(peer.clean_end(), "probe has trailing bytes or no close_notify");
}

void probe(Peer& peer, size_t count) {
  require(peer.send("advisor-probe " + std::to_string(count) + "\n"), "could not send speed probe");
  probe_body(peer, count);
}

void probe_loading() {
  Stage stage;
  Peer peer(stage.listener.port());
  probe(peer, 2 * fragment + 17);
  require(stage.listener.epoch() == 0, "speed probe adopted an inference epoch");
}

void probe_sizes() {
  Stage stage;
  for (const char* size : {"0", "-1", "+1", "01", "67108865", "1x", ""}) {
    Peer peer(stage.listener.port());
    require(peer.send(std::string("advisor-probe ") + size + "\n"), "could not send size fixture");
    require(peer.closed_without_data(), "invalid probe size did not close without application bytes");
  }
  for (size_t size : {size_t(1), max_probe}) {
    Peer peer(stage.listener.port());
    probe(peer, size);
  }
}

void askers() {
  Stage stage;
  std::vector<std::unique_ptr<Peer>> active;
  for (int i = 0; i < 16; ++i) {
    auto peer = std::make_unique<Peer>(stage.listener.port());
    require(peer->send("advisor-"), "another admitted client could not start its command");
    active.push_back(std::move(peer));
  }
  for (const auto& peer : active) require(peer->send("record\n"), "an admitted client was lost");
  for (const auto& peer : active) response(*peer, records());
  active.clear();
  record(stage.listener.port());
}

void legacy_frames(uint16_t version) {
  Stage stage;
  stage.ready = true;
  Peer peer(stage.listener.port());
  require(peer.frame(hello(version), identity(stage.cfg).dump()), "could not send a frame-only HELLO");
  auto reply = peer.header();
  require(reply && reply->epoch == 101 && reply->seq == 0 && reply->ver == 1, "no v1 reply to HELLO");
  require(reply->bytes <= 16384, "HELLO reply exceeds the product reader bound");
  const auto body = peer.read(reply->bytes);
  if (version != 1) {
    require(reply->kind == Kind::Error && body.starts_with(std::string("\x03\0\0\0", 4)), "wire mismatch was not refused");
    record(stage.listener.port());
    return;
  }
  require(reply->kind == Kind::HelloAck && Json::parse(body).at("stage") == 1, "legacy HELLO identity differs");
  Header ping = hello(1);
  ping.kind = Kind::Ping;
  ping.seq = 1;
  ping.step = 867;
  require(peer.frame(ping), "legacy PING write failed");
  for (uint32_t seq = 1; seq <= 4; ++seq) {
    auto answer = peer.header();
    require(answer && answer->epoch == ping.epoch && answer->ver == 1 && answer->seq == seq && !answer->bytes,
            "legacy liveness header differs");
    if (answer->kind == Kind::Pong) {
      require(answer->step == ping.step, "PONG lost the caller's timestamp");
      return;
    }
    require(answer->kind == Kind::Ping, "unexpected frame while waiting for PONG");
    Header pong = *answer;
    pong.kind = Kind::Pong;
    pong.seq = seq + 1;
    require(peer.frame(pong), "could not answer the stage's own heartbeat");
  }
  throw std::runtime_error("legacy PING had no matching PONG");
}

Message receive(Link& link, Kind kind) {
  const auto until = std::chrono::steady_clock::now() + 4s;
  Event e;
  while (std::chrono::steady_clock::now() < until) {
    if (!link.next(&e, 100ms)) continue;
    require(e.type != Event::Type::kDown, "conversation dropped: " + e.why);
    if (e.type == Event::Type::kMessage) {
      require(e.msg.h.kind == kind, "unexpected session frame");
      return std::move(e.msg);
    }
  }
  throw std::runtime_error(std::string("missing conversation frame ") + kind_name(kind));
}

void legacy_conversation() {
  Stage stage(2);
  stage.ready = true;
  standin::StageNode worker(stage.model, 1, stage.listener, nullptr, 0us);
  Link dial(config(false, stage.listener.port(), 2));
  require(dial.wait_up(3s) && stage.listener.wait_up(3s), "frame-only stand-in failed to connect");
  standin::Front front(stage.model, dial, dial, {});
  const std::vector<uint32_t> prompt{4, 8, 15, 16, 23, 42};
  const auto result = front.generate(prompt, 5);
  require(result.code == Code::kNone && result.tokens == standin::reference(stage.model, prompt, 5),
          "frame-only conversation did not produce its reference tokens");
}

void probe_during_prefill() {
  std::mutex mu;
  std::condition_variable cv;
  bool first = false, finish_first = false, finish_all = false;
  auto write = [&](SSL* ssl, const void* data, int size) {
    Header h;
    if (size >= int(kHeaderBytes) && decode(static_cast<const uint8_t*>(data), &h) && h.kind == Kind::Rows) {
      std::unique_lock lock(mu);
      if (!first) {
        first = true;
        cv.notify_all();
        cv.wait_for(lock, 8s, [&] { return finish_first; });
      } else {
        cv.wait_for(lock, 8s, [&] { return finish_all; });
      }
    }
    return SSL_write(ssl, data, size);
  };
  Stage stage(2);
  stage.ready = true;
  standin::StageNode worker(stage.model, 1, stage.listener, nullptr, 0us);
  Link dial(config(false, stage.listener.port(), 2), write);
  require(dial.wait_up(3s) && stage.listener.wait_up(3s), "frame-only peer could not start");
  standin::Front front(stage.model, dial, dial, {});
  const auto epoch = dial.epoch();
  const std::vector<uint32_t> prompt(64, 17);  // Four fragments of prefill.
  auto answer = std::async(std::launch::async, [&] { return front.generate(prompt, 3); });
  {
    std::unique_lock lock(mu);
    require(cv.wait_for(lock, 3s, [&] { return first; }), "no prefill fragment");
  }
  Peer peer(stage.listener.port());
  require(peer.send("advisor-probe 17\n"), "could not ask beside the first prefill fragment");
  {
    std::lock_guard lock(mu);
    finish_first = true;
    cv.notify_all();
  }
  const bool measured = peer.read(17) == std::string(17, '\0') && peer.clean_end();
  {
    std::lock_guard lock(mu);
    finish_all = true;
    cv.notify_all();
  }
  const auto result = answer.get();
  require(epoch == dial.epoch() && result.code == Code::kNone &&
          result.tokens == standin::reference(stage.model, prompt, 3), "probe changed the active conversation");
  require(measured, "probe waited for more than the one permitted prefill fragment");
}

void partial_tls() {
  Stage stage;
  const auto fd = connect_socket(stage.listener.port());
  struct Close {
    net::Socket fd;
    ~Close() { net::close(fd); }
  } socket{fd};
  const char handshake = 0x16;
  require(::send(fd, &handshake, 1, 0) == 1, "could not start a TLS record");
  record(stage.listener.port());
  net::timeouts(fd, 10s);
  char byte;
  require(recv(fd, &byte, 1, 0) == 0, "unfinished TLS handshake did not close");
}

void partial_hello() {
  Stage stage;
  stage.ready = true;
  Peer peer(stage.listener.port());
  const auto body = identity(stage.cfg).dump();
  auto h = hello(1);
  h.bytes = static_cast<uint32_t>(body.size());
  uint8_t bytes[kHeaderBytes];
  encode(h, bytes);
  require(peer.send(std::string(reinterpret_cast<const char*>(bytes), sizeof(bytes)) + body.substr(0, 1)),
          "could not start a HELLO");
  record(stage.listener.port());
  peer.timeout(10s);
  require(peer.closed_without_data() && !stage.listener.epoch(), "unfinished HELLO did not close without adoption");
}

bool descriptor_closed(int fd) {
#ifdef _WIN32
  int type;
  net::Length size = sizeof(type);
  return getsockopt(fd, SOL_SOCKET, SO_TYPE, reinterpret_cast<char*>(&type), &size) == SOCKET_ERROR &&
         WSAGetLastError() == WSAENOTSOCK;
#else
  return fcntl(fd, F_GETFD) == -1 && errno == EBADF;
#endif
}

void stop_answer_fd() {
  std::promise<int> socket;
  auto started = socket.get_future();
  std::atomic<Link*> listener{};
  auto write = [&](SSL* ssl, const void* data, int size) {
    if (Link* link = listener.exchange(nullptr)) {
      socket.set_value(SSL_get_fd(ssl));
      while (!link->stopped()) std::this_thread::yield();
    }
    return SSL_write(ssl, data, size);
  };
  Stage stage(2, write);
  listener = &stage.listener;
  Peer peer(stage.listener.port());
  require(peer.send("advisor-probe " + std::to_string(2 * fragment) + "\n"), "could not start probe");
  require(started.wait_for(10s) == std::future_status::ready, "no answer write");
  const int fd = started.get();
  require(fd >= 0 && !descriptor_closed(fd), "answer did not have a live server descriptor");
  stage.listener.stop();
  require(descriptor_closed(fd), "answer descriptor remains open after Link::stop returned");
}

// Backpressure on one frame, independent of the kernel's socket buffer or the speed of the reader.
long retry_frame(BIO* bio, int op, const char*, size_t, int, long, int result, size_t*) {
  if (op == BIO_CB_WRITE) {
    BIO_set_retry_write(bio);
    return -1;
  }
  return result;
}

void busy_answer_deadline() {
  using Clock = std::chrono::steady_clock;
  std::promise<bool> expired;
  auto result = expired.get_future();
  std::atomic<Link*> listener{};
  SSL* answer = nullptr;
  int answer_fd = -1;
  Clock::time_point deadline{};
  unsigned overdue_turns = 0;
  bool extra_payload = false, reported = false;
  Code opened = Code::kPeerLost;
  auto write = [&](SSL* ssl, const void* data, int size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    if (!answer && size == int(fragment) && std::all_of(bytes, bytes + size, [](auto b) { return b == 0; })) {
      const int n = SSL_write(ssl, data, size);
      if (n > 0) {
        answer = ssl;
        answer_fd = SSL_get_fd(ssl);
        Header frame;
        frame.kind = Kind::Open;
        uint32_t session;
        Link* link = listener.load();
        opened = link->open(link->epoch(), frame, {}, &session);
      }
      return n;
    }
    if (!answer) return SSL_write(ssl, data, size);
    if (ssl == answer) {
      extra_payload = true;
      return SSL_write(ssl, data, size);
    }
    if (deadline == Clock::time_point{}) {
      // The first fragment has returned to the scheduler, which has now set its five-second deadline.
      deadline = Clock::now() + 5s;
      BIO_set_callback_ex(SSL_get_wbio(ssl), retry_frame);
    }
    const int n = SSL_write(ssl, data, size);
    if (n <= 0 && SSL_get_error(ssl, n) == SSL_ERROR_WANT_WRITE) {
      // The answer may end on any thread. It is overdue for good after 3 s and three more turns of this thread.
      const auto now = Clock::now();
      if (!reported && now >= deadline) {
        const bool closed = descriptor_closed(answer_fd);
        if (closed || (++overdue_turns >= 3 && now >= deadline + 3s)) {
          reported = true;
          expired.set_value(closed && !extra_payload);
        }
      }
      std::this_thread::sleep_for(10ms);
    }
    return n;
  };
  Stage stage(2, write);
  listener = &stage.listener;
  stage.ready = true;
  Link dial(config(false, stage.listener.port(), 2));
  require(dial.wait_up(3s) && stage.listener.wait_up(3s), "frame link did not start");
  Peer peer(stage.listener.port());
  require(peer.send("advisor-probe " + std::to_string(2 * fragment) + "\n") &&
          peer.read(fragment) == std::string(fragment, '\0'), "first answer fragment did not arrive");
  require(result.wait_for(12s) == std::future_status::ready, "frame writer did not retry past the answer deadline");
  const bool ended = result.get();
  require(opened == Code::kNone, "the stage could not queue its frame");
  require(ended, "stalled answer remained open or sent payload ahead of the pending frame");
}

void reconnect_cancel_probe() {
  Stage stage(2);
  stage.ready = true;
  auto cfg = config(false, stage.listener.port(), 2);
  Link original(cfg);
  require(original.wait_up(3s), "first dial");
  auto measure = std::make_unique<Peer>(stage.listener.port(), previous, middle.pub, 32768);
  require(measure->send("advisor-probe " + std::to_string(max_probe) + "\n") &&
          measure->read(1) == std::string(1, '\0'), "first measurement");
  original.stop();
  Link replacement(cfg);
  require(replacement.wait_up(3s), "previous stage could not reconnect during probe");
  measure.reset();
  record(stage.listener.port());
  Peer again(stage.listener.port());
  probe(again, 1);
}

void probe_cap() {
  Stage stage;
  // Keep the receiver's window small and leave the bulk of a legal 64 MiB request unread.
  Peer first(stage.listener.port(), previous, middle.pub, 32768);
  require(first.send("advisor-probe " + std::to_string(max_probe) + "\n") && first.read(1) == std::string(1, '\0'),
          "first probe never started streaming");
  Peer second(stage.listener.port());
  require(second.send("advisor-probe 1\n") && second.closed_without_data(), "overlapping probe was not refused");
  record(stage.listener.port());
  probe_body(first, max_probe - 1);
  Peer again(stage.listener.port());
  probe(again, 1);
}

void probe_fairness() {
  std::mutex mu;
  std::condition_variable cv;
  bool streaming = false, release = false, sent_token = false;
  size_t ahead = 0;
  auto write = [&](SSL* ssl, const void* data, int size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    Header h;
    const bool token = size >= int(kHeaderBytes) && decode(bytes, &h) && h.kind == Kind::Token;
    const bool zeros = std::all_of(bytes, bytes + size, [](uint8_t b) { return b == 0; });
    std::unique_lock lock(mu);
    if (zeros && !streaming) {
      streaming = true;
      cv.notify_all();
      cv.wait_for(lock, 5s, [&] { return release; });
    }
    if (zeros && !sent_token) ahead += size;
    if (token) sent_token = true;
    lock.unlock();
    return SSL_write(ssl, data, size);
  };
  Stage stage(2, write);
  stage.ready = true;
  Link dial(config(false, stage.listener.port(), 2));
  require(dial.wait_up(3s) && stage.listener.wait_up(3s), "ordinary connection missing");
  const auto epoch = dial.epoch();
  uint32_t session = 0;
  Header h;
  h.kind = Kind::Open;
  require(dial.open(epoch, h, {}, &session) == Code::kNone, "conversation could not open");
  receive(stage.listener, Kind::Open);
  h.session = session;
  h.kind = Kind::Rows;
  h.flags = flag::kFinal;
  h.rows = 1;
  require(dial.send(epoch, h, std::vector<uint8_t>(stage.model.row_bytes), 1s) == Code::kNone, "could not send a row");
  receive(stage.listener, Kind::Rows);

  Peer peer(stage.listener.port());
  constexpr size_t total = 8 * fragment;
  require(peer.send("advisor-probe " + std::to_string(total) + "\n"), "could not send probe beside the conversation");
  {
    std::unique_lock lock(mu);
    require(cv.wait_for(lock, 3s, [&] { return streaming; }), "no probe fragment beside the open conversation");
  }
  // The token becomes runnable while the first probe fragment is already in its write.
  Header answer;
  answer.kind = Kind::Token;
  answer.rows = 1;
  answer.session = session;
  const auto picks = encode_picks({Pick{23, 0, 0}});
  const auto queued = stage.listener.send(epoch, answer, picks, 1s);
  {
    std::lock_guard lock(mu);
    release = true;
    cv.notify_all();
  }
  require(queued == Code::kNone, "probe displaced the live conversation");
  auto got = receive(dial, Kind::Token);
  require(got.h.epoch == epoch && got.h.session == session && got.payload == picks, "conversation reply changed");
  require(peer.read(total) == std::string(total, '\0') && peer.clean_end(), "probe stream incomplete");
  std::lock_guard lock(mu);
  require(sent_token && ahead <= fragment, "queued token waited behind " + std::to_string(ahead) + " probe bytes");
}

}  // namespace

int main(int argc, char** argv) {
  net::start();
  net::block_sigpipe();
  if (argc == 5) {
    try {
      Peer peer(port_number("--port", argv[2]), load_own_key(argv[3]), load_pinned_keys(argv[4]).at(0));
      const std::string_view request(argv[1]);
      if (request == "--loading-probe") {
        probe(peer, 4097);
      } else if (request == "--loading-record") {
        const std::string expected{std::istreambuf_iterator<char>(std::cin), {}};
        require(peer.send("advisor-record\n"), "could not send record request");
        response(peer, expected);
      } else {
        return 2;
      }
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "stage port during load: %s\n", e.what());
      return 1;
    }
  }
  const std::pair<const char*, void (*)()> cases[]{
      {"record_loading", record_loading}, {"record_ready", record_ready}, {"record_failed", record_failed},
      {"no_record_option", no_record_option}, {"record_trust", record_trust}, {"middle_neighbors", middle_neighbors},
      {"record_long", [] { record_lines("long"); }}, {"record_cut", [] { record_lines("cut"); }},
      {"record_slow", [] { record_lines("slow"); }}, {"idle_asker", idle_asker}, {"askers", askers}, {"probe_loading", probe_loading},
      {"partial_tls", partial_tls}, {"partial_hello", partial_hello}, {"stop_answer_fd", stop_answer_fd},
      {"busy_answer_deadline", busy_answer_deadline}, {"reconnect_cancel_probe", reconnect_cancel_probe},
      {"probe_cap", probe_cap}, {"probe_sizes", probe_sizes}, {"loading_hello", loading_hello},
      {"probe_during_prefill", probe_during_prefill}, {"probe_fairness", probe_fairness}, {"legacy_frames", [] { legacy_frames(1); }},
      {"legacy_conversation", legacy_conversation}, {"wire_version", [] { legacy_frames(2); }}};
  int failures = 0, selected = 0;
  for (const auto& [name, run] : cases) {
    if (argc == 2 && std::string_view(argv[1]) != name) continue;
    ++selected;
    try {
      run();
      std::printf("PASS %s\n", name);
    } catch (const std::exception& e) {
      std::printf("FAIL %s: %s\n", name, e.what());
      ++failures;
    }
  }
  return !selected || failures ? 1 : 0;
}
