// One stage link (docs/stage-link.md): an encrypted, multiplexed connection to the neighbouring stage that comes back
// by itself. The dialing side reconnects; the listening side accepts the pinned peer again. A connection is numbered
// (its epoch); everything a conversation sent over a connection fails with it.
//
// Host only, no model: the stand-in stage (link/standin.hpp) and tests/link_tests.cpp drive it.
#pragma once

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "link/socket.hpp"
#include "link/frame.hpp"
#include "link/secure.hpp"

namespace ragon::link {

using Ms = std::chrono::milliseconds;

// What both ends must agree on before a connection carries anything (HELLO / HELLO_ACK).
struct Identity {
  std::string build;        // the engine build
  std::string manifest;     // the model split's manifest hash
  uint32_t row_bytes = 0;   // one hidden row (GLM-5.3-Flash: 4 x 4096 BF16 = 32,768)
  uint32_t stage = 0;
  uint32_t stages = 2;
};

// A stage with two links sleeps until either has an event. A pending notification survives
// the interval between checking their queues and starting the wait.
class EventSignal {
 public:
  void notify();
  void wait(Ms timeout);
 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool pending_ = false;
};

struct LinkConfig {
  bool listen = false;      // listen for the previous stage, or dial the next one
  std::string host;         // dial: the next stage's address; listen: the address to bind ("" = every address)
  uint16_t port = 18200;
  OwnKey key;
  std::vector<Ed25519Key> pinned;
  Identity me;
  uint32_t fragment_bytes = 256u << 10;  // a decode row waits for at most one fragment of another conversation
  uint64_t window = 64ull << 20;         // receive window per session this side grants (two 32 MiB prefill chunks)
  uint64_t max_message = 64ull << 20;    // the largest message either side sends
  Ms ping_every{500};
  Ms dead_after{3000};
  Ms handshake_timeout{5000};
  Ms reconnect_min{50};
  Ms reconnect_max{2000};
};

struct Message {
  Header h;  // the first fragment's header with `bytes` (and for ROWS `rows`) of the whole message
  std::vector<uint8_t> payload;
};

struct Event {
  enum class Type { kUp, kDown, kMessage };
  Type type = Type::kMessage;
  uint32_t epoch = 0;
  Code code = Code::kNone;  // kDown: why the connection ended
  std::string why;          // kUp: the peer's key fingerprint; kDown: the reason in words
  Message msg;
};

struct LinkStats {
  uint32_t epoch = 0;               // 0 while down
  uint64_t connections = 0;         // connections adopted so far
  std::string last_failure;         // the last connection attempt's or connection's end, in words
  std::vector<double> ping_rtt_ms;  // recent PING round trips, oldest first (at most 4,096)
  uint64_t tcp_bytes_sent = 0;      // this connection's TCP payload bytes the peer acknowledged (TLS records included)
  uint64_t tcp_bytes_received = 0;
  uint64_t frames_sent = 0;
  uint64_t frames_received = 0;
};

class Link {
 public:
  explicit Link(LinkConfig cfg);  // starts the threads; throws when the listening port cannot be bound
  ~Link();
  Link(const Link&) = delete;
  Link& operator=(const Link&) = delete;

  // Queues a session message for the connection `epoch`. Blocks while the session's window at the receiver is full
  // (back-pressure), at most `wait`: kWindowFull then. kPeerLost when the connection is down or not `epoch`.
  // The link fills in epoch, seq and bytes and splits the message into fragments.
  Code send(uint32_t epoch, Header h, std::vector<uint8_t> payload, Ms wait);
  // The next event, waiting at most `wait`; false on timeout or when stopped.
  bool next(Event* e, Ms wait);
  // Notify the stage's shared waiter whenever an event becomes available on this link.
  void notify_on_event(std::shared_ptr<EventSignal> signal);
  const Identity& identity() const { return cfg_.me; }
  uint32_t epoch() const;
  bool wait_up(Ms wait);
  LinkStats stats() const;
  void stop();
  uint16_t port() const { return port_; }  // the bound port when listening (useful with port 0)

 private:
  struct Conn {
    net::Socket fd = net::invalid;
    SSL* ssl = nullptr;
    uint32_t epoch = 0;
    Identity peer;
    Ed25519Key peer_key{};
    uint64_t peer_window = 0;
  };
  struct OutMsg {
    Header h;
    std::vector<uint8_t> payload;
    size_t off = 0;
  };
  struct OutSession {
    std::deque<OutMsg> q;
    uint64_t outstanding = 0;  // payload bytes queued or sent and not yet credited back
  };

  void connector_loop();
  void acceptor_loop();
  void io_loop();
  SSL* handshake(net::Socket fd, std::string* why);
  std::optional<Conn> dial(std::string* why);
  bool hello_exchange(Conn& c, bool dialer, std::string* why);
  std::string identity_mismatch(const Identity& peer, uint64_t peer_window) const;
  void adopt_locked(Conn c);
  void drop(Code code, const std::string& why);
  void drop_locked(Code code, const std::string& why);
  bool fill_write_buffer();
  void handle_frame(const Header& h, const uint8_t* payload);
  void wake();
  static void close_conn(Conn& c);

  LinkConfig cfg_;
  std::unique_ptr<Tls> tls_;
  net::Socket listen_fd_ = net::invalid;
  uint16_t port_ = 0;
  net::Wake wake_;

  mutable std::mutex mu_;
  std::condition_variable cv_;  // send() waiters, event waiters, the connector, wait_up()
  bool stopping_ = false;
  std::optional<Conn> incoming_;  // a ready connection handed to the I/O thread
  uint32_t epoch_ = 0;
  net::Socket conn_fd_ = net::invalid;              // the current connection's socket, for stats()
  uint64_t peer_window_ = 0;
  std::map<uint32_t, OutSession> out_;
  std::map<uint32_t, uint64_t> credit_due_;  // payload bytes the stage took, to return to the sender
  std::map<uint32_t, uint64_t> held_;        // payload bytes received and not yet taken, per session
  std::deque<Event> events_;
  std::shared_ptr<EventSignal> event_signal_;
  uint64_t connections_ = 0;
  std::string last_failure_;
  std::deque<double> rtt_ms_;
  std::atomic<uint64_t> frames_sent_{0}, frames_received_{0};
  uint32_t next_epoch_;

  // The I/O thread's own state.
  Conn conn_;
  std::unique_ptr<Checker> checker_;
  std::deque<Header> ctrl_;  // PONGs to send
  std::vector<uint8_t> wbuf_;
  size_t woff_ = 0;
  uint32_t send_seq_ = 1;
  std::vector<uint8_t> rbuf_;
  size_t roff_ = 0;
  std::map<uint32_t, Message> assembling_;
  std::chrono::steady_clock::time_point last_rx_, next_ping_;

  std::thread io_, helper_;
};

}  // namespace ragon::link
