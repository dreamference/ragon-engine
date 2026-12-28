// One stage link (docs/stage-link.md): an encrypted, multiplexed connection to the neighbouring stage that comes back
// by itself. The dialing side reconnects; the listening side accepts the pinned peer again. A connection is numbered
// (its epoch); everything a conversation sent over a connection fails with it.
//
// Host only, no model: the stand-in stage (link/standin.hpp) and tests/link_tests.cpp drive it.
#pragma once

#include <list>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "link/socket.hpp"
#include "link/cable.hpp"
#include "link/frame.hpp"
#include "link/port.hpp"
#include "link/secure.hpp"

namespace ragon::link {

using Ms = std::chrono::milliseconds;

// The most a link holds for its peer; one frame more ends the connection. A session is in the link while a message of it
// is begun or waits for the stage, or its credit or an answer to it waits for the peer. An honest driver runs 4
// conversations. While the stage takes nothing it gives each up after 30 s or more and starts another, so 256 sessions are
// half an hour of that. Only answers that it ends itself, cancelled or out of memory before their first chunk, follow each
// other faster, and 250 of them would have to during one run of the stage. Released drivers run no more than 4 either.
inline constexpr size_t kMostSessions = 256;
// Every message counts for 1 KiB beside its bytes, because one without bytes is in no session's window. 1 GiB is 16 full
// windows, four times what 4 conversations send ahead.
inline constexpr uint64_t kMostWaiting = 1ull << 30;
inline constexpr uint64_t kMessageCost = 1024;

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
  std::shared_ptr<HeldPort> held;  // listen: the port when it was taken before, on `host`; else the link takes it itself
  OwnKey key;
  std::vector<Ed25519Key> pinned;
  Identity me;
  uint32_t fragment_bytes = 256u << 10;  // a decode row waits for at most one fragment of another conversation
  uint64_t window = 64ull << 20;         // receive window per session this side grants (one 2,048-row prefill chunk waits while the stage runs the one before)
  uint64_t max_message = 64ull << 20;    // the largest message either side sends
  Ms ping_every{500};
  Ms dead_after{3000};
  Ms handshake_timeout{5000};
  Ms reconnect_min{50};
  Ms reconnect_max{2000};
  // Listen: with any of these three the port also answers its neighbors' questions (docs/stage-link.md section 1), from
  // the start of the link on. Without them it takes the link's frames only.
  std::filesystem::path advisor_record;    // sent as it is to who asks for it, read anew each time; empty: there is none
  std::function<bool()> advisor_ready;     // whether a HELLO is answered yet; none: always. Called on the link's thread
  std::vector<Ed25519Key> advisor_peers;   // may ask, as `pinned` may, but not open the link
  // The direct cable to the neighbor; none: TLS carries everything. Set it only for a cable that joins the two boxes
  // directly: the ROWS bytes on it are neither encrypted nor signed (docs/stage-link.md section 8).
  std::shared_ptr<CableCard> cable;
  Ms cable_wait{5000};                     // dialer: from the connection to the other end's answer, else TLS keeps it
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
  uint64_t releases = 0;            // epochs acknowledged by the local lifecycle consumer
  size_t blocked_sends = 0;         // callers waiting on window credit
  uint32_t pending = 0;             // validated candidate awaiting adoption
  std::string last_failure;         // the last connection attempt's or connection's end, in words
  std::vector<double> ping_rtt_ms;  // recent PING round trips, oldest first (at most 4,096)
  uint64_t tcp_bytes_sent = 0;      // this connection's TCP payload bytes the peer acknowledged, on a Mac or Windows those sent (TLS records included)
  uint64_t tcp_bytes_received = 0;
  uint64_t frames_sent = 0;
  uint64_t frames_received = 0;
  enum class CableUse { kOff, kAgreeing, kInUse };
  CableUse cable = CableUse::kOff;
  std::string cable_why;            // while it is not in use: why, in words; empty when the link has none
  uint64_t cable_bytes_sent = 0;    // ROWS bytes that went over the direct cable, over every connection
  uint64_t cable_bytes_received = 0;
};

// Registered owners outlive their registration. release_epoch runs outside the link lock and
// returns after all model work for that epoch has quiesced and its sessions are closed.
class EpochOwner {
 public:
  virtual void release_epoch(uint32_t epoch) = 0;
 protected:
  ~EpochOwner() = default;
};

class Link {
 public:
  explicit Link(LinkConfig cfg);  // starts the threads; throws when the listening port cannot be bound
  using Write = std::function<int(SSL*, const void*, int)>;
  using Decode = bool (*)(const uint8_t*, Header*);
  Link(LinkConfig cfg, Write write, Decode decode_header = decode);
  ~Link();
  Link(const Link&) = delete;
  Link& operator=(const Link&) = delete;

  // Queues a session message for the connection `epoch`. Blocks while the session's window at the receiver is full
  // (back-pressure), at most `wait`: kWindowFull then. kPeerLost when the connection is down or not `epoch`.
  // kOom when queueing it cannot allocate (nothing queued or charged). The link fills in epoch, seq and bytes and
  // splits the message into fragments. An OPEN sent here keeps its number (a caller supplying the number): kProtocol, and
  // nothing queued, unless the number is above every OPEN's before it on this connection.
  Code send(uint32_t epoch, Header h, std::vector<uint8_t> payload, Ms wait);
  // Numbers a conversation and queues its OPEN in one step, so OPENs are queued, written and delivered in the order of
  // their numbers: nonzero, increasing, never given twice (*session; also when the OPEN could not be queued, and then
  // nothing was). Never blocks: a new conversation has its whole window. Once the numbers are used up the connection is
  // drained (kPeerLost) and the next one starts them again.
  Code open(uint32_t epoch, Header h, std::vector<uint8_t> payload, uint32_t* session);
  // Reserve a return address on a separate answer link. It stays unique while that connection is alive.
  Code reserve_mailbox(uint32_t epoch, uint32_t* session);
  // The next event, waiting at most `wait`; false on timeout or when stopped.
  bool next(Event* e, Ms wait, uint32_t expected_epoch = 0);
  // Notify the stage's shared waiter whenever an event becomes available on this link.
  void notify_on_event(std::shared_ptr<EventSignal> signal);
  const Identity& identity() const { return cfg_.me; }
  // A link that listens before its model is loaded names what it serves here, once, before advisor_ready says true. Until
  // then the identity it was made with may leave row_bytes 0.
  void identify(Identity me);
  void attach(EpochOwner& owner);
  void detach(EpochOwner& owner);
  void abort_epoch(uint32_t epoch, Code reason = Code::kPeerLost);
  uint32_t epoch() const;
  // Whether the link is up, waiting at most `wait` for it. `seen` names the connections a caller knows of: the wait also
  // ends once there was another, gone again or not, and *seen is the number at its end, read with the answer.
  bool wait_up(Ms wait, uint64_t* seen = nullptr, const std::atomic<bool>* cancel = nullptr);
  // Set a caller's flag and wake its wait, including a cancel just before wait_up enters its condition wait.
  void cancel_wait_up(std::atomic<bool>& cancel);
  LinkStats stats() const;
  bool stopped() const;
  void stop();
  uint16_t port() const { return port_; }  // the bound port when listening (useful with port 0)

 private:
  struct Conn {
    Conn() = default;
    ~Conn();
    Conn(Conn&& other) noexcept;
    Conn& operator=(Conn&& other) noexcept;
    net::Socket fd = net::invalid;
    SSL* ssl = nullptr;
    uint32_t epoch = 0;
    Identity peer;
    Ed25519Key peer_key{};
    uint64_t peer_window = 0;
    bool peer_cable = false;  // its HELLO named the direct cable
  };
  // One connection's cable with the memory it may use; the keys end before the memory goes.
  struct Lane {
    struct Pages {
      void operator()(uint8_t* p) const { ::operator delete(p, std::align_val_t(4096)); }
    };
    std::unique_ptr<uint8_t, Pages> out, in;
    std::unique_ptr<Cable> cable;
  };
  // Work for the cable's thread, and its answer. `turn` tells whether the connection still waits for it.
  struct CableJob {
    uint64_t turn = 0;
    std::unique_ptr<Lane> lane;     // none: open the card first
    std::optional<CableEnd> peer;   // then join this end
    std::string why;                // the answer: why not
  };
  struct Control {
    Header h;
    std::string text;
  };
  struct OutMsg {
    Header h;
    std::vector<uint8_t> payload;
    size_t off = 0;
  };
  struct OutSession {
    std::deque<OutMsg> q;
    uint64_t outstanding = 0;  // payload bytes queued or sent and not yet credited back
    bool opening = false;      // its OPEN is queued and its last fragment not yet written
  };

  // One that connected and has not yet said all of what it wants.
  struct Asker;
  // What it gets: `bytes` once, or for a probe `left` zeros from the same buffer.
  struct Answer {
    Conn c;
    std::string bytes;
    size_t left = 0;
    bool probe = false;
    short wants = 0;        // the poll() event its next write waits for
    bool writable = false;  // that event is there
    std::chrono::steady_clock::time_point until;  // moved on by every write that goes through
  };

  void connector_loop();
  void acceptor_loop();
  void service_loop();
  bool hear(Asker& a);
  void take_hello(Asker& a);
  void answer(Asker& a);
  std::string record() const;
  void expire_answers();
  void write_answer();
  void end_answer(std::list<Answer>::iterator a);
  void wait_io(short conn_events, int timeout, bool idle);
  void check_identity(const Identity& me) const;
  void refused(const std::string& why);
  void io_loop();
  void lifecycle_loop();
  void offer_locked(Conn c);
  void check_pending_locked();
  SSL* handshake(net::Socket fd, std::string* why);
  std::optional<Conn> dial(std::string* why);
  bool validate(Conn& c, bool dialer, std::string* why);
  bool hello_exchange(Conn& c, bool dialer, std::string* why);
  bool answer_hello(Conn& c, const Header& h, const std::string& payload, std::string* why);
  std::string own_hello() const;
  bool read_hello(Conn& c, const std::string& text, std::string* err) const;
  std::string identity_mismatch(const Identity& peer, uint64_t peer_window) const;
  void adopt_locked(Conn c);
  void drop(Code code, const std::string& why);
  // The DOWN record is reserved at adoption.
  void drop_locked(Code code, const std::string& why);
  void drop_oom();  // an allocation failed on the I/O thread: the connection ends
  Code number_locked(uint32_t epoch, uint32_t* session);
  Code enqueue_locked(Header h, std::vector<uint8_t> payload);  // kOom: nothing queued or charged
  bool fill_write_buffer();
  void queue_time(Kind kind, uint64_t sent_ns);
  void handle_frame(const Header& h, const uint8_t* payload);
  void wake();
  static void close_conn(Conn& c);
  void take_frames();
  void cable_loop();
  void cable_begin_locked();
  void cable_end_locked(std::string why);
  void cable_job_locked(std::unique_ptr<Lane> lane, std::optional<CableEnd> peer);
  void cable_in_use();
  void cable_say(CableSays what, std::string text = {});
  void cable_refuse(std::string why);
  void cable_lost(const std::string& why);
  void cable_answered();
  void cable_heard(const Header& h, const uint8_t* payload);
  bool cable_poll();
  bool cable_agreeing() const {  // the dialer's side, which gives up after cable_wait
    return !cfg_.listen && cable_at_ != CableAt::kOff && cable_at_ != CableAt::kInUse;
  }
  // Half the slots are read and the peer does not know: it is told before more is read, so it never runs out of them.
  bool tells_slots() const { return taken_slots_ - told_slots_ >= kCableSlots / 2; }
  // 1 MiB of frames waits behind one whose bytes are still on the cable: no more is read before they come.
  bool holds_back() const { return awaits_bytes_ && rbuf_.size() - roff_ >= (1u << 20); }
  bool cable_full() const { return sent_slots_ - std::min(returned_slots_, written_slots_) >= kCableSlots; }

  LinkConfig cfg_;
  Write write_;
  Decode decode_header_;
  std::unique_ptr<Tls> tls_;
  net::Socket listen_fd_ = net::invalid;
  uint16_t port_ = 0;
  net::Wake wake_;

  std::mutex stop_mu_;
  mutable std::mutex mu_;
  std::condition_variable cv_;  // send() waiters, event waiters, the connector, wait_up()
  bool stopping_ = false;
  net::Socket handshake_fd_ = net::invalid;  // borrowed while the helper validates a candidate
  std::chrono::steady_clock::time_point pending_deadline_;
  std::optional<Conn> incoming_;  // a ready connection handed to the I/O thread
  uint32_t epoch_ = 0;
  net::Socket conn_fd_ = net::invalid;  // the current connection's socket, for stats()
  uint64_t peer_window_ = 0;
  std::map<uint32_t, OutSession> out_;
  uint32_t last_open_ = 0;     // last number issued for an OPEN or a return mailbox
  uint32_t open_epoch_ = 0;    // the connection epoch_open_ belongs to
  uint32_t epoch_open_ = 0;    // the highest number of an OPEN on that connection
  uint32_t drain_epoch_ = 0;   // awaiting the I/O thread; no more session messages are admitted
  Code drain_reason_ = Code::kPeerLost;
  struct Received {
    uint64_t held = 0;  // payload bytes received and not yet taken by the stage
    uint64_t due = 0;   // payload bytes the stage took, to return to the sender as CREDIT
    uint64_t messages = 0;  // begun or complete, and not yet taken by the stage
  };
  // Per session, at most kMostSessions: made by the I/O thread with a message's first frame, so next() hands a message
  // over without allocating; erased once no message is left and nothing is due.
  std::map<uint32_t, Received> received_;
  uint64_t waiting_ = 0;  // what all those messages count for, at most kMostWaiting
  std::list<Event> events_, reserved_down_;
  std::shared_ptr<EventSignal> event_signal_;
  uint32_t draining_ = 0;
  bool io_finished_ = false;
  size_t owner_count_ = 0;
  uint64_t releases_ = 0;
  size_t blocked_sends_ = 0;
  uint32_t up_waiters_ = 0;  // threads in wait_up()'s wait: 1, read under mu_, means one is blocked there
  // Registration and callback lifetime are serialized separately: an owner may be blocked in send/next.
  std::mutex owners_mu_;
  std::vector<EpochOwner*> owners_;
  uint64_t connections_ = 0;
  std::string last_failure_;
  std::deque<double> rtt_ms_;
  std::atomic<uint64_t> frames_sent_{0}, frames_received_{0};
  uint32_t next_epoch_;
  std::list<Answer> asked_;  // for the I/O thread to take
  size_t answering_ = 0;     // answers not ended yet
  bool probing_ = false;     // one of them is a probe with bytes left

  // The I/O thread's own state.
  Conn conn_;
  std::unique_ptr<Checker> checker_;
  static constexpr int kTimesWaiting = 8;  // 4 s of PINGs at the default 500 ms, longer than dead_after
  std::deque<Control> ctrl_;  // PINGs, PONGs and what is said about the cable
  std::vector<uint8_t> wbuf_;
  size_t woff_ = 0;
  uint32_t send_seq_ = 1;
  std::vector<uint8_t> rbuf_;
  size_t roff_ = 0;
  std::map<uint32_t, Message> assembling_;
  std::list<Answer> answers_;
  std::chrono::steady_clock::time_point last_rx_, next_ping_;

  // The direct cable (docs/stage-link.md section 8). Where the agreement stands is the I/O thread's; a card that is
  // slow to open, and the look-up of the peer's address, keep only the cable's own thread.
  enum class CableAt { kOff, kAwaitsOffer, kOpening, kOffered, kAccepted, kJoining, kInUse };
  static constexpr uint32_t kCableSlots = 16;  // 4 MiB each way: 0.3 ms of a 100 Gbit/s port
  CableAt cable_at_ = CableAt::kOff;
  std::unique_ptr<Lane> lane_;
  std::string cable_fault_;  // the cable failed once: this link does not use it again, and says this
  std::chrono::steady_clock::time_point cable_until_;  // dialer, while agreeing: then it refuses
  std::vector<Arrival> arrivals_;  // the unread ones, no more than the slots
  uint64_t sent_slots_ = 0, written_slots_ = 0, returned_slots_ = 0;  // ours: given to the card, done by it, read there
  uint64_t taken_slots_ = 0, told_slots_ = 0;           // the peer's: read here, and what it was told of that
  std::optional<std::chrono::steady_clock::time_point> awaits_bytes_;  // since when a header is here without its bytes
  std::atomic<uint64_t> cable_sent_{0}, cable_received_{0};
  // Under mu_:
  uint64_t cable_turn_ = 0;
  std::optional<CableJob> cable_work_, cable_done_;
  LinkStats::CableUse cable_use_ = LinkStats::CableUse::kOff;
  std::string cable_why_;

  std::thread io_, helper_, lifecycle_, cable_thread_;
};

}  // namespace ragon::link
