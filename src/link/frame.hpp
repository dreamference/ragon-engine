// The stage link's frames (docs/stage-link.md section 2) and the receive check that every incoming frame passes.
//
// Host only, no I/O: tests/link_tests.cpp feeds the check lost, repeated and reordered frames directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ragon::link {

inline constexpr uint32_t kMagic = 0x534D4C47;  // "GLMS" in little-endian byte order
inline constexpr uint16_t kWireVersion = 1;
inline constexpr size_t kHeaderBytes = 40;

enum class Kind : uint16_t {
  Hello = 1, HelloAck = 2, Ping = 3, Pong = 4, Credit = 5, Bye = 6, Cable = 7,  // link frames
  Open = 16, Rows = 17, Ack = 18, Token = 19, Cancel = 20, Close = 21, Error = 22,  // session frames
};

// What a CABLE frame says, in its `rows` (docs/stage-link.md section 8). Each end sends its first one only to a peer
// whose HELLO named the cable, so a stage without one never sees the kind.
enum class CableSays : uint32_t {
  kOffer = 1,   // the dialer's CableEnd
  kAccept = 2,  // the listener's CableEnd: it has joined the offer and takes writes
  kGo = 3,      // the dialer has joined too: both may write
  kRefuse = 4,  // no cable on this connection; the payload is the reason in words
  kTaken = 5,   // `step`: the slots of this connection read so far, free again
};

namespace flag {
inline constexpr uint32_t kMore = 1u << 0;   // a fragment of the same message follows (a ROWS message is one chunk)
inline constexpr uint32_t kFinal = 1u << 1;  // stage N-1 runs the head and samples
inline constexpr uint32_t kDraft = 1u << 2;  // rows after the first are drafts the next step may drop
inline constexpr uint32_t kEos = 1u << 3;
inline constexpr uint32_t kStop = 1u << 4;
// OPEN: the session resumes from a stored prefix (advisor/reuse.hpp): its first chunk starts at any position up to the
// OPEN's step, the one the last stage answers by ACK.
inline constexpr uint32_t kResume = 1u << 5;
inline constexpr uint32_t kCable = 1u << 6;  // ROWS: the payload does not follow, it is in the receiver's next slot
inline constexpr uint32_t kKnown = (1u << 7) - 1;
}  // namespace flag

struct Header {
  uint16_t ver = kWireVersion;
  Kind kind = Kind::Ping;
  uint32_t flags = 0;
  uint32_t session = 0;
  uint32_t epoch = 0;
  uint32_t seq = 0;
  uint64_t step = 0;
  uint32_t rows = 0;
  uint32_t bytes = 0;
};

bool is_link_kind(Kind k);
bool is_known_kind(uint16_t k);
const char* kind_name(Kind k);

void encode(const Header& h, uint8_t out[kHeaderBytes]);
// False when the magic is wrong; every other field is judged by Checker.
bool decode(const uint8_t in[kHeaderBytes], Header* h);

// Error codes carried by ERROR frames and by a closed connection's reason.
enum class Code : uint32_t {
  kNone = 0,
  kPeerLost = 1,          // the connection died: the request ends with advisor_peer_lost
  kProtocol = 2,          // the peer broke this protocol (a bug): the connection closes
  kVersionMismatch = 3,   // HELLO identity differs (pair_version_mismatch)
  kUnsupported = 4,
  kContextLimit = 5,
  kOom = 6,
  kCancelled = 7,
  kStopped = 8,           // the local side stopped the link
  kWindowFull = 9,        // local only: the session's window stayed full for the whole wait (back-pressure)
};
const char* code_name(Code c);

// A TOKEN frame's payload: 16 bytes per sampled row, its token id u32, the lead of that token's logit over the
// runner-up f32 (the top-2 gap: at a first difference from a reference, a small gap points to a near tie) and a
// digest u64 of the row's logits (FNV-1a over the F32 values: equal digests are bit-identical logits; 0 when the
// stage has no logits, as the stand-in).
struct Pick {
  uint32_t token = 0;
  float gap = 0;
  uint64_t digest = 0;
};
inline constexpr size_t kPickBytes = 16;
std::vector<uint8_t> encode_picks(const std::vector<Pick>& picks);
// False unless the payload holds exactly `rows` picks.
bool decode_picks(const std::vector<uint8_t>& payload, uint32_t rows, std::vector<Pick>* picks);

// The session messages one direction of a connection carries. Requests go down the stages (OPEN, ROWS, CANCEL, CLOSE),
// answers (ACK, TOKEN, ERROR) come back up the same connections, or, in the stand-in ring, straight to stage 0.
enum class Inbound { kRequests, kAnswers, kNothing };
Inbound inbound(bool listen, uint32_t stage, uint32_t stages);

// The receive check (docs/stage-link.md sections 2-3) for one direction of one connection. It owns what can be judged
// from the bytes alone: the wire version, the epoch, the frame counter, known kinds and flags, the direction, nonzero
// session numbers, the fragment chain and size of a message, and the shape of a ROWS chunk. It does not know which
// sessions are open or where they stand: a complete message goes to the stage, whose admission judges its session and
// its position. A returned error is final: the connection closes, and every session on it ends.
class Checker {
 public:
  Checker(uint32_t epoch, uint32_t row_bytes, uint32_t fragment_bytes, uint64_t max_message_bytes, Inbound inbound);

  // Empty when the frame is acceptable; otherwise what was wrong.
  std::string check(const Header& h);
  // Messages whose last fragment has not arrived: all the check keeps per session.
  size_t open_messages() const { return messages_.size(); }

 private:
  struct Partial {
    Kind kind = Kind::Rows;
    uint32_t flags = 0;   // without MORE
    uint64_t step = 0;    // ROWS: where the next fragment starts; other kinds: the message's step
    uint32_t rows = 0;    // other kinds than ROWS: the message's rows
    uint64_t bytes = 0;
  };

  uint32_t epoch_;
  uint32_t row_bytes_;
  uint32_t fragment_bytes_;
  uint64_t max_message_bytes_;
  Inbound inbound_;
  uint32_t next_seq_ = 1;  // HELLO and HELLO_ACK were frame 0 of each direction
  std::unordered_map<uint32_t, Partial> messages_;
};

}  // namespace ragon::link
