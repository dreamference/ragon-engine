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
  Hello = 1, HelloAck = 2, Ping = 3, Pong = 4, Credit = 5, Bye = 6,  // link frames
  Open = 16, Rows = 17, Ack = 18, Token = 19, Cancel = 20, Close = 21, Error = 22,  // session frames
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
inline constexpr uint32_t kKnown = (1u << 6) - 1;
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

// The receive check (docs/stage-link.md sections 2-3) for one direction of one connection. It owns the rules that
// make a lost, repeated or reordered frame visible: the frame counter, the fragment chain of a session's message and
// the positions of its rows. A returned error is final: the connection closes.
class Checker {
 public:
  Checker(uint32_t epoch, uint32_t row_bytes, uint32_t fragment_bytes, uint64_t max_message_bytes);

  // Empty when the frame is acceptable; otherwise what was wrong.
  std::string check(const Header& h);
  // Whether the session is open in this direction (OPEN seen, no CANCEL, CLOSE or ERROR since).
  bool knows(uint32_t session) const { return sessions_.count(session) != 0; }

 private:
  struct Session {
    uint64_t end = 0;            // the position after the last row received
    uint64_t draft_from = 0;     // with a DRAFT batch last: its first position; the next chunk may start in (from, end]
    bool last_draft = false;
    bool resume = false;         // opened with RESUME and no ROWS yet: the first chunk starts in [0, end]
    bool in_message = false;     // fragments with MORE are open
    Kind message_kind = Kind::Rows;
    uint64_t message_bytes = 0;
    uint32_t message_flags = 0;
  };
  std::string check_rows(Session& s, const Header& h);

  uint32_t epoch_;
  uint32_t row_bytes_;
  uint32_t fragment_bytes_;
  uint64_t max_message_bytes_;
  uint32_t next_seq_ = 1;  // HELLO and HELLO_ACK were frame 0 of each direction
  std::unordered_map<uint32_t, Session> sessions_;
};

}  // namespace ragon::link
