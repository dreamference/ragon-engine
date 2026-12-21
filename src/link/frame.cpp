#include "link/frame.hpp"

#include <cstring>

namespace ragon::link {
namespace {

void put16(uint8_t* p, uint16_t v) { p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); }
void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
void put64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
uint16_t get16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t get32(const uint8_t* p) {
  uint32_t v = 0;
  for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}
uint64_t get64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

}  // namespace

bool is_link_kind(Kind k) { return uint16_t(k) < uint16_t(Kind::Open); }

bool is_known_kind(uint16_t k) {
  return (k >= uint16_t(Kind::Hello) && k <= uint16_t(Kind::Bye)) ||
         (k >= uint16_t(Kind::Open) && k <= uint16_t(Kind::Error));
}

const char* kind_name(Kind k) {
  switch (k) {
    case Kind::Hello: return "HELLO";
    case Kind::HelloAck: return "HELLO_ACK";
    case Kind::Ping: return "PING";
    case Kind::Pong: return "PONG";
    case Kind::Credit: return "CREDIT";
    case Kind::Bye: return "BYE";
    case Kind::Open: return "OPEN";
    case Kind::Rows: return "ROWS";
    case Kind::Ack: return "ACK";
    case Kind::Token: return "TOKEN";
    case Kind::Cancel: return "CANCEL";
    case Kind::Close: return "CLOSE";
    case Kind::Error: return "ERROR";
  }
  return "?";
}

const char* code_name(Code c) {
  switch (c) {
    case Code::kNone: return "none";
    case Code::kPeerLost: return "advisor_peer_lost";
    case Code::kProtocol: return "protocol_error";
    case Code::kVersionMismatch: return "pair_version_mismatch";
    case Code::kUnsupported: return "unsupported";
    case Code::kContextLimit: return "context_limit";
    case Code::kOom: return "oom";
    case Code::kCancelled: return "cancelled";
    case Code::kStopped: return "stopped";
    case Code::kWindowFull: return "window_full";
  }
  return "unknown";
}

void encode(const Header& h, uint8_t out[kHeaderBytes]) {
  put32(out + 0, kMagic);
  put16(out + 4, h.ver);
  put16(out + 6, uint16_t(h.kind));
  put32(out + 8, h.flags);
  put32(out + 12, h.session);
  put32(out + 16, h.epoch);
  put32(out + 20, h.seq);
  put64(out + 24, h.step);
  put32(out + 32, h.rows);
  put32(out + 36, h.bytes);
}

bool decode(const uint8_t in[kHeaderBytes], Header* h) {
  if (get32(in) != kMagic) return false;
  h->ver = get16(in + 4);
  h->kind = Kind(get16(in + 6));
  h->flags = get32(in + 8);
  h->session = get32(in + 12);
  h->epoch = get32(in + 16);
  h->seq = get32(in + 20);
  h->step = get64(in + 24);
  h->rows = get32(in + 32);
  h->bytes = get32(in + 36);
  return true;
}

Checker::Checker(uint32_t epoch, uint32_t row_bytes, uint32_t fragment_bytes, uint64_t max_message_bytes)
    : epoch_(epoch), row_bytes_(row_bytes), fragment_bytes_(fragment_bytes), max_message_bytes_(max_message_bytes) {}

std::string Checker::check(const Header& h) {
  if (h.ver != kWireVersion) return "wire version " + std::to_string(h.ver);
  if (!is_known_kind(uint16_t(h.kind))) return "unknown kind " + std::to_string(uint16_t(h.kind));
  if (h.flags & ~flag::kKnown) return "unknown flags";
  if (h.epoch != epoch_) return "epoch " + std::to_string(h.epoch) + ", connection is " + std::to_string(epoch_);
  // One counter per direction: a missing number is a lost frame, a smaller one a repeated or reordered frame.
  if (h.seq != next_seq_) {
    return "frame " + std::to_string(h.seq) + " where " + std::to_string(next_seq_) + " was due (lost or reordered)";
  }
  ++next_seq_;
  if (h.bytes > fragment_bytes_) return "frame of " + std::to_string(h.bytes) + " bytes, above one fragment";
  if (is_link_kind(h.kind)) {
    if (h.flags & flag::kMore) return std::string(kind_name(h.kind)) + " cannot be fragmented";
    if ((h.kind == Kind::Hello || h.kind == Kind::HelloAck)) return "a second HELLO on a connection";
    return {};
  }
  if (h.session == 0) return std::string(kind_name(h.kind)) + " for session 0";
  auto it = sessions_.find(h.session);
  if (h.kind == Kind::Open) {
    bool continuing = it != sessions_.end() && it->second.in_message && it->second.message_kind == Kind::Open;
    if (it != sessions_.end() && !continuing) return "OPEN of a session already open";
    if (!continuing) {
      it = sessions_.emplace(h.session, Session{}).first;
      it->second.end = h.step;
      it->second.resume = (h.flags & flag::kResume) != 0;
    }
  } else if (h.kind == Kind::Rows && it == sessions_.end()) {
    return "ROWS of session " + std::to_string(h.session) + " that was never opened";
  }
  if (it == sessions_.end()) return {};  // TOKEN, ACK, ERROR, CANCEL, CLOSE answer sessions opened the other way
  Session& s = it->second;
  // A session's messages never interleave: fragments continue the open message with its kind and flags.
  if (s.in_message) {
    if (h.kind != s.message_kind) return "a fragment of another kind inside a message";
    if ((h.flags & ~flag::kMore) != s.message_flags) return "flags changed inside a message";
  }
  s.message_bytes = s.in_message ? s.message_bytes + h.bytes : h.bytes;
  if (s.message_bytes > max_message_bytes_) return "message above the largest allowed";
  s.in_message = (h.flags & flag::kMore) != 0;
  s.message_kind = h.kind;
  s.message_flags = h.flags & ~flag::kMore;
  if (h.kind == Kind::Rows) return check_rows(s, h);
  if (!s.in_message && (h.kind == Kind::Cancel || h.kind == Kind::Close || h.kind == Kind::Error)) {
    sessions_.erase(it);
  }
  return {};
}

std::string Checker::check_rows(Session& s, const Header& h) {
  if (h.rows == 0 || uint64_t(h.rows) * row_bytes_ != h.bytes) {
    return "ROWS of " + std::to_string(h.rows) + " rows in " + std::to_string(h.bytes) + " bytes";
  }
  bool first_fragment = s.message_bytes == h.bytes;
  if (!first_fragment) {
    // The next fragment of the chunk continues exactly where the last one stopped.
    if (h.step != s.end) return "ROWS fragment at " + std::to_string(h.step) + ", expected " + std::to_string(s.end);
  } else if (s.last_draft) {
    // After a drafted batch [from, end) the next chunk starts in (from, end]: at least its first row was kept.
    if (h.step <= s.draft_from || h.step > s.end) {
      return "ROWS at " + std::to_string(h.step) + " after a draft batch [" + std::to_string(s.draft_from) + ", " +
             std::to_string(s.end) + ")";
    }
  } else if (s.resume) {
    // After an OPEN with RESUME at p the first chunk starts anywhere in [0, p]: where both stages resumed from.
    if (h.step > s.end) {
      return "ROWS at " + std::to_string(h.step) + " after an OPEN that resumes at most at " + std::to_string(s.end);
    }
  } else if (h.step != s.end) {
    return "ROWS at " + std::to_string(h.step) + ", expected " + std::to_string(s.end);
  }
  if (first_fragment) {
    s.draft_from = h.step;
    s.last_draft = (h.flags & flag::kDraft) != 0;
    s.resume = false;
  }
  s.end = h.step + h.rows;
  return {};
}

std::vector<uint8_t> encode_picks(const std::vector<Pick>& picks) {
  std::vector<uint8_t> p(picks.size() * kPickBytes);
  for (size_t i = 0; i < picks.size(); ++i) {
    uint8_t* o = p.data() + i * kPickBytes;
    std::memcpy(o, &picks[i].token, 4);
    std::memcpy(o + 4, &picks[i].gap, 4);
    std::memcpy(o + 8, &picks[i].digest, 8);
  }
  return p;
}

bool decode_picks(const std::vector<uint8_t>& payload, uint32_t rows, std::vector<Pick>* picks) {
  if (payload.size() != size_t(rows) * kPickBytes) return false;
  picks->resize(rows);
  for (uint32_t i = 0; i < rows; ++i) {
    const uint8_t* o = payload.data() + size_t(i) * kPickBytes;
    std::memcpy(&(*picks)[i].token, o, 4);
    std::memcpy(&(*picks)[i].gap, o + 4, 4);
    std::memcpy(&(*picks)[i].digest, o + 8, 8);
  }
  return true;
}

}  // namespace ragon::link
