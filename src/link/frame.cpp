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
  return (k >= uint16_t(Kind::Hello) && k <= uint16_t(Kind::Cable)) ||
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
    case Kind::Cable: return "CABLE";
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

Inbound inbound(bool listen, uint32_t stage, uint32_t stages) {
  if (stages == 2) return stage == 0 ? Inbound::kAnswers : Inbound::kRequests;  // one connection, both directions
  // A dialer gets the answers its next stage relays back; the ring's last stage, dialing stage 0, gets none.
  if (!listen) return stage + 1 == stages ? Inbound::kNothing : Inbound::kAnswers;
  return stage == 0 ? Inbound::kAnswers : Inbound::kRequests;
}

Checker::Checker(uint32_t epoch, uint32_t row_bytes, uint32_t fragment_bytes, uint64_t max_message_bytes,
                 Inbound inbound)
    : epoch_(epoch),
      row_bytes_(row_bytes),
      fragment_bytes_(fragment_bytes),
      max_message_bytes_(max_message_bytes),
      inbound_(inbound) {}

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
  const bool answer = h.kind == Kind::Ack || h.kind == Kind::Token || h.kind == Kind::Error;
  if (inbound_ != (answer ? Inbound::kAnswers : Inbound::kRequests)) {
    return std::string(kind_name(h.kind)) + " in the wrong direction";
  }
  const bool more = (h.flags & flag::kMore) != 0;
  const uint32_t flags = h.flags & ~(flag::kMore | flag::kCable);  // a message may change to the cable on its way
  const bool rows = h.kind == Kind::Rows;
  if (!rows && (h.flags & flag::kCable)) return std::string(kind_name(h.kind)) + " by the cable";
  if (rows && (h.rows == 0 || uint64_t(h.rows) * row_bytes_ != h.bytes)) {
    return "ROWS of " + std::to_string(h.rows) + " rows in " + std::to_string(h.bytes) + " bytes";
  }
  // A session's messages never interleave: fragments continue the open message with its kind, flags and position.
  auto it = messages_.find(h.session);
  if (it != messages_.end()) {
    const Partial& p = it->second;
    if (h.kind != p.kind) return "a fragment of another kind inside a message";
    if (flags != p.flags) return "flags changed inside a message";
    if (h.step != p.step) {
      return std::string(kind_name(h.kind)) + " fragment at " + std::to_string(h.step) + ", expected " +
             std::to_string(p.step);
    }
    if (!rows && h.rows != p.rows) return "rows changed inside a message";
  }
  const uint64_t bytes = (it == messages_.end() ? 0 : it->second.bytes) + h.bytes;
  if (bytes > max_message_bytes_) return "message above the largest allowed";
  if (rows && h.step > UINT64_MAX - h.rows) return "ROWS past the largest position";
  if (!more) {
    if (it != messages_.end()) messages_.erase(it);
    return {};
  }
  messages_[h.session] = Partial{h.kind, flags, rows ? h.step + h.rows : h.step, h.rows, bytes};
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
