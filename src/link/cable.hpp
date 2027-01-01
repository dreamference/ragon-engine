// The direct cable of two DGX Sparks (docs/stage-link.md section 8): the small interface behind which the link moves its
// ROWS bytes by RDMA. The link agrees on it over its own TLS connection and keeps every header there.
//
// Host memory only. link/cable.cpp holds the card that libibverbs drives; tests/link_cable_tests.cpp has a stand-in.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "link/socket.hpp"

namespace ragon::link {

// What one end tells the other before any byte moves: where its queue is and which memory it opened.
struct CableEnd {
  uint32_t queue = 0;
  uint32_t first = 0;  // the first packet's number
  uint32_t mtu = 0;    // the card's code for its packet size, not bytes
  uint32_t key = 0;    // opens the memory at `address`, and ends with the Cable
  uint64_t address = 0;
  std::array<uint8_t, 16> port{};  // the port's address (GID)
};
std::string cable_text(const CableEnd& end);
bool read_cable_text(std::string_view text, CableEnd* end);

// The link's own memory, `slots` times `slot_bytes` each way. The other end writes into `in` and into nothing else.
struct CableBuffers {
  const uint8_t* out = nullptr;
  uint8_t* in = nullptr;
  size_t slot_bytes = 0;
  uint32_t slots = 0;
};

struct Arrival {
  uint32_t seq = 0;    // the number of the frame whose bytes these are
  uint32_t bytes = 0;
};

// One connection's queue. Arrivals come in the order of the writes. Every false names its reason and is final.
class Cable {
 public:
  virtual ~Cable() = default;  // ends its keys: after it nobody writes into the buffers
  virtual CableEnd end() const = 0;
  // May block while the peer's address is looked up. Once it is true the peer's writes are taken.
  virtual bool join(const CableEnd& peer, std::string* why) = 0;
  // Sends slot `slot` of `out` into the same slot of the peer's `in`. The slot is the card's until `written` counts it.
  virtual bool write(uint32_t slot, uint32_t bytes, uint32_t seq, std::string* why) = 0;
  // Adds what came since the last call to both, until `arrivals`, the unread ones, are one more than the slots: that is
  // more than an honest peer can have under way, and the connection is to end. What is left comes with the next call.
  virtual bool poll(std::vector<Arrival>* arrivals, uint64_t* written, std::string* why) = 0;
  // ready() becomes readable with the next failure, and with `all` also with the next arrival or finished write. What
  // came before the call does not count, so poll() once more after it.
  virtual bool arm(bool all, std::string* why) = 0;
  virtual net::Socket ready() const = 0;
};

class CableCard {
 public:
  virtual ~CableCard() = default;
  // Opens the card for one connection; null with the reason when it cannot. Called only when both ends want the cable.
  virtual std::unique_ptr<Cable> open(const CableBuffers& buffers, std::string* why) = 0;
};

// The RDMA port that carries `address`, this box's address on the direct cable. Loads libibverbs with the first open().
std::shared_ptr<CableCard> verbs_card(std::string address);

}  // namespace ragon::link
