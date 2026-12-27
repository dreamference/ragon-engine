// The port that a program of the engine listens on: which one, and having it from before the model load on.
#pragma once

#include <cstdint>
#include <string>

namespace ragon::link {

// The port `text` names, for the option that gave it. Throws std::invalid_argument with that option for anything but a
// whole number from 1 to 65535: 70000 would be port 4464, and 0 a port that nobody was told.
uint16_t port_number(const std::string& option, const std::string& text);

// A port that this program has and does not serve yet. No other program can take it, and whoever dials it is refused, as
// on a port that nobody has: so a program takes it before a model load of minutes, a taken port costs no load, and its
// callers see no difference until it listens. Throws std::runtime_error with the address, the port, the reason and what
// to do when the port cannot be had; `option` is the one that chooses another.
class HeldPort {
 public:
  // `host` "" is every address. A name with several addresses must have the port free on each, since a caller may dial any
  // of them and would reach the port's other holder; the port is held on the first that this machine has. Port 0: any.
  HeldPort(const std::string& host, uint16_t port, const std::string& option);
  ~HeldPort();
  HeldPort(const HeldPort&) = delete;
  HeldPort& operator=(const HeldPort&) = delete;

  uint16_t port() const { return port_; }
  // The socket, for the caller to close. listen() serves the port from then on, or throws as above; release() leaves
  // listening on it to the caller, who does so at once and says a failure's reason with refusal().
  intptr_t listen(int backlog);
  intptr_t release();
  std::string refusal(const std::string& why) const { return where_ + why + in_use_; }

 private:
  intptr_t socket_ = -1;
  uint16_t port_ = 0;
  std::string where_, in_use_;
};

}  // namespace ragon::link
