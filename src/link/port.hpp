// The port that a program of the engine listens on: which one, and having it from before the model load on.
#pragma once

#ifdef __APPLE__
#include <sys/socket.h>
#endif

#include <cstdint>
#include <string>

namespace ragon::link {

// The port `text` names, for the option that gave it. Throws std::invalid_argument with that option for anything but a
// whole number from 1 to 65535: 70000 would be port 4464, and 0 a port that nobody was told.
uint16_t port_number(const std::string& option, const std::string& text);

// Which addresses of a name must have the port free. A name can have several: `localhost` is often ::1 and 127.0.0.1.
enum class Addresses {
  // The first, which is held. A server: another program may have the port on the others.
  first,
  // Each that this machine has; the first of them is held. A link: its peer may dial any of them, and would reach the
  // port's other holder.
  every,
};

// A port that this program is to serve once its model is loaded, in minutes. Whoever dials it until then is refused at
// once, as on a port that nobody has, and a port that is taken now costs no load. Linux and Windows: the program has the
// port from now on, and no other can take it. macOS: it is only tried now and taken when the program is to listen,
// because macOS leaves a call to a port that is bound and does not listen without an answer until the caller gives up
// (75 s by default). Another program can take it there in between, and then the start is refused after the load. Throws
// std::runtime_error with the address, the port, the reason and what to do when the port cannot be had; `option` is the
// one that chooses another.
class HeldPort {
 public:
  // `host` "" is every address of this machine. Port 0: any.
  HeldPort(const std::string& host, uint16_t port, const std::string& option, Addresses free);
  ~HeldPort();
  HeldPort(const HeldPort&) = delete;
  HeldPort& operator=(const HeldPort&) = delete;

  uint16_t port() const { return port_; }
  // Serves the port from now on, or throws as above. The socket is the caller's to close.
  intptr_t listen(int backlog);
  // For a server that listens on the socket itself, at once: socket() is ready for that and still closed here, until
  // release() leaves it to the server. The server's failure to listen is said with refusal().
  intptr_t socket();
  void release() noexcept { socket_ = -1; }
  std::string refusal(const std::string& why) const { return where_ + why + in_use_; }

 private:
  intptr_t socket_ = -1;
#ifdef __APPLE__
  sockaddr_storage address_{};  // with the port, to take when the program is to listen
#endif
  uint16_t port_ = 0;
  std::string where_, in_use_;
};

}  // namespace ragon::link
