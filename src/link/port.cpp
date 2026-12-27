#include "link/port.hpp"

#include <charconv>
#include <memory>
#include <stdexcept>
#include <utility>

#include "link/socket.hpp"

namespace ragon::link {
namespace {

std::string cannot_listen(const addrinfo& a, const std::string& port) {
  char address[NI_MAXHOST] = "";
  getnameinfo(a.ai_addr, static_cast<net::Length>(a.ai_addrlen), address, sizeof(address), nullptr, 0, NI_NUMERICHOST);
  return "cannot listen on " + std::string(address) + " port " + port + ": ";
}

}  // namespace

uint16_t port_number(const std::string& option, const std::string& text) {
  uint16_t port = 0;
  const char* const end = text.data() + text.size();
  if (const auto [at, error] = std::from_chars(text.data(), end, port); error != std::errc() || at != end || port == 0)
    throw std::invalid_argument(option + ": \"" + text + "\" is no port (a whole number from 1 to 65535)");
  return port;
}

HeldPort::HeldPort(const std::string& host, uint16_t port, const std::string& option, Addresses free)
    : in_use_("; end the program that has this port, or choose another port with " + option) {
  net::start();
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string number = std::to_string(port);
  const int rc = getaddrinfo(host.empty() ? nullptr : host.c_str(), number.c_str(), &hints, &res);
  if (rc != 0) throw std::runtime_error("listen address " + host + ": " + net::address_error(rc));
  const std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(res, freeaddrinfo);
  const auto refuse = [&](const addrinfo& a, int why) {
    throw std::runtime_error(cannot_listen(a, number) + net::bind_message(why) +
                             (net::in_use(why) ? in_use_ : "; choose another address or port with " + option));
  };
  const addrinfo* mine = free == Addresses::first ? res : nullptr;
  int why = 0;
  // Each is tried and released before the port is taken: held together, "every address" of IPv4 and of IPv6 would refuse
  // each other.
  for (const addrinfo* a = mine ? nullptr : res; a; a = a->ai_next) {
    if (const auto fd = net::bound(*a, &why); fd != net::invalid) {
      net::close(fd);
      if (!mine) mine = a;
    } else if (!net::absent(why) || (!mine && !a->ai_next)) {
      refuse(*a, why);
    }
  }
  where_ = cannot_listen(*mine, number);
  const auto fd = net::bound(*mine, &why);
  if (fd == net::invalid) refuse(*mine, why);
  socket_ = static_cast<intptr_t>(fd);  // nothing throws from here on
  sockaddr_storage at{};
  net::Length size = sizeof(at);
  getsockname(fd, reinterpret_cast<sockaddr*>(&at), &size);
  port_ = ntohs(at.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&at)->sin6_port
                                         : reinterpret_cast<sockaddr_in*>(&at)->sin_port);
#ifdef __APPLE__
  address_ = at;
  net::close(static_cast<net::Socket>(std::exchange(socket_, -1)));
  where_ = cannot_listen(*mine, std::to_string(port_));  // the port that is taken later, also when any was asked for
#endif
}

HeldPort::~HeldPort() {
  if (socket_ != -1) net::close(static_cast<net::Socket>(socket_));
}

intptr_t HeldPort::socket() {
#ifdef __APPLE__
  if (socket_ == -1) {
    addrinfo mine{};
    mine.ai_family = address_.ss_family;
    mine.ai_socktype = SOCK_STREAM;
    mine.ai_addr = reinterpret_cast<sockaddr*>(&address_);
    mine.ai_addrlen = address_.ss_len;
    int why = 0;
    const auto fd = net::bound(mine, &why);
    if (fd == net::invalid) throw std::runtime_error(refusal(net::bind_message(why)));
    socket_ = static_cast<intptr_t>(fd);
  }
#endif
  if (!net::before_listen(static_cast<net::Socket>(socket_))) throw std::runtime_error(refusal(net::message()));
  return socket_;
}

intptr_t HeldPort::listen(int backlog) {
  if (::listen(static_cast<net::Socket>(socket()), backlog) != 0)
    throw std::runtime_error(refusal(net::bind_message(net::error())));
  return std::exchange(socket_, -1);
}

}  // namespace ragon::link
