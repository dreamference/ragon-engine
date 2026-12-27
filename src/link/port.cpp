#include "link/port.hpp"

#include <charconv>
#include <stdexcept>

namespace ragon::link {

uint16_t port_number(const std::string& option, const std::string& text) {
  uint16_t port = 0;
  const char* const end = text.data() + text.size();
  if (const auto [at, error] = std::from_chars(text.data(), end, port); error != std::errc() || at != end || port == 0)
    throw std::invalid_argument(option + ": \"" + text + "\" is no port (a whole number from 1 to 65535)");
  return port;
}

}  // namespace ragon::link
