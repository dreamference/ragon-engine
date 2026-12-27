// The port that a program of the engine listens on.
#pragma once

#include <cstdint>
#include <string>

namespace ragon::link {

// The port `text` names, for the option that gave it. Throws std::invalid_argument with that option for anything but a
// whole number from 1 to 65535: 70000 would be port 4464, and 0 a port that nobody was told.
uint16_t port_number(const std::string& option, const std::string& text);

}  // namespace ragon::link
