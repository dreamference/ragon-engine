// What a failed device call throws.
#pragma once

#include <stdexcept>
#include <string>

#include "backend/runtime.hpp"

namespace ragon::gpu {

// Throws for a call that returned `e` (not kSuccess): std::runtime_error.
[[noreturn]] inline void throw_error(Error e, const std::string& what) {
  const std::string text = what + ": " + error_string(e);
  throw std::runtime_error(text);
}

}  // namespace ragon::gpu
