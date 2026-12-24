// What a Metal allocation that found no memory throws: std::bad_alloc with its text, as gpu::MemoryError of
// backend/error.hpp, which needs a GPU runtime's headers. This one needs none, so host-only builds use it too.
#pragma once

#include <cstdio>
#include <new>
#include <string>

namespace ragon::metal {

class MemoryError : public std::bad_alloc {
 public:
  explicit MemoryError(const std::string& what) noexcept { std::snprintf(what_, sizeof what_, "%s", what.c_str()); }
  const char* what() const noexcept override { return what_; }

 private:
  char what_[192];
};

}  // namespace ragon::metal
