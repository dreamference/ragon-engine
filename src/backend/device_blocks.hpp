// Device memory an object holds until it goes. Rule: every allocation is in such a list from the moment it exists, and
// the list frees itself, so a constructor that throws gives back all it took: C++ then destroys the members but does
// not run the object's own destructor.
#pragma once

#include <cstddef>
#include <vector>

#include "backend/runtime.hpp"

namespace ragon::gpu {

class DeviceBlocks : public std::vector<void*> {
 public:
  DeviceBlocks() = default;
  DeviceBlocks(const DeviceBlocks&) = delete;
  DeviceBlocks& operator=(const DeviceBlocks&) = delete;
  ~DeviceBlocks() { free_all(); }

  // Allocates `bytes` into *p and holds them. The place in the list is made first: it can throw, and nothing is held yet.
  Error add(void** p, size_t bytes) {
    push_back(nullptr);
    void* got = nullptr;
    const Error e = device_alloc(&got, bytes);
    if (e == kSuccess) *p = back() = got;
    else pop_back();
    return e;
  }
  // Frees the newest one: its owner could not fill it.
  void drop_last() {
    give_back(back());
    pop_back();
  }
  void free_all() {
    for (void* p : *this) give_back(p);
    clear();
  }

 private:
  // The runtime also keeps a failed free as the thread's last error, and the next check of launches would report it.
  static void give_back(void* p) {
    if (device_free(p) != kSuccess) (void)last_error();
  }
};

}  // namespace ragon::gpu
