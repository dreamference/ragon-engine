// serve/host_memory.cpp for the stand-in server: the same, but that the machine's memory is what RAGON_STANDIN_HOST_MB says,
// "AVAILABLE TOTAL" in MiB, when it is set. A start reads both before it plans.
#define host_available_mb host_available_mb_host_os
#define host_total_mb host_total_mb_host_os
#include "serve/host_memory.cpp"
#undef host_available_mb
#undef host_total_mb

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ragon::serve {

static bool given(long& available, long& total) {
  const char* text = std::getenv("RAGON_STANDIN_HOST_MB");
  if (text && std::sscanf(text, "%ld %ld", &available, &total) != 2)
    throw std::runtime_error("stand-in: RAGON_STANDIN_HOST_MB is not \"AVAILABLE TOTAL\"");
  return text;
}

long host_available_mb() {
  long available = 0, total = 0;
  return given(available, total) ? available : host_available_mb_host_os();
}

long host_total_mb() {
  long available = 0, total = 0;
  return given(available, total) ? total : host_total_mb_host_os();
}

}  // namespace ragon::serve
