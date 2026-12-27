// The held port on its way to proxygen (serve/serve_held.hpp): whichever allocation fails from the moment that a
// listener takes the socket, the descriptor is closed once. A second close() would hit whatever has the number by then.
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <new>
#include <utility>

#include "serve/serve_held.hpp"

namespace {
int g_socket = -1;            // the held socket
int g_null = -1;              // takes its number when it is closed: nothing else gets that, so each close counts
int g_closes = 0;             // of g_socket
thread_local int t_nth = 0;   // which allocation from the adoption on is to fail (0: none)
thread_local int t_left = 0;  // how many of them are still to come
}  // namespace

extern "C" int close(int fd) {
  if (fd < 0 || fd != g_socket) return int(syscall(SYS_close, fd));
  ++g_closes;
  return dup2(g_null, fd) < 0 ? -1 : 0;
}

// A listener that takes a socket asks for its address first, and only then allocates.
extern "C" int getsockname(int fd, sockaddr* address, socklen_t* size) noexcept {
  if (fd == g_socket && t_nth) t_left = std::exchange(t_nth, 0);
  return int(syscall(SYS_getsockname, fd, address, size));
}

void* operator new(size_t size) {
  if (t_left && --t_left == 0) throw std::bad_alloc();
  if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

int main() {
  int failures = 0;
  g_null = ::open("/dev/null", O_RDONLY);
  // The listener's list of sockets, the options' list of listeners, and the server's first.
  for (int nth = 1; nth <= 3; ++nth) {
    bool thrown = false;
    int fd = -1;
    g_closes = 0;
    {
      ragon::link::HeldPort held("127.0.0.1", 0, "--port", ragon::link::Addresses::first);
      g_socket = fd = int(held.socket());
      t_nth = nth;
      try {
        ragon::serve::serve_held(held, "127.0.0.1", proxygen::HTTPServerOptions(), [] {});
      } catch (const std::bad_alloc&) {
        thrown = true;
      }
    }
    t_nth = t_left = 0;
    g_socket = -1;
    ::close(fd);
    const bool ok = thrown && g_closes == 1;
    std::printf("%s allocation %d fails: %s, the socket is closed %d times\n", ok ? "ok  " : "FAIL", nth,
                thrown ? "the caller is told" : "the caller is not told", g_closes);
    failures += !ok;
  }
  return failures ? 1 : 0;
}
