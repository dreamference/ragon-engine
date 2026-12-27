// listen() of a machine that refuses it when RAGON_STANDIN_NO_LISTEN is set: the last thing of a server's start that can
// fail, with its model loaded. Linux only; linked into or preloaded with the server under tests/serve_ports_test.py.
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>

extern "C" int listen(int fd, int backlog) {
  if (std::getenv("RAGON_STANDIN_NO_LISTEN")) return errno = EADDRINUSE, -1;
  return int(syscall(SYS_listen, fd, backlog));
}
