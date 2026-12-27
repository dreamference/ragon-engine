// The socket and wake descriptors of one encrypted stage link.
#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ragon::link::net {
#ifdef _WIN32
using Socket = SOCKET;
using Length = int;
using Poll = WSAPOLLFD;
constexpr Socket invalid = INVALID_SOCKET;
inline void start() {
  struct Runtime {
    Runtime() {
      WSADATA data;
      if (WSAStartup(MAKEWORD(2, 2), &data)) throw std::runtime_error("cannot initialize Winsock");
    }
    ~Runtime() { WSACleanup(); }
  };
  static Runtime runtime;
}
inline void close(Socket fd) { closesocket(fd); }
// Ends a blocked call on it, as shutdown() alone does elsewhere: here that only refuses the calls that come after it.
inline void interrupt(Socket fd) {
  shutdown(fd, SD_BOTH);
  CancelIoEx(reinterpret_cast<HANDLE>(fd), nullptr);
}
inline int error() { return WSAGetLastError(); }
inline std::string address_error(int code) { return gai_strerrorA(code); }
inline bool connecting() { return error() == WSAEWOULDBLOCK; }
inline bool absent(int code) { return code == WSAEADDRNOTAVAIL || code == WSAEAFNOSUPPORT; }  // no such address here
inline bool in_use(int code) { return code == WSAEADDRINUSE || code == WSAEACCES; }  // for bind_message()'s reasons
inline int poll(Poll* fds, int n, int ms) { return WSAPoll(fds, n, ms); }
inline void block_sigpipe() {}
// Overlapped, as socket() makes them: on any other socket Windows ignores SO_RCVTIMEO and SO_SNDTIMEO (a 500 ms timeout
// had not ended a recv after 3 s), and a call waits until another thread's call on the same socket has ended.
inline Socket open(int family, int type, int protocol) {
  return WSASocketW(family, type, protocol, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
}
inline Socket accept(Socket fd) { return ::accept(fd, nullptr, nullptr); }
inline bool nonblocking(Socket fd, bool on) {
  u_long flag = on;
  return ioctlsocket(fd, FIONBIO, &flag) == 0;
}
#else
using Socket = int;
using Length = socklen_t;
using Poll = pollfd;
constexpr Socket invalid = -1;
inline void start() {}
inline void close(Socket fd) { ::close(fd); }
inline void interrupt(Socket fd) { shutdown(fd, SHUT_RDWR); }  // ends a blocked read or write on it
inline int error() { return errno; }
inline std::string address_error(int code) { return gai_strerror(code); }
inline bool connecting() { return errno == EINPROGRESS; }
inline bool absent(int code) { return code == EADDRNOTAVAIL || code == EAFNOSUPPORT; }  // no such address here
inline bool in_use(int code) { return code == EADDRINUSE; }
using ::poll;
inline void block_sigpipe() {
  sigset_t s;
  sigemptyset(&s);
  sigaddset(&s, SIGPIPE);
  pthread_sigmask(SIG_BLOCK, &s, nullptr);
}
inline Socket private_fd(Socket fd) {
  if (fd == invalid) return invalid;
  int status = fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
  // Darwin can deliver SIGPIPE to another thread, even when the writer blocks it.
  const int on = 1;
  if (status == 0) status = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
  if (status < 0) {
    const int saved_errno = errno;
    close(fd);
    errno = saved_errno;
    return invalid;
  }
  return fd;
}
inline Socket open(int family, int type, int protocol) {
#ifdef __linux__
  return socket(family, type | SOCK_CLOEXEC, protocol);
#else
  return private_fd(socket(family, type, protocol));
#endif
}
inline Socket accept(Socket fd) {
#ifdef __linux__
  return accept4(fd, nullptr, nullptr, SOCK_CLOEXEC);
#else
  return private_fd(::accept(fd, nullptr, nullptr));
#endif
}
inline bool nonblocking(Socket fd, bool on) {
  const int flags = fcntl(fd, F_GETFL);
  return flags >= 0 && fcntl(fd, F_SETFL, on ? flags | O_NONBLOCK : flags & ~O_NONBLOCK) == 0;
}
#endif

inline std::string message(int code = error()) { return std::system_category().message(code); }

template<class T>
inline bool option(Socket fd, int level, int name, const T& value) {
  return setsockopt(fd, level, name, reinterpret_cast<const char*>(&value), sizeof(value)) == 0;
}

inline void timeouts(Socket fd, std::chrono::milliseconds t) {
#ifdef _WIN32
  const DWORD value = static_cast<DWORD>(t.count());
#else
  const timeval value{long(t.count() / 1000), static_cast<decltype(timeval::tv_usec)>((t.count() % 1000) * 1000)};
#endif
  option(fd, SOL_SOCKET, SO_RCVTIMEO, value);
  option(fd, SOL_SOCKET, SO_SNDTIMEO, value);
}

// Why a stage may not bind an address. Windows says only "forbidden by its access permissions" (10013) when a program
// holds the port on every address, or the port is in a reserved range.
inline std::string bind_message(int code) {
#ifdef _WIN32
  if (code == WSAEACCES) return "the port is in use by a program on every address, or reserved by Windows";
#endif
  return message(code);
}

// A socket bound to one address, which no other program can bind while it does not listen yet (link/port.hpp);
// invalid, with the system's reason in *why, when it cannot be. A restart need not wait for the last connections of the
// program before it to time out: SO_REUSEADDR is for that. On Linux it also lets another program that sets it bind the
// port too, for as long as nobody listens, so there it is set only for a port that is said to be in use, and only for the
// bind; before_listen() sets it for good, because a port whose old connections lack it is refused to the next start.
inline Socket bound(const addrinfo& a, int* why) {
  const Socket fd = open(a.ai_family, a.ai_socktype, a.ai_protocol);
  if (fd != invalid) {
    const auto binds = [&] { return bind(fd, a.ai_addr, static_cast<Length>(a.ai_addrlen)) == 0; };
#ifdef _WIN32
    const bool had = option(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1) && binds();
#elif defined(__linux__)
    // "In use" is said of old connections that linger, of a program that listens, and of one that has bound the port with
    // SO_REUSEADDR and does not listen yet. The second try is refused only for the program that listens. The third case
    // cannot be told from the first: both then have the port, and one of them is refused when it listens.
    bool had = binds();
    if (!had && in_use(error()))
      had = option(fd, SOL_SOCKET, SO_REUSEADDR, 1) && binds() && option(fd, SOL_SOCKET, SO_REUSEADDR, 0);
#else
    const bool had = option(fd, SOL_SOCKET, SO_REUSEADDR, 1) && binds();
#endif
    if (had) return fd;
  }
  *why = error();
  if (fd != invalid) close(fd);
  return invalid;
}

// False, with the system's reason in error(), when the next start could be refused the port.
inline bool before_listen([[maybe_unused]] Socket fd) {
#ifdef __linux__
  return option(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#else
  return true;
#endif
}

inline bool connected(Socket fd, std::chrono::milliseconds timeout, std::string* why) {
  Poll p{fd, POLLOUT, 0};
  int ready = net::poll(&p, 1, int(timeout.count()));
  int err = 0;
  Length len = sizeof(err);
  if (ready > 0 && getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) == 0 && err == 0 &&
      (p.revents & POLLOUT)) return true;
  *why = ready == 0 ? "connect timed out" : "connect: " + message(err ? err : error());
  return false;
}

// A pollable wakeup for the I/O thread; the descriptors live as long as their Link.
class Wake {
 public:
  Wake() {
    start();
#ifdef _WIN32
    // WSAPoll accepts sockets only. Bind both ends to ephemeral loopback ports and connect
    // them to one another so an unrelated datagram cannot enter this private wake queue.
    sockaddr_in addr[2]{};
    bool ok = true;
    for (int i = 0; i != 2 && ok; ++i) {
      fds_[i] = open(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
      addr[i].sin_family = AF_INET;
      addr[i].sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      int len = sizeof(addr[i]);
      ok = fds_[i] != invalid && bind(fds_[i], reinterpret_cast<sockaddr*>(&addr[i]), len) == 0 &&
           getsockname(fds_[i], reinterpret_cast<sockaddr*>(&addr[i]), &len) == 0;
    }
    for (int i = 0; i != 2 && ok; ++i)
      ok = connect(fds_[i], reinterpret_cast<sockaddr*>(&addr[1-i]), sizeof(addr[i])) == 0 && nonblocking(fds_[i], true);
#elif defined(__linux__)
    bool ok = pipe2(fds_, O_NONBLOCK | O_CLOEXEC) == 0;
#else
    bool ok = pipe(fds_) == 0;
    for (int i = 0; i != 2 && ok; ++i)
      ok = fcntl(fds_[i], F_SETFD, FD_CLOEXEC) == 0 && nonblocking(fds_[i], true);
#endif
    if (!ok) {
      const auto why = message();
      release();
      throw std::runtime_error("link wakeup: " + why);
    }
  }
  ~Wake() { release(); }
  Wake(const Wake&) = delete;
  Wake& operator=(const Wake&) = delete;
  Socket reader() const { return fds_[0]; }
  void notify() {
    const char byte = 1;
#ifdef _WIN32
    send(fds_[1], &byte, 1, 0);
#else
    (void)!write(fds_[1], &byte, 1);  // a full pipe has already woken the reader
#endif
  }
  void drain() {
    char buf[64];
#ifdef _WIN32
    while (recv(fds_[0], buf, sizeof(buf), 0) > 0) {}
#else
    while (read(fds_[0], buf, sizeof(buf)) > 0) {}
#endif
  }
 private:
  Socket fds_[2] = {invalid, invalid};
  void release() {
    for (auto fd : fds_) if (fd != invalid) net::close(fd);
  }
};
}  // namespace ragon::link::net
