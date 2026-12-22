// Descriptor ownership and wakeup behavior of a stage process on Linux and Darwin.
#include "link/socket.hpp"

#include <sys/wait.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace net = ragon::link::net;

namespace {

void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", what);
    std::exit(1);
  }
}

// Take a snapshot before starting any threads. Exclude the directory's own descriptor
// by checking which entries still exist after the iterator closes.
std::set<int> open_fds() {
  std::set<int> fds;
  for (const auto& entry : std::filesystem::directory_iterator("/dev/fd")) {
    fds.insert(std::stoi(entry.path().filename().string()));
  }
  std::erase_if(fds, [](int fd) { return fcntl(fd, F_GETFD) < 0; });
  return fds;
}

void check_exec(const char* self, const std::set<int>& fds) {
  std::vector<std::string> args{self, "--after-exec"};
  for (int fd : fds) args.push_back(std::to_string(fd));
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);

  pid_t child = fork();
  require(child >= 0, "could not fork descriptor check");
  if (child == 0) {
    execvp(self, argv.data());
    _exit(127);
  }
  int status;
  require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "stage descriptors survived exec or the child check failed");
}

void check_stage(const char* self) {
  int listener = net::open(AF_INET, SOCK_STREAM, 0);
  int client = net::open(AF_INET, SOCK_STREAM, 0);
  require(listener >= 0 && client >= 0, "could not open stage sockets");
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  auto* addr = reinterpret_cast<sockaddr*>(&address);
  socklen_t len = sizeof(address);
  require(bind(listener, addr, len) == 0 && listen(listener, 1) == 0 &&
              getsockname(listener, addr, &len) == 0 && connect(client, addr, len) == 0,
          "could not connect stage sockets");
  int peer = net::accept(listener);
  require(peer >= 0, "could not accept stage socket");

  const auto before = open_fds();
  {
    net::Wake wake;
    auto ends = open_fds();
    for (int fd : before) ends.erase(fd);
    require(ends.size() == 2 && ends.contains(wake.reader()), "wake must own both pipe ends");
    for (int fd : ends) {
      int flags = fcntl(fd, F_GETFL);
      require(flags >= 0 && (flags & O_NONBLOCK), "wake pipe end can block");
    }

    pollfd ready{wake.reader(), POLLIN, 0};
    for (int cycle = 0; cycle != 2; ++cycle) {
      require(poll(&ready, 1, 0) == 0, "drained pipe still signals");
      wake.notify();
      wake.notify();
      require(poll(&ready, 1, 0) == 1 && (ready.revents & POLLIN), "wake notification lost");
      wake.drain();
    }
    require(poll(&ready, 1, 0) == 0, "wake pipe did not drain");

    ends.insert({listener, client, peer});
    check_exec(self, ends);
  }
  require(open_fds() == before, "wake descriptors leaked after shutdown");
  net::close(peer);
  net::close(client);
  net::close(listener);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    require(argc == 7 && std::string(argv[1]) == "--after-exec", "expected five stage descriptors");
    for (int i = 2; i < argc; ++i) {
      require(fcntl(std::stoi(argv[i]), F_GETFD) < 0 && errno == EBADF, "descriptor inherited after exec");
    }
  } else {
    check_stage(argv[0]);
  }
}
