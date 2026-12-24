// A test's own scratch folder: NAME-XXXXXX under $TMPDIR (where mktemp(1) puts it), else under /tmp. When the
// folder cannot be made or takes no data (a read-only or full drive), the test ends here with one line on stderr that
// names the path and the system's reason, exit 1; before, a /tmp with 0 bytes free ended three tests with an uncaught
// exception, a missing key file or a bare exit 2.
#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <fcntl.h>
#include <unistd.h>

[[noreturn]] inline void no_temp_dir(const char* what, const std::string& path, int err) {
  std::fprintf(stderr, "cannot %s %s: %s\n", what, path.c_str(), std::strerror(err));
  std::exit(1);
}

inline std::string make_temp_dir(const char* name) {
  const char* top = std::getenv("TMPDIR");
  std::string dir = std::string(top && *top ? top : "/tmp") + "/" + name + "-XXXXXX";
  if (!::mkdtemp(dir.data())) no_temp_dir("make the test folder", dir, errno);
  // A full drive can still take a folder (a tmpfs does), so 1 MiB is written to it as a trial.
  const std::string probe = dir + "/probe", data(1 << 20, 'x');
  int err = 0;
  const int fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) err = errno;
  for (size_t at = 0; !err && at < data.size();) {
    const ssize_t n = ::write(fd, data.data() + at, data.size() - at);
    if (n > 0) at += size_t(n);
    else if (n == 0) err = ENOSPC;
    else if (errno != EINTR) err = errno;
  }
  if (fd >= 0 && ::close(fd) != 0 && !err) err = errno;  // a network drive may name its full disk only here
  ::unlink(probe.c_str());
  if (err) {
    ::rmdir(dir.c_str());
    no_temp_dir("write the test file", probe, err);
  }
  return dir;
}
