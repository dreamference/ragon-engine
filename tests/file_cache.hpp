// How much of a file the system keeps in its file cache (Linux), for the tests of what a loader leaves there.
#pragma once
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ragon::test {

// Bytes of `path` in the file cache. The file is written back first: only a written-back page can be dropped.
inline size_t cached_bytes(const std::string& path) {
  const size_t page = size_t(::sysconf(_SC_PAGESIZE));
  const int fd = ::open(path.c_str(), O_RDONLY);
  struct stat st {};
  if (fd < 0 || ::fsync(fd) != 0 || ::fstat(fd, &st) != 0) throw std::runtime_error("cannot read " + path);
  const size_t n = size_t(st.st_size);
  void* p = ::mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  std::vector<unsigned char> in((n + page - 1) / page);
  const int bad = ::mincore(p, n, in.data());
  ::munmap(p, n);
  if (bad) throw std::runtime_error("mincore " + path);
  return page * size_t(std::count_if(in.begin(), in.end(), [](unsigned char c) { return c & 1; }));
}

}  // namespace ragon::test
#endif
