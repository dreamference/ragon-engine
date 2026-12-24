// The names src/serve/metal_serve.mm uses that only macOS has, for its Linux test build (tests/metal_standin).
#pragma once

#include <sys/socket.h>
#include <sys/stat.h>

#include <cstdint>

#define st_mtimespec st_mtim
#define SO_NOSIGPIPE 0  // no option of Linux: refused, and the server ignores SIGPIPE anyway

inline int _NSGetExecutablePath(char*, uint32_t*) { return -1; }
