// What the real cable (src/link/cable.cpp) takes from the card in one poll(), over the stand-in of libibverbs.so.1 in
// standin_verbs.cpp. This program is linked with that library, so the cable's dlopen() finds it loaded.
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "link/cable.hpp"

using namespace ragon::link;

extern "C" long standin_arrivals, standin_finished, standin_receives;
extern "C" uint32_t standin_seq;

// The system's word that the port speaks RoCE v2, which no file of a machine without the card says.
static FILE* open_file(const char* as, const char* path, const char* mode) {
  if (!std::strstr(path, "/standin0/")) {
    return reinterpret_cast<FILE* (*)(const char*, const char*)>(dlsym(RTLD_NEXT, as))(path, mode);
  }
  FILE* const f = std::tmpfile();
  std::fputs("RoCE v2\n", f);
  std::rewind(f);
  return f;
}
extern "C" FILE* fopen(const char* path, const char* mode) { return open_file("fopen", path, mode); }
extern "C" FILE* fopen64(const char* path, const char* mode) { return open_file("fopen64", path, mode); }

static int failures = 0;
static void expect(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAILED", what.c_str());
  failures += !ok;
}

int main() {
  constexpr uint32_t kSlots = 16;
  static uint8_t out[kSlots * 4096], in[kSlots * 4096];
  std::string why;
  const auto card = verbs_card("10.0.0.1");
  const std::unique_ptr<Cable> cable = card->open({out, in, 4096, kSlots}, &why);
  expect(cable != nullptr, "the cable opens on the stand-in (" + why + ")");
  if (!cable) return 1;

  // An honest neighbor: every slot's bytes came, and every write of ours is done.
  std::vector<Arrival> unread;
  uint64_t written = 0;
  standin_arrivals = standin_finished = kSlots;
  expect(cable->poll(&unread, &written, &why) && unread.size() == kSlots && written == kSlots,
         "one call takes all the slots hold: " + std::to_string(unread.size()) + " arrivals, " +
             std::to_string(written) + " writes done");

  // One that never stops: the call ends soon after the first arrival too many, which tells the link to end it.
  unread.clear();
  standin_arrivals = 100000;
  const bool well = cable->poll(&unread, &written, &why);
  expect(well && unread.size() > kSlots && unread.size() <= 2 * kSlots,
         "a neighbor that writes on and on: " + std::to_string(unread.size()) + " arrivals in one call");

  // What a call left comes with the next ones, in order, and a receive waits for every slot again.
  while (standin_arrivals > 0 && cable->poll(&unread, &written, &why)) {
    for (size_t i = 1; i < unread.size(); ++i) failures += unread[i].seq != unread[i - 1].seq + 1;
    unread.erase(unread.begin(), unread.end() - 1);
  }
  expect(standin_seq == kSlots + 100000 && unread.back().seq == standin_seq - 1, "nothing is lost between the calls");
  expect(standin_receives == long(kSlots), "a receive waits for every slot");
  std::printf("%d failures\n", failures);
  return failures ? 1 : 0;
}
