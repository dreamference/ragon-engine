// The shared-memory probe says why a reading failed (dreamference/ragon-tracker#4914): the status of both readings is
// "unknown error", and only the cause says which one it was and what to do. The probe's own source runs, on a stand-in
// device.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define main probe_main
#include "shared_memory_probe.cu"
#undef main

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  std::printf("FAILED: %s\n", what.c_str());
  ++failures;
}

template <class Read>
void says(const char* cause, const char* reading, Read read) {
  std::string said = "no failure";
  try {
    read();
  } catch (const std::exception& e) {
    said = e.what();
  }
  expect(said.find(cause) != std::string::npos,
         std::string(reading) + " failed for \"" + cause + "\", and the probe says: " + said);
}

int probe() {
  char name[] = "ragon-shared-memory-probe", sequence[] = "steps";
  char* arguments[] = {name, sequence, nullptr};
  return probe_main(2, arguments);
}
}  // namespace

int main() {
  expect(probe() == 0, "a sequence whose readings succeed ends with 0");

  gpu::shared_cause = "no counter of shared memory for this process";
  says(gpu::shared_cause, "shared memory", [] { shared_now(); });
  expect(probe() == 1, "a sequence without its shared reading ends with 1");
  gpu::shared_cause = nullptr;

  gpu::own_cause = "no adapter with memory of its own";
  says(gpu::own_cause, "dedicated memory", [] { say("before"); });
  expect(probe() == 1, "a sequence without its dedicated reading ends with 1");

  if (!failures) std::puts("shared memory probe: pass");
  return failures != 0;
}
