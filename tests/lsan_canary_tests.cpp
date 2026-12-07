// lsan_canary_tests: leaks on purpose. Under RAGON_SANITIZE on Linux ctest expects it to fail (WILL_FAIL): if it
// passes, LeakSanitizer did not run, and the sanitizer build's clean runs prove nothing (docs/memory-tracking.md).
#include <cstdio>
#include <cstdlib>

int main() {
  void* volatile leaked = std::malloc(4242);
  leaked = nullptr;
  std::printf("leaked 4242 bytes on purpose\n");
  return 0;
}
