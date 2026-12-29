// What windows_memory() says of this computer (dreamference/ragon-tracker#3326). On Windows the answers are judged by what the
// system then does: memory that this process commits and fills has to be missing in the next reading. Elsewhere stand-ins of
// the two Windows headers (tests/advisor_fixture/windows) answer, and every number is compared exactly.
#include "advisor/windows_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace ragon::advisor;
namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  std::printf("FAILED: %s\n", what.c_str());
  ++failures;
}

#ifdef _WIN32
void say(const char* when, const StageMemory& m) {
  std::printf("%s: host %ld, system commit %ld, process commit %ld, page file %ld MiB\n", when, m.host_mb, m.commit_mb,
              m.process_commit_mb, m.page_file_mb);
}

// Other programs move the numbers too, so one of three tries has to show the block on every counter, and its return.
bool shows_a_block() {
  constexpr long mib = 1024;
  constexpr size_t size = size_t(mib) << 20;
  const StageMemory before = windows_memory();
  void* block = VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!block) return false;
  // Text that differs from page to page, so that Windows does not fold the pages into fewer.
  for (size_t i = 0; i < size / sizeof(size_t); ++i) static_cast<size_t*>(block)[i] = i * 0x9e3779b97f4a7c15u;
  const StageMemory held = windows_memory();
  VirtualFree(block, 0, MEM_RELEASE);
  const StageMemory after = windows_memory();
  say("before", before);
  say("with 1024 MiB committed and filled", held);
  say("after", after);
  const auto near_block = [](long fell) { return fell >= mib * 3 / 4 && fell <= mib * 3 / 2; };
  bool shown = true;
  for (auto field : {&StageMemory::host_mb, &StageMemory::commit_mb, &StageMemory::process_commit_mb})
    shown = shown && near_block(before.*field - held.*field) && near_block(after.*field - held.*field);
  return shown;
}

void check_readings() {
  const StageMemory m = windows_memory();
  ULONGLONG installed_kb = 0;
  expect(GetPhysicallyInstalledSystemMemory(&installed_kb), "Windows does not say how much memory is installed");
  expect(m.host_mb > 0 && ULONGLONG(m.host_mb) <= installed_kb >> 10, "the free host memory is none or above what is installed");
  expect(m.commit_mb > 0 && m.process_commit_mb > 0, "no commit is left, or it was not read");
  // The same limit from the other function: what may be committed in all, less the memory Windows sees, is the page files.
  MEMORYSTATUSEX total{};
  total.dwLength = sizeof(total);
  expect(GlobalMemoryStatusEx(&total), "Windows does not say its commit limit");
  const long files = long((total.ullTotalPageFile - std::min(total.ullTotalPageFile, total.ullTotalPhys)) >> 20);
  expect(std::abs(m.page_file_mb - files) <= 64, "the page files' size is " + std::to_string(m.page_file_mb) +
                                                     " MiB, and the other reading says " + std::to_string(files));
  bool shown = false;
  for (int i = 0; i < 3 && !shown; ++i) shown = shows_a_block();
  expect(shown, "1024 MiB in use do not show in the readings");
}
#else
class Setting {
 public:
  Setting(const char* name, const char* value) : name_(name) { setenv(name, value, 1); }
  ~Setting() { unsetenv(name_); }
  Setting(const Setting&) = delete;
  Setting& operator=(const Setting&) = delete;

 private:
  const char* name_;
};

void check(const StageMemory& m, long host, long process, long commit, long file, const std::string& when) {
  const std::pair<const char*, std::pair<long, long>> fields[] = {{"free host memory", {m.host_mb, host}},
                                                                  {"process commit", {m.process_commit_mb, process}},
                                                                  {"system commit", {m.commit_mb, commit}},
                                                                  {"page file", {m.page_file_mb, file}}};
  for (const auto& [name, pair] : fields)
    expect(pair.first == pair.second, when + ": " + name + " is read as " + std::to_string(pair.first) + " MiB, not " +
                                          std::to_string(pair.second));
}
void refused(const StageMemory& m, const char* what, const std::string& when) {
  // A plan of nothing: only the missing reading can refuse it.
  const std::string why = m.refusal(size_t(0));
  expect(why.find(what) != why.npos && why.find("not known") != why.npos, when + ": the stage may load: " + why);
}

void check_readings() {
  {  // Four different sizes, so that no counter can stand for another. Half a MiB more is no whole one.
    const Setting pages("FIXTURE_FREE_PAGES", std::to_string(15003 * 128 + 64).c_str());
    const Setting process("FIXTURE_PROCESS_MIB", "12001"), file("FIXTURE_PAGE_FILE_MIB", "2048");
    const StageMemory m = windows_memory();
    check(m, 10240, 12001, 15003, 2048, "a healthy box");
    expect(m.dedicated && m.dedicated_mb == 98110 && m.dedicated_total_mb == 98128, "the adapter's two sizes changed");
    expect(m.refusal(size_t(0)).empty(), "a healthy box is refused: " + m.refusal(size_t(0)));
  }
  {  // More is committed than the limit now allows, and the limit is below the memory: nothing is left, not a huge rest.
    const Setting pages("FIXTURE_FREE_PAGES", "-5"), file("FIXTURE_PAGE_FILE_MIB", "-1");
    const StageMemory m = windows_memory();
    check(m, 10240, 10241, 0, 0, "no commit left");
    expect(!m.refusal(size_t(0)).empty(), "a box without commit is not refused");
  }
  {
    const Setting failed("FIXTURE_HOST_ERROR", "1");
    const StageMemory m = windows_memory();
    check(m, -1, -1, 10241, 30720, "the host reading failed");
    refused(m, "available host memory", "the host reading failed");
  }
  for (const char* error : {"FIXTURE_SYSTEM_ERROR", "FIXTURE_NO_PAGE_SIZE"}) {
    const Setting failed(error, "1");
    const StageMemory m = windows_memory();
    check(m, 10240, 10241, -1, -1, error);
    refused(m, "available system commit", error);
  }
  ragon::gpu::adapter_read = false;
  const StageMemory unread = windows_memory();
  refused(unread, "the GPU's dedicated memory", "the adapter was not read");
  expect(unread.unread && std::string(unread.unread) == "the test's adapter is not read", "the cause is not handed up");
}
#endif
}  // namespace

int main() {
  check_readings();
  if (failures) return 1;
  std::printf("the Windows memory reading is right\n");
  return 0;
}
