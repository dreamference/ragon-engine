// The GLM-5.3 stages' memory guard (src/advisor/memory_guard.hpp) on a fake /proc/meminfo: the load refusal, the
// watchdog's reading and its exit code. The Mac's
// counters are recorded or synthetic, and the Metal server's request guard is judged by the same ones. Host only, no GPU.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "advisor/memory_guard.hpp"
#include "serve/host_memory.hpp"

using namespace ragon::advisor;
using namespace std::chrono_literals;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// A meminfo-shaped file with `kb` kB of MemAvailable and `file_mb` MiB of file cache, a quarter of it active, replaced in
// one rename so a reader never sees half of it.
void write_meminfo_kb(const std::string& path, long kb, long file_mb) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    f << "MemTotal:       127535484 kB\nMemFree:          1234567 kB\nMemAvailable:   " << kb
      << " kB\nBuffers:            4096 kB\nActive(anon):     999999 kB\nActive(file):   " << file_mb / 4 * 1024
      << " kB\nInactive(file): " << (file_mb - file_mb / 4) * 1024 << " kB\n";
  }
  std::filesystem::rename(tmp, path);
}

void write_meminfo(const std::string& path, long mb, long file_mb = 16384) { write_meminfo_kb(path, mb * 1024, file_mb); }

// The zones of a DGX Spark whose low watermarks are `mb` MiB together, in pages of `page` bytes as the kernel writes them:
// one large and one small zone, each with the lines around "low" that a reader must not take for it.
void write_zoneinfo(const std::string& path, long mb, long boost_mb = 0, long page = ragon::page_bytes()) {
  const long per_mb = (1L << 20) / page, boost = boost_mb * per_mb / 2;
  std::ofstream f(path);
  for (long pages : {4L, mb * per_mb - 4})
    f << "Node 0, zone   Normal\n  pages free     9999999\n        boost    " << boost
      << "\n        min      260608\n        low      " << pages + boost << "\n        high     1529600\n        promo    2164096\n      nr_free_pages 9999999\n";
}

std::string temp_path(const char* name) {
  return (std::filesystem::temp_directory_path() / (std::string("ragon-guard-") + std::to_string(getpid()) + "-" + name))
      .string();
}

void test_refuse_load() {
  const size_t gib = size_t(1) << 30;
  // Box 0 with the model server stopped, 106 GiB available; the full stage planned at 88.2 GiB of weights + 1 GiB.
  expect(refuse_load(108544, size_t(89.2 * gib)).empty(), "a plan that leaves 16.8 GiB loads");
  expect(refuse_load(10240 + 1024, gib).empty(), "a plan that leaves exactly the reserve loads");
  const std::string why = refuse_load(10240 + 1023, gib);
  expect(!why.empty() && why.find("short by 1 MiB") != std::string::npos, "one MiB short refuses: " + why);
  // Before the fix the loader held 106.8 GiB for the same stage: refused on any box.
  expect(!refuse_load(108544, size_t(106.8 * gib)).empty(), "the old 106.8 GiB hold refuses");
  expect(!refuse_load(-1, 0).empty(), "an unreadable MemAvailable refuses");
  expect(refuse_load(ragon::mem_available_mb("/nonexistent/meminfo"), 0).find("cannot read") == 0,
         "a missing meminfo reads as unreadable");
}

// A stage of the pair on box 1: it plans 98,529 MiB, so it needs 108,769 available once the file cache is full. With
// the cache empty MemAvailable shows up to 3,515 MiB more (the low watermarks), and the load's own reading takes that.
void test_cold_cache() {
  const std::string mem = temp_path("cold"), zones = temp_path("zones");
  write_zoneinfo(zones, 3515);
  const size_t plan = size_t(98529) << 20;
  const auto refusal = [&](long avail, long file) {
    write_meminfo(mem, avail, file);
    return linux_stage_memory(mem, zones).refuse_stage_load(plan);
  };
  expect(refusal(108769, 16384).empty(), "a full cache: the plan and the reserve are enough");
  expect(refusal(108769, 7032).empty(), "a cache of twice the low watermarks is full");
  expect(refusal(108768, 16384).find("short by 1 MiB") != std::string::npos, "a full cache, 1 MiB less: refused");
  const std::string why = refusal(108769 + 3514, 0);
  expect(why.find("short by 1 MiB") != std::string::npos && why.find("3515 MiB of it only until") != std::string::npos,
         "an empty cache: refused where filling it would leave less than the reserve: " + why);
  expect(refusal(108769 + 3515, 0).empty(), "an empty cache and 3,515 MiB more: starts");
  expect(refusal(108769 + 2515, 2000).empty() && !refusal(108769 + 2514, 2000).empty(),
         "2,000 MiB in the cache: half of them are taken off already");
  // The watchdog's reading is MemAvailable itself.
  write_meminfo(mem, 9000, 0);
  expect(linux_stage_memory(mem, zones).available_mb() == 9000, "the watchdog reads MemAvailable as it is");
  std::filesystem::remove(zones);
  expect(refusal(200000, 0).find("cannot read the file cache") != std::string::npos, "no zoneinfo: refused");
  std::filesystem::remove(mem);
#ifdef __linux__
  expect(linux_stage_memory().sample().cold_mb >= 0, "this box's own file cache and watermarks are readable");
#endif
}

// One zone's free lists per CPU as /proc/zoneinfo prints them, in pages: what each holds, and the limit of the moment.
struct Parked { long count, high; };
void add_parked(const std::string& path, const std::vector<Parked>& cpus) {
  std::ofstream f(path, std::ios::app);
  f << "  pagesets\n";
  for (size_t i = 0; i < cpus.size(); ++i)
    f << "    cpu: " << i << "\n              count:    " << cpus[i].count << "\n              high:     " << cpus[i].high
      << "\n              batch:    63\n              high_min: 44759\n              high_max: 198274\n"
         "  vm stats threshold: 125\n";
  f << "  node_unreclaimable:  0\n  start_pfn:           1048576\n";
}

// Free pages the kernel keeps in lists per CPU are in neither MemFree nor MemAvailable. A start counts them as an estimate
// for the host as a whole, whatever the size of a page; not every request can use them.
void test_parked(long page) {
  const std::string mem = temp_path("parked"), zones = temp_path("parked-zones");
  const std::string pages = ", pages of " + std::to_string(page / 1024) + " KiB";
  const long per_mb = (1L << 20) / page;
  // `held` MiB over 20 CPUs, each list 100 pages under the limit of the moment.
  const auto lists = [&](long held) {
    std::vector<Parked> cpus(20, {held * per_mb / 20, held * per_mb / 20 + 100});
    cpus[0].count += held * per_mb % 20;
    return cpus;
  };
  const auto refusal = [&](long avail, long file, const std::vector<std::vector<Parked>>& in_zones, long plan_mb) {
    write_meminfo(mem, avail, file);
    write_zoneinfo(zones, 3515, 0, page);
    for (const auto& cpus : in_zones) add_parked(zones, cpus);
    const auto s = ragon::start_memory(mem, zones, page);
    StageMemory box{s.available_mb};
    box.cold_mb = s.cold_mb, box.parked_mb = s.parked_mb;
    return box.refusal(size_t(plan_mb) << 20);
  };
  // Box 1 of the pair, 2026-12-24: 3 drafts, 1,712 MiB of store, two conversations, a plan of 99,891 MiB.
  const long plan = 99891, need = plan + kStartReserveMb, file = 9942;
  // The least MiB available that a start takes is `least`, to the MiB.
  const auto edge = [&](long least, const std::vector<std::vector<Parked>>& in_zones, long cached = 9942) {
    return refusal(least, cached, in_zones, plan).empty() &&
           refusal(least - 1, cached, in_zones, plan).find("short by 1 MiB") != std::string::npos;
  };
  // It started with 110,295 available and some 788 in the lists, and its lowest was 9,787. That the lists then held some
  // 1,350 more is inferred from the other counters: they were not read in that run.
  expect(refusal(110295, file, {lists(788)}, plan).empty(), "the pair's box 1 as it was: starts" + pages);
  expect(refusal(9787, 15345, {lists(788 + 1350)}, 0).empty(), "and at its lowest, with 1,350 more assumed in the lists, the sum is above the reserve" + pages);
  // The lists fill while nothing else changes: the least start moves by exactly what they took.
  expect(edge(need - 688, {lists(688)}) && edge(need - 688 - 1350, {lists(688 + 1350)}),
         "1,350 MiB go into the lists: the same start, to the MiB" + pages);
  // An arm64 host, 2026-12-24: the lists grew from 1,338 to 1,563 MiB, past the 1,357 of their least limits (high_min).
  expect(edge(need - 1338, {lists(1338)}) && edge(need - 1338 - 225, {lists(1338 + 225)}),
         "lists that grow past their least limit: the same start, to the MiB" + pages);
  expect(edge(need, {}), "a kernel that prints no lists: MemAvailable alone" + pages);
  expect(edge(need - 700, {{{0, 100}, {300 * per_mb, 100}}, {{400 * per_mb, 100}}}), "every CPU of every zone counts" + pages);
  // At the least admitted MemAvailable, charge both the plan and the empty file cache.
  // The rest is MemAvailable alone, including when the lists hold more than the start can credit.
  for (long parked : {0L, 1L, 2048L, 3497L}) {
    const long remaining = std::max(8192L, 10240L - parked);
    expect(edge(plan + 3515 + remaining, {lists(parked)}, 0),
           "exact fit leaves " + std::to_string(remaining) + " MiB of MemAvailable with " +
               std::to_string(parked) + " MiB in the lists; one MiB less refuses" + pages);
  }
  expect(edge(need + 3515 - 788, {lists(788)}, 0), "an empty file cache is taken off as before" + pages);
  const std::string why = refusal(need - 788 - 5, file, {lists(788)}, plan);
  expect(why.find("only 109338 MiB is available") != std::string::npos && why.find("788 MiB") != std::string::npos &&
             why.find("free lists per CPU") != std::string::npos && why.find("short by 5 MiB") != std::string::npos,
         "a refusal names both: " + why);
  const std::string full = refusal(need - 2048 - 5, file, {lists(3497)}, plan);
  expect(full.find("3497 MiB") != std::string::npos && full.find("2048 of them count") != std::string::npos,
         "and says when not all of the lists count: " + full);
  std::filesystem::remove(mem);
  std::filesystem::remove(zones);
}

void test_lists_return_to_available() {
  const auto mem = temp_path("returning"), zones = temp_path("returning-zones");
  const long per_mb = (1L << 20) / ragon::page_bytes();
  const long need = 20000 + kStartReserveMb;
  const auto write = [&](long available, long lists) {
    write_meminfo(mem, available, 9942);
    write_zoneinfo(zones, 3515);
    add_parked(zones, {{lists * per_mb, 4000 * per_mb}});
  };
  auto policy = linux_stage_memory(mem, zones);
  for (bool returned : {false, true}) {
    write(need - 3000, 3823);
    int waits = 0;
    const auto why = policy.refuse_stage_load(size_t(20000) << 20, [&] {
      ++waits;
      if (returned) write(need, 823);
    });
    expect(waits > 0 && why.empty() == returned,
           "large per-CPU lists: wait for actual available memory, then decide: " + why);
  }
  std::filesystem::remove(mem);
  std::filesystem::remove(zones);
}

// The box's OOM killer reads MemAvailable alone and stops other programs at 6,227 MiB of it on a DGX Spark. With 3,497 MiB
// in the lists a watchdog that counted them would let MemAvailable fall to 4,695 first.
void test_parked_watchdog() {
  const std::string mem = temp_path("watch"), zones = temp_path("watch-zones");
  write_meminfo(mem, 8191);
  write_zoneinfo(zones, 3515);
  add_parked(zones, {{3497 * ((1L << 20) / ragon::page_bytes()), 100}});
  const StageMemoryPolicy policy = linux_stage_memory(mem, zones);
  expect(policy.sample().parked_mb == 3497 && policy.available_mb() == 8191 && policy.available_mb() < kFloorMb,
         "the watchdog reads MemAvailable without the lists");
  std::filesystem::remove(mem);
  std::filesystem::remove(zones);
}

// The kernel raises a zone's low watermark when memory is fragmented and takes the boost off MemAvailable as it does the
// rest of the watermark. The review's box 0: a plan of 95,069 MiB, 3,515 MiB of low watermarks and 1,024 of boost. It
// started with 108,824 available and an empty cache; with 9,078 MiB cached that leaves 9,216.
void test_boost() {
  const std::string mem = temp_path("boost"), zones = temp_path("boost-zones");
  const size_t plan = size_t(95069) << 20;
  const auto refusal = [&](long avail, long file, long boost) {
    write_meminfo(mem, avail, file);
    write_zoneinfo(zones, 3515, boost);
    return linux_stage_memory(mem, zones).sample().refusal(plan);
  };
  expect(refusal(108824, 0, 0).empty(), "no boost, an empty cache: starts at its threshold");
  expect(refusal(108824, 0, 1024).find("short by 1024 MiB") != std::string::npos, "1,024 MiB of boost: refused by 1,024");
  expect(refusal(108824 + 1024, 0, 1024).empty() && !refusal(108824 + 1023, 0, 1024).empty(),
         "and starts with 1,024 MiB more, not with 1 less");
  // The same box with its cache filled: MemAvailable has lost half of what is cached.
  expect(refusal(108824 + 1024 - 4539, 9078, 1024).empty() && !refusal(108824 + 1023 - 4539, 9078, 1024).empty(),
         "a cache of twice the raised watermark is full: the same threshold");
  // The most a DGX Spark's kernel adds: 8,964 MiB, one and a half times its high watermark.
  const std::string why = refusal(108824, 0, 8964);
  expect(why.find("short by 8964 MiB") != std::string::npos && why.find("holds 8964 MiB of the box back") != std::string::npos,
         "8,964 MiB of boost: refused, and the refusal names it: " + why);
  // The counters of a DGX Spark, 2026-12-23, in 4 KiB pages: 8,963.9 MiB of boost in 12,478.9 of low watermarks. Without
  // the boost it is 3,515 MiB exactly.
  std::ofstream(zones) << "        boost    0\n        low      4470\n        boost    2294752\n        low      3190090\n"
                          "        boost    0\n        low      32\n";
  write_meminfo(mem, 108824, 0);
  const auto counted = ragon::start_memory(mem, zones, 4096);
  StageMemory box{counted.available_mb};
  box.cold_mb = counted.cold_mb, box.boost_mb = counted.boost_mb;
  const auto waits = [&](size_t planned) {
    int pauses = 0;
    StageMemoryPolicy{false, [&] { return box; }}.refuse_stage_load(planned, [&] { ++pauses; });
    return pauses;
  };
  const size_t most = plan + (size_t(8964 + 1) << 20);  // short by twice the boost and the MiB of rounding
  expect(box.cold_mb == 12479 && box.boost_mb == 8964 && waits(plan) == kBoostWaitS && waits(plan + 1) == kBoostWaitS &&
             waits(most) == kBoostWaitS && waits(most + 1) == 0,
         "a recorded box: 12,479 MiB of low watermarks, 8,964 of them boost, to the MiB");
  std::filesystem::remove(mem);
  std::filesystem::remove(zones);
}

// A raised watermark may be all that keeps the plan from loading: the start waits for it, up to kBoostWaitS seconds. `at` is what
// the box shows after each second.
void test_boost_wait() {
  const size_t plan = size_t(20000) << 20;
  const auto box = [](long avail, long boost) {
    StageMemory m{avail};
    m.cold_mb = 3515 + boost, m.boost_mb = boost;
    return m;
  };
  int pauses = 0;
  const auto start = [&](const std::function<StageMemory(int second)>& at) {
    pauses = 0;
    return StageMemoryPolicy{false, [&] { return at(pauses); }}.refuse_stage_load(plan, [&] { ++pauses; });
  };
  const long enough = 20000 + 10240 + 3515;
  expect(start([&](int s) { return box(enough, s < 3 ? 8964 : 0); }).empty() && pauses == 3,
         "the boost ends after 3 s: the start waits 3 s and loads");
  const std::string why = start([&](int) { return box(enough, 8964); });
  expect(pauses == 30 && why.find("short by 8964 MiB") != std::string::npos && why.find("waited 30 s") != std::string::npos &&
             why.find("as root: `sysctl -w vm.watermark_scale_factor=$(sysctl -n vm.watermark_scale_factor)`.") !=
                 std::string::npos,
         "it does not end: refused after 30 s, and the refusal says so and how to end it: " + why);
  // Reclaimable kernel memory may give the boost back a second time: whether it does is not known before it falls.
  expect(!start([&](int) { return box(enough - 1, 8964); }).empty() && pauses == 30, "short by the boost and 1 MiB: waits");
  expect(!start([&](int s) { return box(enough - 1, s < 3 ? 8964 : 0); }).empty() && pauses == 3,
         "the boost ends and the start is still 1 MiB short: refused then, not after 30 s");
  expect(!start([&](int) { return box(enough - 8964 - 2, 8964); }).empty() && pauses == 0,
         "short by more than twice the boost: refused at once");
  // The lists per CPU count here as they do in the check itself, neither more nor less.
  const auto with_lists = [&](long avail) {
    StageMemory m = box(avail, 8964);
    m.parked_mb = 100;
    return m;
  };
  expect(!start([&](int) { return with_lists(enough - 100 - 8964 - 1); }).empty() && pauses == 30,
         "100 MiB in the lists, short by twice the boost and 1 MiB: waits");
  expect(!start([&](int) { return with_lists(enough - 100 - 8964 - 2); }).empty() && pauses == 0, "and 1 MiB less: refused at once");
  expect(start([&](int) { return box(enough + 8964, 8964); }).empty() && pauses == 0, "enough beside the boost: no wait");
  expect(!start([&](int s) { return box(s < 2 ? enough : enough - 500, 8964); }).empty() && pauses == 30,
         "another program takes 500 MiB during the wait: the start waits on");
  expect(!start([&](int s) { return box(s < 2 ? enough : enough - 9000, 8964); }).empty() && pauses == 2,
         "it takes more than the boost: refused at once");
}

// Linux takes the low watermarks off MemAvailable twice, for the file cache and for reclaimable kernel memory, each time
// at most half of what there is. Free pages and both caches stay as they are and only the boost ends: `lacks` is what the
// start is short of before that, in MiB, for a plan that fits exactly afterwards.
void test_boost_counts_twice() {
  const std::string mem = temp_path("twice"), zones = temp_path("twice-zones");
  const long low = 3515, plan = 95069, need = (plan + kStartReserveMb) * 1024;
  const struct { long file, reclaimable, boost, lacks; const char* what; } rows[] = {
      {9078, 7032, 1024, 1025, "the review's box, 1 MiB through reclaimable memory"},
      {0, 0, 1024, 1024, "no cache of either kind"},
      {9078, 9078, 1024, 2048, "both kinds of cache full"},
      {0, 24958, 8964, 17928, "the largest boost, no file cache"},
      {8001, 9078, 1024, 2049, "a file cache that is half a MiB past full: MemAvailable and the cache each round against it"}};
  for (const auto& r : rows) {
    const auto taken = [&](long cache, long raised) { return std::min(cache * 1024 / 2, (low + raised) * 1024); };
    const long clear = need + low * 1024 - taken(r.file, 0);
    int pauses = 0;
    const auto start = [&](long less_mb) {
      const auto show = [&](long raised) {
        write_zoneinfo(zones, low, raised);
        write_meminfo_kb(mem, clear - less_mb * 1024 + taken(r.file, 0) - taken(r.file, raised) + taken(r.reclaimable, 0) -
                                  taken(r.reclaimable, raised), r.file);
      };
      show(r.boost);
      pauses = 0;
      const auto policy = linux_stage_memory(mem, zones);
      const std::string first = policy.sample().refusal(size_t(plan) << 20);
      const std::string last = policy.refuse_stage_load(size_t(plan) << 20, [&] { ++pauses, show(0); });
      return std::pair(first, last);
    };
    const auto [first, last] = start(0);
    expect(first.find("short by " + std::to_string(r.lacks) + " MiB") != std::string::npos && pauses == 1 && last.empty(),
           std::string(r.what) + ": short by " + std::to_string(r.lacks) + ", waits and starts, after " +
               std::to_string(pauses) + " s: " + last);
    const auto less = start(1).second;
    expect(less.find("short by 1 MiB") != std::string::npos || (pauses == 0 && r.lacks > 2 * r.boost && !less.empty()),
           std::string(r.what) + ", with 1 MiB less: refused: " + less);
  }
  std::filesystem::remove(mem);
  std::filesystem::remove(zones);
}

// One start on a file that changes between two opens: a FIFO gives `first` to the first reader that opens it and
// `second` to every later one. Returns how often it was opened.
int opens_of(const std::string& path, const std::string& first, const std::string& second, const std::function<void()>& start) {
  std::filesystem::remove(path);
  if (mkfifo(path.c_str(), 0600) != 0) return -1;
  std::atomic<bool> done{false};
  std::atomic<int> opens{0};
  std::thread writer([&] {
    while (!done) {
      const int fd = ::open(path.c_str(), O_WRONLY | O_NONBLOCK);  // fails while nobody has it open for reading
      if (fd < 0) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      const std::string& text = opens++ == 0 ? first : second;
      if (::write(fd, text.data(), text.size()) != ssize_t(text.size())) opens = -100;
      ::close(fd);
      // The next open is a new reader's only once this one has closed.
      std::this_thread::sleep_for(200ms);
    }
  });
  start();
  done = true;
  writer.join();
  std::filesystem::remove(path);
  return opens;
}

std::string text_of(const std::string& path) {
  std::ifstream f(path);
  return std::string((std::istreambuf_iterator<char>(f)), {});
}

// The zones and meminfo are two files: the kernel raises a watermark by 3,072 MiB, or takes that back, while a start
// reads them, and 1 MiB comes free. The box before refuses the plan by 1 MiB and the box with the boost by 3,072.
void test_boost_between_reads() {
  const std::string mem = temp_path("between"), zones = temp_path("between-zones"), text = temp_path("between-text");
  const size_t plan = size_t(95069) << 20;
  const auto low = [&](long boost) {
    write_zoneinfo(text, 3515, boost);
    return text_of(text);
  };
  const std::string plain = low(0), raised = low(3072);
  write_meminfo(mem, 108824, 0);
  std::string why;
  opens_of(zones, plain, raised, [&] { why = linux_stage_memory(mem, zones).sample().refusal(plan); });
  expect(why.find("short by 3072 MiB") != std::string::npos, "a boost comes between the reads: refused by it: " + why);
  opens_of(zones, raised, plain, [&] { why = linux_stage_memory(mem, zones).sample().refusal(plan); });
  expect(why.find("short by 3072 MiB") != std::string::npos, "a boost goes between the reads: this sample still counts it");
  std::filesystem::remove(mem);
  std::filesystem::remove(text);
}

// Pages move between the lists and the free ones while a start reads the two files, so one reading of the zones may count
// pages that MemAvailable has as well. The reading with less in the lists counts.
void test_parked_between_reads() {
  const std::string mem = temp_path("lists"), zones = temp_path("lists-zones"), text = temp_path("lists-text");
  const long per_mb = (1L << 20) / ragon::page_bytes();
  const auto with = [&](long held_mb) {
    write_zoneinfo(text, 3515);
    add_parked(text, {{held_mb * per_mb, 2000 * per_mb}});
    return text_of(text);
  };
  const std::string full = with(2000), emptied = with(500);
  const size_t plan = size_t(95069) << 20;
  write_meminfo(mem, 95069 + 10240 - 500 - 1);
  std::string why;
  for (const auto& [first, second] : {std::pair(full, emptied), std::pair(emptied, full)}) {
    opens_of(zones, first, second, [&] { why = linux_stage_memory(mem, zones).sample().refusal(plan); });
    expect(why.find("short by 1 MiB") != std::string::npos, "the lists change between the reads: the lower reading counts: " + why);
  }
  std::filesystem::remove(mem);
  std::filesystem::remove(text);
}

// The review's rows: 2 MiB of files read between two samples of the same box, with 1 MiB more or less available. Each
// sample alone decides one way; the availability of one with the cache of the other decides the other way.
void test_one_sample() {
  const std::string mem = temp_path("sample"), zones = temp_path("sample-zones"), text = temp_path("sample-text");
  write_zoneinfo(zones, 3515);
  const size_t plan = size_t(95069) << 20;
  struct Sample { long avail, file; };
  const auto of = [&](Sample s) {
    write_meminfo(text, s.avail, s.file);
    return text_of(text);
  };
  const struct { Sample before, after; bool starts; } rows[] = {{{105309, 7028}, {105308, 7030}, false},
                                                                {{105309, 7030}, {105310, 7028}, true}};
  for (const auto& r : rows) {
    const auto as_said = [&](const std::string& why) {
      return r.starts ? why.empty() : why.find("short by 1 MiB") != std::string::npos;
    };
    const std::string want = r.starts ? "starts" : "refused by 1 MiB";
    for (const Sample s : {r.before, r.after}) {
      write_meminfo(mem, s.avail, s.file);
      const std::string why = linux_stage_memory(mem, zones).sample().refusal(plan);
      expect(as_said(why), std::to_string(s.avail) + " available, " + std::to_string(s.file) + " cached: " + want);
    }
    std::string why;
    const int opens = opens_of(mem, of(r.before), of(r.after), [&] { why = linux_stage_memory(mem, zones).sample().refusal(plan); });
    expect(opens == 1 && as_said(why), "the counters change after the first read: still " + want + ", from " +
                                           std::to_string(opens) + " read: " + why);
  }
  std::filesystem::remove(zones);
  std::filesystem::remove(text);
}

constexpr uint64_t gib = uint64_t{1} << 30;

// A Mac with `available` bytes to hand out, half of them free and half file-backed, and the rest anonymous.
struct MacSample {
  uint64_t available = 64 * gib;
  int pressure = 1;
  uint64_t page = 16384;

  ragon::MacMemory counters() const {
    const uint64_t pages = available / 16384, file = pages / 2;
    return {page, pages - file, 0, file, 0, (64 * gib - available) / 16384};
  }
  long available_mb() const { return mac_stage_available_mb(pressure, counters()); }
};

void test_darwin_switch() {
  const auto path = temp_path("switch"), zones = temp_path("switch-zones");
  write_meminfo(path, 64 * 1024);
  write_zoneinfo(zones, 3515);
  int reads = 0;
  auto sample = [&] {
    ++reads;
    return 64L * 1024;
  };
  // A 52 GiB hold leaves 12 GiB on a 64 GiB host: allowed by the pair, refused by the Mac chain.
  for (const char* value : {static_cast<const char*>(nullptr), "0", "true"}) {
    const auto policy = darwin_stage_memory(value, sample, path, zones);
    expect(policy.refuse_stage_load(52 * gib).empty(), "switch off admits a valid pair plan above 48 GiB");
  }
  std::filesystem::remove(path);
  std::filesystem::remove(zones);
  expect(reads == 0, "switch off never queries Darwin");
  auto policy = darwin_stage_memory("1", sample);
  expect(policy.mac_chain && policy.refuse_stage_load(48 * gib).empty() && reads == 1,
         "enabled chain judges its plan with the Darwin reader");
}

void test_darwin_load() {
  MacSample sample;
  auto policy = darwin_stage_memory("1", [&] { return sample.available_mb(); });
  expect(policy.refuse_stage_load(48 * gib).empty(), "48 GiB wired with exactly 16 GiB left loads");
  sample.available = 96 * gib;  // Isolate the ceiling from the reserve.
  expect(!policy.refuse_stage_load(48 * gib + 1).empty(), "one byte over the wired ceiling defers");
  sample.available = 48 * gib;
  expect(policy.refuse_stage_load(32 * gib).empty(), "the counters leave exactly 16 GiB");
  expect(!policy.refuse_stage_load(32 * gib + 1).empty(), "one byte into reserved headroom defers");
  for (int pressure : {2, 4, 0, 3}) {
    sample.pressure = pressure;
    expect(!policy.refuse_stage_load(0).empty(), "non-normal pressure defers despite ample memory");
  }
  sample.pressure = 1;
  sample.page = 0;
  expect(!policy.refuse_stage_load(0).empty(), "failed counters defer");
  sample.page = 16384;
  sample.available = 0;
  expect(!policy.refuse_stage_load(0).empty(), "exhausted memory defers");
}

// Pages of 16 KiB from the MiB vm_stat's lines were recorded in; `spec` is counted in free and in external.
ragon::MacMemory mib(uint64_t free, uint64_t spec, uint64_t external, uint64_t internal, uint64_t purgeable = 0) {
  return {16384, (free + spec) * 64, spec * 64, external * 64, purgeable * 64, internal * 64};
}

void test_mac_counters() {
  using ragon::mac_available_mb;
  expect(mac_available_mb(mib(100, 0, 50, 900)) == 150, "free and file-backed pages are available, anonymous ones not");
  expect(mac_available_mb(mib(100, 30, 50, 900)) == 150, "speculative pages, in both counters, count once");
  expect(mac_available_mb(mib(100, 0, 50, 900, 20)) == 170, "purgeable pages are available");
  expect(mac_available_mb({}) == -1, "a failed read is unreadable");
}

// Recorded on a 64 GB M5 Pro (MiB): free, speculative, active, inactive, and the kernel's percentage. The second row is
// the same Mac with 20,500 MiB of ordinary memory taken by another program.
struct Recorded { uint64_t free, spec, active, inactive; long level_mb; };
constexpr Recorded kIdle{22679, 6, 18792, 18814, 60293}, kBallast{2164, 6, 34161, 23950, 59637};

void test_other_programs_memory() {
  // How much of active and inactive was file-backed was not recorded; the ballast's memory is not, so any split of the
  // idle row holds for both.
  const uint64_t queued = kIdle.active + kIdle.inactive;
  for (uint64_t file : {uint64_t{6}, queued / 2, queued}) {
    const auto counters = [&](const Recorded& r) { return mib(r.free, r.spec, file, r.active + r.inactive + r.spec - file); };
    const auto idle = counters(kIdle), ballast = counters(kBallast);
    const std::string split = " (" + std::to_string(file) + " MiB file-backed)";
    expect(ragon::mac_available_mb(idle) - ragon::mac_available_mb(ballast) == 20515,
           "20,500 MiB taken by another program lowers the stage's reading by as much" + split);
    const long before = ragon::mac_request_mb(idle, idle, kIdle.level_mb);
    const long after = ragon::mac_request_mb(ballast, idle, kBallast.level_mb);
    expect(before >= 60280 && before <= kIdle.level_mb, "the server's idle reading stays the start's" + split);
    expect(before - after >= 20490 && before - after <= 20530, "and falls by as much" + split);
  }
  // Stage 0 plans 28,383 MiB: with its 16 GiB it fits the idle Mac and not the one that is already in use.
  auto now = mib(kIdle.free, kIdle.spec, queued, kIdle.spec);
  const auto policy = darwin_stage_memory("1", [&] { return mac_stage_available_mb(1, now); });
  expect(policy.refuse_stage_load(uint64_t{28383} << 20).empty(), "stage 0 loads on the idle Mac");
  now = mib(kBallast.free, kBallast.spec, queued, kBallast.active + kBallast.inactive + kBallast.spec - queued);
  expect(!policy.refuse_stage_load(uint64_t{28383} << 20).empty(), "stage 0 defers beside the other program");
}

// Two 131,072-token sessions on a 64 GB Mac with nothing else running, the lowest sample recorded (MiB): 1,217 free,
// 14,862 file-backed, 27 purgeable, the kernel's percentage at 20,316.
void test_request_guard() {
  using ragon::serve::refuse_request;
  const long level = 20316, reserve = ragon::serve::metal_admit_reserve_mb(64 * gib);
  const auto ready = mib(1217, 0, 14862, 4237, 27);
  expect(ragon::mac_available_mb(ready) == 16106 && reserve == 16384, "its counters alone are under the reserve");
  expect(refuse_request(ragon::mac_request_mb(ready, ready, level), reserve).empty(), "the server takes its own requests");
  // Another program takes `n` MiB: out of file-backed memory, the level unmoved.
  const auto taken = [&](uint64_t n) { return ragon::mac_request_mb(mib(1217, 0, 14862 - n, 4237 + n, 27), ready, level); };
  expect(taken(3932) == 16384 && refuse_request(taken(3932), reserve).empty(), "exactly the reserve left: served");
  expect(refuse_request(taken(3933), reserve).find("host memory low: 16383 MB") == 0, "one MiB more: refused");
  expect(ragon::mac_request_mb(mib(9000, 0, 14862, 237, 27), ready, 23592) == 23592, "never above the kernel's figure");
  expect(ragon::mac_request_mb({}, ready, level) == level && ragon::mac_request_mb(ready, {}, level) == level,
         "failed counters leave the kernel's figure");
}

// A program closes: what it gives back is available memory, and is not also credited as held. The kernel's figure is far
// above or unreadable, so it does not hide the sum.
void test_request_guard_turnover() {
  using ragon::serve::refuse_request;
  const long reserve = ragon::serve::metal_admit_reserve_mb(64 * gib);
  const auto ready = mib(1217, 0, 14862, 4237, 27);
  for (long level : {40000L, -1L}) {
    const auto held = [&](uint64_t available, uint64_t anonymous) {
      return ragon::mac_request_mb(mib(available - 27, 0, 0, anonymous + 27, 27), ready, level);
    };
    const std::string kernel = level < 0 ? ", kernel's figure unreadable" : ", kernel's figure at 40,000";
    expect(held(16106, 4210) == 20316, "ready: 16,106 MiB and the 4,210 programs held" + kernel);
    expect(held(18154, 2162) == 20316, "2,048 MiB given back move, and are not added" + kernel);
    expect(held(13100, 3000) == 16100 && !refuse_request(held(13100, 3000), reserve).empty(),
           "fewer programs, less memory: 16,100 MiB is refused" + kernel);
  }
}

// The server's ready sample when the first `failed` reads of the counters fail, and how many reads it took.
void test_ready_sample() {
  using ragon::serve::refuse_request;
  const long level = 20316, reserve = ragon::serve::metal_admit_reserve_mb(64 * gib);
  const auto idle = mib(1217, 0, 14862, 4237, 27), low = mib(1217, 0, 14862 - 3933, 4237 + 3933, 27);
  int reads = 0, paused_ms = 0;
  const auto start = [&](int failed) {
    reads = paused_ms = 0;
    return ragon::mac_ready_memory([&] { return ++reads <= failed ? ragon::MacMemory{} : idle; },
                                   [&](int ms) { paused_ms += ms; });
  };
  auto ready = start(0);
  expect(ready.page && reads == 1 && paused_ms == 0, "a good first read is the sample, with no wait");
  ready = start(1);
  expect(reads == 2, "one failed read: read once more, and never after a good one");
  expect(ragon::mac_request_mb(low, ready, level) == 16383 &&
             !refuse_request(ragon::mac_request_mb(low, ready, level), reserve).empty(),
         "and the guard still refuses at 16,383 MiB");
  expect(ragon::serve::mac_ready_line(ready, level) ==
             "ready with 20316 MB available for requests, 4210 MB of it held by programs",
         "and the start names what programs hold");
  ready = start(4);
  expect(ready.page && reads == 5, "four failed reads: the fifth is the sample");
  ready = start(1000);
  expect(!ready.page && reads == 5 && paused_ms == 200, "every read failed: five reads in 0.2 s, then the start goes on");
  expect(ragon::mac_request_mb(low, ready, level) == level, "and requests are judged by the kernel's figure");
  const std::string failed = ragon::serve::mac_ready_line(ready, level);
  expect(failed.find("could not be read") != std::string::npos && failed.find("20316 MB") != std::string::npos &&
             failed.find("held") == std::string::npos, "and the start says so: " + failed);
  const std::string none = ragon::serve::mac_ready_line(mib(20000, 0, 0, 0), level);
  expect(none.find(" 0 MB of it held") != std::string::npos && none.find("could not") == std::string::npos,
         "no anonymous memory reads differently: " + none);
}

// Admit at full capacity, then return exactly 16 GiB once while loading. The next
// sample models a change while serving. Use the same watchdog and default exit as the stage.
int darwin_stage_status(const MacSample& serving) {
  const pid_t child = fork();
  if (child < 0) return -1;
  if (child == 0) {
    std::mutex mutex;
    std::condition_variable sampled;
    int reads = 0;
    auto policy = darwin_stage_memory("1", [&] {
      std::lock_guard<std::mutex> lock(mutex);
      ++reads;
      sampled.notify_all();
      if (reads == 1) return MacSample{}.available_mb();
      if (reads == 2) return MacSample{16 * gib}.available_mb();
      return serving.available_mb();
    });
    if (!policy.refuse_stage_load(48 * gib).empty()) std::_Exit(2);
    MemoryWatchdog guard(policy, 1ms);
    std::unique_lock<std::mutex> lock(mutex);
    // A fourth sample proves the third was admitted. A deferral exits on the third.
    std::_Exit(sampled.wait_for(lock, 2s, [&] { return reads >= 4; }) ? 0 : 3);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) return -1;
  return WEXITSTATUS(status);
}

void test_darwin_watchdog() {
  expect(darwin_stage_status(MacSample{16 * gib}) == 0, "serving continues at exactly 16 GiB");
  expect(darwin_stage_status(MacSample{16 * gib - 16384}) == kLowMemoryExit,
         "one page below runtime headroom defers");
  expect(darwin_stage_status(MacSample{64 * gib, 2}) == kLowMemoryExit,
         "new warning pressure during serving defers");
  expect(darwin_stage_status(MacSample{64 * gib, 1, 0}) == kLowMemoryExit,
         "loss of the counters after load defers");
}

void test_watchdog_reads() {
  const std::string path = temp_path("reads");
  write_meminfo(path, 20480);
  std::mutex m;
  std::condition_variable cv;
  long seen = -2;
  int calls = 0;
  {
    MemoryWatchdog w(path, kFloorMb, 10ms, [&](long mb, const char*) {
      std::lock_guard<std::mutex> l(m);
      seen = mb, ++calls;
      cv.notify_all();
    });
    std::this_thread::sleep_for(100ms);
    {
      std::lock_guard<std::mutex> l(m);
      expect(calls == 0, "20 GiB available: no call");
    }
    write_meminfo(path, kFloorMb);
    std::this_thread::sleep_for(100ms);
    {
      std::lock_guard<std::mutex> l(m);
      expect(calls == 0, "exactly the floor: no call");
    }
    write_meminfo(path, 7168);
    std::unique_lock<std::mutex> l(m);
    expect(cv.wait_for(l, 2s, [&] { return calls > 0; }) && seen == 7168, "7 GiB available: called with 7168 MiB");
  }
  expect(calls == 1, "called once");
  std::filesystem::remove(path);
}

void test_watchdog_skips_unreadable() {
  const std::string path = temp_path("missing");
  int calls = 0;
  {
    MemoryWatchdog w(path, kFloorMb, 10ms, [&](long, const char*) { ++calls; });
    std::this_thread::sleep_for(100ms);
  }
  expect(calls == 0, "an unreadable meminfo: no call, and the watchdog stops with its owner");
}

// The default action in a child process: exit code 75 within the period once MemAvailable is below the floor, and
// a normal exit while it is not.
int child_status(long avail_mb) {
  const std::string path = temp_path("child");
  write_meminfo(path, avail_mb);
  const pid_t pid = fork();
  if (pid == 0) {
    MemoryWatchdog w(path);  // the stages' settings: kFloorMb, 100 ms, exit_low
    std::this_thread::sleep_for(500ms);
    std::_Exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  std::filesystem::remove(path);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// The same with a stderr that is full and that nobody reads.
int unread_child_status() {
  const std::string path = temp_path("unread");
  write_meminfo(path, 6144);
  int ends[2];
  if (pipe(ends) != 0) return -1;
  const pid_t pid = fork();
  if (pid == 0) {
    fcntl(ends[1], F_SETFL, O_NONBLOCK);
    while (write(ends[1], "x", 1) == 1) {
    }
    fcntl(ends[1], F_SETFL, 0);
    dup2(ends[1], STDERR_FILENO);
    MemoryWatchdog w(path);
    std::this_thread::sleep_for(5s);
    std::_Exit(0);  // held by its own message
  }
  int status = 0;
  waitpid(pid, &status, 0);
  close(ends[0]), close(ends[1]);
  std::filesystem::remove(path);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

void test_watchdog_exits() {
  expect(unread_child_status() == kLowMemoryExit, "6 GiB available and nobody reads stderr: the process exits all the same");
  expect(child_status(6144) == kLowMemoryExit, "6 GiB available: the process exits with code 75");
  expect(child_status(20480) == 0, "20 GiB available: the process runs to its own end");
}

}  // namespace

int main() {
  test_refuse_load();
  test_cold_cache();
  for (long page : {4096L, 16384L, 65536L}) test_parked(page);
  test_lists_return_to_available();
  test_parked_watchdog();
  test_boost();
  test_boost_wait();
  test_boost_counts_twice();
  test_one_sample();
  test_boost_between_reads();
  test_parked_between_reads();
  test_darwin_switch();
  test_darwin_load();
  test_mac_counters();
  test_other_programs_memory();
  test_request_guard();
  test_request_guard_turnover();
  test_ready_sample();
  test_darwin_watchdog();
  test_watchdog_reads();
  test_watchdog_skips_unreadable();
  test_watchdog_exits();
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
