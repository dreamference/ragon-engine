// mem_track_tests: the allocation registry (backend/mem_track.hpp) and the process footprint (serve/process_stats.hpp)
// without a GPU: counted under the scope's class, uncounted on free, frees it never saw counted apart, an address the
// runtime reuses replaces its stale entry, handles balance, threads that allocate at once lose nothing.
#include "backend/mem_track.hpp"
#include "serve/process_stats.hpp"

#include <cstdio>
#include <thread>
#include <vector>

namespace mem = ragon::mem;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}
int64_t bytes(mem::Kind k, mem::Class c) { return mem::totals().bytes[int(k)][int(c)]; }
int64_t objects(mem::Kind k, mem::Class c) { return mem::totals().objects[int(k)][int(c)]; }
}  // namespace

int main() {
  int a = 0, b = 0, c = 0;
  mem::on_alloc(&a, 100, mem::Kind::device);
  check(bytes(mem::Kind::device, mem::Class::other) == 100 && objects(mem::Kind::device, mem::Class::other) == 1,
        "an allocation outside any scope is class other");
  {
    mem::Scope s(mem::Class::store);
    mem::on_alloc(&b, 64, mem::Kind::device);
    {
      mem::Scope inner(mem::Class::checkpoints);
      mem::on_alloc(&c, 32, mem::Kind::pinned);
    }
  }
  check(bytes(mem::Kind::device, mem::Class::store) == 64, "the scope names the class");
  check(bytes(mem::Kind::pinned, mem::Class::checkpoints) == 32, "scopes nest, and the kind is the funnel's");
  mem::on_free(&c);
  mem::on_free(&b);
  mem::on_free(&a);
  const mem::Totals t = mem::totals();
  int64_t live = 0;
  for (const auto& row : t.bytes)
    for (int64_t v : row) live += v;
  check(live == 0, "every free uncounts its allocation");
  mem::on_free(&a);
  check(mem::totals().untracked_frees == 1, "a free of an unknown pointer is counted apart, nothing goes negative");
  mem::on_alloc(&a, 10, mem::Kind::device);
  mem::on_alloc(&a, 20, mem::Kind::device);  // the runtime handed the address out again: the first free bypassed us
  check(bytes(mem::Kind::device, mem::Class::other) == 20 && objects(mem::Kind::device, mem::Class::other) == 1,
        "a reused address replaces its stale entry");
  mem::on_free(&a);
  mem::on_free(nullptr);
  mem::on_alloc(nullptr, 5, mem::Kind::device);
  check(objects(mem::Kind::device, mem::Class::other) == 0 && mem::totals().untracked_frees == 1, "null is ignored");

  mem::on_handle(mem::Handle::graph_exec, 1);
  mem::on_handle(mem::Handle::graph_exec, 1);
  mem::on_handle(mem::Handle::graph_exec, -1);
  check(mem::handles(mem::Handle::graph_exec) == 1 && mem::handles(mem::Handle::event) == 0, "handles balance");
  mem::on_handle(mem::Handle::graph_exec, -1);

  {  // 8 threads, each with its own scope, 1000 allocations and frees apiece
    std::vector<std::thread> ts;
    std::vector<std::vector<char>> blocks(8, std::vector<char>(1000));
    for (int i = 0; i < 8; ++i)
      ts.emplace_back([&blocks, i] {
        mem::Scope s(i % 2 ? mem::Class::image : mem::Class::embed);
        for (char& x : blocks[i]) mem::on_alloc(&x, 3, mem::Kind::pool);
        for (int j = 0; j < 500; ++j) mem::on_free(&blocks[i][j]);
      });
    for (std::thread& t2 : ts) t2.join();
    check(objects(mem::Kind::pool, mem::Class::image) == 2000 && objects(mem::Kind::pool, mem::Class::embed) == 2000 &&
              bytes(mem::Kind::pool, mem::Class::image) == 6000,
          "threads allocating at once: every count kept, each under its own thread's scope");
    for (auto& blk : blocks)
      for (int j = 500; j < 1000; ++j) mem::on_free(&blk[j]);
    check(objects(mem::Kind::pool, mem::Class::image) == 0 && objects(mem::Kind::pool, mem::Class::embed) == 0,
          "and every free");
  }

  ragon::serve::ProcessStats ps;
  ragon::serve::parse_proc_status("Name:\tx\nVmRSS:\t  2048 kB\nThreads:\t7\nVmSwap:\t0 kB\n", ps);
  check(ps.resident_bytes == 2048 * 1024 && ps.threads == 7, "VmRSS and Threads read from a status text");
  const ragon::serve::ProcessStats now = ragon::serve::process_stats();
  check(now.resident_bytes > 0 && now.threads >= 1 && now.handles >= 3,
        "this process: resident memory, threads and its open handles (stdin, stdout, stderr at least)");
  std::printf("     resident %lld bytes, %d threads, %d handles\n", static_cast<long long>(now.resident_bytes), now.threads,
              now.handles);
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
  return failures ? 1 : 0;
}
