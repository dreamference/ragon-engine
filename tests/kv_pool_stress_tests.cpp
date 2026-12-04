// KvPool under encode-ahead (paged Metal, stage 0): random fork / truncate / append / free of sessions while the
// "device" runs the encoded work several command buffers behind the host. Host only, no weights, no Metal device.
//
// The model: device memory is an array of pages holding token ids; every host operation encodes commands (page copies
// for copy-on-write, token writes, reads that must see the session's content) into the command buffer being encoded;
// each command resolves its pages when it is encoded (a per-step table snapshot) and runs later, in order, when the
// device catches up. The pool's retire() is called by the host before each operation; complete(k) is called when the
// device finishes buffer k. A page that retire() hands out while a queued command still touches it is overwritten or
// poisoned, and the read that follows fails: so a pool that frees too early cannot pass. The same run with the
// epoch rule switched off (the host never calls seal(), the GB10 step-boundary rule) must fail, which proves the
// check has teeth.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "core/kv_pool.hpp"

namespace {

using ragon::KvPool;
using ragon::KvPool128;
constexpr uint32_t kPoison = 0xDEADDEADu;

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

struct Session {
  std::vector<int> table;
  std::vector<uint32_t> tokens;  // what the session holds, position by position
};

struct Command {
  enum Kind { Copy, Write, Read } kind;
  int src = 0, dst = 0;              // Copy: page src into page dst
  int page = 0, offset = 0;          // Write: one token
  uint32_t value = 0;
  std::vector<int> table;            // Read: the table as encoded
  std::vector<uint32_t> expect;      // Read: the tokens it must see
};

template <class Pool>
struct Sim {
  static constexpr int kPage = Pool::kPageTokens;
  Pool pool;
  std::vector<uint32_t> mem;
  std::map<int, Session> sessions;
  std::deque<std::vector<Command>> sealed;  // committed buffers, oldest first; the front has serial next_run
  std::vector<Command> open;
  uint64_t next_run = 1;
  bool epochs;
  int read_failures = 0, refused = 0, reads = 0;
  uint32_t next_token = 1;
  int next_id = 0;
  std::mt19937 rng;

  Sim(int pages, bool epochs_on, unsigned seed)
      : pool(pages), mem(static_cast<size_t>(pages) * kPage, kPoison), epochs(epochs_on), rng(seed) {
    if (epochs) pool.track_buffers();
  }

  int pick(int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

  void run_buffer(const std::vector<Command>& buf) {
    for (const Command& c : buf) {
      if (c.kind == Command::Copy) {
        for (int i = 0; i < kPage; ++i) mem[c.dst * kPage + i] = mem[c.src * kPage + i];
      } else if (c.kind == Command::Write) {
        mem[c.page * kPage + c.offset] = c.value;
      } else {
        ++reads;
        bool ok = true;
        for (size_t pos = 0; pos < c.expect.size(); ++pos)
          ok &= mem[c.table[pos / kPage] * kPage + pos % kPage] == c.expect[pos];
        if (!ok) ++read_failures;
      }
    }
  }
  // The device finishes the oldest committed buffer (its completion handler runs).
  void device_step() {
    if (sealed.empty()) return;
    run_buffer(sealed.front());
    sealed.pop_front();
    if (epochs) pool.complete(next_run++);
  }
  void commit() {
    if (epochs) pool.seal();
    sealed.push_back(std::move(open));
    open.clear();
  }
  void retire() { pool.retire(); }

  void encode_read(const Session& s) {
    if (s.tokens.empty()) return;
    Command c;
    c.kind = Command::Read;
    c.table = s.table;
    c.expect = s.tokens;
    open.push_back(std::move(c));
  }

  bool append(int id, int n) {
    Session& s = sessions[id];
    const int from = static_cast<int>(s.tokens.size());
    std::vector<typename Pool::Copy> copies;
    const std::vector<int> before = s.table;
    if (!pool.ensure(s.table, from, from + n, &copies)) {
      ++refused;
      return false;
    }
    // A page the pool just handed out is poisoned by the host at once (a host-side fill of a reused page, as a debug
    // build does): a queued read that still needs the old content of that page now sees the poison.
    for (size_t i = 0; i < s.table.size(); ++i)
      if (s.table[i] != 0 && (i >= before.size() || before[i] == 0))
        for (int k = 0; k < kPage; ++k) mem[s.table[i] * kPage + k] = kPoison;
    for (const auto& cp : copies)
      for (int k = 0; k < kPage; ++k) mem[cp.dst * kPage + k] = kPoison;
    for (const auto& cp : copies) {
      Command c;
    c.kind = Command::Copy;
      c.src = cp.src, c.dst = cp.dst;
      open.push_back(c);
    }
    for (int i = 0; i < n; ++i) {
      const int pos = from + i;
      Command c;
    c.kind = Command::Write;
      c.page = s.table[pos / kPage], c.offset = pos % kPage, c.value = next_token++;
      open.push_back(c);
      s.tokens.push_back(c.value);
    }
    return true;
  }
};

// One random history. Returns the read failures it produced.
template <class Pool>
int history(int pages, bool epochs, unsigned seed, int ops, int* refused, int* reads) {
  constexpr int kPage = Pool::kPageTokens;
  Sim<Pool> sim(pages, epochs, seed);
  for (int op = 0; op < ops; ++op) {
    sim.retire();
    const int kind = sim.pick(100);
    auto random_session = [&]() -> int {
      if (sim.sessions.empty()) return -1;
      auto it = sim.sessions.begin();
      std::advance(it, sim.pick(static_cast<int>(sim.sessions.size())));
      return it->first;
    };
    if (kind < 25 || sim.sessions.empty()) {  // a new session
      const int id = sim.next_id++;
      sim.sessions[id];
      if (!sim.append(id, 1 + sim.pick(3 * kPage))) sim.sessions.erase(id);
    } else if (kind < 55) {  // append to a session
      const int id = random_session();
      sim.append(id, 1 + sim.pick(2 * kPage));
      sim.encode_read(sim.sessions[id]);
    } else if (kind < 70) {  // fork a prefix (often not page aligned) into a new session
      const int src = random_session();
      const Session& s = sim.sessions[src];
      if (s.tokens.empty()) continue;
      const int n = 1 + sim.pick(static_cast<int>(s.tokens.size()));
      const int id = sim.next_id++;
      Session& child = sim.sessions[id];
      sim.pool.share(child.table, sim.sessions[src].table, n);
      child.tokens.assign(sim.sessions[src].tokens.begin(), sim.sessions[src].tokens.begin() + n);
      sim.encode_read(child);
      if (sim.pick(2)) sim.append(id, 1 + sim.pick(kPage));  // the write that copies the shared last page
      sim.encode_read(child);
    } else if (kind < 85) {  // truncate to a random length, then maybe append again (rewrites freed positions)
      const int id = random_session();
      Session& s = sim.sessions[id];
      const int n = sim.pick(static_cast<int>(s.tokens.size()) + 1);
      sim.pool.truncate(s.table, n);
      s.tokens.resize(n);
      if (sim.pick(2)) sim.append(id, 1 + sim.pick(kPage));
      sim.encode_read(s);
    } else if (kind < 95) {  // free a session
      const int id = random_session();
      sim.pool.truncate(sim.sessions[id].table, 0);
      sim.sessions.erase(id);
    } else {  // the resume pattern: drop the shared pages past a point, rewrite from there
      const int id = random_session();
      Session& s = sim.sessions[id];
      const int n = sim.pick(static_cast<int>(s.tokens.size()) + 1);
      sim.pool.unshare(s.table, n);
      s.tokens.resize(n);
      sim.pool.truncate(s.table, n);
      sim.append(id, 1 + sim.pick(2 * kPage));
      sim.encode_read(s);
    }
    // Encode-ahead: commit a buffer now and then; the device lags 0..3 buffers behind.
    if (sim.pick(3) == 0) sim.commit();
    while (static_cast<int>(sim.sealed.size()) > sim.pick(4)) sim.device_step();
    // A buffer that is never committed would hold its pages for ever: commit before it grows large.
    if (sim.open.size() > 400) sim.commit();
  }
  // Drain: everything reads what it should; then free everything and the pool is whole again.
  for (auto& [id, s] : sim.sessions) sim.encode_read(s);
  sim.commit();
  while (!sim.sealed.empty()) sim.device_step();
  for (auto& [id, s] : sim.sessions) sim.pool.truncate(s.table, 0);
  sim.sessions.clear();
  if (epochs) {
    sim.commit();  // the buffer open when the last releases happened
    while (!sim.sealed.empty()) sim.device_step();
  }
  sim.pool.retire();
  *refused += sim.refused;
  *reads += sim.reads;
  if (epochs) {
    expect(sim.pool.free_pages() == sim.pool.capacity(), "every page is free again after the drain");
    expect(sim.pool.pending_pages() == 0, "nothing is left pending after the drain");
    for (int p = 1; p <= sim.pool.capacity(); ++p)
      if (sim.pool.refs(p) != 0) {
        expect(false, "a page keeps a reference after the drain");
        break;
      }
  }
  return sim.read_failures;
}

template <class Pool>
void stress() {
  int refused = 0, reads = 0, bad = 0;
  for (unsigned seed = 1; seed <= 150; ++seed) bad += history<Pool>(40 + seed % 60, true, seed, 1500, &refused, &reads);
  expect(bad == 0, "no read ever saw a recycled or overwritten page (epoch retire)");
  std::printf("stress (page %d): 150 histories, %d reads checked, %d appends refused for want of pages, %d bad reads\n", Pool::kPageTokens, reads,
              refused, bad);

  // The negative control: without serials the pool frees at the next retire(), while buffers are still queued.
  int control_bad = 0, r2 = 0, k2 = 0;
  for (unsigned seed = 1; seed <= 30; ++seed) control_bad += history<Pool>(40 + seed % 60, false, seed, 1500, &r2, &k2);
  expect(control_bad > 0, "the check detects a pool that frees at the step boundary (negative control)");
  std::printf("control (page %d): step-boundary retire, %d bad reads in 30 histories (must be > 0)\n", Pool::kPageTokens,
              control_bad);
}

// complete() is the only call a completion handler makes, from another thread: it never moves the mark back, and
// retire() on the host sees every page whose stamp the mark has passed.
template <class Pool>
void completion_thread() {
  constexpr int kPage = Pool::kPageTokens;
  Pool pool(512);
  pool.track_buffers();
  std::vector<std::vector<int>> tables;
  uint64_t sealed = 0;
  for (int i = 0; i < 400; ++i) {
    std::vector<int> t;
    expect(pool.ensure(t, 0, kPage, nullptr), "page for the completion test");
    pool.truncate(t, 0);  // released in buffer sealed + 1
    sealed = pool.seal();
  }
  expect(pool.free_pages() == 111 && pool.pending_pages() == 400, "400 pages wait for their buffers");
  std::atomic<uint64_t> top{0};
  std::thread device([&] {
    for (uint64_t k = 1; k <= sealed; ++k) {
      pool.complete(k);
      if (k % 7 == 0) pool.complete(k > 3 ? k - 3 : 1);  // a late, lower mark changes nothing
      top.store(k);
    }
  });
  int last_free = 0;
  while (top.load() < sealed) {
    pool.retire();
    expect(pool.free_pages() >= last_free, "retire never gives pages back");
    last_free = pool.free_pages();
  }
  device.join();
  pool.retire();
  expect(pool.free_pages() == pool.capacity() && pool.pending_pages() == 0, "all pages free once every buffer completed");
}

template <class Pool>
void stamps() {
  constexpr int kPage = Pool::kPageTokens;
  Pool pool(8);
  pool.track_buffers();
  std::vector<int> a, b;
  pool.ensure(a, 0, kPage, nullptr);
  pool.ensure(b, 0, kPage, nullptr);
  pool.truncate(a, 0);  // released while buffer 1 is encoded
  expect(pool.seal() == 1, "first serial is 1");
  pool.truncate(b, 0);  // released while buffer 2 is encoded
  expect(pool.seal() == 2, "second serial is 2");
  pool.retire();
  expect(pool.free_pages() == 5, "nothing is free before a buffer completes");
  pool.complete(1);
  pool.retire();
  expect(pool.free_pages() == 6 && pool.pending_pages() == 1, "buffer 1 frees its page only");
  pool.complete(2);
  pool.retire();
  expect(pool.free_pages() == 7 && pool.pending_pages() == 0, "buffer 2 frees the rest");

  // Reclaim inside one host step: a release stamps the open buffer, so retire() cannot give the page back before that
  // buffer is committed and has completed. The caller drains first (seal, wait for completion), then retires.
  std::vector<int> c;
  pool.ensure(c, 0, 7 * kPage, nullptr);  // takes every page
  pool.truncate(c, 0);
  pool.retire();
  std::vector<int> d;
  expect(!pool.ensure(d, 0, kPage, nullptr), "a page released in the open buffer is not reusable in the same step");
  const uint64_t k = pool.seal();
  pool.retire();
  expect(pool.free_pages() == 0, "sealed but not completed: still held");
  pool.complete(k);
  pool.retire();
  expect(pool.ensure(d, 0, kPage, nullptr), "after seal, completion and retire the page is reusable");

  // The Metal server's reclaim (eng-metal-paged S2, Model::kv_drain): a step's buffer is committed and its completion
  // handler has not run yet; an eviction then releases pages while nothing is encoded, so no commit will ever seal
  // their serial. The drain waits for the queue, then seals that empty serial and completes it itself; the late
  // handler of the step's buffer must not move the completed serial back.
  pool.truncate(d, 0);
  pool.complete(pool.seal());
  pool.retire();
  std::vector<int> e, f;
  pool.ensure(e, 0, 4 * kPage, nullptr);
  pool.ensure(f, 0, 3 * kPage, nullptr);  // the pool is full
  const uint64_t step = pool.seal();       // the step's buffer, committed; its handler runs later
  pool.truncate(e, 0);                     // the eviction, in the empty open buffer
  pool.retire();
  expect(pool.free_pages() == 0 && pool.pending_pages() == 4, "evicted pages wait for the open serial");
  pool.complete(pool.seal());  // kv_drain after the queue is idle
  pool.complete(step);         // the step's handler, late
  pool.retire();
  expect(pool.free_pages() == 4 && pool.pending_pages() == 0, "the drain frees pages released with nothing encoded");
  expect(pool.ensure(e, 0, 4 * kPage, nullptr), "the admission then takes them");
}

}  // namespace

int main() {
  stamps<KvPool>();
  stamps<KvPool128>();
  completion_thread<KvPool>();
  completion_thread<KvPool128>();
  stress<KvPool>();
  stress<KvPool128>();
  if (failures) {
    std::printf("%d kv pool stress check(s) failed\n", failures);
    return 1;
  }
  std::printf("all kv pool stress tests passed\n");
  return 0;
}
