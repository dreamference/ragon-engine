// The Metal server's slot and page policy (serve/metal_pages.hpp, eng-metal-paged S2) on the host: a simulated
// server runs requests through choose_slot, the admission's need and reclaim, the prompt's pages and decode steps,
// writing each position's token into a simulated page memory, and checks that every slot reads back its own sequence
// (forks share pages and copy a shared page before writing it). Fork of fork, an unaligned fork with the parent
// writing on, the eviction order, refusal with nothing evicted, and a pool held 100 % by running requests.
#include <cstdio>
#include <string>
#include <vector>

#include "serve/metal_pages.hpp"

namespace {

using ragon::KvPool128;
using ragon::serve::choose_slot;
using ragon::serve::MetalSlot;
using ragon::serve::SlotChoice;
using ragon::serve::SlotPages;

int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

constexpr int kPT = KvPool128::kPageTokens;

// The server's calls, with a page memory that holds each position's token.
struct Server {
  KvPool128 pool;
  std::vector<std::vector<int>> tables;
  std::vector<MetalSlot> sl;
  std::vector<char> busy;
  std::vector<std::vector<uint32_t>> mem;  // page -> its kPT positions
  SlotPages pages;
  long tick = 0;
  std::vector<std::pair<int, bool>> evictions;
  // npages usable pages (the pool's page 0 is reserved)
  explicit Server(int npages, int nslots, int snaps = 2)
      : pool(npages + 1), tables(size_t(nslots)), sl(size_t(nslots)), busy(size_t(nslots), 0),
        mem(size_t(npages + 1), std::vector<uint32_t>(kPT, 0)),
        pages(pool, [this](int s) -> std::vector<int>& { return tables[size_t(s)]; }) {
    for (MetalSlot& s : sl) s.snap_pos.assign(size_t(snaps), -1), s.snap_used.assign(size_t(snaps), 0);
  }
  void evicted(int s, bool whole) {
    evictions.push_back({s, whole});
    MetalSlot& m = sl[size_t(s)];
    if (whole) {
      m.fed.clear();
      for (int& p : m.snap_pos) p = -1;
    } else {
      m.fed.resize(std::min(m.fed.size(), size_t(ragon::serve::last_snap(m))));
      m.stale = true;
    }
  }
  bool make_room(const std::function<int(const KvPool128::Refs*)>& need, const std::vector<int>& keep) {
    const bool ok = need(nullptr) <= pages.have() ||
                    pages.reclaim(need, sl, busy, keep, [&](int s, bool whole) { evicted(s, whole); });
    pool.retire();  // the model's kv_drain (every step is done in the simulation)
    return ok && need(nullptr) <= pool.free_pages();
  }
  // the model's kv_room: pages for [from, to), shared pages copied first
  bool room(int s, int from, int to) {
    pool.retire();
    std::vector<KvPool128::Copy> cps;
    if (!pool.ensure(tables[size_t(s)], from, to, &cps)) return false;
    for (const KvPool128::Copy& c : cps) mem[size_t(c.dst)] = mem[size_t(c.src)];
    return true;
  }
  void write(int s, int pos, uint32_t tok) {
    const std::vector<int>& t = tables[size_t(s)];
    mem[size_t(t.at(size_t(pos / kPT)))][size_t(pos % kPT)] = tok;
  }
  // Positions [0, n) of slot s read back as `want`.
  bool reads(int s, const std::vector<uint32_t>& want) {
    const std::vector<int>& t = tables[size_t(s)];
    for (size_t i = 0; i < want.size(); ++i) {
      if (i / kPT >= t.size() || t[i / kPT] == 0) return false;
      if (mem[size_t(t[i / kPT])][i % kPT] != want[i]) return false;
    }
    return true;
  }
  struct Run {
    bool admitted = false;
    SlotChoice ch;
    int decoded = 0;
  };
  // One request: the prompt, then up to `decode` tokens (each next token decode_tok(i)); `park` ends it (else the
  // slot stays busy). A snapshot is saved where the prompt ends, as the server does.
  Run request(const std::vector<uint32_t>& ids, int decode, bool park = true, uint32_t salt = 7) {
    Run r;
    const SlotChoice ch = choose_slot(sl, busy, ids);
    r.ch = ch;
    if (ch.ts < 0) return r;
    const int ts = ch.ts, bs = ch.bs, bk = ch.bk, reuse = int(ch.reuse), P = int(ids.size());
    const int donor = bs >= 0 && bk >= 0 && ts != bs ? bs : -1;
    busy[size_t(ts)] = 1;
    std::vector<int> keep = {ts};
    if (bs >= 0) keep.push_back(bs);
    if (!make_room([&](const KvPool128::Refs* g) { return pages.admit_need(ts, reuse, P, donor, g); }, keep)) {
      busy[size_t(ts)] = 0;
      return r;
    }
    r.admitted = true;
    MetalSlot& slot = sl[size_t(ts)];
    slot.used = ++tick;
    slot.stale = false;
    if (bs >= 0 && bk < 0) {
      for (int& p : slot.snap_pos)
        if (p > reuse) p = -1;
    } else if (bs >= 0) {
      if (ts != bs) slot.fed.clear(), slot.snap_pos.assign(slot.snap_pos.size(), -1);
      else
        for (int& p : slot.snap_pos)
          if (p > reuse) p = -1;
    } else {
      slot.fed.clear();
      slot.snap_pos.assign(slot.snap_pos.size(), -1);
    }
    pages.admit(ts, reuse, P, donor);
    expect(room(ts, reuse, P + 1), "an admitted prompt finds its pages");
    for (int i = reuse; i < P; ++i) write(ts, i, ids[size_t(i)]);
    slot.fed = ids;
    // the snapshot where the prompt ends (the oldest one replaced)
    size_t k = 0;
    for (size_t i = 1; i < slot.snap_pos.size(); ++i)
      if (slot.snap_pos[i] < 0 || (slot.snap_pos[k] >= 0 && slot.snap_used[i] < slot.snap_used[k])) k = i;
    slot.snap_pos[k] = P, slot.snap_used[k] = ++tick;
    for (int i = 0; i < decode; ++i) {
      const int pos = int(slot.fed.size());
      const bool ok = room(ts, pos, pos + 1) ||
                      (make_room([&](const KvPool128::Refs* g) { return pool.needed(tables[size_t(ts)], pos, pos + 1, g); },
                                 {ts}) &&
                       room(ts, pos, pos + 1));
      if (!ok) break;  // finish_reason length
      const uint32_t t = salt * 1000003u + uint32_t(pos);
      write(ts, pos, t);
      slot.fed.push_back(t);
      ++r.decoded;
    }
    if (park) busy[size_t(ts)] = 0;
    return r;
  }
  bool consistent() {  // every slot reads its sequence
    for (size_t s = 0; s < sl.size(); ++s)
      if (!reads(int(s), sl[s].fed)) return false;
    return true;
  }
};

std::vector<uint32_t> seq(int n, uint32_t base) {
  std::vector<uint32_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[size_t(i)] = base + uint32_t(i);
  return v;
}

std::vector<uint32_t> cat(std::vector<uint32_t> a, const std::vector<uint32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

void extend_restore_new() {
  Server S(64, 1);  // one slot: a snapshot restores in place (with an empty slot free it would fork into it)
  const auto A = seq(300, 1);
  auto r = S.request(A, 20);
  expect(r.admitted && r.ch.bs < 0 && r.ch.ts == 0, "a first prompt is a new sequence in slot 0");
  // the next turn extends the slot's sequence verbatim
  const auto A2 = cat(S.sl[0].fed, seq(50, 90000));
  r = S.request(A2, 10);
  expect(r.ch.bs == 0 && r.ch.bk < 0 && r.ch.reuse == 320, "a verbatim next turn extends the slot");
  // a re-rendered turn: back to the snapshot at the end of A2's prompt
  const auto A3 = cat(A2, seq(40, 70000));
  r = S.request(A3, 10);
  expect(r.ch.bs == 0 && r.ch.bk >= 0 && r.ch.ts == 0 && r.ch.reuse == A2.size(), "a re-rendered turn restores in place");
  expect(S.consistent(), "extend and restore keep every slot's sequence");
}

void fork_of_fork_unaligned() {
  Server S(64, 4);
  const auto A = seq(300, 1);
  S.request(A, 0);                                          // slot 0: A, snapshot at 300
  S.sl[0].snap_pos[1] = 200;                                // a snapshot inside a page (200 % 128 != 0)
  const auto B = cat(seq(200, 1), seq(60, 50000));          // shares A's first 200 positions
  auto r = S.request(B, 30);
  expect(r.ch.bs == 0 && r.ch.bk == 1 && r.ch.ts != 0 && r.ch.reuse == 200, "an unaligned fork from slot 0");
  const int b = r.ch.ts;
  expect(S.tables[0][0] == S.tables[size_t(b)][0], "the fork shares the parent's whole first page");
  expect(S.tables[0][1] != S.tables[size_t(b)][1], "the shared partial page was copied before the fork wrote it");
  expect(S.reads(0, A), "the parent's sequence is untouched by the fork");
  // the parent writes on past its prompt into its (now private) second and third pages
  S.busy[0] = 0;
  auto A2 = cat(A, seq(100, 80000));
  r = S.request(A2, 5);
  expect(r.ch.bs == 0 && r.ch.ts == 0, "the parent extends");
  // a fork of the fork, at an unaligned position inside the fork's own pages
  S.sl[size_t(b)].snap_pos[1] = 230;
  const auto C = cat(std::vector<uint32_t>(S.sl[size_t(b)].fed.begin(), S.sl[size_t(b)].fed.begin() + 230), seq(30, 60000));
  r = S.request(C, 30);
  expect(r.admitted && r.ch.bs == b && r.ch.ts != b && r.ch.ts != 0, "a fork of the fork");
  expect(S.tables[0][0] == S.tables[size_t(r.ch.ts)][0], "three holders share the first page");
  expect(S.pool.refs(S.tables[0][0]) == 3, "the first page has three references");
  expect(S.consistent(), "forks of forks read their own sequences");
}

void eviction_order() {
  // 12 usable pages; three parked slots of 3 pages each: a 250-position prompt (its snapshot at 250, pages 0-1) and
  // 70 decoded positions, page 2 holding only decode-written positions
  Server S(12, 4);
  for (int s = 0; s < 3; ++s) S.request(seq(250, uint32_t(100000 * (s + 1))), 70);
  expect(S.pool.free_pages() == 3, "three slots of three pages leave three free");
  // a prompt of 4 pages needs 1 more: the least recently used slot's tail past its snapshot goes first
  S.evictions.clear();
  auto r = S.request(seq(500, 900000), 0);
  expect(r.admitted && r.ch.ts == 3, "the new prompt is admitted in the empty slot");
  expect(S.evictions.size() == 1 && S.evictions[0] == std::make_pair(0, false), "first: slot 0's decode tail");
  expect(S.sl[0].stale && S.sl[0].fed.size() == 250, "slot 0 keeps its prompt, resumable from its snapshot only");
  // slot 0's next turn restores its snapshot (no extend of a stale slot)
  const auto A2 = cat(seq(250, 100000), seq(10, 5));
  S.evictions.clear();
  r = S.request(A2, 0);
  expect(r.admitted && r.ch.bs == 0 && r.ch.bk >= 0, "a stale slot resumes from its snapshot");
  // a prompt that needs every other parked slot whole
  S.evictions.clear();
  const int before = S.pool.free_pages();
  r = S.request(seq(1700, 700000), 0);  // 14 pages: more than the pool
  expect(!r.admitted, "a prompt larger than the pool is refused");
  expect(S.evictions.empty() && S.pool.free_pages() == before, "a refusal evicts nothing");
  expect(S.consistent(), "eviction leaves the kept slots readable");
  // tails first across slots, then whole slots, least recently used first
  S.evictions.clear();
  r = S.request(seq(640, 600000), 0);  // 6 pages
  expect(r.admitted, "a prompt that fits once parked slots go is admitted");
  bool tails_first = true, seen_whole = false;
  for (auto& e : S.evictions) {
    if (e.second) seen_whole = true;
    else if (seen_whole) tails_first = false;
  }
  expect(tails_first && !S.evictions.empty(), "tails before whole slots");
  expect(S.consistent(), "the slots left read their sequences");
}

void pressure_full_pool() {
  // 8 pages, 4 slots running (never parked): admission and decode at 100 %
  Server S(8, 4);
  int admitted = 0, refused = 0;
  for (int s = 0; s < 4; ++s) {
    auto r = S.request(seq(250, uint32_t(10000 * (s + 1))), 0, false);  // 2 pages each, held
    (r.admitted ? admitted : refused) += 1;
  }
  expect(admitted == 4 && refused == 0 && S.pool.free_pages() == 0, "four running requests fill the pool");
  // a running request's next decode page: none (nothing is parked), the stream ends
  S.busy[0] = 0;
  S.busy[0] = 1;
  const int pos = int(S.sl[0].fed.size());
  std::vector<int>& t = S.tables[0];
  const bool ok = S.room(0, pos, pos + 10) ||
                  (S.make_room([&](const KvPool128::Refs* g) { return S.pool.needed(t, pos, pos + 10, g); }, {0}) &&
                   S.room(0, pos, pos + 10));
  expect(!ok, "a decode step past the pool with every slot running gets no page");
  expect(S.consistent(), "nothing running was evicted");
  // one ends and parks: its pages are the next admission's
  S.busy[1] = 0;
  S.busy[0] = 0;
  auto r = S.request(seq(200, 777), 5);
  expect(r.admitted, "a parked slot's pages admit the next request");
  expect(S.consistent(), "after pressure every slot reads its sequence");
}

void decode_runs_out() {
  Server S(4, 2);
  auto r = S.request(seq(300, 1), 1000);  // 3 pages for 300 + decode: the 4th page, then none
  expect(r.admitted && r.decoded == 4 * kPT - 300, "decode stops where the pool ends (finish_reason length)");
  expect(S.consistent(), "the stopped stream's pages stay valid");
}

}  // namespace

int main() {
  extend_restore_new();
  fork_of_fork_unaligned();
  eviction_order();
  pressure_full_pool();
  decode_runs_out();
  if (failures) {
    std::printf("metal_pages_tests: %d FAILED\n", failures);
    return 1;
  }
  std::printf("metal_pages_tests: all passed\n");
  return 0;
}
