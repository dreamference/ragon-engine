// The advisor pair's greedy loop and stage server (src/advisor/pair.hpp) without weights or a GPU: the stand-in
// stage's integer arithmetic (link/standin.hpp) behind StageModel, over a real encrypted link on loopback. Every run
// must give the tokens standin::reference() computes in one process position by position.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <map>
#include <mutex>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <dlfcn.h>
#include <execinfo.h>
#include <netinet/tcp.h>
#include <unistd.h>

#include "log_pipe.hpp"
#endif

#include <openssl/ssl.h>

#include <nlohmann/json.hpp>

#include "advisor/memory_guard.hpp"
#include "advisor/packed_chain.hpp"
#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"
#include "advisor/stage_output.hpp"
#include "advisor/reuse.hpp"
#include "backend/error.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"
#include "link/standin.hpp"

using namespace ragon::link;
using namespace ragon::advisor;
using standin::History;

// Controlled allocation failures. t_allocs counts this thread's allocations (a reader that must allocate nothing shows
// no change). Armed with a thread and n (fail_nth), the n-th allocation on that thread from then on throws
// std::bad_alloc once and counts in g_fail_fired: stage 1's server runs on its own thread, so a sweep over n reaches
// every allocation one request makes there, in order. Every other allocation is malloc's.
static thread_local uint64_t t_allocs = 0;
static std::atomic<std::thread::id> g_fail_thread{};
static std::atomic<int> g_fail_nth{0};
static std::atomic<int> g_fail_fired{0};
static std::atomic<bool> g_fail_on{false};  // once the n-th failed, every later one on that thread fails too

// Every thread but the spared ones (the tests' own) fails each allocation while g_any_all is set: the links' I/O, dialer
// and acceptor threads and stage 1's server. The threads that saw a fault are kept.
static thread_local bool t_spared = false;
static std::atomic<bool> g_any_all{false};
static std::atomic<unsigned> g_any_fired{0};
static std::atomic<std::thread::id> g_any_at[4096]{};
static std::atomic<std::thread::id> g_io0{}, g_io1{};  // the links' I/O threads, seen by their frame readers
static std::atomic<std::thread::id> g_server{};

static void note_fault() { g_any_at[g_any_fired.fetch_add(1) % 4096] = std::this_thread::get_id(); }

// Allocation places. A count of allocations does not name one: on the I/O threads it depends on when a PING falls due and
// how the bytes arrive. A place does: the chain of return addresses from operator new to the thread's entry, with the
// thread's role (which end's I/O thread, stage 1's server, another). While g_sites_on is set, an allocation of an
// unspared thread (or of g_sites_thread alone) whose place never failed fails there and then: whatever the timing, no
// place is met and left out. As a trial's first failure each of a place's first kRuns runs counts as one of its own. The
// table is fixed: recording allocates nothing, and a trial's failures have no limit below the table's own: the first
// trial of the reconnect sweep fails more than 64 places, and one that it met but spared might never be met again.
// `met` and `ever` outlive a sweep: together the fault and the reconnect sweep fail every place that either of them met,
// also behind a failure that ends the connection (unfailed()).
constexpr int kSites = 4096;
constexpr unsigned kRuns = 8, kBehind = 1u << kRuns;
enum Role { kIo0 = 1, kIo1, kServer, kOther };
struct AllocSite {
  std::atomic<uint64_t> key{0};
  std::atomic<int> role{0};
  std::atomic<unsigned> runs{0};    // in this trial
  std::atomic<unsigned> done{0};    // one bit a run that failed first in a trial; kBehind: one behind another failure
  std::atomic<bool> counts{false};  // met where it should fail
  std::atomic<bool> met{false}, ever{false};  // met at all, and failed, since forget_sites()
  std::atomic<void*> pc[24]{};
};
struct SiteRun {
  std::atomic<int> site{-1};
  std::atomic<unsigned> run{0};
  void set(int s, unsigned r) { run = r; site = s; }
};
static AllocSite g_sites[kSites];
static SiteRun g_failed[kSites], g_again;  // g_again: fails in this trial although it did before
static std::atomic<int> g_faults{0};        // failed in this trial
static std::atomic<bool> g_sites_on{false}, g_lasting{false};
static std::atomic<int> g_behind_role{0};  // not 0: only this role's allocations count behind a failure, of its own
static std::atomic<std::thread::id> g_sites_thread{};
static std::atomic<int> g_sites_in{0};  // allocations being entered now

// The return addresses above this call, innermost first; allocates nothing but on its first call (main() makes it).
static int call_stack(void** pc, int n) {
#ifdef _WIN32
  return CaptureStackBackTrace(0, DWORD(n), pc, nullptr);
#else
  return backtrace(pc, n);
#endif
}

// The start of the binary that holds `pc`; null when none does.
static const char* binary_of(const void* pc) {
#ifdef _WIN32
  HMODULE m = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          static_cast<const char*>(pc), &m)) return nullptr;
  return reinterpret_cast<const char*>(m);
#else
  Dl_info in{};
  return pc && dladdr(pc, &in) ? static_cast<const char*>(in.dli_fbase) : nullptr;
#endif
}
// Whether `pc` lies in this program itself, not in a system library.
static bool own_code(const void* pc) {
  static const char* const self = binary_of(&g_sites);
  return binary_of(pc) == self;
}

// Places that one thread met belong to one kind of thread: g_kind joins them (a union-find over the table, kOther's only),
// so the dialer and the acceptor are two whatever functions the compiler merged or inlined.
static int g_kind[kSites];
static std::atomic_flag g_kind_lock = ATOMIC_FLAG_INIT;
static thread_local int t_last_site = -1;
static int kind_of(int s) {
  while (g_kind[s] != s) s = g_kind[s];
  return s;
}
static void join_kind(int at) {
  while (g_kind_lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
  if (t_last_site >= 0) g_kind[kind_of(at)] = kind_of(t_last_site);
  t_last_site = at;
  g_kind_lock.clear(std::memory_order_release);
}

static bool site_fails() {
  void* pc[64];
  const int n = call_stack(pc, 64);
  const auto me = std::this_thread::get_id();
  const int role = me == g_io0.load() ? kIo0 : me == g_io1.load() ? kIo1 : me == g_server.load() ? kServer : kOther;
  uint64_t key = role;
  for (int i = 0; i < n; ++i) key = (key ^ uint64_t(uintptr_t(pc[i]))) * 1099511628211ull;
  key |= 1;
  int at = int(key >> 40) % kSites;
  for (int looked = 0;; at = (at + 1) % kSites) {
    if (++looked > kSites) std::abort();  // full: a place left out would go unseen
    uint64_t old = g_sites[at].key;
    if (old == 0 && g_sites[at].key.compare_exchange_strong(old, key)) {
      for (int i = 0; i < 24; ++i) g_sites[at].pc[i] = i + 2 < n ? pc[i + 2] : nullptr;
      g_sites[at].role = role;
      break;
    }
    if (old == key) break;
  }
  AllocSite& s = g_sites[at];
  s.met = true;
  if (role == kOther) join_kind(at);
  const unsigned run = ++s.runs, bit = run <= kRuns ? 1u << (run - 1) : 0;
  int faults = g_faults;
  do {
    if (faults > 0 && s.ever && (g_lasting || (g_behind_role && (role != g_behind_role || g_failed[0].site < 0 ||
                                                                 g_sites[g_failed[0].site].role != role)))) return false;
    const bool again = faults == 0 && g_again.site == at && g_again.run == run;
    if (faults >= kSites || !(again || (faults == 0 ? bit && !(s.done & bit) : !s.done))) {
      s.counts = true;
      return false;
    }
    // Another thread that failed first in between puts this place behind that failure: it counts only by the new look.
  } while (!g_faults.compare_exchange_weak(faults, faults + 1));
  s.counts = true;
  g_failed[faults].set(at, run);
  s.done |= faults == 0 ? bit : kBehind;
  s.ever = true;
  return true;
}

// A failure of this test, until its last handler has ended: a connection it ends is down by then (Spared::calm()).
static std::atomic<int> g_unhandled{0};
// Where the newest failures were thrown, the last at g_thrown - 1: for the message about one that never ends.
static std::atomic<void*> g_thrown_at[64][24]{};
static std::atomic<unsigned> g_thrown{0};
struct Failure : std::bad_alloc {
  Failure() {
    ++g_unhandled;
    void* pc[24] = {};
    call_stack(pc, 24);
    auto& at = g_thrown_at[g_thrown.fetch_add(1) % 64];
    for (int i = 0; i < 24; ++i) at[i] = pc[i];
  }
  Failure(const Failure& o) : std::bad_alloc(o) { ++g_unhandled; }
  ~Failure() override { --g_unhandled; }
};
struct Deciding {  // calm() misses no failure between its decision and its throw
  Deciding() { ++g_sites_in; }
  ~Deciding() { --g_sites_in; }
};

void* operator new(std::size_t n) {
  ++t_allocs;
  if (g_fail_thread.load(std::memory_order_relaxed) == std::this_thread::get_id()) {
    const Deciding deciding;
    if (g_fail_nth.load(std::memory_order_relaxed) > 0 && g_fail_nth.fetch_sub(1) == 1) {
      ++g_fail_fired;
      throw Failure();
    }
    if (g_fail_on && g_fail_fired.load() > 0) throw Failure();
  }
  if (!t_spared && g_any_all.load(std::memory_order_relaxed)) {
    const Deciding deciding;
    if (g_any_all) {
      note_fault();
      throw Failure();
    }
  }
  if (!t_spared && g_sites_on.load(std::memory_order_relaxed)) {
    const Deciding deciding;
    const auto only = g_sites_thread.load();
    if (g_sites_on && (only == std::thread::id{} || only == std::this_thread::get_id()) && site_fails()) {
      if (g_lasting && ++g_fail_fired == 1) {  // the first failure's thread has no memory from here on
        g_fail_thread = std::this_thread::get_id();
        g_fail_on = true;
      }
      throw Failure();
    }
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// A link's registrations, read where they are kept: a test that asked a link to call its owners instead would call an
// expired one exactly when the rule it checks is broken. An explicit instantiation may name a private member.
using LinkOwners = std::vector<EpochOwner*> Link::*;
LinkOwners link_owners();
template <LinkOwners member>
struct RevealOwners {
  friend LinkOwners link_owners() { return member; }
};
template struct RevealOwners<&Link::owners_>;

// Its count of connections, of one type with owner_count_ where size_t is a uint64_t.
using LinkConnections = uint64_t Link::*;
LinkConnections link_connections();
template <LinkConnections member>
struct RevealConnections {
  friend LinkConnections link_connections() { return member; }
};
template struct RevealConnections<&Link::connections_>;

// The same for members told apart by their type alone.
template <typename Member>
struct Private {
  static inline Member at = nullptr;
  static Member get() { return at; }
};
template <auto member>
struct Reveal {
  static inline const bool set = (Private<decltype(member)>::at = member, true);
};
template struct Reveal<&EventSignal::mu_>;
template struct Reveal<&EventSignal::pending_>;
template struct Reveal<&Link::event_signal_>;
template struct Reveal<&StageServer::events_>;
template struct Reveal<&StageServer::model_mu_>;
template struct Reveal<&Driver::model_mu_>;
template struct Reveal<&Link::mu_>;
template struct Reveal<&Link::events_>;
template struct Reveal<&Link::pending_deadline_>;
template struct Reveal<&Link::up_waiters_>;
template struct Reveal<&Link::owner_count_>;
template struct Reveal<&Link::cv_>;

struct PairLinkHeld {
  size_t received = 0, out = 0, assembling = 0;
  uint64_t waiting = 0;
  bool empty() const { return received == 0 && out == 0 && assembling == 0 && waiting == 0; }
};
template <typename Tag>
struct PairLinkMap {
  static inline auto read = +[](const Link&) -> size_t { return 0; };
};
template <typename Tag, auto member>
struct RevealPairLinkMap {
  static inline const bool set = (PairLinkMap<Tag>::read = +[](const Link& l) { return (l.*member).size(); }, true);
};
struct PairTagReceived {};
struct PairTagOut {};
struct PairTagAssembling {};
template struct RevealPairLinkMap<PairTagReceived, &Link::received_>;
template struct RevealPairLinkMap<PairTagOut, &Link::out_>;
template struct RevealPairLinkMap<PairTagAssembling, &Link::assembling_>;

using LinkWaiting = uint64_t Link::*;
LinkWaiting link_waiting();
template <LinkWaiting member>
struct RevealWaiting {
  friend LinkWaiting link_waiting() { return member; }
};
template struct RevealWaiting<&Link::waiting_>;

PairLinkHeld pair_held_in(Link& l) {
  std::lock_guard lk(l.*Private<std::mutex Link::*>::get());
  return {PairLinkMap<PairTagReceived>::read(l), PairLinkMap<PairTagOut>::read(l),
          PairLinkMap<PairTagAssembling>::read(l), l.*link_waiting()};
}

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

OwnKey key() {
  static std::mt19937_64 rng(20261218);
  Ed25519Key seed;
  for (auto& b : seed) b = uint8_t(rng());
  return key_from_seed(seed);
}

const standin::Model kModel{256, 2, 50};  // 64 floats a row, two stages, a vocabulary of 50

// Options of the stages a test makes from here on (read when a Standin is made).
// g_kv_sensitive: each row first adds a sum over its stage's whole history, so every earlier position's cache value
// changes the tokens and digests (standin::apply_stage alone reads only the last one, the state). Such runs are
// compared with an uncached run of the same stages, not with standin::reference().
// g_kv_bytes: the reuse cache per position; 0 is a stage of recurrent layers only (GLM-5.3's KDA): the state alone
// carries the history, no per-position cache is kept.
// g_context: the most positions a conversation holds.
// g_draft_cap: the drafts a step a stage with a draft model verifies (max_draft()); -1: one row less than its chunk.
bool g_kv_sensitive = false;
size_t g_kv_bytes = 64;
uint64_t g_context = 1 << 20;
int g_draft_cap = -1;
// g_draft_sensitive: what a stand-in drafts also depends on every row of its draft layer's cache (one draft in three is
// made wrong by them), so a wrong row changes the proposals.
bool g_draft_sensitive = false;

// A stand-in's draft layer as a conversation leaves it: row p is made of the target's row p and the token at p + 1, as
// the real layer's cache; `done` rows are committed, those after them are a step's own drafts. `hidden` keeps the
// target's last four rows, row p in slot p % 4.
struct DraftLayer {
  std::vector<uint64_t> rows;
  uint64_t done = 0;
  uint64_t hidden[4] = {};
  std::vector<uint32_t> read;  // the tokens the committed rows read: the conversation's at 1, 2, ...
  bool operator==(const DraftLayer& o) const {
    return done == o.done && std::equal(hidden, hidden + 4, o.hidden) && read == o.read && rows.size() >= done &&
           o.rows.size() >= done && std::equal(rows.begin(), rows.begin() + long(done), o.rows.begin());
  }
};
// The steps of a restore that can fail.
enum class RestoreStep : int { kNone, kCache, kState, kReplay, kDevice };

// Stages [first, last] of the stand-in model as one StageModel; `skip_first` drops the first stage's arithmetic
// (a stage that skipped a layer must change the tokens).
// A draft model for the stand-in: from `seen` (seen[j] is the token at position j + 1 of the conversation) drafts k
// tokens after seen.back() into out.
using Drafter = std::function<void(const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out)>;

class Standin final : public StageModel {
 public:
  Standin(uint32_t first, uint32_t last, uint32_t max_rows, bool skip_first = false, std::chrono::microseconds per_run = {},
          Drafter drafter = {}, uint32_t stages = 2)
      : stages_(stages), first_(first), last_(last), max_rows_(max_rows), skip_first_(skip_first), per_run_(per_run),
        drafter_(std::move(drafter)), rows_(size_t(max_rows) * kModel.floats()), kv_sensitive_(g_kv_sensitive),
        kv_bytes_(g_kv_bytes), context_(g_context),
        draft_cap_(g_draft_cap >= 0 ? uint32_t(g_draft_cap) : max_rows - 1) {}
  // Faults: the n-th next cache or state store throws (0: the next one); a restore flips the cache value of one
  // earlier position (a corrupted entry the tokens must show).
  std::atomic<bool> fail_rewind{false};
  int fail_kv_in = -1, fail_state_in = -1, corrupt_restore_pos = -1;
  // The next restores that throw. Each leaves what a real one can: wrong history at position 0, which position() does
  // not show and only a newly opened conversation is free of.
  std::atomic<int> fail_restores{0};
  // The next restore fails at this step, by bad_alloc with fail_memory.
  std::atomic<RestoreStep> fail_step{RestoreStep::kNone};
  std::atomic<bool> fail_memory{false};
  // The next failing step of a restore (fail_step) or of a store (fail_kv_in, fail_state_in) is a device call that finds
  // no memory: its code goes through the engine's converter (backend/error.hpp), as the GPU stage's does.
  std::atomic<bool> fail_device{false};
  // The draft layer of session s when its committed position was last `at`: kept over a CLOSE, readable from another
  // thread. Empty: it never stood there.
  std::optional<DraftLayer> layer_at(uint32_t s, uint64_t at) const {
    std::lock_guard<std::mutex> l(mu_);
    const auto it = layers_.find({s, at});
    return it == layers_.end() ? std::nullopt : std::optional<DraftLayer>(it->second);
  }
  std::atomic<uint32_t> last_opened{0};
  // The next openings that find no device memory, counted from now or, with fail_reopen, from the next failed restore.
  std::atomic<int> fail_opens{0};
  std::atomic<bool> fail_reopen{false};
  // The next waits for a request's work and the next ends of a request that find its work failed for want of memory.
  std::atomic<int> fail_settles{0}, fail_ends{0}, settles{0}, ends{0};
  // The next closes of an open conversation whose release fails.
  std::atomic<int> fail_closes{0};
  std::function<void()> on_failed_close;  // on the thread that closes, before it goes on
  uint64_t max_context() const override { return context_; }
  uint32_t max_draft() const override { return drafter_ ? draft_cap_ : 0; }
  uint32_t vocab() const override { return kModel.vocab; }
  uint32_t row_bytes() const override { return kModel.row_bytes; }
  uint32_t max_rows() const override { return max_rows_; }
  uint32_t shared_rows() const override { return shared ? shared : max_rows_; }
  uint32_t shared = 0;  // set before the conversations start
  bool has_embed() const override { return first_ == 0; }
  bool has_head() const override { return last_ + 1 == stages_; }
  void open(uint32_t s) override {
    if (fail_opens > 0) {
      --fail_opens;
      throw std::runtime_error("session state: out of device memory");
    }
    hist_[s] = std::vector<History>(last_ - first_ + 1);
    opened.push_back(s);
    last_opened = s;
    open_ = int(hist_.size());
  }
  const char* close(uint32_t s) override {
    const bool fails = hist_.erase(s) && fail_closes > 0 && fail_closes--;
    draft_.erase(s);
    open_ = int(hist_.size());
    if (fails && on_failed_close) on_failed_close();
    return fails ? "no release" : nullptr;
  }
  void settle() override {
    ++settles;
    if (fail_settles > 0) {
      --fail_settles;
      throw std::bad_alloc();
    }
  }
  void end(uint32_t s) override {
    ++ends;
    StageModel::end(s);
    if (fail_ends > 0) {
      --fail_ends;
      throw std::bad_alloc();
    }
  }
  std::vector<uint32_t> opened;  // the sessions in the order opened; read it once the stage has answered them
  int open_count() const { return open_; }  // readable from another thread
  bool log_runs = false;
  struct Piece {
    uint32_t session;
    uint64_t pos;
    uint32_t rows;
  };
  std::vector<Piece> pieces;   // as runs, with where each began and its rows
  std::vector<uint32_t> runs;  // with log_runs: the session of each run, in order; read it in on_run or at the end
  // Called at the end of every run on the thread that runs it (stage 1: the server's); set before that thread starts.
  void set_on_run(std::function<void()> f) { on_run_ = std::move(f); }
  bool knows(uint32_t s) const override { return hist_.count(s) != 0; }
  uint64_t position(uint32_t s) const override { return hist_.at(s)[0].end(); }
  std::function<void()> before_tokens, before_picks;
  // As the GPU stage: a run past the context throws length_error, and so does a draft step past it (the draft
  // model's steps after the rows sit at the positions that follow them).
  void set_max_context(uint64_t n) { context_ = n; }  // before the conversations start
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    if (before_tokens) before_tokens();
    for (uint32_t i = 0; i < n; ++i) kModel.embed(tokens[i], rows_.data() + size_t(i) * kModel.floats());
    apply(s, n);
  }
  void run_rows(uint32_t s, const uint8_t* rows, uint32_t n) override {
    std::memcpy(rows_.data(), rows, size_t(n) * kModel.row_bytes);
    apply(s, n);
  }
  void read_rows(uint8_t* rows) override { std::memcpy(rows, rows_.data(), size_t(n_) * kModel.row_bytes); }
  std::vector<Pick> picks(uint32_t n) override {
    if (before_picks) before_picks();
    if (n == 0 || n > n_) throw std::logic_error("picks of rows the last run did not have");
    std::vector<Pick> p;
    for (uint32_t r = n_ - n; r < n_; ++r) {
      const float* row = rows_.data() + size_t(r) * kModel.floats();
      p.push_back({kModel.sample(row), 0.f, fnv1a(row, kModel.row_bytes)});
    }
    return p;
  }
  uint64_t rows_run() const { return rows_run_; }  // positions computed, readable from another thread

  // Context reuse: a position's cache is each stage's history value after it, the state is the value at the
  // session's position (a restore takes it from there, not from the cache: a wrong state changes the tokens). The
  // sizes are padded so the store's budget, not the arena's 256-byte rounding, decides what fits.
  size_t reuse_kv_bytes() const override { return kv_bytes_; }
  size_t reuse_state_bytes() const override { return 256; }
  uint32_t reuse_align() const override { return drafter_ ? 4 : 2; }
  bool reuse_complete(uint32_t s) const override {
    const auto it = draft_.find(s);
    return !drafter_ || (it != draft_.end() && it->second.done == position(s));
  }
  void* reuse_region(size_t bytes) override {
    region_.assign(bytes, 0);
    return region_.data();
  }
  void reuse_store_kv(uint32_t s, void* buf, int buf_start, int buf_len, int from, int to) override {
    const std::vector<History>& h = hist_.at(s);
    if (from < buf_start || to > buf_start + buf_len || uint64_t(to) > h[0].end()) throw std::logic_error("store");
    if (fail_kv_in >= 0 && fail_kv_in-- == 0) {
      device_fault();
      throw std::runtime_error("reuse store: copy failed");
    }
    if (kv_bytes_ == 0) return;
    auto* b = static_cast<uint8_t*>(buf);
    for (int p = from; p < to; ++p)
      for (size_t k = 0; k < h.size(); ++k)
        std::memcpy(b + size_t(p - buf_start) * 64 + k * 8, &h[k].prefix[size_t(p) + 1], 8);
    // Row p - 4 of the draft layer under position p: it read the token at p - 3, which this position's key covers.
    for (int p = std::max(from, 4); drafter_ && p < to; ++p)
      std::memcpy(b + size_t(p - buf_start) * 64 + kDraftSlot, &draft_.at(s).rows.at(size_t(p) - 4), 8);
  }
  void reuse_store_state(uint32_t s, void* dst) override {
    const std::vector<History>& h = hist_.at(s);
    if (fail_state_in >= 0 && fail_state_in-- == 0) {
      device_fault();
      throw std::runtime_error("reuse state: copy failed");
    }
    for (size_t k = 0; k < h.size(); ++k) std::memcpy(static_cast<uint8_t*>(dst) + k * 8, &h[k].prefix.back(), 8);
    if (drafter_) std::memcpy(static_cast<uint8_t*>(dst) + kDraftSlot, draft_.at(s).hidden, 32);
  }
  void reuse_restore(uint32_t s, const std::vector<ragon::PrefixKvTree::Segment>& segs, int n,
                     const void* state, const std::vector<uint32_t>& prompt) override {
    std::vector<History>& h = hist_.at(s);
    const RestoreStep fault = fail_step.exchange(RestoreStep::kNone);
    const auto step = [&](RestoreStep at) {
      if (fault != at) return;
      if (fail_reopen.exchange(false)) fail_opens = 1;
      for (History& x : h) x.prefix[0] ^= 0x5a5a;
      if (fail_memory.exchange(false)) throw std::bad_alloc();
      device_fault(at == RestoreStep::kDevice);
      throw std::runtime_error("reuse restore: step " + std::to_string(int(at)) + " failed");
    };
    if (h[0].end() != 0) throw std::logic_error("restore into a used session");
    if (fail_restores > 0) {
      --fail_restores;
      if (fail_reopen.exchange(false)) fail_opens = 1;
      for (History& x : h) x.prefix[0] ^= 0x5a5a;
      throw std::runtime_error("reuse restore: copy failed");
    }
    for (size_t k = 0; k < h.size(); ++k) {
      if (kv_bytes_ == 0) {  // no cache: the positions before the state hold the state's value (never read)
        uint64_t v = 0;
        std::memcpy(&v, static_cast<const uint8_t*>(state) + k * 8, 8);
        for (int p = 0; p + 1 < n; ++p) h[k].prefix.push_back(v);
      }
      for (const auto& g : segs)
        for (int p = g.from; p < g.to && p + 1 < n; ++p) {
          uint64_t v = 0;
          std::memcpy(&v, static_cast<const uint8_t*>(g.buf) + size_t(p - g.buf_start) * 64 + k * 8, 8);
          h[k].prefix.push_back(v);
        }
      uint64_t v = 0;
      std::memcpy(&v, static_cast<const uint8_t*>(state) + k * 8, 8);
      h[k].prefix.push_back(v);
      if (h[k].end() != uint64_t(n)) throw std::logic_error("restore: segments do not cover the prefix");
    }
    if (corrupt_restore_pos >= 0 && corrupt_restore_pos + 1 < n) h[0].prefix[size_t(corrupt_restore_pos) + 1] ^= 1;
    if (drafter_) {
      DraftLayer& d = draft_[s] = {};
      for (const auto& g : segs)
        for (int p = std::max(g.from, 4); p < g.to; ++p) {
          uint64_t v = 0;
          std::memcpy(&v, static_cast<const uint8_t*>(g.buf) + size_t(p - g.buf_start) * 64 + kDraftSlot, 8);
          d.rows.push_back(v);
        }
      if (d.rows.size() != size_t(n) - 4) throw std::logic_error("restore: segments do not cover the draft layer");
      step(RestoreStep::kCache);
      std::memcpy(d.hidden, static_cast<const uint8_t*>(state) + kDraftSlot, 32);
      step(RestoreStep::kState);
      d.done = uint64_t(n) - 4;
      d.read.assign(prompt.begin() + 1, prompt.begin() + n - 3);
      const uint32_t calls = std::min<uint32_t>(4, max_rows_);
      for (uint32_t i = 0; i < 4; i += calls) {
        if (i + calls >= 4) step(RestoreStep::kReplay);  // the last call: what earlier ones wrote is there
        for (uint32_t j = i; j < std::min(4u, i + calls); ++j) {
          const uint64_t p = uint64_t(n) - 4 + j;
          read_row(d, d.hidden[p % 4], prompt.at(p + 1));
        }
      }
      record(s, d);
    } else {
      step(RestoreStep::kCache);
      step(RestoreStep::kState);
    }
    step(RestoreStep::kDevice);
  }
  void rewind(uint32_t s, uint64_t pos) override {
    if (fail_rewind.exchange(false)) throw std::bad_alloc();
    std::vector<History>& h = hist_.at(s);
    const uint64_t end = h[0].end();
    if (pos <= run_at_.at(s) || pos > end) throw std::logic_error("rewind outside the last run");
    // As the GPU stage: one conversation's rollback states at a time, those of the last run that kept any.
    if (drafter_ && kept_run_ != s) throw std::logic_error("rewind after another conversation's run");
    for (History& hs : h) hs.rewind(pos);
    n_ = 0;  // as the real stage: the last run's rows are gone
    rewinds_++;
  }
  void draft(uint32_t s, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) override {
    if (!drafter_) throw std::logic_error("no draft model");
    if (rows == 0 || rows > n_) throw std::logic_error("draft over rows the last run did not have");
    DraftLayer& d = draft_[s];
    const uint64_t start = hist_.at(s)[0].end() - n_;  // what follows the run's start is dropped
    d.rows.resize(start);
    d.read.resize(start);
    d.done = start;
    for (uint32_t i = 0; i < rows; ++i) {
      const uint64_t h = fnv1a(rows_.data() + size_t(i) * kModel.floats(), kModel.row_bytes);
      d.hidden[(start + i) % 4] = h;
      read_row(d, h, next[i]);
    }
    record(s, d);
    if (k > 1 && d.read.size() + k - 1 > context_) throw std::length_error("a draft step past the context");
    if (k == 0) return;
    drafter_(d.read, k, out);
    for (uint32_t i = 0; i < k; ++i) {
      uint64_t sum = 0;
      for (uint64_t v : d.rows) sum = sum * 31 + v;
      if (g_draft_sensitive && (sum ^ (sum >> 32)) % 3 == 0) out[i] = (out[i] + 1) % kModel.vocab;
      if (i + 1 < k) d.rows.push_back(mix(d.rows.back(), out[i]));  // a step's own drafts, not committed
    }
  }
  int rewinds() const { return rewinds_; }

 private:
  static constexpr size_t kDraftSlot = 48;  // of a position's 64 bytes and of the state: after both stages' histories
  static uint64_t mix(uint64_t h, uint32_t token) {
    const uint64_t v[2] = {h, token};
    return fnv1a(v, sizeof v);
  }
  static void read_row(DraftLayer& d, uint64_t hidden, uint32_t token) {
    d.rows.push_back(mix(hidden, token));
    d.read.push_back(token);
    ++d.done;
  }
  void record(uint32_t s, const DraftLayer& d) {
    if (!g_draft_sensitive) return;
    std::lock_guard<std::mutex> l(mu_);
    layers_[{s, d.done}] = d;
  }
  // With fail_device: a call returns that the device has no memory, or (a launch) only leaves it as the last error.
  void device_fault(bool launch = false) {
    if (!fail_device.exchange(false)) return;
    ragon::gpu::Error e = ragon::gpu::failed(ragon::gpu::kOutOfMemory);
    if (launch) e = ragon::gpu::last_error();
    ragon::gpu::throw_error(e, "stand-in");
  }
  void apply(uint32_t s, uint32_t n) {
    // As the GPU stage's check after its launches: an error an earlier call left behind would fail this run.
    if (ragon::gpu::last_error() != ragon::gpu::kSuccess) throw std::runtime_error("forward: a stale device error");
    if (n > max_rows_) throw std::invalid_argument("more rows than a run takes");
    std::vector<History>& h = hist_.at(s);
    const uint64_t pos = h[0].end();
    if (pos + n > context_) throw std::length_error("context of " + std::to_string(context_) + " exceeded");
    for (uint32_t st = first_; st <= last_; ++st) {
      History& hs = h[st - first_];
      if (st == first_ && skip_first_) {
        for (uint32_t r = 0; r < n; ++r) hs.prefix.push_back(hs.prefix.back());
        continue;
      }
      if (!kv_sensitive_) {
        standin::apply_stage(kModel, st, hs, pos, rows_.data(), n);
        continue;
      }
      for (uint32_t r = 0; r < n; ++r) {
        float* row = rows_.data() + size_t(r) * kModel.floats();
        uint64_t sum = 0;
        for (uint64_t v : hs.prefix) sum = sum * 31 + v;
        for (size_t j = 0; j < kModel.floats(); ++j) row[j] += float((sum >> (j % 8)) % 5);
        standin::apply_stage(kModel, st, hs, pos + r, row, 1);
      }
    }
    n_ = n;
    run_at_[s] = pos;
    if (n <= draft_cap_ + 1) kept_run_ = s;
    if (log_runs) runs.push_back(s), pieces.push_back({s, pos, n});
    rows_run_ += n;
    if (per_run_.count()) std::this_thread::sleep_for(per_run_);
    if (on_run_) on_run_();
  }
  uint32_t stages_, first_, last_, max_rows_;
  bool skip_first_;
  std::chrono::microseconds per_run_;
  Drafter drafter_;
  std::function<void()> on_run_;
  std::map<uint32_t, DraftLayer> draft_;
  mutable std::mutex mu_;
  std::map<std::pair<uint32_t, uint64_t>, DraftLayer> layers_;
  std::atomic<int> rewinds_{0};
  std::vector<float> rows_;
  uint32_t n_ = 0;
  uint32_t kept_run_ = 0;  // the conversation of the last run no longer than a drafted batch
  std::map<uint32_t, uint64_t> run_at_;  // where each conversation's own last run began; others may have run since
  std::map<uint32_t, std::vector<History>> hist_;
  std::atomic<int> open_{0};
  std::atomic<uint64_t> rows_run_{0};
  std::vector<uint8_t> region_;
  bool kv_sensitive_;
  size_t kv_bytes_;
  uint64_t context_;
  uint32_t draft_cap_;
};

uint32_t g_fragment = 0;  // a test's smaller fragment (both stages), 0: the link's default
uint64_t g_window = 0;    // a test's smaller session window (both stages), 0: the link's default
Ms g_ping{100};           // the links' PING interval
Ms g_silence{600};        // the silence after which an end gives its connection up

// While a FaultsOnly lives, only a failure (or the test itself) ends a connection, never a thread that got no processor
// for 0.6 s: a sweep reads a lost connection as the work of its fault. An end that is lost closes its socket, and the
// other one sees that at once. A PING, its PONG and its time fall into every trial.
struct FaultsOnly {
  Ms ping = g_ping, silence = g_silence;
  explicit FaultsOnly(Ms every) {
    g_ping = every;
    g_silence = std::chrono::hours(1);
  }
  ~FaultsOnly() {
    g_ping = ping;
    g_silence = silence;
  }
};

LinkConfig config(uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port) {
  LinkConfig c;
  if (g_fragment) c.fragment_bytes = g_fragment;
  if (g_window) c.window = c.max_message = g_window;
  c.listen = listen;
  c.host = "127.0.0.1";
  c.port = port;
  c.key = own;
  c.pinned = {peer.pub};
  c.me.build = "pair-test";
  c.me.manifest = "standin";
  c.me.row_bytes = kModel.row_bytes;
  c.me.stage = stage;
  c.me.stages = 2;
  c.ping_every = g_ping;
  c.dead_after = g_silence;
  c.reconnect_min = Ms(20);
  c.reconnect_max = Ms(200);
  return c;
}

// A TCP socket of the test's own. Windows opens none before net::start(), and a case may need one before any Link.
net::Socket tcp_socket() {
  net::start();
  return net::open(AF_INET, SOCK_STREAM, 0);
}

// Say of a stage whose log is this process's stderr, where the case does not look at it.
void to_the_log(std::string_view line) { std::fprintf(stderr, "%.*s\n", int(line.size()), line.data()); }

// Stage 1 on its own thread behind a listening link; destroyed = killed. `on_run` runs on the server's thread after
// each of the model's runs (installed before the thread starts).
struct Stage1 {
  std::unique_ptr<Link> link;
  Standin model;
  size_t conversations;  // --conversations of this stage
  std::unique_ptr<PrefixReuse> reuse;  // with reuse_bytes > 0
  std::unique_ptr<StageServer> server;
  std::thread thread;
  Stage1(const OwnKey& k1, const OwnKey& k0, uint16_t port, uint32_t chunk, bool skip_first = false,
         std::chrono::microseconds per_run = {}, size_t reuse_bytes = 0, uint32_t stride = 0, Drafter drafter = {},
         std::function<void(const StageServer&)> on_run = {}, Link::Decode decode_in = decode, const Say& say = to_the_log,
         size_t at_once = 1)
      : link(std::make_unique<Link>(config(1, true, k1, k0, port), SSL_write, decode_in)),
        model(1, 1, chunk, skip_first, per_run, std::move(drafter)), conversations(at_once) {
    if (reuse_bytes) reuse = std::make_unique<PrefixReuse>(model, reuse_bytes, stride, say);
    server = std::make_unique<StageServer>(model, *link, places(), reuse.get(), nullptr, say);
    if (on_run) model.set_on_run([this, on_run] { on_run(*server); });
    thread = std::thread([this] { server->run(); });
  }
  size_t places() const {  // as StageStart::sessions()
    return std::max(conversations, StageServer::sessions_for(model.max_draft() > 0, reuse != nullptr));
  }
  // The acceptor looks for the end every 100 ms while nobody connects. A connection that says nothing has it in a
  // handshake, which stop() cuts at once: the sweeps end a few hundred pairs.
  ~Stage1() {
    const auto fd = tcp_socket();
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    to.sin_port = htons(link->port());
    (void)!connect(fd, reinterpret_cast<const sockaddr*>(&to), sizeof(to));
    server->stop();
    net::close(fd);
    thread.join();
    link->stop();
  }
};

// Another program's listener that got this port number (#2138). It reuses addresses as the stages do: it takes a port
// that nobody listens on, even while closed connections still name it.
struct Squatter {
  net::Socket fd = net::invalid;
  explicit Squatter(uint16_t port) : fd(tcp_socket()) {
    if (fd == net::invalid) return;
#ifndef _WIN32
    net::option(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    at.sin_port = htons(port);
    if (bind(fd, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) != 0 || listen(fd, 1) != 0) {
      net::close(fd);
      fd = net::invalid;
    }
  }
  Squatter(const Squatter&) = delete;
  Squatter& operator=(const Squatter&) = delete;
  ~Squatter() {
    if (fd != net::invalid) net::close(fd);
  }
  bool bound() const { return fd != net::invalid; }
};

// A port the test owns for a whole case, for a stage that others name and that is killed and started again (#2138):
// nobody else can take it while the stage is away. Each connection to it goes on to the stage's own port, a new one
// after each start; while it leads nowhere, a connection is closed at once, as if refused.
class Door {
 public:
  Door() : own_(tcp_socket()) {
#ifdef _WIN32
    net::option(own_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#endif
    sockaddr_in at = loopback(0);
    net::Length len = sizeof(at);
    if (own_ == net::invalid || bind(own_, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) != 0 ||
        listen(own_, 16) != 0 || getsockname(own_, reinterpret_cast<sockaddr*>(&at), &len) != 0) {
      const auto why = net::message();
      if (own_ != net::invalid) net::close(own_);
      throw std::runtime_error("door: " + why);
    }
    port_ = ntohs(at.sin_port);
    acceptor_ = std::thread([this] { accept_all(); });
  }
  Door(const Door&) = delete;
  Door& operator=(const Door&) = delete;
  ~Door() {
    stopping_ = true;
    acceptor_.join();
    net::close(own_);
    for (auto& p : passes_) {
      net::interrupt(p.dialler);
      net::interrupt(p.stage);
    }
    for (auto& p : passes_) {
      p.up.join();
      p.down.join();
      net::close(p.dialler);
      net::close(p.stage);
    }
  }
  uint16_t port() const { return port_; }
  // Where the next connections go, 0 for nowhere. A connection that already goes on stays until one of its ends closes.
  void lead_to(uint16_t stage_port) { to_ = stage_port; }

 private:
  struct Pass {
    net::Socket dialler, stage;
    std::thread up, down;
  };
  static sockaddr_in loopback(uint16_t port) {
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    at.sin_port = htons(port);
    return at;
  }
  static net::Socket dial(uint16_t port) {
    if (!port) return net::invalid;
    const net::Socket fd = tcp_socket();
    const sockaddr_in at = loopback(port);
    if (fd != net::invalid && connect(fd, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) == 0) return fd;
    if (fd != net::invalid) net::close(fd);
    return net::invalid;
  }
  // One direction of a connection; its end ends both.
  static void pass_on(net::Socket from, net::Socket to) {
#ifdef MSG_NOSIGNAL
    constexpr int kQuiet = MSG_NOSIGNAL;
#else
    constexpr int kQuiet = 0;  // Darwin: SO_NOSIGPIPE from net::open; Windows has no SIGPIPE
#endif
    std::vector<char> buffer(1 << 16);
    for (bool open = true; open;) {
      const auto n = recv(from, buffer.data(), int(buffer.size()), 0);
      open = n > 0;
      for (long long sent = 0; open && sent < n;) {
        const auto k = send(to, buffer.data() + sent, int(n - sent), kQuiet);
        open = k > 0;
        sent += open ? k : 0;
      }
    }
    net::interrupt(from);
    net::interrupt(to);
  }
  void accept_all() {
    while (!stopping_) {
      net::Poll p{own_, POLLIN, 0};
      if (net::poll(&p, 1, 50) <= 0) continue;
      const net::Socket dialler = net::accept(own_);
      if (dialler == net::invalid) continue;
      const net::Socket stage = dial(to_);
      if (stage == net::invalid) {
        net::close(dialler);
        continue;
      }
      for (const auto fd : {dialler, stage}) net::option(fd, IPPROTO_TCP, TCP_NODELAY, 1);
      auto& pass = passes_.emplace_back();
      pass.dialler = dialler;
      pass.stage = stage;
      pass.up = std::thread(pass_on, dialler, stage);
      pass.down = std::thread(pass_on, stage, dialler);
    }
  }

  net::Socket own_;
  uint16_t port_ = 0;
  std::atomic<uint16_t> to_{0};
  std::atomic<bool> stopping_{false};
  std::vector<Pass> passes_;  // the acceptor's own until it is joined
  std::thread acceptor_;
};

std::vector<uint32_t> prompt_of(size_t n, uint32_t seed) {
  std::vector<uint32_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = (seed * 31 + uint32_t(i) * 17) % 50;
  return p;
}

GenerateConfig gen(uint32_t max_new, std::vector<uint32_t> stop = {}) {
  GenerateConfig g;
  g.max_new = max_new;
  g.stop = std::move(stop);
  g.chunk_deadline = Ms(5000);
  g.decode_deadline = Ms(5000);
  return g;
}

// A place as offsets into its binaries, for addr2line.
std::string place_name(const std::atomic<void*> (&place)[24]) {
  std::string out;
  for (const auto& pc : place) {
    const char* const base = pc ? binary_of(pc) : nullptr;
    if (!base) break;
    char b[64];
    std::snprintf(b, sizeof(b), " %s+%zx", own_code(pc) ? "" : "lib", size_t(static_cast<char*>(pc.load()) - base));
    out += b;
  }
  return out;
}

// Waits until every failure of this test has left its last handler. Returns what is still there at `end`, or nothing.
std::string unhandled(std::chrono::steady_clock::time_point end) {
  while (true) {
    const int deciding = g_sites_in, alive = g_unhandled;
    if (!deciding && !alive) return "";
    if (std::chrono::steady_clock::now() >= end) {
      return "failures still alive: " + std::to_string(alive) + ", allocations still being decided: " +
             std::to_string(deciding) + "; the last failure was at" + place_name(g_thrown_at[(g_thrown - 1) % 64]);
    }
    std::this_thread::yield();
  }
}

// This thread's allocations never fail while a Spared lives; on exit every fault is off.
struct Spared {
  Spared() { t_spared = true; }
  ~Spared() {
    calm();
    t_spared = false;
  }
  // No allocation fails from here on, and what failed before has had its effect: a connection that a failure ends is no
  // longer up. Without the last wait a trial could take the connection that came back for the one that stays, while the
  // failure of its first PING was still on its way to the link's handler. A handler takes well under a second; one that
  // has not ended after 60 s never will. The program ends there: the pair cannot be judged, and to take it down would
  // wait for the same thread.
  static void calm() {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    g_sites_on = false;
    g_any_all = false;
    // The last that may still make a thread fail from there on.
    while (g_sites_in && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    g_fail_nth = 0;
    g_fail_on = false;
    g_fail_thread = std::thread::id{};
    if (const std::string left = unhandled(end); !left.empty()) {
      expect(false, "a trial's failures did not end within 60 s, no later test runs: " + left);
      std::printf("FAIL\n");
      std::fflush(stdout);
      std::_Exit(1);
    }
  }
};

// A chain of real StageServers and pinned loopback links around deterministic CPU stage models.
struct ChainStage {
  Standin model;
  std::unique_ptr<Link> incoming, outgoing;
  std::unique_ptr<StageServer> server;
  std::thread thread;
  ChainStage(uint32_t index, uint32_t count, Ms delay)
      : model(index, index, 3, false, delay, {}, count) {}
  ~ChainStage() {
    if (server) server->stop();
    if (thread.joinable()) thread.join();
  }
};

struct Chain {
  std::vector<std::unique_ptr<Door>> doors;  // with `restarts`: the port the previous stage dials
  std::vector<std::unique_ptr<ChainStage>> nodes;
  std::vector<OwnKey> keys;
  std::vector<uint16_t> ports;  // the port the previous stage dials: the stage's own, or its door
  uint32_t count, refuse_at;
  Ms final_delay;
  Say say;
  // `restarts`: a stage that is killed and started again comes back behind the same port (#2138).
  Chain(uint32_t count, uint32_t refuse_at = 0, Ms final_delay = {}, bool restarts = false, Say said = to_the_log)
      : doors(count), nodes(count), keys(count), ports(count), count(count), refuse_at(refuse_at),
        final_delay(final_delay), say(std::move(said)) {
    for (auto& k : keys) k = key();
    for (uint32_t n = 1; restarts && n < count; ++n) {
      doors[n] = std::make_unique<Door>();
      ports[n] = doors[n]->port();
    }
    for (uint32_t n = count; n-- > 0;) start(n);
  }
  // As the pair tool starts a stage: the next stage first, then the listener for the previous one.
  void start(uint32_t n) {
    auto& node = nodes[n] = std::make_unique<ChainStage>(n, count, n + 1 == count ? final_delay : Ms(0));
    if (n + 1 < count) {
      auto cfg = config(n, false, keys[n], keys[n+1], ports[n+1]);
      cfg.me.stages = count;
      if (final_delay.count()) cfg.max_message = cfg.window = 3 * kModel.row_bytes;
      node->outgoing = std::make_unique<Link>(cfg);
      if (!node->outgoing->wait_up(Ms(3000))) throw std::runtime_error("test stage did not connect");
    }
    if (n > 0) {
      auto cfg = config(n, true, keys[n], keys[n-1], doors[n] ? 0 : ports[n]);
      cfg.me.stages = count;
      if (final_delay.count()) cfg.max_message = cfg.window = 3 * kModel.row_bytes;
      node->incoming = std::make_unique<Link>(cfg);
      if (doors[n])
        doors[n]->lead_to(node->incoming->port());
      else
        ports[n] = node->incoming->port();
      node->server = std::make_unique<StageServer>(node->model, *node->incoming, n == refuse_at ? 0 : 1,
                                                   nullptr, node->outgoing.get(), say);
      node->thread = std::thread([server = node->server.get()] { server->run(); });
    }
  }

  // Killed, not stopped: its links go first, so no CANCEL or ERROR of its own reaches a neighbour.
  void kill(uint32_t n) {
    if (doors[n]) doors[n]->lead_to(0);
    if (nodes[n]->incoming) nodes[n]->incoming->stop();
    if (nodes[n]->outgoing) nodes[n]->outgoing->stop();
    nodes[n].reset();
  }

  Answer generate(const std::vector<uint32_t>& p, uint32_t tokens) {
    Driver d(nodes[0]->model, nodes[0]->outgoing.get());
    auto g = gen(tokens);
    g.confirm_admission = true;
    return d.generate(p, g);
  }
  bool released() const {
    const auto end = std::chrono::steady_clock::now() + Ms(1500);
    do {
      if (std::all_of(nodes.begin(), nodes.end(), [](const auto& n) { return !n || !n->model.open_count(); }))
        return true;
      std::this_thread::sleep_for(Ms(5));
    } while (std::chrono::steady_clock::now() < end);
    return false;
  }
};

void test_chain_order() {
  const auto p = prompt_of(11, 2);
  for (uint32_t count : {2u, 3u, 4u}) {
    Chain chain(count);
    Standin whole(0, count-1, 3, false, {}, {}, count);
    Driver oracle(whole, nullptr);
    const auto a = chain.generate(p, 14), b = oracle.generate(p, gen(14));
    const auto expected = standin::reference({kModel.row_bytes, count, kModel.vocab}, p, 14);
    expect(a.end == Answer::End::kMaxNew && a.tokens == expected && a.picks.size() == b.picks.size() &&
           std::equal(a.picks.begin(), a.picks.end(), b.picks.begin(),
                      [](const Pick& x, const Pick& y) { return x.digest == y.digest; }),
           std::to_string(count) + " stages: ordered prefill and decode equal the whole model");
    expect(chain.released(), "CLOSE frees every hop");
  }
}

void test_chain_refuse() {
  for (uint32_t count : {2u, 3u, 4u}) {
    for (uint32_t refused = 1; refused < count; ++refused) {
      Chain chain(count, refused);
      const auto a = chain.generate(prompt_of(5, 1), 2);
      expect(a.end == Answer::End::kFailed && a.code == Code::kOom && a.tokens.empty() &&
             a.why.find("stage " + std::to_string(refused)) != std::string::npos &&
             std::all_of(chain.nodes.begin(), chain.nodes.end(), [](const auto& n) { return n->model.rows_run() == 0; }),
             "stage " + std::to_string(refused) + " refuses before any prompt rows run");
      expect(chain.released(), "admission refusal rolls back previously opened stages");
    }
  }
  // Speculation stays off a chain: its admission is a RESUME OPEN, and only the stage with the head drafts.
  Chain chain(3);
  GenerateConfig g = gen(2);
  g.confirm_admission = true;
  g.draft = 1;
  const auto refuses = [](auto&& make) {
    try {
      make();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  expect(refuses([&] { Driver(chain.nodes[0]->model, chain.nodes[0]->outgoing.get()).generate(prompt_of(5, 1), g); }) &&
             chain.released(), "drafts with a confirmed admission are refused, nothing opened");
  Standin drafting(1, 1, 3, false, {}, [](const auto&...) {}, 3);
  expect(refuses([&] {
           StageServer(drafting, *chain.nodes[1]->incoming, 4, nullptr, chain.nodes[1]->outgoing.get());
         }), "a middle stage that drafts is refused");
}

void test_chain_loss() {
  for (uint32_t count : {2u, 3u, 4u}) {
    Chain chain(count);
    const uint32_t lost = count == 4 ? 2 : 1;
    const auto p = prompt_of(3, 5);
    chain.nodes[0]->model.before_tokens = [&] {
      if (chain.nodes[0]->model.rows_run() == p.size()) chain.nodes[lost].reset();
    };
    const auto start = std::chrono::steady_clock::now();
    const auto a = chain.generate(p, 4);
    expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost && a.tokens.size() == 1 &&
           (lost == 1 || a.why.find("stage 2") != std::string::npos) &&
           std::chrono::steady_clock::now() - start < Ms(2500),
           std::to_string(count) + " stages: active receiver loss reaches the driver before its deadline");
    expect(chain.released(), "loss frees surviving stages");
  }
}

// The middle stage of three between two bare links: stage 0 and stage 2 are this test, so every frame that crosses
// the middle is seen on both sides. Nothing else joins the ends.
void test_chain_relay() {
  const OwnKey k0 = key(), k1 = key(), k2 = key();
  auto cfg = [](uint32_t stage, bool listen, const OwnKey& own, const OwnKey& peer, uint16_t port) {
    auto c = config(stage, listen, own, peer, port);
    c.me.stages = 3;
    return c;
  };
  Link last(cfg(2, true, k2, k1, 0));
  ChainStage middle(1, 3, Ms(0));
  middle.outgoing = std::make_unique<Link>(cfg(1, false, k1, k2, last.port()));
  if (!middle.outgoing->wait_up(Ms(3000))) throw std::runtime_error("relay fixture: the middle did not connect");
  middle.incoming = std::make_unique<Link>(cfg(1, true, k1, k0, 0));
  middle.server = std::make_unique<StageServer>(middle.model, *middle.incoming, 4, nullptr, middle.outgoing.get());
  middle.thread = std::thread([&] { middle.server->run(); });
  Link first(cfg(0, false, k0, k1, middle.incoming->port()));
  if (!first.wait_up(Ms(3000)) || !last.wait_up(Ms(3000))) throw std::runtime_error("relay fixture did not connect");

  auto take = [](Link& l, Message* m, Ms wait = Ms(2000)) {
    const auto end = std::chrono::steady_clock::now() + wait;
    for (Event e; l.next(&e, std::max(Ms(0), std::chrono::duration_cast<Ms>(end - std::chrono::steady_clock::now())));)
      if (e.type == Event::Type::kMessage) {
        *m = std::move(e.msg);
        return true;
      }
    return false;
  };
  auto header = [](Kind kind, uint32_t session, uint64_t step = 0, uint32_t rows = 0, uint32_t flags = 0) {
    Header h;
    h.kind = kind;
    h.session = session;
    h.step = step;
    h.rows = rows;
    h.flags = flags;
    return h;
  };
  const auto put = [](Link& l, const Header& h, std::vector<uint8_t> payload = {}) {
    return l.send(l.epoch(), h, std::move(payload), Ms(1000)) == Code::kNone;
  };
  // A reply sent by stage 2 arrives at stage 0 unchanged but for the session number of the hop.
  auto relayed = [&](const Header& reply, const std::vector<uint8_t>& payload, uint32_t session) {
    Message m;
    return put(last, reply, payload) && take(first, &m) && m.h.kind == reply.kind && m.h.session == session &&
           m.h.step == reply.step && m.h.rows == reply.rows && m.h.flags == reply.flags && m.payload == payload;
  };
  auto open = [&](uint32_t session, Message* m) {
    const std::string json = PrefixReuse::offer({1, 2}, {}, PrefixReuse::kStride);
    return put(first, header(Kind::Open, session, 0, 0, flag::kResume), {json.begin(), json.end()}) &&
           take(last, m) && m->h.kind == Kind::Open && m->h.flags == flag::kResume &&
           m->payload == std::vector<uint8_t>(json.begin(), json.end());
  };

  Message m;
  const uint32_t up = 77;  // the hops number their sessions apart
  const bool opened = open(up, &m) && m.h.session != up;
  expect(opened, "relay: OPEN goes down under the hop's own session");
  if (!opened) return;
  const uint32_t down = m.h.session;
  expect(relayed(header(Kind::Ack, down), {}, up), "relay: the admission ACK returns 2 to 1 to 0");
  const std::vector<uint8_t> row(kModel.row_bytes);
  expect(put(first, header(Kind::Rows, up, 0, 1), row) && take(last, &m) && m.h.kind == Kind::Rows &&
         m.h.session == down && m.h.step == 0 && m.h.rows == 1 && m.h.flags == 0 && m.payload.size() == row.size(),
         "relay: ROWS go down after the middle layers");
  expect(relayed(header(Kind::Ack, down, 0), {}, up), "relay: a chunk's ACK returns 2 to 1 to 0");
  expect(put(first, header(Kind::Rows, up, 1, 1, flag::kFinal), row) && take(last, &m) &&
         m.h.session == down && m.h.step == 1 && m.h.flags == flag::kFinal, "relay: FINAL reaches the last stage");
  expect(relayed(header(Kind::Token, down, 1, 1, flag::kEos | flag::kStop), encode_picks({{42, 0.5f, 0x1234567890abcdefull}}), up),
         "relay: the terminal TOKEN, its flags and its pick return 2 to 1 to 0");
  expect(put(first, header(Kind::Close, up)) && take(last, &m) && m.h.kind == Kind::Close && m.h.session == down,
         "relay: CLOSE goes down");
  expect(put(last, header(Kind::Token, down, 1, 1), encode_picks({{1, 0.f, 0}})) && !take(first, &m, Ms(200)),
         "relay: a reply to a closed conversation stops at the middle");

  std::vector<uint8_t> error(4);
  const uint32_t code = uint32_t(Code::kContextLimit);
  std::memcpy(error.data(), &code, 4);
  for (char c : std::string("stage 2: full")) error.push_back(uint8_t(c));
  const bool reopened = open(up + 1, &m) && m.h.session != down;
  expect(reopened, "relay: the next conversation opens under a new session");
  if (!reopened) return;
  const uint32_t second = m.h.session;
  // Checked before the ACK is sent: the link keeps the order of one session's frames, not of two sessions'.
  expect(put(last, header(Kind::Token, down, 1, 1), encode_picks({{1, 0.f, 0}})) && !take(first, &m, Ms(200)),
         "relay: a late reply to the closed conversation never reaches the next one");
  expect(relayed(header(Kind::Ack, second), {}, up + 1), "relay: the next conversation is admitted after it");
  expect(relayed(header(Kind::Error, second), error, up + 1),
         "relay: the last stage's ERROR returns with its code and reason");
  expect(take(last, &m) && m.h.kind == Kind::Cancel, "relay: the failed conversation is cancelled below");
  expect(open(up + 2, &m) && put(first, header(Kind::Cancel, up + 2)), "relay: a third conversation opens");
  const uint32_t cancelled = m.h.session;
  expect(take(last, &m) && m.h.kind == Kind::Cancel && m.h.session == cancelled, "relay: CANCEL goes down");
  // CLOSE only goes down: from below it fails the link's own check, as ROWS do, and ends the connection.
  uint32_t refused = 0;
  expect(open(up + 3, &m) && put(last, header(Kind::Close, m.h.session)) && take(first, &m) &&
         m.h.kind == Kind::Error && m.h.session == up + 3 && m.payload.size() >= 4 &&
         (std::memcpy(&refused, m.payload.data(), 4), Code(refused) == Code::kPeerLost),
         "relay: a frame from below that is no reply ends the connection, not relayed");
  const auto end = std::chrono::steady_clock::now() + Ms(1500);
  while (middle.model.open_count() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(Ms(5));
  expect(middle.model.open_count() == 0, "relay: the middle stage holds nothing afterwards");
}

// The middle of three stages is lost in the prompt and in the answer: both ends free the conversation, an answer
// meanwhile fails at once, and the stage that comes back behind its port serves the next one.
void test_chain_restart() {
  Chain chain(3, 0, {}, true);
  const auto prompt = prompt_of(7, 5);
  const auto expected = standin::reference({kModel.row_bytes, 3, kModel.vocab}, prompt, 12);
  const auto answers = [&](const std::string& what) {
    const auto a = chain.generate(prompt, 12);
    expect(a.end == Answer::End::kMaxNew && a.tokens == expected, what + (a.why.empty() ? "" : " (" + a.why + ")"));
  };
  answers("restart: the chain answers before the loss");
  const Link* const upper = chain.nodes[0]->outgoing.get();
  for (const bool decoding : {false, true}) {
    const std::string when = decoding ? "restart, decode: " : "restart, prefill: ";
    const uint16_t had = chain.nodes[1]->incoming->port();
    const uint64_t at = chain.nodes[0]->model.rows_run() + (decoding ? prompt.size() + 2 : 3);
    chain.nodes[0]->model.before_tokens = [&] {
      if (chain.nodes[1] && chain.nodes[0]->model.rows_run() >= at) chain.kill(1);
    };
    const auto start = std::chrono::steady_clock::now();
    const auto lost = chain.generate(prompt, 12);
    expect(lost.end == Answer::End::kFailed && lost.code == Code::kPeerLost && !chain.nodes[1] &&
           lost.tokens.size() == (decoding ? 3u : 0u) && std::chrono::steady_clock::now() - start < Ms(2500),
           when + "the loss ends the answer before its deadline (" + std::to_string(lost.tokens.size()) + " tokens, " +
               code_name(lost.code) + ")");
    expect(chain.released(), when + "stages 0 and 2 free the conversation while the middle is away");
    const auto down = std::chrono::steady_clock::now();
    const auto away = chain.generate(prompt, 12);
    expect(away.end == Answer::End::kFailed && away.code == Code::kPeerLost && away.tokens.empty() &&
           std::chrono::steady_clock::now() - down < Ms(500), when + "an answer meanwhile fails at once");
    chain.nodes[0]->model.before_tokens = {};
    // Another program takes the port the middle stage had, and tries the one stage 0 dials (#2138).
    Squatter took(had), named(chain.ports[1]);
    expect(!named.bound(), when + "nobody else can take the port stage 0 dials while the middle is away");
    chain.start(1);
    // The returned stage's own end first: stage 0 may have redialled the old listener as it went away.
    expect(chain.nodes[1]->incoming->wait_up(Ms(3000)) && chain.nodes[0]->outgoing->wait_up(Ms(3000)) &&
           chain.nodes[0]->outgoing.get() == upper,
           when + "stage 0's link comes back by itself");
    answers(when + "the next answer equals the reference");
    expect(chain.released(), when + "every stage is free again");
  }
}

void test_chain_backpressure() {
  // Three chunks fill the one-chunk window behind a slow final stage.
  const auto prompt = prompt_of(9, 2);
  Chain chain(4, 0, Ms(1250));
  const auto answer = chain.generate(prompt, 1);
  const auto expected = standin::reference({kModel.row_bytes, 4, kModel.vocab}, prompt, 1);
  expect(answer.end == Answer::End::kMaxNew && answer.tokens == expected,
         "four stages: a blocked prefill hop waits for credit and returns the reference token");
  expect(chain.released(), "slow prefill releases all stages");
}

// Made-up readings of a Windows box. Each refusing case breaks one limit only, so its reason names that limit.
void test_dedicated_admission() {
  // The 100 MiB that others are measured to use come off the free memory. The reserve holds the desktop's share.
  const long total = 98304;
  const size_t plan = size_t(total - 100 - 12288) << 20;
  const StageMemory box{10240, total - 100, total - 100 - 12288 + 10240, true, total, 1 << 20};
  expect(box.refusal(plan).empty(), "windows box: a plan at every limit loads");
  const auto refused = [](StageMemory m, size_t planned, const std::string& reason, const std::string& what) {
    const std::string why = m.refusal(planned);
    expect(why.rfind(reason, 0) == 0, "windows box: " + what + " refuses: " + why);
  };
  const auto with = [&](long StageMemory::*field, long mb) {
    StageMemory m = box;
    m.*field = mb;
    return m;
  };

  refused(with(&StageMemory::host_mb, 10239), plan, "host memory: 10239 MiB", "host memory one MiB under 10 GiB");
  refused(with(&StageMemory::commit_mb, box.commit_mb - 1), plan, "system commit: ", "commit one MiB under 10 GiB");
  refused(with(&StageMemory::dedicated_mb, total - 101), plan, "dedicated GPU memory: the stage plans",
          "dedicated memory one MiB under the 12 GiB reserve");
  StageMemory roomy = box;
  roomy.commit_mb = 1 << 20;
  refused(roomy, plan + 1, "dedicated GPU memory: the stage plans", "a plan one byte into the reserve");
  expect(roomy.refusal(plan + 1).find("short by 1 MiB") != std::string::npos, "windows box: the refusal says the shortfall");

  // A box set to 96 GiB may report up to 256 MiB less. The reserve is still taken from what it reports.
  const size_t small = size_t(1) << 30;
  expect(StageMemory{20480, 98048, 40960, true, 98048, 40960}.refusal(small).empty(),
         "windows box: 256 MiB below 96 GiB loads");
  StageMemory lowest = roomy;
  lowest.dedicated_mb = lowest.dedicated_total_mb = 98048;
  const size_t lowest_plan = size_t(98048 - 12288) << 20;
  expect(lowest.refusal(lowest_plan).empty(), "windows box: the lowest reading keeps the exact 12 GiB reserve");
  refused(lowest, lowest_plan + 1, "dedicated GPU memory: the stage plans",
          "one byte into the reserve at the lowest reading");
  // A smaller carve-out refuses whatever the plan, and names the setting.
  const StageMemory below{20480, 98047, 40960, true, 98047, 40960};
  refused(below, small, "dedicated GPU memory: the adapter has 98047 MiB", "257 MiB below 96 GiB");
  expect(below.refusal(small).find("Set the dedicated GPU memory to 96 GiB") != std::string::npos,
         "windows box: the refusal names the 96 GiB setting");
  refused({20480, 65360, 40960, true, 65360, 40960}, small,
          "dedicated GPU memory: the adapter has 65360 MiB", "a 64 GiB carve-out");
  StageMemory larger = roomy;
  larger.dedicated_mb += 1024;
  larger.dedicated_total_mb += 1024;
  expect(larger.refusal(plan + (size_t(1024) << 20)).empty(), "use measured capacity above the floor");
  refused(with(&StageMemory::process_commit_mb, box.commit_mb - 1), plan, "process commit: ", "a process cap");

  refused(with(&StageMemory::host_mb, -1), plan, "available host memory: not known", "an unreadable host counter");
  refused(with(&StageMemory::commit_mb, -1), plan, "available system commit: not known", "an unreadable commit counter");
  refused(with(&StageMemory::process_commit_mb, -1), plan, "available process commit: not known",
          "an unreadable process commit counter");
  for (auto field : {&StageMemory::dedicated_mb, &StageMemory::dedicated_total_mb})
    refused(with(field, -1), plan, "the GPU's dedicated memory and its use: not known", "an unreadable dedicated counter");
  refused(roomy, ~size_t(0), "dedicated GPU memory: the stage plans", "a plan in size_t's last MiB");

  expect(with(&StageMemory::commit_mb, 100).available_mb() == 100 && with(&StageMemory::host_mb, -1).available_mb() == -1,
         "windows box: the watchdog reads the scarcest of the three");
  expect(StageMemory{10240 + 64}.refusal(size_t(64) << 20).empty() &&
             StageMemory{10240 + 63}.refusal(size_t(64) << 20) == refuse_load(10240 + 63, size_t(64) << 20),
         "elsewhere host memory alone decides, with the same words");
}

// One process with both stages: the reference's tokens, whatever the chunking.
void test_single() {
  for (uint32_t chunk : {1u, 3u, 64u}) {
    Standin whole(0, 1, chunk);
    Driver d(whole, nullptr);
    for (size_t n : {1, 7, 10}) {
      const auto p = prompt_of(n, uint32_t(n));
      const Answer a = d.generate(p, gen(40));
      expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, p, 40) && a.picks.size() == 40,
             "single process, chunk " + std::to_string(chunk) + ", prompt " + std::to_string(n) + ": the reference");
      expect(whole.open_count() == 0, "single process: the conversation's state is freed");
    }
  }
}

// Two stages over the link equal one process, token and digest; a stop token ends the answer and is kept.
void test_pair() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 3);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "pair: the link comes up");
  Standin st0(0, 0, 3), whole(0, 1, 3);
  Driver pair(st0, &l0), one(whole, nullptr);
  for (size_t n : {1, 3, 10}) {
    const auto p = prompt_of(n, uint32_t(n) + 5);
    const Answer a = pair.generate(p, gen(30)), b = one.generate(p, gen(30));
    bool digests = a.picks.size() == b.picks.size();
    for (size_t i = 0; digests && i < a.picks.size(); ++i) digests = a.picks[i].digest == b.picks[i].digest;
    expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, p, 30) && digests,
           "pair, prompt " + std::to_string(n) + " (" + std::to_string((n + 2) / 3) +
               " chunks): the reference's tokens and the single process's digests");
  }
  const auto p = prompt_of(9, 2);
  const auto ref = standin::reference(kModel, p, 30);
  const uint32_t stop = ref[6];
  const size_t first = size_t(std::find(ref.begin(), ref.end(), stop) - ref.begin());
  const Answer a = pair.generate(p, gen(30, {49 == stop ? 48u : 49u, stop}));
  expect(a.end == Answer::End::kStop && a.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + first + 1),
         "pair: the first stop token ends the answer and is kept (" + std::to_string(a.tokens.size()) + " tokens)");
  const Answer m = pair.generate(prompt_of(4, 1), gen(1));
  expect(m.end == Answer::End::kMaxNew && m.tokens.size() == 1, "pair: max_new 1 is the prompt's pick only");
  // Stage 1 frees on the CLOSE frame, which may still be on its way.
  for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
  expect(st0.open_count() == 0 && s1.model.open_count() == 0, "pair: both stages free a finished conversation");
}

// The forced-prefix probe: forced tokens replace the picks as decode steps, their picks are still recorded, and the
// step after them is the model's choice after prompt + prefix; pair and single process agree bit for bit.
void test_forced() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 3);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "forced: the link comes up");
  Standin st0(0, 0, 3), whole(0, 1, 3);
  Driver pair(st0, &l0), one(whole, nullptr);
  const auto p = prompt_of(7, 3);
  const Answer free = one.generate(p, gen(20));
  auto same_picks = [](const std::vector<Pick>& a, const std::vector<Pick>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
      if (a[i].token != b[i].token || a[i].gap != b[i].gap || a[i].digest != b[i].digest) return false;
    return true;
  };
  for (Driver* d : {&one, &pair}) {
    const std::string who = d == &one ? "single process" : "pair";
    GenerateConfig g = gen(13);
    g.forced.assign(free.tokens.begin(), free.tokens.begin() + 12);
    const Answer own = d->generate(p, g);
    expect(own.end == Answer::End::kMaxNew && own.tokens == std::vector<uint32_t>(free.tokens.begin(), free.tokens.begin() + 13) &&
               same_picks(own.picks, free.picks, 13),
           "forced, " + who + ": its own free run's prefix gives the free run's tokens, gaps and digests");
    // Another token at position 3: every later pick is the model's choice after prompt + the forced tokens before it.
    GenerateConfig h = gen(6);
    h.forced.assign(free.tokens.begin(), free.tokens.begin() + 5);
    h.forced[3] = (h.forced[3] + 1) % 50;
    h.stop = {h.forced[1], h.forced[4]};  // a stop id among the forced tokens does not end the answer
    const Answer alt = d->generate(p, h);
    bool picks = alt.picks.size() == 6;
    for (size_t i = 0; picks && i < 6; ++i) {
      std::vector<uint32_t> hist = p;
      hist.insert(hist.end(), h.forced.begin(), h.forced.begin() + i);
      picks = alt.picks[i].token == standin::reference(kModel, hist, 1)[0];
    }
    expect(alt.tokens.size() == 6 && std::equal(h.forced.begin(), h.forced.end(), alt.tokens.begin()) &&
               alt.tokens[5] == alt.picks[5].token && picks,
           "forced, " + who + ": an altered prefix runs to its end and each pick is the reference's after it");
    if (d == &pair) {
      const Answer alone = one.generate(p, h);
      expect(same_picks(alt.picks, alone.picks, 6), "forced: the pair's picks equal the single process's bit for bit");
    }
    // An empty prefix (an item that diverges at the answer's first token) is one free step: the free run's first pick.
    GenerateConfig e = gen(1);
    e.forced.clear();
    const Answer first = d->generate(p, e);
    expect(first.end != Answer::End::kFailed && first.tokens == std::vector<uint32_t>{free.tokens[0]} &&
               first.picks.size() == 1 && same_picks(first.picks, free.picks, 1),
           "forced, " + who + ": an empty prefix gives the free run's first pick, its gap and digest");
  }
}

// --force's file: the jobs it names, each with its prefix and max_new = prefix + 1 (an empty prefix: one free step);
// a bad line is refused; a probe line carries "forced" and "picks" whatever its prefix length, a free run's neither.
void test_forced_jobs() {
  const std::vector<PairJob> jobs = {{"p1", "low", {1, 2}, 2048, "", {}}, {"p1", "high", {1, 3}, 4096, "", {}},
                                     {"p2", "low", {4}, 2048, "", {}}};
  std::istringstream f("{\"prompt_id\": \"p2\", \"effort\": \"low\", \"prefix\": [9, 8, 7]}\n\n"
                       "{\"prompt_id\": \"p1\", \"effort\": \"high\", \"prefix\": [5]}\n"
                       "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": []}\n");
  const auto got = forced_jobs(jobs, f);
  expect(got.size() == 3 && got[1].id == "p1" && got[1].effort == "high" && got[1].forced == std::vector<uint32_t>{5} &&
             got[1].max_new == 2 && got[1].tokens == jobs[1].tokens && got[2].id == "p2" &&
             got[2].forced == std::vector<uint32_t>{9, 8, 7} && got[2].max_new == 4,
         "forced jobs: the named jobs in prompt order, each with its prefix and max_new = prefix + 1");
  expect(got.size() == 3 && got[0].id == "p1" && got[0].effort == "low" && got[0].forced &&
             got[0].forced->empty() && got[0].max_new == 1 && got[0].tokens == jobs[0].tokens,
         "forced jobs: an empty prefix is kept as one free step (max_new 1)");
  if (got.size() == 3) {
    nlohmann::ordered_json at0, free_line;
    add_probe_fields(at0, got[0], {42});
    add_probe_fields(free_line, jobs[0], {42});
    expect(at0.contains("forced") && at0["forced"] == 0 && at0["picks"] == nlohmann::ordered_json::array({42}),
           "forced jobs: an empty prefix's line carries forced 0 and its one pick");
    expect(!free_line.contains("forced") && !free_line.contains("picks"), "forced jobs: a free run's line has neither");
  }
  for (const char* bad : {"{\"prompt_id\": \"p3\", \"effort\": \"low\", \"prefix\": [1]}",
                          "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": [1]}\n"
                          "{\"prompt_id\": \"p1\", \"effort\": \"low\", \"prefix\": [2]}"}) {
    std::istringstream b(bad);
    bool refused = false;
    try {
      forced_jobs(jobs, b);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    expect(refused, std::string("forced jobs: refused: ") + bad);
  }
}

// A bounded wait on a public observation. Model and cleanup barriers below hold until the test releases them.
template <class Predicate>
bool observed(Predicate ready, Ms timeout = Ms(3000)) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (!ready()) {
    if (std::chrono::steady_clock::now() >= until) return false;
    std::this_thread::sleep_for(Ms(5));
  }
  return true;
}

// The middle stage loses the last one in an answer while no thread but this one can allocate: it ends the conversation
// as with memory, and the chain serves again once memory is back.
void test_chain_loss_oom() {
  Spared spared;
  Chain chain(3);
  auto& middle = *chain.nodes[1];
  const auto prompt = prompt_of(4, 5);
  const auto expected = standin::reference({kModel.row_bytes, 3, kModel.vocab}, prompt, 6);
  const uint64_t releases = middle.outgoing->stats().releases;
  bool ended = false;
  chain.nodes[0]->model.before_tokens = [&] {
    if (g_any_all || chain.nodes[0]->model.rows_run() < prompt.size() + 1) return;
    g_any_fired = 0;
    g_any_all = true;
    middle.outgoing->abort_epoch(middle.outgoing->epoch());
    ended = observed([&] { return middle.outgoing->stats().releases == releases + 1 && !middle.model.open_count(); });
  };
  const auto lost = chain.generate(prompt, 6);
  expect(ended && g_any_fired > 0, "loss without memory: the middle stage frees the conversation (" +
                                       std::to_string(g_any_fired) + " allocations failed)");
  expect(lost.end == Answer::End::kFailed && !lost.tokens.empty() && lost.tokens.size() < 6,
         "loss without memory: the answer fails and keeps its tokens");
  chain.nodes[0]->model.before_tokens = {};
  Spared::calm();
  expect(chain.released(), "loss without memory: every stage is free");
  expect(observed([&] { return middle.outgoing->epoch() && chain.nodes[0]->outgoing->epoch(); }),
         "loss without memory: both links come back");
  const auto again = chain.generate(prompt, 6);
  expect(again.end == Answer::End::kMaxNew && again.tokens == expected,
         "loss without memory: the next answer equals the reference" + (again.why.empty() ? "" : " (" + again.why + ")"));
}

// A middle stage resumes nothing: an offer that names points is refused as unsupported before its slot check and before
// its model opens anything, with a place free and with none.
void test_chain_points() {
  for (const bool occupied : {false, true}) {
    Chain chain(3);
    Link& link = *chain.nodes[0]->outgoing;
    ChainStage& middle = *chain.nodes[1];
    const auto offer = [&](const std::vector<uint32_t>& points, Message* m) {
      const std::string json = PrefixReuse::offer(prompt_of(6, 7), points, 2);
      Header h;
      h.kind = Kind::Open;
      h.flags = flag::kResume;
      h.step = points.empty() ? 0 : points[0];
      uint32_t id = 0;
      if (link.open(link.epoch(), h, {json.begin(), json.end()}, &id) != Code::kNone) return false;
      for (Event e; link.next(&e, Ms(2000));) {
        if (e.type != Event::Type::kMessage || e.msg.h.session != id) continue;
        *m = std::move(e.msg);
        return true;
      }
      return false;
    };
    Message sibling, refused;
    const bool held = !occupied || (offer({}, &sibling) && sibling.h.kind == Kind::Ack);
    const bool got = offer({4, 2}, &refused) && refused.h.kind == Kind::Error;
    uint32_t code = 0;
    if (got && refused.payload.size() >= 4) std::memcpy(&code, refused.payload.data(), 4);
    if (occupied) {
      Header close;
      close.kind = Kind::Close;
      close.session = sibling.h.session;
      link.send(link.epoch(), close, {}, Ms(1000));
    }
    const bool freed = chain.released();
    middle.server->stop();
    middle.thread.join();
    expect(held && got && Code(code) == Code::kUnsupported && freed && middle.model.opened.size() == size_t(occupied),
           std::string("points on a middle stage, its place ") + (occupied ? "taken" : "free") + ": " +
               ragon::link::code_name(Code(code)) + ", " +
               std::to_string(middle.model.opened.size() - size_t(occupied)) + " sessions opened for it");
  }
}

// An OPEN that finds the next stage gone ends with peer_lost, and the middle stage opens nothing for it.
void test_chain_disconnected() {
  Chain chain(3);
  ChainStage& middle = *chain.nodes[1];
  chain.kill(2);
  expect(observed([&] { return !middle.outgoing->epoch(); }), "no next stage: the middle stage sees the loss");
  const Answer a = chain.generate(prompt_of(5, 1), 2);
  const bool freed = chain.released();
  middle.server->stop();
  middle.thread.join();
  expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost && freed && middle.model.opened.empty(),
         "no next stage: peer_lost with " + std::to_string(middle.model.opened.size()) + " sessions opened (" + a.why + ")");
}

// A middle stage whose constructor runs out of memory at any place leaves both links with the registrations they had.
// Neither link ever has a peer, so no connection ends and nothing calls an owner: a registration left behind is seen in
// the list, never through a call into the dead server.
void test_server_attach_oom() {
  struct Earlier final : EpochOwner {
    void release_epoch(uint32_t) override {}
  } above, below;
  const OwnKey own = key(), peer = key();
  int threw = 0;
  bool built = false;
  for (int n = 1; !built && n < 20; ++n) {
    Link incoming(config(1, true, own, peer, 0)), outgoing(config(1, true, own, peer, 0));
    incoming.attach(above);
    outgoing.attach(below);
    const auto &up = incoming.*link_owners(), &down = outgoing.*link_owners();
    const std::vector<EpochOwner*> up0 = up, down0 = down;
    Standin model(1, 1, 3, false, {}, {}, 3);
    std::optional<StageServer> server;
    g_fail_fired = 0;
    g_fail_nth = n;
    g_fail_thread = std::this_thread::get_id();
    try {
      server.emplace(model, incoming, 1, nullptr, &outgoing);
    } catch (const std::bad_alloc&) {
    }
    Spared::calm();
    built = server.has_value();
    threw += !built;
    const bool both = !built || (up.size() == 2 && down.size() == 2);
    server.reset();
    expect(both && up == up0 && down == down0,
           "a middle stage " + std::string(built ? "that ended" : "that failed at allocation " + std::to_string(n)) +
               ": registrations left above " + std::to_string(up.size() - 1) + ", below " + std::to_string(down.size() - 1));
  }
  expect(built && threw >= 3, "a middle stage's constructor: " + std::to_string(threw) + " allocations, each failed once");
}

// A middle stage sleeps until either of its links has an event. What that takes, piece by piece and without a clock:
// both links and the server hold one signal, and the idle server waits on it; a link leaves a notification for each of
// its three events by the time the event can be read; a notification left before the wait ends it, and one that comes
// during the wait does too. A missed one leaves this test waiting for good.
// The last stage's limit is for its start: one without a stage before it ends, one that had it stays when that is lost.
void test_stage_wait() {
  const OwnKey k0 = key(), k1 = key();
  Link l1(config(1, true, k1, k0, 0));
  Standin model(1, 1, 3);
  StageServer server(model, l1, 4);
  expect(!server.run(Ms(0)), "stage wait: a stage that nobody dials ends");
  auto l0 = std::make_unique<Link>(config(0, false, k0, k1, l1.port()));
  expect(l0->wait_up(Ms(3000)) && l1.wait_up(Ms(3000)), "stage wait: connected");
  auto end = std::async(std::launch::async, [&] { return server.run(Ms(0)); });
  const auto stays = [&] { return end.wait_for(Ms(500)) == std::future_status::timeout; };
  expect(stays(), "stage wait: a connected stage stays, whatever its limit");
  l0.reset();
  expect(l1.stats().connections == 1 && observed([&] { return l1.epoch() == 0; }), "stage wait: the connection is lost");
  expect(stays(), "stage wait: a stage that lost the one before it stays");
  server.stop();
  expect(end.get(), "stage wait: a stage told to end did not give up");
}

// An idle stage whose limit has passed needs no memory: one refused allocation on its thread does not end it. The link
// has measured a round trip first, so a copy of its statistics would allocate.
void test_stage_wait_oom() {
  const OwnKey k0 = key(), k1 = key();
  Link l1(config(1, true, k1, k0, 0)), l0(config(0, false, k0, k1, l1.port()));
  Standin model(1, 1, 3);
  StageServer server(model, l1, 4);
  expect(l1.wait_up(Ms(3000)) && observed([&] { return !l1.stats().ping_rtt_ms.empty(); }),
         "stage wait without memory: connected, a round trip measured");
  auto end = std::async(std::launch::async, [&] {
    g_fail_fired = 0;
    g_fail_nth = 1;
    g_fail_thread = std::this_thread::get_id();
    try {
      return std::string(server.run(Ms(0)) ? "told to end" : "gave up");
    } catch (const std::bad_alloc&) {
      return std::string("ended by std::bad_alloc");
    }
  });
  const bool stays = end.wait_for(Ms(1000)) == std::future_status::timeout;
  const int refused = g_fail_fired;
  Spared::calm();
  server.stop();
  const std::string how = end.get();
  expect(stays && how == "told to end", "stage wait without memory: the connected stage stays (" + how + ", " +
                                            std::to_string(refused) + " allocations refused)");
}

// OutageWait::gave_up as in pair.cpp, over a link that does `meanwhile` between the end of a wait in vain and whatever
// its caller does next.
namespace outage {
namespace link {
using ragon::link::Ms;
struct Link {
  uint64_t connections = 1;
  bool up = false;
  int waits = 0;
  std::function<void()> meanwhile;
  uint32_t epoch() const { return up; }
  ragon::link::LinkStats stats() const {
    ragon::link::LinkStats s;
    s.connections = connections;
    return s;
  }
  bool wait_up(Ms wait, uint64_t* seen = nullptr) {
    const bool was_up = up, other = seen && std::exchange(*seen, connections) != connections;
    if (was_up || other || wait == Ms(0)) return was_up;
    ++waits;
    if (meanwhile) std::exchange(meanwhile, {})();
    return false;
  }
};
}  // namespace link
struct OutageWait {
  bool gave_up();
  link::Link& link_;
  const link::Ms most_;
  std::mutex mu_;
  std::optional<uint64_t> given_up_;
};
#include "outage_wait.hpp"
}  // namespace outage

void test_outage_wait() {
  {
    outage::link::Link link;
    outage::OutageWait wait{link, Ms(1000), {}, {}};
    link.meanwhile = [&] { link.connections = 2, link.up = true; };
    expect(wait.gave_up() && link.waits == 1, "outage: the first wait is in vain");
    link.up = false;
    expect(wait.gave_up() && link.waits == 2, "outage: the connection adopted as it ended has an outage of its own");
    expect(!wait.gave_up() && link.waits == 2, "outage: each is waited for once");
  }
  // A connection that comes and goes before the waiting thread runs: its outage has the whole time again.
  Link link(config(1, true, key(), key(), 0));
  std::mutex& mu = link.*Private<std::mutex Link::*>::get();
  const Ms most(1500);
  ragon::advisor::OutageWait wait(link, most);
  auto end = std::async(std::launch::async, [&] { return wait.gave_up(); });
  expect(observed([&] {
           std::lock_guard lock(mu);
           return link.*Private<uint32_t Link::*>::get() == 1;
         }), "outage: a question waits");
  std::this_thread::sleep_for(Ms(500));
  const auto lost = std::chrono::steady_clock::now();
  {
    std::lock_guard lock(mu);
    ++(link.*link_connections());
  }
  (link.*Private<std::condition_variable Link::*>::get()).notify_all();
  expect(end.get() && std::chrono::steady_clock::now() - lost >= most, "outage: a connection lost during the wait starts it again");
}

void test_chain_wake() {
  const auto pending = [](EventSignal& s, bool take) {
    std::lock_guard lock(s.*Private<std::mutex EventSignal::*>::get());
    bool& left = s.*Private<bool EventSignal::*>::get();
    return take ? std::exchange(left, false) : left;
  };
  // Whether a notification was left, taking it.
  const auto notified = [&](EventSignal& s) { return pending(s, true); };
  const auto link_signal = Private<std::shared_ptr<EventSignal> Link::*>::get();
  {
    const OwnKey own = key(), peer = key();
    Link incoming(config(1, true, own, peer, 0)), outgoing(config(1, true, own, peer, 0));
    Standin model(1, 1, 3, false, {}, {}, 3);
    StageServer server(model, incoming, 4, nullptr, &outgoing);
    const auto& waits_on = server.*Private<std::shared_ptr<EventSignal> StageServer::*>::get();
    expect(waits_on && incoming.*link_signal == waits_on, "wake: the link above notifies the middle stage's signal");
    expect(waits_on && outgoing.*link_signal == waits_on, "wake: the link below notifies the middle stage's signal");
    if (!waits_on) return;
    waits_on->notify();
    std::thread relay([&] { server.run(); });
    // Only a wait on the signal takes the notification.
    expect(observed([&] { return !pending(*waits_on, false); }), "wake: the idle middle stage waits on its signal");
    server.stop();
    relay.join();
  }
  const OwnKey k0 = key(), k1 = key();
  const auto signal = std::make_shared<EventSignal>();
  Link l1(config(1, true, k1, k0, 0));
  l1.notify_on_event(signal);
  Event e;
  const auto next_is = [&](Event::Type type) { return l1.next(&e, Ms(3000)) && e.type == type; };
  {
    Link l0(config(0, false, k0, k1, l1.port()));
    expect(next_is(Event::Type::kUp) && notified(*signal), "wake: a connection notifies");
    Header open;
    open.kind = Kind::Open;
    open.session = 1;
    expect(l0.wait_up(Ms(3000)) && l0.send(l0.epoch(), open, {}, Ms(1000)) == Code::kNone &&
               next_is(Event::Type::kMessage) && notified(*signal), "wake: a message notifies");
  }
  expect(next_is(Event::Type::kDown) && notified(*signal), "wake: a lost connection notifies");

  EventSignal s;
  s.notify();
  s.wait(std::chrono::hours(1));
  expect(!notified(s), "wake: a notification left before the wait ends it, once");
  for (int i = 0; i < 200; ++i) {  // the waiter is asleep in most rounds; each must end
    std::promise<void> entered;
    std::thread waiter([&] {
      entered.set_value();
      s.wait(std::chrono::hours(1));
    });
    entered.get_future().wait();
    s.notify();
    waiter.join();
  }
  expect(!notified(s), "wake: a notification during the wait ends it");
}

// A peer that says nothing after it connected is dropped when the handshake's time is over: a stage that
// listens then takes the next connection, one that dials tries again. stop() does not wait for that time. The silent
// ends close before the Links do, so a Link that waits for them for good fails here and does not hang.
void test_silent_peer() {
  using Time = std::chrono::steady_clock;
  const Ms allowed(500), bound(5000);
  const OwnKey k0 = key(), k1 = key();
  // Reads what the Link sends, answers nothing, and says whether the Link closed the connection.
  const auto closed = [&](net::Socket fd) {
    char bytes[4096];
    const auto until = Time::now() + bound;
    while (Time::now() < until) {
      net::Poll p{fd, POLLIN, 0};
      if (net::poll(&p, 1, 50) > 0 && recv(fd, bytes, sizeof(bytes), 0) <= 0) return true;
    }
    return false;
  };
  const auto port_of = [](net::Socket fd) {
    sockaddr_in at{};
    net::Length len = sizeof(at);
    getsockname(fd, reinterpret_cast<sockaddr*>(&at), &len);
    return ntohs(at.sin_port);
  };
  const auto caller = [&](net::Socket listener) {
    net::Poll p{listener, POLLIN, 0};
    return net::poll(&p, 1, int(bound.count())) > 0 ? net::accept(listener) : net::invalid;
  };
  const auto call = [](uint16_t port) {
    const auto fd = tcp_socket();
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    to.sin_port = htons(port);
    expect(connect(fd, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) == 0, "silent peer: connected");
    return fd;
  };
  // Not before the time either: a connection refused at once would prove nothing about the timeout.
  const auto in_time = [&](Time::time_point start) { return Time::now() - start >= allowed / 2; };
  {
    auto c = config(1, true, k1, k0, 0);
    c.handshake_timeout = allowed;
    Link listens(c);
    const auto start = Time::now();
    const auto silent = call(listens.port());
    expect(closed(silent) && in_time(start), "silent peer: the listening stage drops it after the handshake's time");
    expect(observed([&] { return !listens.stats().last_failure.empty(); }), "silent peer: the listening stage names it");
    const auto second = call(listens.port());
    {
      Link next(config(0, false, k0, k1, listens.port()));
      expect(next.wait_up(bound), "silent peer: the stage behind it in the queue comes up");
      net::close(silent);
      net::close(second);
    }
  }
  {
    auto peer = std::make_unique<Squatter>(0);
    auto c = config(0, false, k0, k1, port_of(peer->fd));
    c.handshake_timeout = allowed;
    const auto start = Time::now();
    Link dials(c);
    const auto silent = caller(peer->fd);
    expect(silent != net::invalid && closed(silent) && in_time(start),
           "silent peer: the dialling stage drops it after the handshake's time");
    expect(observed([&] { return !dials.stats().last_failure.empty(); }), "silent peer: the dialling stage names it");
    const auto again = caller(peer->fd);
    expect(again != net::invalid, "silent peer: the dialling stage tries again");
    for (const auto fd : {silent, again}) if (fd != net::invalid) net::close(fd);
    peer.reset();
  }
  {
    auto peer = std::make_unique<Squatter>(0);
    auto c = config(0, false, k0, k1, port_of(peer->fd));
    c.handshake_timeout = Ms(600000);
    Link dials(c);
    const auto silent = caller(peer->fd);
    char first;
    expect(silent != net::invalid && recv(silent, &first, 1, 0) == 1, "silent peer: inside a handshake");
    auto stopped = std::async(std::launch::async, [&] { dials.stop(); });
    expect(stopped.wait_for(bound) == std::future_status::ready, "silent peer: stop() cuts the handshake");
    if (silent != net::invalid) net::close(silent);
    peer.reset();
    stopped.get();
  }
}

// The port of a stage on localhost, in use on any one address localhost has here: the stage does not start and names
// that address. The system's own name and sockets, so that Windows, with its own errors for this, runs it too.
void test_listen_in_use() {
  const OwnKey k0 = key(), k1 = key();
  const auto stage = [&](uint16_t port, std::string* why) -> std::unique_ptr<Link> {
    auto c = config(1, true, k1, k0, port);
    c.host = "localhost";
    c.handshake_timeout = Ms(1000);
    try {
      return std::make_unique<Link>(c);
    } catch (const std::exception& e) {
      *why = e.what();
      return nullptr;
    }
  };
  // Another program's hold on one address, or on every address of its family; as exclusive as a stage's own.
  // `restarts`: it takes the port also where only connections that ended still linger on it, as a stage does.
  const auto hold = [](const sockaddr_storage& of, bool every, uint16_t port, bool restarts = false) {
    sockaddr_storage at = of;
    auto& v4 = reinterpret_cast<sockaddr_in&>(at);
    auto& v6 = reinterpret_cast<sockaddr_in6&>(at);
    const bool six = at.ss_family == AF_INET6;
    (six ? v6.sin6_port : v4.sin_port) = htons(port);
    if (every && six) v6.sin6_addr = in6addr_any;
    if (every && !six) v4.sin_addr.s_addr = htonl(INADDR_ANY);
    auto fd = net::open(at.ss_family, SOCK_STREAM, 0);
#ifdef _WIN32
    net::option(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
    (void)restarts;
#else
    if (restarts) net::option(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
    if (six) net::option(fd, IPPROTO_IPV6, IPV6_V6ONLY, 1);
    if (bind(fd, reinterpret_cast<sockaddr*>(&at), six ? sizeof(v6) : sizeof(v4)) == 0) return fd;
    net::close(fd);
    return net::invalid;
  };
  const auto port_of = [](net::Socket fd) {
    sockaddr_storage at{};
    net::Length len = sizeof(at);
    getsockname(fd, reinterpret_cast<sockaddr*>(&at), &len);
    return ntohs(at.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6&>(at).sin6_port
                                          : reinterpret_cast<sockaddr_in&>(at).sin_port);
  };
  net::start();
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  expect(getaddrinfo("localhost", "0", &hints, &res) == 0, "listen in use: localhost has an address");
  std::vector<std::pair<std::string, sockaddr_storage>> addresses;
  for (const addrinfo* a = res; a; a = a->ai_next) {
    char text[NI_MAXHOST] = "";
    getnameinfo(a->ai_addr, static_cast<net::Length>(a->ai_addrlen), text, sizeof(text), nullptr, 0, NI_NUMERICHOST);
    sockaddr_storage at{};
    std::memcpy(&at, a->ai_addr, a->ai_addrlen);
    const auto fd = hold(at, false, 0);  // an address of the hosts file that this machine does not have
    if (fd == net::invalid) continue;
    net::close(fd);
    addresses.emplace_back(text, at);
  }
  if (res) freeaddrinfo(res);
  // A port this test lets go may be given to another program, and a stage then rightly refuses it. Such a round begins
  // again on another port, at most kRounds times. Where a stage refuses a port nobody has, the fault is the stage's.
  constexpr int kRounds = 10;
  const auto taken = [&](uint16_t port, const std::string& but = "") {
    return std::any_of(addresses.begin(), addresses.end(), [&](const auto& address) {
      if (address.first == but) return false;
      const auto fd = hold(address.second, false, port, true);
      if (fd != net::invalid) net::close(fd);
      return fd == net::invalid;
    });
  };
  if (!addresses.empty()) {
    // The stage closes a caller that says nothing, so that connection's end lingers on its port. A stage started again
    // takes the port at once.
    std::string why = "started";
    std::unique_ptr<Link> s1;
    bool lost = true;
    for (int round = 0; round < kRounds && lost; ++round) {
      s1 = stage(0, &why);
      expect(s1 != nullptr, "listen in use: a port the system picks: " + why);
      if (!s1) break;
      const uint16_t port = s1->port();
      sockaddr_storage to = addresses[0].second;  // the one the stage listens on
      const bool six = to.ss_family == AF_INET6;
      (six ? reinterpret_cast<sockaddr_in6&>(to).sin6_port : reinterpret_cast<sockaddr_in&>(to).sin_port) = htons(port);
      const auto fd = net::open(to.ss_family, SOCK_STREAM, 0);
      net::timeouts(fd, Ms(5000));
      char byte;
      expect(connect(fd, reinterpret_cast<sockaddr*>(&to), six ? sizeof(sockaddr_in6) : sizeof(sockaddr_in)) == 0 &&
                 recv(fd, &byte, 1, 0) == 0,
             "listen in use: the stage closes a caller first");
      net::close(fd);
      s1.reset();
      // On the first attempt an unrelated listener wins before the deliberate holder can bind.
      const auto rival = round ? net::invalid : hold(addresses[0].second, false, port, true);
      if (rival != net::invalid) expect(listen(rival, 1) == 0, "listen in use: the rival listens");
      const auto thief = round ? net::invalid : hold(addresses[0].second, false, port, true);  // the first goes to one
      if (thief != net::invalid) expect(listen(thief, 1) == 0, "listen in use: the deliberate holder listens");
      s1 = stage(port, &why);
      lost = !s1 && ((!round && thief == net::invalid) || taken(port));
      if (thief != net::invalid) net::close(thief);
      if (rival != net::invalid) net::close(rival);
    }
    expect(s1 != nullptr, "listen in use: a restart takes its port at once: " + why);
  }
  for (const auto& [text, at] : addresses) {
    for (const bool every : {false, true}) {
#ifdef __APPLE__
      // Here a stage may take one address beside a holder of every address, and a peer of that address reaches the stage.
      if (every) continue;
#endif
      const std::string what = "listen in use: localhost, " + text + (every ? " held with every address" : " held");
      std::string why;
      std::unique_ptr<Link> s1;
      uint16_t port = 0;
      bool lost = true;
      for (int round = 0; round < kRounds && lost; ++round) {
        net::Socket fd = net::invalid;
        for (int i = 0; i < 100 && fd == net::invalid; ++i) {  // a port that is free on every address, held on this one
          fd = hold(at, every, 0);
          port = port_of(fd);
          if (fd != net::invalid && taken(port, text)) {
            net::close(fd);
            fd = net::invalid;
          }
        }
        why = "it started";
        stage(port, &why);
        const bool named = why.starts_with("cannot listen on " + text + " port " + std::to_string(port) + ": ");
        if (fd != net::invalid && !named && taken(port, text)) {  // another program's hold on another address came first
          net::close(fd);
          continue;
        }
        expect(fd != net::invalid && named, what + ": " + why);
        expect(!every || why.find("in use") != std::string::npos, what + ": the refusal says that the port is in use");
        if (fd != net::invalid) net::close(fd);
        const auto thief = round ? net::invalid : hold(at, false, port, true);  // the first port goes to another program
        if (thief != net::invalid) expect(listen(thief, 1) == 0, what + ": the deliberate holder listens");
        s1 = stage(port, &why);
        lost = !s1 && ((!round && thief == net::invalid) || taken(port));
        if (thief != net::invalid) net::close(thief);
      }
      auto peer = config(0, false, k0, k1, port);
      peer.host = "localhost";
      Link s0(peer);
      expect(s1 && s0.wait_up(Ms(10000)), what + ": the stage starts once the port is free: " + why);
    }
  }
}

// A dialer without memory for its failure's text still names the failure.
void test_dial_oom() {
  Spared spared;
  const OwnKey k0 = key(), k1 = key();
  uint16_t port = 0;
  {
    Link gone(config(1, true, k1, k0, 0));
    port = gone.port();
  }
  const auto to_gone = config(0, false, k0, k1, port);
  // What the link itself allows one attempt, the pause before it, and a second for a busy machine. Windows asks a port
  // that refuses again and reports it after about 2 s.
  const Ms one_attempt = to_gone.handshake_timeout + to_gone.reconnect_max + Ms(1000);
  Link dialer(to_gone);
  expect(observed([&] { return !dialer.stats().last_failure.empty(); }, one_attempt),
         "dial: a refused connection is named");
  g_any_all = true;
  const bool named = observed([&] { return dialer.stats().last_failure == "out of memory"; }, one_attempt);
  Spared::calm();
  expect(named, "dial, no memory: the reason is \"" + dialer.stats().last_failure + "\"");
}

// Uses only the original pair interface so the same case can run on a link without the cleanup gate.
void test_quiescent_adoption() {
  const OwnKey k0 = key(), k1 = key();
  std::promise<void> entered, resume;
  auto started = entered.get_future();
  auto barrier = resume.get_future().share();
  bool first_run = true;
  Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, {}, [&](const StageServer&) {
    if (first_run) {
      first_run = false;
      entered.set_value();
      barrier.wait();
    }
  });
  const auto config0 = config(0, false, k0, k1, s1.link->port());
  Link old(config0);
  Standin model(0, 0, 4);
  Driver driver(model, &old);
  expect(old.wait_up(Ms(3000)), "quiescence: original driver up");
  const auto prompt = prompt_of(4, 17);
  auto request = std::async(std::launch::async, [&] { return driver.generate(prompt, gen(3)); });
  expect(started.wait_for(Ms(3000)) == std::future_status::ready, "quiescence: receiver inside a model run");
  old.stop();
  expect(request.get().end == Answer::End::kFailed && observed([&] { return !s1.link->epoch(); }),
         "quiescence: old request failed while receiver still holds its model session");

  Link replacement(config0);
  expect(replacement.wait_up(Ms(3000)), "quiescence: replacement handshake succeeds");
  expect(!s1.link->wait_up(Ms(200)) && s1.model.open_count() == 1,
         "quiescence: replacement waits for the in-flight model run to release its session");
  resume.set_value();
  expect(s1.link->wait_up(Ms(3000)) && s1.model.open_count() == 0, "quiescence: old session gone before UP");
  Driver fresh(model, &replacement);
  const auto a = fresh.generate(prompt, gen(3));
  expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, prompt, 3),
         "quiescence: reused session number completes on the replacement");
}

void test_epoch_release() {
  const OwnKey k0 = key(), k1 = key();
  std::promise<void> resume;
  auto barrier = resume.get_future().share();
  std::atomic<bool> pause{false}, in_model{false};
  g_window = kModel.row_bytes * 4;
  Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, {}, [&](const StageServer&) {
    if (pause) {
      in_model = true;
      barrier.wait();
    }
  });
  Link dial(config(0, false, k0, k1, s1.link->port()));
  g_window = 0;
  Standin model(0, 0, 4);
  Driver driver(model, &dial);
  expect(dial.wait_up(Ms(3000)) && s1.link->wait_up(Ms(3000)), "epoch release: both endpoints up");
  const auto prompt = prompt_of(32, 7);
  for (bool blocked : {false, true}) {
    const auto old = dial.epoch();
    const auto count = dial.stats().releases;
    const auto remote_count = s1.link->stats().releases;
    std::future<Answer> request;
    if (blocked) {
      pause = true;
      request = std::async(std::launch::async, [&] { return driver.generate(prompt, gen(3)); });
      expect(observed([&] { return in_model && dial.stats().blocked_sends && s1.model.open_count(); }),
             "epoch release: driver is waiting for send credit with a live stage session");
    } else {
      Header open;
      open.kind = Kind::Open;
      open.session = 81;
      expect(dial.send(old, open, {}, Ms(100)) == Code::kNone &&
                 observed([&] { return s1.model.open_count() == 1; }),
             "epoch release: live stage session, idle driver");
    }
    dial.abort_epoch(old);
    if (blocked) {
      expect(request.wait_for(Ms(2000)) == std::future_status::ready, "epoch release: loss interrupts blocked send");
      pause = false;
      resume.set_value();
      const auto a = request.get();
      expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost, "epoch release: interrupted request fails");
    }
    expect(observed([&] {
      const auto a = dial.stats(), b = s1.link->stats();
      return a.releases == count + 1 && b.releases == remote_count + 1 &&
             a.epoch && a.epoch != old && a.epoch == b.epoch;
    }), "epoch release: exactly one local acknowledgement per end and a new UP without an answer waiter");
    expect(model.open_count() == 0 && s1.model.open_count() == 0, "epoch release: both models released");
    dial.abort_epoch(old);
    const auto a = driver.generate(prompt, gen(3));
    expect(a.end == Answer::End::kMaxNew && a.tokens == standin::reference(kModel, prompt, 3),
           "epoch release: next request returns reference tokens");
  }
}

class PausedCleanup final : public EpochOwner {
 public:
  std::promise<uint32_t> entered;
  std::promise<void> resume;
  void release_epoch(uint32_t epoch) override {
    if (calls++ == 0) {
      entered.set_value(epoch);
      resume.get_future().wait();
    }
  }
  std::atomic<unsigned> calls{0};
};

void test_pending_cleanup() {
  const OwnKey k0 = key(), k1 = key();
  enum class End { Expire, Disconnect, Stop };
  for (auto end : {End::Expire, End::Disconnect, End::Stop}) {
    Link server(config(1, true, k1, k0, 0));
    PausedCleanup cleanup;
    auto entered = cleanup.entered.get_future();
    server.attach(cleanup);
    auto connecting = config(0, false, k0, k1, server.port());
    // A held candidate stays alive beyond its five-second local lifetime.
    connecting.dead_after = Ms(20000);
    Link original(connecting);
    expect(original.wait_up(Ms(3000)) && server.wait_up(Ms(3000)), "pending: initial epoch");
    const auto epoch = server.epoch();
    const auto before_validation = std::chrono::steady_clock::now();
    Link first(connecting);
    expect(first.wait_up(Ms(3000)) && entered.wait_for(Ms(3000)) == std::future_status::ready &&
               entered.get() == epoch,
           "pending: validated replacement starts local drain");
    const auto candidate = first.epoch();
    expect(server.epoch() == 0 && server.stats().pending == candidate, "pending: first candidate held");
    original.stop();
    Link second(connecting);
    expect(observed([&] { return !second.stats().last_failure.empty(); }) &&
               second.stats().connections == 0 && server.stats().pending == candidate,
           "pending: second candidate refused, first retained");
    second.stop();
    if (end == End::Stop) {
      auto stopped = std::async(std::launch::async, [&] { server.stop(); });
      expect(observed([&] { return first.epoch() != candidate; }) &&
                 stopped.wait_for(Ms(0)) == std::future_status::timeout,
             "pending: stop closes the candidate and waits for delayed cleanup");
      cleanup.resume.set_value();
      stopped.get();
      expect(!server.stats().pending && !server.epoch() && server.stats().connections == 1,
             "pending: stop completes without adoption");
    } else if (end == End::Disconnect) {
      first.stop();
      expect(observed([&] { return !server.stats().pending; }) && !server.epoch() && !server.stats().releases,
             "pending: disconnected candidate removed while the cleanup gate stays closed");
      Link next(connecting);
      expect(next.wait_up(Ms(3000)) && observed([&] { return server.stats().pending == next.epoch(); }),
             "pending: another live candidate can take the vacant slot");
      cleanup.resume.set_value();
      expect(server.wait_up(Ms(3000)) && server.epoch() == next.epoch(), "pending: live candidate adopted after release");
      server.detach(cleanup);
      expect(cleanup.calls == 1 && server.stats().releases == 1, "pending: disconnect leaves one acknowledgement");
      continue;
    } else {
      expect(observed([&] { return server.stats().pending != candidate && first.epoch() != candidate; }, Ms(6500)) &&
                 !server.epoch() && server.stats().releases == 0,
             "pending: candidate expires without releasing the old cleanup gate");
      expect(std::chrono::steady_clock::now() - before_validation >= std::chrono::seconds(5),
             "pending: live candidate held for its full five seconds");
      cleanup.resume.set_value();
      expect(server.wait_up(Ms(3500)) && server.epoch() != epoch && server.epoch() != candidate,
             "pending: after cleanup only a fresh candidate is adopted");
    }
    expect(cleanup.calls == 1 && server.stats().releases == 1, "pending: old epoch released once");
    server.detach(cleanup);
  }
}

// A stage 1 that skips its first layer gives other tokens; rows at a wrong position end the conversation with ERROR.
void test_wrong() {
  const OwnKey k0 = key(), k1 = key();
  {
    Stage1 s1(k1, k0, 0, 4, true);
    Link l0(config(0, false, k0, k1, s1.link->port()));
    l0.wait_up(Ms(3000));
    Standin st0(0, 0, 4);
    Driver d(st0, &l0);
    const auto p = prompt_of(8, 3);
    expect(d.generate(p, gen(20)).tokens != standin::reference(kModel, p, 20), "mutation: a skipped layer is seen");
  }
  Stage1 s1(k1, k0, 0, 4);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  const uint32_t e = l0.epoch();
  Header open;
  open.kind = Kind::Open;
  open.session = 7;
  l0.send(e, open, {}, Ms(1000));
  Header rows;
  rows.kind = Kind::Rows;
  rows.session = 7;
  rows.rows = 1;
  rows.flags = flag::kFinal;
  rows.step = 0;
  l0.send(e, rows, std::vector<uint8_t>(kModel.row_bytes), Ms(1000));
  Event ev;
  bool token = false;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage) { token = ev.msg.h.kind == Kind::Token; break; }
  }
  // A conversation opened at position 5 (the link allows it) that this stage holds at 0.
  open.session = 8;
  open.step = 5;
  l0.send(e, open, {}, Ms(1000));
  rows.session = 8;
  rows.step = 5;
  l0.send(e, rows, std::vector<uint8_t>(kModel.row_bytes), Ms(1000));
  bool error = false;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage) { error = ev.msg.h.kind == Kind::Error && ev.msg.h.session == 8; break; }
  }
  expect(token && error && s1.model.open_count() == 1 && l0.epoch() == e,
         "a chunk at a position the stage does not hold: ERROR, that conversation dropped, the link stays");
}

// Stage 1 killed mid-answer: that answer fails at once with advisor_peer_lost; the next runs once stage 1 is back.
void test_kill() {
  const OwnKey k0 = key(), k1 = key();
  Door door;
  auto s1 = std::make_unique<Stage1>(k1, k0, 0, 4);
  const uint16_t had = s1->link->port(), port = door.port();
  door.lead_to(had);
  Link l0(config(0, false, k0, k1, port));
  l0.wait_up(Ms(3000));
  Standin st0(0, 0, 4, false, std::chrono::microseconds(1000));
  Driver d(st0, &l0);
  std::thread killer([&] {
    std::this_thread::sleep_for(Ms(300));
    door.lead_to(0);
    s1.reset();
  });
  const auto t0 = std::chrono::steady_clock::now();
  const Answer a = d.generate(prompt_of(6, 4), gen(1000000));
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  killer.join();
  expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost && !a.tokens.empty() && ms < 3000,
         "kill: the answer fails with " + std::string(code_name(a.code)) + " after " + std::to_string(a.tokens.size()) +
             " tokens, " + std::to_string(int(ms - 300)) + " ms after the kill");
  expect(st0.open_count() == 0, "kill: stage 0 frees the failed conversation");
  const Answer down = d.generate(prompt_of(6, 4), gen(5));
  expect(down.end == Answer::End::kFailed && down.code == Code::kPeerLost, "kill: while down, an answer fails at once");
  // Another program takes the port stage 1 had, and tries the one stage 0 dials (#2138).
  Squatter took(had), named(port);
  expect(!named.bound(), "kill: while down, nobody else can take the port stage 0 dials");
  s1 = std::make_unique<Stage1>(k1, k0, 0, 4);
  door.lead_to(s1->link->port());
  // The new stage's end first: stage 0 may have redialled the old listener as it went away.
  expect(s1->link->wait_up(Ms(5000)) && l0.wait_up(Ms(5000)), "kill: the link comes back by itself");
  const auto p = prompt_of(6, 4);
  const Answer b = d.generate(p, gen(25));
  expect(b.end == Answer::End::kMaxNew && b.tokens == standin::reference(kModel, p, 25),
         "kill: the next answer runs and equals the reference");
}

void test_picks_payload() {
  const std::vector<Pick> p{{154820, 1.5f, 0x0123456789abcdefull}, {7, 0.f, 1}};
  std::vector<Pick> q;
  const auto bytes = encode_picks(p);
  expect(bytes.size() == 2 * ragon::link::kPickBytes && decode_picks(bytes, 2, &q) && q[0].token == 154820 && q[0].gap == 1.5f &&
             q[0].digest == 0x0123456789abcdefull && q[1].token == 7 && !decode_picks(bytes, 3, &q),
         "TOKEN payload: 16 bytes per pick, the row count checked");
}

// The greedy pick: the first of equal maxima and its gap; any non-finite logit anywhere in the row fails the pick.
void test_pick() {
  const std::vector<float> row{1.f, 3.f, 3.f, 2.5f};
  const Pick p = pick_of(row.data(), row.size());
  expect(p.token == 1 && p.gap == 0.f && p.digest == fnv1a(row.data(), 16), "pick: the first of equal maxima, gap 0");
  const std::vector<float> lead{0.f, -1.f, 2.f};
  expect(pick_of(lead.data(), 3).token == 2 && pick_of(lead.data(), 3).gap == 2.f, "pick: the top-2 gap");
  for (float bad : {std::nanf(""), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
    for (size_t at : {0, 2, 3}) {
      std::vector<float> l{1.f, 5.f, 2.f, 0.f};
      l[at] = bad;
      bool threw = false;
      try {
        pick_of(l.data(), l.size());
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect(threw, "pick: " + std::to_string(bad) + " at " + std::to_string(at) + " fails the pick");
    }
  }
}

bool refused(const std::function<void()>& f, const std::string& word) {
  try {
    f();
  } catch (const RunMismatch& e) {
    return std::string(e.what()).find(word) != std::string::npos;
  }
  return false;
}

// Both stages take their settings from the same options (link_manifest). Equal ones connect; a pair that holds its
// weights differently is refused at HELLO, whichever side dials, and so is a resume of the other form's answers.
void test_weights_setting() {
  PairSettings bf16;
  bf16.ckpt = {{"revision", "r1"}, {"digest", "0011"}};
  bf16.cut = 24;
  bf16.layers = 45;
  bf16.chunk = 512;
  expect(bf16.weights == ragon::Glm53WeightFormat::kBf16, "weights: a pair that names no form holds bf16");
  PairSettings w8 = bf16;
  w8.weights = ragon::Glm53WeightFormat::kW8;
  auto connects = [](const PairSettings& s0, const PairSettings& s1, std::string* why) {
    const OwnKey k0 = key(), k1 = key();
    LinkConfig c1 = config(1, true, k1, k0, 0);
    c1.me.manifest = link_manifest(s1);
    Link l1(c1);
    LinkConfig c0 = config(0, false, k0, k1, l1.port());
    c0.me.manifest = link_manifest(s0);
    Link l0(c0);
    const bool up = l0.wait_up(Ms(1000));
    *why = l0.stats().last_failure + " / " + l1.stats().last_failure;
    return up;
  };
  std::string why;
  expect(connects(w8, w8, &why) && connects(bf16, bf16, &why), "weights: a pair with one setting connects");
  // Stage 1 would refuse the first prompt with a longer piece, so the pair does not form.
  PairSettings longer = bf16;
  longer.chunk = 2048;
  expect(!connects(longer, bf16, &why) && why.find("manifest") != std::string::npos,
         "chunk: 2,048 on stage 0 against 512 on stage 1 is refused (" + why + ")");
  expect(!connects(bf16, longer, &why) && why.find("manifest") != std::string::npos,
         "chunk: 512 on stage 0 against 2,048 on stage 1 is refused");
  expect(!connects(w8, bf16, &why) && why.find("manifest") != std::string::npos,
         "weights: stage 0 w8 against stage 1 bf16 is refused (" + why + ")");
  expect(!connects(bf16, w8, &why) && why.find("manifest") != std::string::npos,
         "weights: stage 0 bf16 against stage 1 w8 is refused");
  const PairJob a{"p1", "low", {1, 2}, 16, ""};
  nlohmann::ordered_json line;
  line["prompt_id"] = a.id;
  line["effort"] = a.effort;
  line["run"] = run_identity(w8, "aa");
  line["prompt_sha256"] = ids_sha256(a.tokens);
  line["max_new"] = a.max_new;
  line["ids"] = {3};
  std::istringstream same(line.dump());
  expect(read_answered(same, run_identity(w8, "aa")).size() == 1, "weights: a resume with the same setting is kept");
  expect(refused([&] { std::istringstream in(line.dump()); read_answered(in, run_identity(bf16, "aa")); }, "weights"),
         "weights: a resume with the other setting is refused");
  // Four questions at once with drafts and a store are more than stage 1 holds by itself: both stages must say so. Up to
  // what it holds, stage 0 alone does.
  PairSettings four = bf16;
  four.draft = 3, four.reuse_bytes = 1 << 20, four.conversations = 4;
  PairSettings one = four, two = four, plain = four, plain_one = one;
  one.conversations = 1, two.conversations = 2;
  plain.reuse_bytes = plain_one.reuse_bytes = 0, plain_one.conversations = 1;
  expect(connects(four, four, &why), "conversations: both stages with four connect (" + why + ")");
  expect(!connects(four, one, &why) && why.find("manifest") != std::string::npos,
         "conversations: four on stage 0 alone are refused (" + why + ")");
  expect(connects(two, one, &why) && connects(plain, plain_one, &why),
         "conversations: as many as stage 1 holds by itself need no word to it (" + why + ")");
  // A shared split names every cut and the chunk beside the weights; the Spark pair's record has no such key.
  PairSettings cuts = bf16;
  cuts.stage_cuts = {8, 24};
  expect(link_manifest(cuts).find(" stage cuts [8,24] of 45 weights bf16 chunk 512") != std::string::npos,
         "weights: a shared split's manifest (" + link_manifest(cuts) + ")");
  expect(run_identity(cuts, "aa").at("stage_cuts") == cuts.stage_cuts && !run_identity(w8, "aa").contains("stage_cuts"),
         "weights: only a shared split's run names its cuts");
}

// An answer's record, whole: every field in its order, with the gap and the digest of each pick. The record is a vector
// of fields that moves as it grows, on Windows (6, 9, 13) between the two lists of a free run.
void test_answer_line() {
  Answer a;
  a.end = Answer::End::kMaxNew;
  a.tokens = {7, 9};
  a.picks = {{7, 0.5f, 0x1f}, {9, 0.25f, 0xabcdef0123456789}};
  a.prefill_ms = 1.5, a.decode_ms = 2.5;
  PairJob job{"p1", "low", {1, 2}, 2, ""};
  const std::string start = "{\"prompt_id\":\"p1\",\"effort\":\"low\",\"run\":{\"build\":\"aa\"},\"prompt_sha256\":\"" +
                            ids_sha256(job.tokens) + "\",\"max_new\":2,\"n_prompt\":2,\"ids\":[7,9],\"end\":\"max_new\",";
  const std::string end = "\"gaps\":[0.5,0.25],\"digests\":[\"000000000000001f\",\"abcdef0123456789\"],"
                          "\"prefill_ms\":1.5,\"decode_ms\":2.5}";
  const nlohmann::ordered_json run = {{"build", "aa"}};
  const std::string free_run = answer_line(job, run, a).dump();
  expect(free_run == start + end, "answer line: a free run's record: " + free_run);
  job.forced = std::vector<uint32_t>{7};
  const std::string forced = answer_line(job, run, a).dump();
  expect(forced == start + "\"forced\":1,\"picks\":[7,9]," + end, "answer line: a forced run's record: " + forced);
}

// The pair tool's run record: renders judged against the reference hash; resume only into the same run identity.
void test_run_record() {
  expect(ids_sha256({1, 2, 154820}) == "710d038521d72e31297720d0ff460970bc2da3f39fe8fe4a3da2a19ecc98173e",
         "run record: ids_sha256 is the sha256 of json.dumps(ids)");
  const PairJob a{"p1", "low", {1, 2, 154820}, 2048, ids_sha256({1, 2, 154820})};
  PairJob b{"p2", "high", {7, 8}, 4096, ids_sha256({7, 9})}, c{"p3", "low", {5}, 2048, ""};
  const auto bad = render_mismatches({a, b, c});
  expect(bad == std::vector<std::string>{"p2 high"}, "run record: a render that differs from its hash is named");

  nlohmann::ordered_json run;
  run["build"] = "aa";
  run["ckpt"] = {{"revision", "r1"}, {"digest", "0011"}};
  run["cut"] = 24;
  run["layers"] = 46;
  run["stop"] = {154820, 154827};
  run["max_chunk"] = 512;
  auto line = [&](const PairJob& j, const nlohmann::ordered_json& r) {
    nlohmann::ordered_json o;
    o["prompt_id"] = j.id;
    o["effort"] = j.effort;
    o["run"] = r;
    o["prompt_sha256"] = ids_sha256(j.tokens);
    o["max_new"] = j.max_new;
    o["ids"] = {3, 154820};
    return o.dump() + "\n";
  };
  std::istringstream same(line(a, run));
  const AnsweredMap done = read_answered(same, run);
  expect(done.size() == 1 && already_answered(done, a) && !already_answered(done, c),
         "run record: an answer of the same run is kept, others run");
  for (const char* key : {"build", "cut", "stop", "max_chunk"}) {
    nlohmann::ordered_json other = run;
    other[key] = 1;
    expect(refused([&] { std::istringstream in(line(a, other)); read_answered(in, run); }, key),
           std::string("run record: another ") + key + " is refused");
  }
  // A key only one of the two has (a file of a build that had another setting) is refused either way round.
  nlohmann::ordered_json extra = run;
  extra["linear"] = "blocked";
  expect(refused([&] { std::istringstream in(line(a, extra)); read_answered(in, run); }, "keys this run does not") &&
             refused([&] { std::istringstream in(line(a, run)); read_answered(in, extra); }, "linear missing"),
         "run record: a key only the file or only the run has is refused");
  nlohmann::ordered_json rev = run;
  rev["ckpt"]["revision"] = "r2";
  expect(refused([&] { std::istringstream in(line(a, rev)); read_answered(in, run); }, "ckpt"),
         "run record: another checkpoint revision is refused");
  nlohmann::ordered_json old = nlohmann::ordered_json::parse(line(a, run));
  old.erase("run");
  expect(refused([&] { std::istringstream in(old.dump()); read_answered(in, run); }, "no run identity"),
         "run record: a line from before the record is refused");
  PairJob more = a;
  more.max_new = 4096;
  expect(refused([&] { already_answered(done, more); }, "max_new"), "run record: another max_new is refused");
  PairJob other_prompt = a;
  other_prompt.tokens = {1, 2, 154827};
  expect(refused([&] { already_answered(done, other_prompt); }, "prompt ids"),
         "run record: another render of the same prompt is refused");

  namespace fs = std::filesystem;
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const fs::path dir = fs::temp_directory_path() / ("pair-tests-ckpt-" + std::to_string(pid));
  fs::create_directories(dir);
  auto write = [&](const fs::path& f, const std::string& text) { std::ofstream(f, std::ios::binary) << text; };
  write(dir / "config.json", "{\"num_hidden_layers\": 46}");
  write(dir / "model-00001-of-00002.safetensors", "12345678");
  write(dir / "model-00002-of-00002.safetensors", "1234");
  const auto c1 = checkpoint_identity(dir.string());
  const auto c1_slash = checkpoint_identity(dir.string() + "/");
  write(dir / "model-00002-of-00002.safetensors", "12345");
  const auto c2 = checkpoint_identity(dir.string());
  write(dir.string() + ".revision", "1d00738646cbb0c6d0a9eb403dac5f366f1473a7\n");
  const auto c3 = checkpoint_identity(dir.string());
  write(dir / "config.json", "{\"num_hidden_layers\": 47}");
  const auto c4 = checkpoint_identity(dir.string());
  expect(c1 == c1_slash && c1["revision"] == "" && c1 != c2 && c2["digest"] == c3["digest"] &&
             c3["revision"] == "1d00738646cbb0c6d0a9eb403dac5f366f1473a7" && c3["digest"] != c4["digest"],
         "run record: the checkpoint identity follows a weight file's size, the config and the revision file");
  // One run writes an answer file at a time; the lock goes with the run, and what it wrote stays.
  const std::string out = (dir / "answers.jsonl").string();
  {
    const auto held = open_answers(out);
    std::fputs("kept\n", held.file.get());
    expect(refused([&] { open_answers(out); }, "another run"), "run record: a second writer of --out is refused");
  }
  {
    const auto next = open_answers(out);
    expect(next.text == "kept\n", "run record: --out is read from its beginning");
    std::fputs("more\n", next.file.get());
  }
  std::stringstream text;
  text << std::ifstream(out).rdbuf();
  expect(text.str() == "kept\nmore\n", "run record: the next run appends to --out");
  const auto unreadable = [](const std::string& path, const std::string& says) {
    try {
      open_answers(path);
    } catch (const std::exception& e) {
      return std::string(e.what()).rfind(says, 0) == 0;
    }
    return false;
  };
  expect(unreadable(dir.string(), "cannot open"), "run record: a directory as --out is refused");
#ifdef __linux__  // this file opens for reading and appending, and its first read fails
  expect(unreadable("/proc/self/mem", "cannot read"), "run record: a failed read of --out is refused");
#endif
  fs::remove_all(dir);
  fs::remove(dir.string() + ".revision");
}

// Stage 1 holds at most kMaxSessions conversations per connection: one more OPEN is answered by ERROR oom.
void test_session_cap() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 4);
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  const uint32_t e = l0.epoch();
  Header open;
  open.kind = Kind::Open;
  const uint32_t cap = uint32_t(StageServer::kMaxSessions);
  for (uint32_t id = 1; id <= cap + 1; ++id) {
    open.session = id;
    l0.send(e, open, {}, Ms(1000));
  }
  Event ev;
  uint32_t err_session = 0, err_code = 0;
  while (l0.next(&ev, Ms(2000))) {
    if (ev.type == Event::Type::kMessage && ev.msg.h.kind == Kind::Error) {
      err_session = ev.msg.h.session;
      if (ev.msg.payload.size() >= 4) std::memcpy(&err_code, ev.msg.payload.data(), 4);
      break;
    }
  }
  expect(err_session == cap + 1 && Code(err_code) == Code::kOom && s1.model.open_count() == int(cap),
         "cap: OPEN number " + std::to_string(cap + 1) + " on one connection gets ERROR " +
             code_name(Code(err_code)) + ", " + std::to_string(s1.model.open_count()) + " stay open");
  Header close;
  close.kind = Kind::Close;
  close.session = 1;
  l0.send(e, close, {}, Ms(1000));
  open.session = cap + 2;
  l0.send(e, open, {}, Ms(1000));
  std::string error;
  while (l0.next(&ev, Ms(500))) {
    if (ev.type == Event::Type::kMessage && ev.msg.h.kind == Kind::Error) {
      error += " ERROR on " + std::to_string(ev.msg.h.session);
    } else if (ev.type != Event::Type::kMessage) {
      error += " link event " + std::to_string(int(ev.type));
    }
  }
  expect(error.empty() && s1.model.open_count() == int(cap) && l0.epoch() == e,
         "cap: a CLOSE frees a place for the next OPEN (" + std::to_string(s1.model.open_count()) +
             " open" + error + ")");
}

// Answers that fail while the link stays up (stage 1 too slow for the deadline) release stage 1's conversation:
// more failures than the cap on one connection, then an answer that runs and equals the reference.
void test_release() {
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, 4, false, std::chrono::microseconds(30000));
  Link l0(config(0, false, k0, k1, s1.link->port()));
  l0.wait_up(Ms(3000));
  Standin st0(0, 0, 4);
  Driver d(st0, &l0);
  const auto p = prompt_of(6, 9);
  int failed = 0;
  const int n = int(StageServer::kMaxSessions) * 2 + 1;
  for (int i = 0; i < n; ++i) {
    GenerateConfig g = gen(5);
    g.chunk_deadline = Ms(5);
    failed += d.generate(p, g).end == Answer::End::kFailed;
  }
  const Answer b = d.generate(p, gen(5));
  for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
  expect(failed == n && b.end == Answer::End::kMaxNew && b.tokens == standin::reference(kModel, p, 5) &&
             s1.model.open_count() == 0,
         "release: " + std::to_string(failed) + " timed-out answers free stage 1's conversations; the next runs");
}


// Draft models for the speculation tests. `truth` is prompt + the reference's answer: seen[j] is truth[j + 1].
Drafter oracle(std::vector<uint32_t> truth) {
  return [truth](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    for (uint32_t i = 0; i < k; ++i) {
      const size_t at = seen.size() + 1 + i;
      out[i] = at < truth.size() ? truth[at] : 0;
    }
  };
}
Drafter never(std::vector<uint32_t> truth) {
  const Drafter right = oracle(std::move(truth));
  return [right](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    right(seen, k, out);
    for (uint32_t i = 0; i < k; ++i) out[i] = (out[i] + 1) % kModel.vocab;
  };
}
// Right except at positions divisible by 3: batches end at every kind of cut.
Drafter mixed(std::vector<uint32_t> truth) {
  const Drafter right = oracle(std::move(truth));
  return [right](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    right(seen, k, out);
    for (uint32_t i = 0; i < k; ++i) {
      if ((seen.size() + 1 + i) % 3 == 0) out[i] = (out[i] + 1) % kModel.vocab;
    }
  };
}

bool same_digests(const Answer& a, const Answer& b) {
  if (a.picks.size() != b.picks.size()) return false;
  for (size_t i = 0; i < a.picks.size(); ++i) {
    if (a.picks[i].digest != b.picks[i].digest || a.picks[i].token != b.picks[i].token) return false;
  }
  return true;
}

GenerateConfig drafted(uint32_t max_new, uint32_t k, std::vector<uint32_t> stop = {}) {
  GenerateConfig g = gen(max_new, std::move(stop));
  g.draft = k;
  return g;
}

// The acceptance rule: draft i is kept while it equals pick i; the last pick is never compared.
void test_kept() {
  auto picks = [](std::vector<uint32_t> t) {
    std::vector<Pick> p;
    for (uint32_t x : t) p.push_back({x, 0.f, 0});
    return p;
  };
  expect(kept_drafts(picks({5, 6, 7, 8}), {5, 6, 7}) == 3, "kept: every draft equal to the pick before it is kept");
  expect(kept_drafts(picks({5, 6, 7, 8}), {5, 9, 7}) == 1, "kept: the first mismatch ends the batch (a later match does not count)");
  expect(kept_drafts(picks({5, 6, 7, 8}), {4, 6, 7}) == 0, "kept: a wrong first draft keeps none");
  expect(kept_drafts(picks({5}), {}) == 0, "kept: no drafts, nothing kept");
}

// One process: drafted runs give the tokens and the picks (digests) of the run without drafts, whatever the drafts,
// the batch size, the chunking and the cut; right drafts take fewer steps, wrong ones none fewer.
void test_draft_single() {
  for (uint32_t chunk : {1u, 4u, 64u}) {
    for (size_t n : {1, 6, 11}) {
      const auto p = prompt_of(n, uint32_t(n) * 3 + chunk);
      const auto ref = standin::reference(kModel, p, 40);
      std::vector<uint32_t> truth = p;
      truth.insert(truth.end(), ref.begin(), ref.end());
      Standin plain(0, 1, chunk);
      Driver d0(plain, nullptr);
      const Answer base = d0.generate(p, gen(40));
      struct Kind {
        const char* name;
        Drafter dr;
      } kinds[] = {{"right", oracle(truth)}, {"wrong", never(truth)}, {"mixed", mixed(truth)}};
      for (const Kind& kd : kinds) {
        for (uint32_t k : {1u, 3u, 4u}) {
          Standin whole(0, 1, std::max(chunk, k + 1), false, {}, kd.dr);
          Driver d(whole, nullptr);
          const Answer a = d.generate(p, drafted(40, k));
          const std::string what = std::string("draft single, ") + kd.name + ", k " + std::to_string(k) + ", chunk " +
                                   std::to_string(chunk) + ", prompt " + std::to_string(n);
          expect(a.end == Answer::End::kMaxNew && a.tokens == ref && same_digests(a, base),
                 what + ": the tokens and digests of the run without drafts");
          if (kd.name[0] == 'r') {
            expect(a.accepted == a.drafted && a.steps <= (39 + k) / (k + 1) + 1,
                   what + ": every draft kept (" + std::to_string(a.steps) + " steps for 39 tokens)");
          } else if (kd.name[0] == 'w') {
            expect(a.accepted == 0 && a.steps == 39 && whole.rewinds() == 39,
                   what + ": none kept, one step a token, every step rewound");
          } else {
            expect(a.accepted > 0 && a.accepted < a.drafted, what + ": some kept (" + std::to_string(a.accepted) +
                                                                 " of " + std::to_string(a.drafted) + ")");
          }
          expect(whole.open_count() == 0, what + ": state freed");
        }
      }
    }
  }
}

// Two stages over the link: drafted batches with rejected suffixes roll both stages back; the answer equals the
// single process without drafts token for token and digest for digest; a stop token inside a kept batch ends it.
void test_draft_pair() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(10, 77);
  const auto ref = standin::reference(kModel, p, 60);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  for (int kind = 0; kind < 3; ++kind) {
    const Drafter dr = kind == 0 ? oracle(truth) : kind == 1 ? mixed(truth) : never(truth);
    Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, dr);
    Link l0(config(0, false, k0, k1, s1.link->port()));
    expect(l0.wait_up(Ms(3000)), "draft pair: the link comes up");
    Standin st0(0, 0, 4), whole(0, 1, 4);
    Driver pair(st0, &l0), one(whole, nullptr);
    const Answer base = one.generate(p, gen(60));
    const Answer a = pair.generate(p, drafted(60, 3));
    const std::string what = std::string("draft pair, ") + (kind == 0 ? "right" : kind == 1 ? "mixed" : "wrong");
    expect(a.end == Answer::End::kMaxNew && a.tokens == ref && same_digests(a, base),
           what + ": the reference's tokens and the single process's digests (" + std::to_string(a.steps) +
               " steps, " + std::to_string(a.accepted) + " of " + std::to_string(a.drafted) + " kept)");
    expect(kind != 0 || a.steps < 20, what + ": right drafts take a quarter of the round trips");
    expect(kind == 0 || (st0.rewinds() > 0 && s1.model.rewinds() > 0), what + ": both stages rolled back");
    // A stop token in the middle of a batch: the answer ends there, as without drafts.
    const uint32_t stop = ref[22];
    const size_t first = size_t(std::find(ref.begin(), ref.end(), stop) - ref.begin());
    const Answer b = pair.generate(p, drafted(60, 3, {stop}));
    expect(b.end == Answer::End::kStop && b.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + first + 1),
           what + ": a stop token inside a batch ends the answer there (" + std::to_string(b.tokens.size()) + ")");
    // max_new inside a batch: exactly max_new tokens.
    const Answer c = pair.generate(p, drafted(9, 3));
    expect(c.end == Answer::End::kMaxNew && c.tokens == std::vector<uint32_t>(ref.begin(), ref.begin() + 9),
           what + ": max_new inside a batch gives exactly max_new tokens");
    for (int i = 0; i < 100 && s1.model.open_count() != 0; ++i) std::this_thread::sleep_for(Ms(10));
    expect(st0.open_count() == 0 && s1.model.open_count() == 0, what + ": both stages free the conversations");
  }
}

// The end of the context: with r = 0 .. K positions left after the prompt, an answer with K = 3 ends, stops and fails
// where the one without drafts does, with its tokens, digests and code, in one process and over the link, also when
// the two stages hold different contexts (the smaller one ends the answer).
void test_draft_context() {
  const OwnKey k0 = key(), k1 = key();
  const uint32_t K = 3;
  const auto p = prompt_of(9, 41);
  const auto ref = standin::reference(kModel, p, 20);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  for (uint32_t r = 0; r <= K; ++r) {
    const uint64_t limit = p.size() + r;
    // max_new at the last position that fits; a stop token there; no end before the context runs out.
    const GenerateConfig cases[] = {gen(r + 1), gen(20, {ref[r]}), gen(20)};
    for (int dk = 0; dk < 2; ++dk) {
      const Drafter dr = dk == 0 ? oracle(truth) : mixed(truth);
      for (size_t c = 0; c < 3; ++c) {
        GenerateConfig g = cases[c];
        const std::string what = "draft context, room " + std::to_string(r) + (dk ? ", mixed" : ", right") +
                                 (c == 0 ? ", max_new at the end" : c == 1 ? ", stop at the end" : ", runs out");
        Standin plain(0, 1, 4), whole(0, 1, 4, false, {}, dr);
        plain.set_max_context(limit);
        whole.set_max_context(limit);
        Driver d0(plain, nullptr), d(whole, nullptr);
        g.draft = 0;
        const Answer base = d0.generate(p, g);
        g.draft = K;
        const Answer a = d.generate(p, g);
        expect(base.tokens.size() == r + 1 || c == 1, what + ": without drafts, " + std::to_string(r + 1) + " tokens");
        expect(a.end == base.end && a.code == base.code && a.tokens == base.tokens && same_digests(a, base),
               what + ", one process: the end, code, tokens and digests of the run without drafts (" +
                   std::to_string(a.tokens.size()) + " v " + std::to_string(base.tokens.size()) + " tokens: " +
                   a.why + ")");
        // Over the link, the stages' contexts equal or either one larger: the answer runs out at the smaller.
        const uint64_t sizes[][2] = {{limit, limit}, {limit, limit + K}, {limit + K, limit}, {limit, limit + 1},
                                     {limit + 1, limit}};
        for (const auto& sz : sizes) {
          const std::string at = what + ", pair, contexts " + std::to_string(sz[0]) + " (driver) and " +
                                 std::to_string(sz[1]) + " (head)";
          Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, dr), s1p(k1, k0, 0, 4);
          s1.model.set_max_context(sz[1]);
          s1p.model.set_max_context(sz[1]);
          Link l0(config(0, false, k0, k1, s1.link->port())), l0p(config(0, false, k0, k1, s1p.link->port()));
          expect(l0.wait_up(Ms(3000)) && l0p.wait_up(Ms(3000)), at + ": the links come up");
          Standin st0(0, 0, 4), st0p(0, 0, 4);
          st0.set_max_context(sz[0]);
          st0p.set_max_context(sz[0]);
          Driver pair(st0, &l0), pair0(st0p, &l0p);
          g.draft = 0;
          const Answer pbase = pair0.generate(p, g);
          g.draft = K;
          const Answer pa = pair.generate(p, g);
          expect(pa.end == pbase.end && pa.code == pbase.code && pa.tokens == pbase.tokens &&
                     same_digests(pa, pbase) && pa.tokens == base.tokens,
                 at + ": the end, code, tokens and digests of the pair without drafts (" +
                     std::to_string(pa.tokens.size()) + " v " + std::to_string(pbase.tokens.size()) + " tokens: " +
                     pa.why + ")");
        }
      }
    }
  }
}

// The stage server keeps speculation state only for conversations with drafts: a plain pair holds none, and a closed
// one leaves none. Read on the server's thread in each of stage 1's runs: the conversation's OPEN, and the CLOSE of
// the one before it (a connection's frames arrive in order), are done by then.
void test_draft_states() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(6, 5);
  const auto ref = standin::reference(kModel, p, 30);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  std::mutex mu;
  std::vector<size_t> held;  // one entry a run of stage 1
  Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, oracle(truth), [&](const StageServer& server) {
    const size_t n = server.draft_states();
    std::lock_guard<std::mutex> l(mu);
    held.push_back(n);
  });
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "draft states: the link comes up");
  Standin st0(0, 0, 4);
  Driver pair(st0, &l0);
  // k 0, then k 3, then k 0 again: the last one's runs see the k 3 conversation closed.
  for (uint32_t k : {0u, 3u, 0u}) {
    {
      std::lock_guard<std::mutex> l(mu);
      held.clear();
    }
    const Answer a = pair.generate(p, drafted(30, k));
    std::lock_guard<std::mutex> l(mu);  // the answer came after the runs: their entries are in
    const size_t due = k ? 1 : 0;
    const bool all = !held.empty() && std::all_of(held.begin(), held.end(), [&](size_t n) { return n == due; });
    std::string seen;
    for (size_t n : held) seen += std::to_string(n);
    expect(a.end == Answer::End::kMaxNew && all, "draft states, k " + std::to_string(k) + ": " + std::to_string(due) +
                                                     " held in each of stage 1's runs (" + seen + ")");
  }
}

}  // namespace

// Context reuse (advisor/reuse.hpp). Chunk 4, a state every 8 positions: a prompt resumes from the largest multiple
// of 8 below the length it shares with a stored prompt (and below its own length), on both stages; the tokens and
// digests equal an uncached run's and only the positions after the resume point are computed.
constexpr uint32_t kReuseChunk = 4, kReuseStride = 8;

std::vector<uint32_t> spliced(const std::vector<uint32_t>& head, size_t keep, size_t n, uint32_t seed) {
  std::vector<uint32_t> p(head.begin(), head.begin() + keep);
  for (uint32_t t : prompt_of(n - keep, seed)) p.push_back(t);
  if (keep < head.size() && keep < n && p[keep] == head[keep]) p[keep] = (head[keep] + 1) % 50;  // diverge AT keep
  return p;
}

// A pair with reuse on both stages, and an uncached single process to compare against.
struct ReusePair {
  OwnKey k0 = key(), k1 = key();
  std::unique_ptr<Door> door;  // with `restarts`: stage 0 dials it, so stage 1 may come back on another port
  std::unique_ptr<Stage1> s1;
  uint16_t port = 0;
  std::unique_ptr<Link> l0;
  Standin st0{0, 0, kReuseChunk}, whole{0, 1, kReuseChunk};
  std::unique_ptr<PrefixReuse> r0;
  std::unique_ptr<Driver> pair, one;
  explicit ReusePair(size_t budget0 = 1 << 20, size_t budget1 = 1 << 20, bool reuse1 = true, bool restarts = false,
                     const Say& say = to_the_log)
      : door(restarts ? std::make_unique<Door>() : nullptr) {
    s1 = std::make_unique<Stage1>(k1, k0, 0, kReuseChunk, false, std::chrono::microseconds{}, reuse1 ? budget1 : 0,
                                  kReuseStride, Drafter{}, std::function<void(const StageServer&)>{}, decode, say);
    port = s1->link->port();
    if (door) {
      door->lead_to(port);
      port = door->port();
    }
    l0 = std::make_unique<Link>(config(0, false, k0, k1, port));
    l0->wait_up(Ms(3000));
    r0 = std::make_unique<PrefixReuse>(st0, budget0, kReuseStride, say);
    pair = std::make_unique<Driver>(st0, l0.get(), r0.get(), say);
    one = std::make_unique<Driver>(whole, nullptr);
  }
  // Runs `p` on the pair; checks it against the uncached run, the reuse point and the positions each stage computed.
  Answer run(const std::vector<uint32_t>& p, uint32_t want_reused, const std::string& what, uint32_t max_new = 12) {
    const uint64_t rows0 = st0.rows_run(), rows1 = s1->model.rows_run();
    const Answer a = pair->generate(p, gen(max_new));
    const Answer b = one->generate(p, gen(max_new));
    // Stage 1 counts the last decode step's rows after it answered: wait for it.
    const uint64_t want = p.size() - want_reused + max_new - 1;
    for (int i = 0; i < 100 && s1->model.rows_run() - rows1 < want; ++i) std::this_thread::sleep_for(Ms(5));
    const uint64_t ran0 = st0.rows_run() - rows0, ran1 = s1->model.rows_run() - rows1;
    expect(a.end == Answer::End::kMaxNew && (g_kv_sensitive || a.tokens == standin::reference(kModel, p, max_new)) &&
               same_digests(a, b),
           what + ": the uncached run's tokens and digests" + (a.why.empty() ? "" : " (" + a.why + ")"));
    expect(a.reused == want_reused && ran0 == want && ran1 == want,
           what + ": resumed at " + std::to_string(a.reused) + " (want " + std::to_string(want_reused) +
               "), computed " + std::to_string(ran0) + " / " + std::to_string(ran1) + " positions (want " +
               std::to_string(want) + ")");
    return a;
  }
};

// What the caller of a streaming stage 0 reads: the lines so far. It can stop reading (hold), or be gone after some bytes.
class Caller final : public std::streambuf {
 public:
  explicit Caller(size_t gone_after = SIZE_MAX, Ms pace = Ms(0)) : gone_after_(gone_after), pace_(pace) {}
  void hold(bool on) {
    std::lock_guard lock(mu_);
    held_ = on;
    free_.notify_all();
  }
  std::string text() {
    std::lock_guard lock(mu_);
    return text_;
  }
  size_t largest() {
    std::lock_guard lock(mu_);
    return largest_;
  }
  // Waits until the first write has come to this caller.
  void await_write() {
    for (int i = 0; i < 2000; ++i, std::this_thread::sleep_for(Ms(5)))
      if (std::lock_guard lock(mu_); asked_) return;
    expect(false, "a write comes to the caller");
  }

 private:
  std::streamsize xsputn(const char* s, std::streamsize n) override {
    std::this_thread::sleep_for(pace_);
    std::unique_lock lock(mu_);
    asked_ = true;
    // Whoever waits for this caller where it must not goes on after 30 s, and the test says what is wrong.
    if (!free_.wait_for(lock, std::chrono::seconds(30), [this] { return !held_; })) held_ = false;
    if (text_.size() + size_t(n) > gone_after_) return 0;
    text_.append(s, size_t(n));
    largest_ = std::max(largest_, size_t(n));
    return n;
  }
  int overflow(int c) override {
    const char byte = char(c);
    return xsputn(&byte, 1) == 1 ? c : traits_type::eof();
  }
  size_t largest_ = 0;
  const size_t gone_after_;
  const Ms pace_;
  std::mutex mu_;
  std::condition_variable free_;
  bool held_ = false, asked_ = false;
  std::string text_;
};

std::string streamed(const Answer& a, const std::string& record) {
  std::string lines;
  for (uint32_t id : a.tokens) lines += std::to_string(id) + "\n";
  return lines + record + "\n";
}

void reader_reads() { expect(false, "stream: a caller that reads is not given up"); }

// One answer through the stream: the caller reads its ids and then its record, whose ids are the same.
Answer stream_one(Driver& d, const std::vector<uint32_t>& p, GenerateConfig g, const std::string& what) {
  Caller caller;
  std::ostream out(&caller);
  AnswerStream stream(out, reader_reads);
  g.on_token = [&](uint32_t id) { stream.token(id); };
  const Answer a = d.generate(p, g);
  PairJob job;
  job.tokens = p;
  const std::string record = answer_line(job, {}, a).dump();
  stream.line(record);
  expect(stream.finish() && a.end != Answer::End::kFailed && caller.text() == streamed(a, record) &&
             nlohmann::json::parse(record).at("ids") == nlohmann::json(a.tokens),
         what + ": the ids streamed are the record's (" + std::to_string(a.tokens.size()) + ")" + a.why);
  return a;
}

void test_stream() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(10, 77);
  const auto ref = standin::reference(kModel, p, 60);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  const auto head = [&](size_t n) { return std::vector<uint32_t>(ref.begin(), ref.begin() + n); };
  const size_t stopped = size_t(std::find(ref.begin(), ref.end(), ref[22]) - ref.begin()) + 1;
  for (const uint32_t k : {0u, 3u}) {
    for (const bool right : {true, false}) {
      Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, right ? oracle(truth) : mixed(truth));
      Link l0(config(0, false, k0, k1, s1.link->port()));
      expect(l0.wait_up(Ms(3000)), "stream: the link comes up");
      Standin st0(0, 0, 4);
      Driver pair(st0, &l0);
      const std::string what = "stream, " + std::to_string(k) + (right ? " right" : " mixed") + " drafts";
      const Answer a = stream_one(pair, p, drafted(60, k), what);
      expect(a.tokens == ref && (k == 0 || a.accepted > 0), what + ": several tokens in a step, the reference's");
      expect(stream_one(pair, p, drafted(60, k, {ref[22]}), what + ", stop").tokens == head(stopped), what + ": ends at the stop token");
      for (const uint32_t most : {1u, 21u, 22u, 23u, 24u})
        expect(stream_one(pair, p, drafted(most, k), what + ", limit").tokens == head(most), what + ": ends at the limit");
    }
  }
  ReusePair r;
  const auto shared = prompt_of(30, 7);
  for (const uint32_t reused : {0u, 24u}) {
    const Answer a = stream_one(*r.pair, shared, gen(12), "stream, reuse");
    expect(a.reused == reused && a.tokens == standin::reference(kModel, shared, 12), "stream: context reuse gives the same ids");
  }
}

// A caller that does not read holds up no token, and one that is gone ends the answer on both stages.
void test_stream_reader() {
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(10, 77);
  Stage1 s1(k1, k0, 0, 4, false, std::chrono::microseconds(500));
  Link l0(config(0, false, k0, k1, s1.link->port()));
  expect(l0.wait_up(Ms(3000)), "stream reader: the link comes up");
  Standin st0(0, 0, 4);
  Driver pair(st0, &l0);
  const auto freed = [&] {
    for (int i = 0; i < 400 && s1.model.open_count(); ++i) std::this_thread::sleep_for(Ms(5));
    return st0.open_count() == 0 && s1.model.open_count() == 0;
  };
  {
    Caller caller;
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads);
    GenerateConfig g = gen(200);
    g.on_token = [&](uint32_t id) { stream.token(id); };
    caller.hold(true);
    auto answer = std::async(std::launch::async, [&] { return pair.generate(p, g); });
    const bool done = answer.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
    expect(done && freed() && caller.text().empty(), "stream: an answer nobody reads is computed and closed on both stages");
    caller.hold(false);
    const Answer a = answer.get();
    stream.line("record");
    expect(stream.finish() && a.tokens == standin::reference(kModel, p, 200) && caller.text() == streamed(a, "record"),
           "stream: and then read whole");
  }
  {
    Caller caller(12);
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads);
    GenerateConfig g = gen(4000);
    g.on_token = [&](uint32_t id) { stream.token(id); };
    const Answer a = pair.generate(p, g);
    expect(a.end == Answer::End::kFailed && a.tokens.size() < 2000 && a.why == "stage 0: nobody reads the answer any more",
           "stream: a caller that is gone ends the answer after " + std::to_string(a.tokens.size()) + " tokens: " + a.why);
    expect(freed(), "stream: neither stage keeps its conversation");
    expect(!stream.finish(), "stream: and the end says so");
  }
  {  // A caller that is there and reads nothing: no more waits for it than the limit, and then the answer fails.
    Caller caller;
    std::ostream out(&caller);
    int given_up = 0;
    // The bytes are the limit here: a busy box needed more than 1.5 s for 400 of them.
    AnswerStream stream(out, [&] { ++given_up, caller.hold(false); }, {400, Ms(20000)});
    size_t most = 0, bytes = 0;
    GenerateConfig g = gen(4000);
    g.on_token = [&](uint32_t id) {
      stream.token(id);
      most = std::max(most, bytes += std::to_string(id).size() + 1);
    };
    caller.hold(true);
    const Answer a = pair.generate(p, g);
    expect(a.end == Answer::End::kFailed && a.why == "stage 0: the caller does not read the answer" && most > 390 && most <= 400,
           "stream: " + std::to_string(most) + " bytes waited for a caller that reads nothing: " + a.why);
    expect(freed(), "stream: and neither stage keeps its conversation");
    expect(!stream.line("record"), "stream: nothing follows");
    const auto start = std::chrono::steady_clock::now();
    expect(!stream.finish() && !stream.finish() && given_up == 1, "stream: the caller is given up, once");
    expect(std::chrono::steady_clock::now() - start < Ms(1000), "stream: and the end does not wait again");
  }
  {  // The same at the end, all answers computed.
    Caller caller;
    std::ostream out(&caller);
    int given_up = 0;
    AnswerStream stream(out, [&] { ++given_up, caller.hold(false); }, {size_t{8} << 20, Ms(300)});
    caller.hold(true);
    const auto start = std::chrono::steady_clock::now();
    stream.line("record");
    expect(!stream.finish() && given_up == 1 && std::chrono::steady_clock::now() - start >= Ms(300),
           "stream: the end waits as long as the limit says and not for ever");
  }
  {  // A caller that takes a page now and then, over both limits: slow, and it gets everything in order.
    Caller caller(SIZE_MAX, Ms(100));
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads, {8192, Ms(1000)});
    std::string all;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20000; ++i) {
      if (!stream.line(std::to_string(i))) break;
      all += std::to_string(i) + "\n";
    }
    expect(stream.finish() && caller.text() == all, "stream: a slow caller gets every token in order");
    expect(std::chrono::steady_clock::now() - start > Ms(2000), "stream: though it took longer than a stall may");
  }
  {  // A caller that takes less than a write's worth at a time: seen by the bytes it leaves unread, whatever the program does.
    Caller caller;
    std::ostream out(&caller);
    std::atomic<int> given_up{0};
    std::atomic<size_t> unread{1000};
    AnswerStream stream(out, [&] { ++given_up, caller.hold(false); }, {64, Ms(600)}, {[&] { return unread.load(); }, nullptr});
    caller.hold(true);
    stream.line("record");
    for (int i = 0; i < 20; ++i) std::this_thread::sleep_for(Ms(100)), --unread;
    expect(given_up == 0, "stream: a caller that takes a byte now and then is not given up");
    for (int i = 0; i < 500 && given_up == 0; ++i) std::this_thread::sleep_for(Ms(10));
    expect(given_up == 1 && !stream.finish(), "stream: when it stops it is, though nobody waits for it");
  }
  {  // Where the system tells no such number, a full pipe gets single bytes.
    Caller caller;
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads, {64, Ms(5000)}, {nullptr, [] { return size_t{1}; }});
    const std::string line(200, 'a');
    expect(stream.line(line) && stream.finish() && caller.text() == line + "\n" && caller.largest() == 1,
           "stream: a byte at a time arrives whole");
  }
  {  // A message waits for nobody.
    Caller caller;
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads, {32, Ms(5000)});
    caller.hold(true);
    const bool first = stream.offer(std::string(31, 'a')), second = stream.offer("b");
    caller.hold(false);
    expect(first && !second && stream.finish() && caller.text() == std::string(31, 'a') + "\n",
           "stream: a message that finds no room is dropped whole");
  }
  {  // A line larger than what may wait: its first part waits here, the rest with the program, and it arrives whole.
    Caller caller;
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads, {32, Ms(5000)});
    caller.hold(true);
    const std::string first(31, 'a'), second(63, 'b'), third(200, 'c');
    expect(stream.line(first), "stream: a line that fits is taken at once");
    auto rest = std::async(std::launch::async, [&] { return stream.line(second); });
    expect(rest.wait_for(Ms(250)) == std::future_status::timeout, "stream: 64 bytes do not wait in a queue of 32 that is full");
    caller.hold(false);
    expect(rest.get() && stream.line(third) && stream.finish() && caller.text() == first + "\n" + second + "\n" + third + "\n",
           "stream: lines larger than the queue arrive whole and in order");
  }
  {  // A message larger than what may wait, and nobody reads: held, and given up like any other after one wait.
    Caller caller;
    std::ostream out(&caller);
    std::atomic<int> given_up{0};
    AnswerStream stream(out, [&] { ++given_up, caller.hold(false); }, {32, Ms(300)});
    caller.hold(true);
    const auto start = std::chrono::steady_clock::now();
    const bool taken = stream.offer(std::string(100, 'a'));
    expect(taken && !stream.finish() && given_up == 1, "stream: a message larger than the queue waits for its reader");
    const auto took = std::chrono::steady_clock::now() - start;
    expect(took >= Ms(300) && took < Ms(3000), "stream: and as long as the limit says");
  }
  {  // It comes behind what waits already, also where that runs over the end of the queue and back to its start.
    Caller caller;
    std::ostream out(&caller);
    AnswerStream stream(out, reader_reads, {32, Ms(5000)});
    const std::string first(20, 'a'), second(24, 'b'), large(5000, 'c');
    stream.line(first);
    for (int i = 0; i < 1000 && caller.text().size() < 21; ++i) std::this_thread::sleep_for(Ms(5));
    caller.hold(true);
    const bool taken = stream.line(second) && stream.offer(large);
    caller.hold(false);
    expect(taken && stream.finish() && caller.text() == first + "\n" + second + "\n" + large + "\n",
           "stream: a message larger than the queue comes behind what waits, in order");
  }
  // The messages of a program, at its own limit: `words` are said and the end begins while nobody reads, and then all is read.
  const auto said = [](const std::vector<std::string>& words) {
    Caller answers, caller;
    std::ostream out(&answers), err(&caller);
    StageOutput output("program", out, err);
    caller.hold(true);
    for (const std::string& w : words) {
      output.note(w);
      caller.await_write();  // the first is being written, and stays so, when the next is said
    }
    auto code = std::async(std::launch::async, [&] { return output.end(3); });
    std::this_thread::sleep_for(Ms(100));
    caller.hold(false);
    expect(code.get() == 3 && answers.text().empty(), "messages: the exit code is the run's");
    return caller.text();
  };
  const size_t limit = stream_limits().bytes;
  for (const size_t size : {limit - 1, limit, limit + 1, 2 * limit}) {  // each with its line end
    const std::string record(size - 1, 'r');
    expect(said({record}) == record + "\n", "messages: one of " + std::to_string(size) + " bytes arrives whole");
  }
  {  // The failed answer's record comes right behind "the link is still down", which may not be written yet.
    const std::string record(limit, 'r'), fits(limit - 1, 'f');
    expect(said({"down", record}) == "down\n" + record + "\n", "messages: a large one behind a short one arrives");
    expect(said({fits, record}) == fits + "\n" + record + "\n", "messages: and behind all that may wait");
    const std::string lost = "program: messages left out because too many were unread or memory ran out: ";
    expect(said({record, "b", record, "c"}) == record + "\n" + lost + "3\n",
           "messages: one large one is held, and the reader is told how many were left out");
    expect(said({"down", fits, "c"}) == "down\nc\n" + lost + "1\n", "messages: one that fits the limit keeps to it");
  }
  {  // What the header says of the largest answer at the default context: any id, gap and digest at its longest.
    Answer a;
    a.tokens.assign(65536, 154829);
    a.picks.assign(65536, {154829, -1.17549435e-38f, UINT64_MAX});
    const size_t size = streamed(a, answer_line({}, {}, a).dump()).size();
    expect(size < size_t{4} << 20 && stream_limits().bytes == size_t{8} << 20 && stream_limits().stall == std::chrono::minutes(5),
           "stream: a whole answer fits: " + std::to_string(size) + " bytes");
  }
  expect(pair.generate(p, gen(20)).tokens == standin::reference(kModel, p, 20), "stream: the next answer is whole");
}

void test_reuse_hit_miss_partial() {
  ReusePair r;
  const auto a = prompt_of(30, 7);
  r.run(a, 0, "reuse: first prompt (a miss)");
  // Shares 27 positions with a: resumes from 24, the largest state at most 27 (8, 16, 24 were stored).
  const auto b = spliced(a, 27, 40, 11);
  r.run(b, 24, "reuse: hit, shares 27 of 30");
  // b again: its own states up to 40 are stored, but its last position always runs: resumes from 32.
  r.run(b, 32, "reuse: the same prompt again");
  // A shorter shared prefix: 13 positions, so 8.
  r.run(spliced(a, 13, 20, 12), 8, "reuse: partial prefix of 13");
  // Fewer than one stride shared: a miss.
  r.run(spliced(a, 7, 20, 13), 0, "reuse: 7 shared, below the first state");
  r.run(prompt_of(25, 40), 0, "reuse: nothing shared");
  // A prompt that ends exactly on a stored state: the state before it.
  r.run(std::vector<uint32_t>(a.begin(), a.begin() + 24), 16, "reuse: a stored prefix as the whole prompt");
  // Single process with reuse: the same rule without the exchange.
  Standin solo(0, 1, kReuseChunk);
  PrefixReuse rs(solo, 1 << 20, kReuseStride);
  Driver d(solo, nullptr, &rs);
  d.generate(a, gen(5));
  const uint64_t before = solo.rows_run();
  const Answer s = d.generate(b, gen(5));
  expect(s.reused == 24 && solo.rows_run() - before == 40 - 24 + 4 && s.tokens == standin::reference(kModel, b, 5),
         "reuse: single process resumes from 24 and equals the reference");
  for (int i = 0; i < 100 && (r.st0.open_count() || r.s1->model.open_count()); ++i) std::this_thread::sleep_for(Ms(5));
  expect(r.st0.open_count() == 0 && r.s1->model.open_count() == 0, "reuse: both stages free finished conversations");
}

// The store's bound: whatever is asked, it never holds more than its budget, in the tree's account and in the region;
// the least recently used prefixes go first.
void test_reuse_bound() {
  bool threw = false;
  try {
    Standin t(0, 0, kReuseChunk);
    PrefixReuse bad(t, 1 << 20, 6);  // not a multiple of the chunk
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "reuse bound: a stride off the chunk grid is refused");
  threw = false;
  try {
    Standin t(0, 0, kReuseChunk);
    PrefixReuse bad(t, 100, kReuseStride);  // below one state
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "reuse bound: a budget below one state is refused");
  // One 30-position prompt stores 3 states (3 x 256) and 24 positions (24 x 64): 2,304 bytes; 4,096 holds one.
  const size_t budget = 4096;
  ReusePair r(budget, budget);
  const auto a = prompt_of(30, 21);
  r.run(a, 0, "reuse bound: a");
  r.run(spliced(a, 29, 33, 22), 24, "reuse bound: a's prefix is held");
  r.run(prompt_of(30, 23), 0, "reuse bound: c, unrelated, evicts a's oldest leaves");
  bool within = r.r0->bytes() <= budget && r.r0->region_in_use() <= budget && r.s1->reuse->bytes() <= budget &&
                r.s1->reuse->region_in_use() <= budget;
  std::mt19937 rng(7);
  std::vector<uint32_t> last;
  for (int i = 0; i < 30; ++i) {
    const size_t n = 9 + rng() % 40;  // up to 48 positions: 6 states and 48 positions, 4,608 bytes, above the budget
    auto p = prompt_of(n, 100 + uint32_t(i));
    if (p[0] == a[0]) p[0] = (p[0] + 1) % 50;  // nothing of a: a's prefixes only age
    last = p;
    const Answer x = r.pair->generate(p, gen(3));
    within = within && x.end == Answer::End::kMaxNew && x.tokens == standin::reference(kModel, p, 3) &&
             r.r0->bytes() <= budget && r.r0->region_in_use() <= budget && r.s1->reuse->bytes() <= budget &&
             r.s1->reuse->region_in_use() <= budget;
  }
  expect(within, "reuse bound: 30 more prompts, every answer right and both stores within " +
                     std::to_string(budget) + " bytes (stage 0 holds " + std::to_string(r.r0->bytes()) + ")");
  // Evicting does not stop storing: the last prompt is held on both stages.
  const Answer h = r.pair->generate(last, gen(3));
  expect(h.reused >= kReuseStride && h.tokens == standin::reference(kModel, last, 3),
         "reuse bound: after the evictions the last prompt (" + std::to_string(last.size()) + " positions) resumes from " +
             std::to_string(h.reused));
  // a was used least recently: it is gone (or only partly there); the answer is still right.
  const Answer again = r.pair->generate(a, gen(5));
  expect(again.reused < 24 && again.tokens == standin::reference(kModel, a, 5),
         "reuse bound: a after the others resumes from " + std::to_string(again.reused) + " (evicted) and is right");
}

// A stage of the real model's sizes without its memory: what the store's budget holds is counted, no byte is copied.
class SizedStage final : public StageModel {
 public:
  SizedStage(size_t state, size_t kv) : state_(state), kv_(kv) {}
  uint32_t row_bytes() const override { return 4; }
  uint32_t max_rows() const override { return 512; }
  bool has_embed() const override { return true; }
  bool has_head() const override { return true; }
  void open(uint32_t) override {}
  const char* close(uint32_t) override { return nullptr; }
  bool knows(uint32_t) const override { return true; }
  uint64_t position(uint32_t) const override { return 0; }
  uint64_t max_context() const override { return 65536; }
  void run_tokens(uint32_t, const uint32_t*, uint32_t) override {}
  void run_rows(uint32_t, const uint8_t*, uint32_t) override {}
  void read_rows(uint8_t*) override {}
  std::vector<Pick> picks(uint32_t) override { return {}; }
  uint32_t vocab() const override { return 154880; }
  void rewind(uint32_t, uint64_t) override {}
  void draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) override {}
  size_t reuse_kv_bytes() const override { return kv_; }
  size_t reuse_state_bytes() const override { return state_; }
  uint32_t reuse_align() const override { return 4; }
  void* reuse_region(size_t) override { return &region_; }  // offsets from it are kept, nothing is read or written

 private:
  size_t state_, kv_;
  uint8_t region_ = 0;
};

// The pair's stores at the engine's own spacing of states, with the real model's sizes (cut 24, three drafts): 7,680
// bytes a position on both boxes, 80,818,176 bytes a state on box 0 and 71,870,464 on box 1.
void test_reuse_pair_stores() {
  constexpr size_t kKv = 7680, kState[2] = {80818176, 71870464}, kStoreMb[2] = {1040, 704};
  constexpr uint32_t kStep = 8192;
  const auto read = [](PrefixReuse& r, const std::vector<uint32_t>& p) {  // a prefill in chunks of 512
    r.begin();
    for (uint64_t at = 512; at < p.size(); at += 512) r.after_run(0, p, at);
    r.after_run(0, p, p.size());
  };
  const auto top = [](const PrefixReuse& r, const std::vector<uint32_t>& p) {
    const auto have = r.have(p);
    return have.empty() ? 0u : have[0];
  };
  for (const int box : {0, 1}) {
    const std::string who = "reuse stores, box " + std::to_string(box) + ": ";
    SizedStage st(kState[box], kKv);
    PrefixReuse r(st, kStoreMb[box] << 20);
    for (const uint32_t seed : {1u, 2u, 3u}) {
      const auto p = prompt_of(41236, seed);
      read(r, p);
      const auto have = r.have(p);
      expect(have.size() == 5 && have.front() == 40960 && have.back() == kStep,
             who + "all of a conversation of 41,236 tokens is held, whatever was read before it: " +
                 std::to_string(have.size()) + " points up to " + std::to_string(top(r, p)));
    }
    expect(r.region_in_use() <= r.budget(), who + "within its budget");
    // The longest prompt that a step does not cover, and the first that it does: the last token always runs.
    for (const uint32_t step : {kStep, 2 * kStep, 40960u}) {
      const auto over = prompt_of(step + 1, 100 + step);
      read(r, over);
      const std::vector<uint32_t> at(over.begin(), over.end() - 1), under(over.begin(), over.end() - 2);
      expect(top(r, over) == step && top(r, at) == step - kStep && top(r, under) == step - kStep,
             who + "a prompt of " + std::to_string(step + 1) + " tokens resumes at " + std::to_string(top(r, over)) +
                 ", of one less at " + std::to_string(top(r, at)) + ", of two less at " + std::to_string(top(r, under)));
    }
    // Two conversations do not fit: the older one keeps at most a part.
    const auto a = prompt_of(41236, 4), b = prompt_of(41236, 5);
    read(r, a), read(r, b);
    expect(top(r, b) == 40960 && top(r, a) < 40960,
           who + "a second long conversation takes the first one's room (" + std::to_string(top(r, a)) + ")");
    // Two that begin alike, as every chat does: the first one's opening run stays under the second, a step of positions
    // more (60 MiB). Box 1 has 16 MiB less than that needs in a store of 688 MiB.
    const auto alike = [](uint32_t seed) {
      auto p = prompt_of(41236, seed);
      std::fill_n(p.begin(), 8, 50u);
      return p;
    };
    PrefixReuse two(st, kStoreMb[box] << 20);
    read(two, alike(7)), read(two, alike(8));
    expect(top(two, alike(8)) == 40960, who + "the second of two conversations that begin alike is held up to " +
                                             std::to_string(top(two, alike(8))));
    if (box == 1) {
      PrefixReuse less(st, size_t(688) << 20);
      read(less, alike(7)), read(less, alike(8));
      expect(top(less, alike(8)) < 40960, who + "688 MiB hold it only up to " + std::to_string(top(less, alike(8))));
    }
  }
  for (const int shared : {0, 1, 8, 60, 600, 3000, 5000, 8000, 9000}) {
    SizedStage model(kState[0], kKv);
    PrefixReuse store(model, size_t(2048) << 20, 2048);
    for (uint32_t seed = 1; seed <= 10; ++seed) {
      auto text = prompt_of(41236, seed);
      std::fill_n(text.begin(), shared, 50u);
      read(store, text);
      expect(top(store, text) == 40960 && store.region_in_use() <= store.budget(),
             "reuse stores: the latest text fits after " + std::to_string(seed - 1) +
             " others with a common prefix of " + std::to_string(shared));
    }
  }
  // A store too small for the conversation keeps its beginning and refuses its last state.
  SizedStage st(kState[1], kKv);
  PrefixReuse small(st, size_t(642) << 20);
  const auto p = prompt_of(41236, 6);
  read(small, p);
  expect(top(small, p) == 32768, "reuse stores: 642 MiB on box 1 hold it up to " + std::to_string(top(small, p)));
}

// A repeated prompt at the engine's own spacing: it resumes at the last step below its length and answers as uncached.
void test_reuse_engine_step() {
  constexpr uint32_t kStep = 8192;
  for (const uint32_t n : {kStep - 1, kStep, kStep + 1, kStep + 700, 2 * kStep, 2 * kStep + 1}) {
    Standin st(0, 1, 512);
    PrefixReuse r(st, size_t(4) << 20);
    Driver d(st, nullptr, &r);
    const auto p = prompt_of(n, n);
    const Answer first = d.generate(p, gen(4));
    const uint64_t before = st.rows_run();
    const Answer again = d.generate(p, gen(4));
    const uint32_t want = (n - 1) / kStep * kStep;
    expect(first.reused == 0 && again.reused == want && st.rows_run() - before == n - want + 3 &&
               again.tokens == standin::reference(kModel, p, 4) && same_digests(first, again),
           "reuse step: a prompt of " + std::to_string(n) + " tokens again resumes at " + std::to_string(again.reused) +
               " (want " + std::to_string(want) + "), the answer as uncached");
  }
}

// A restart of either box empties its store: the next prompt resumes from 0 (the points both hold), right; the one
// after it is cached again on both.
void test_reuse_restart() {
  ReusePair r(1 << 20, 1 << 20, true, true);
  const auto a = prompt_of(30, 31);
  const auto b = spliced(a, 27, 40, 32);
  r.run(a, 0, "reuse restart: a");
  const uint16_t had = r.s1->link->port();
  r.door->lead_to(0);
  r.s1.reset();
  // Another program takes the port stage 1 had, and tries the one stage 0 dials (#2138).
  Squatter took(had), named(r.port);
  expect(!named.bound(), "reuse restart: nobody else can take the port stage 0 dials while stage 1 is away");
  r.s1 = std::make_unique<Stage1>(r.k1, r.k0, 0, kReuseChunk, false, std::chrono::microseconds{}, 1 << 20,
                                  kReuseStride);
  r.door->lead_to(r.s1->link->port());
  expect(r.s1->link->wait_up(Ms(5000)) && r.l0->wait_up(Ms(5000)),
         "reuse restart: the link comes back to the new stage 1");
  r.run(b, 0, "reuse restart: stage 1 restarted, stage 0 holds a: resumes from 0");
  r.run(spliced(b, 39, 44, 33), 32, "reuse restart: both hold b again");
  r.pair.reset();
  r.r0.reset();
  r.r0 = std::make_unique<PrefixReuse>(r.st0, 1 << 20, kReuseStride);
  r.pair = std::make_unique<Driver>(r.st0, r.l0.get(), r.r0.get());
  r.run(spliced(b, 39, 44, 34), 0, "reuse restart: stage 0 restarted, stage 1 holds b: resumes from 0");
  r.run(spliced(b, 39, 44, 35), 32, "reuse restart: both hold it again");
}

// An OPEN with the prompt's ids larger than one fragment (4 KiB here; 256 KiB on the pair, about 37,000 ids) arrives
// whole, RESUME and all.
void test_reuse_fragmented_open() {
  g_fragment = 4096;
  {
    ReusePair r;
    const auto a = prompt_of(2000, 51);  // the OPEN's JSON is about 6.6 KB: two fragments
    r.run(a, 0, "reuse, fragmented OPEN: a (2,000 positions)");
    r.run(spliced(a, 1990, 2010, 52), 1984, "reuse, fragmented OPEN: shares 1,990");
  }
  g_fragment = 0;
}

// The cache-sensitive oracle: with every earlier cache value feeding the rows, a resumed answer still equals the
// uncached one, and a restore that corrupts a single earlier position's value (3 of 24) is seen in the digests.
void test_reuse_kv_oracle() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 61);
    r.run(a, 0, "reuse, cache-sensitive: a");
    r.run(spliced(a, 27, 40, 62), 24, "reuse, cache-sensitive: shares 27 with a");
    const auto c = spliced(a, 27, 44, 63);
    r.st0.corrupt_restore_pos = 3;
    const Answer bad = r.pair->generate(c, gen(12));
    r.st0.corrupt_restore_pos = -1;
    const Answer good = r.one->generate(c, gen(12));
    expect(bad.reused == 24 && bad.end == Answer::End::kMaxNew && !same_digests(bad, good),
           "reuse, cache-sensitive: a restore with position 3's cache value corrupted changes the digests");
  }
  g_kv_sensitive = false;
}

// Stage 0 by hand on its own link: OPENs and ROWS as the driver sends them, for tests of what stage 1 accepts.
struct RawStage0 {
  OwnKey k0 = key(), k1 = key();
  std::unique_ptr<Stage1> s1;
  std::unique_ptr<Link> l0;
  Standin st0;
  std::map<uint32_t, std::vector<Message>> inbox;  // answers read while waiting for another session's
  explicit RawStage0(size_t budget1, Drafter drafter1 = {}, std::function<void(const StageServer&)> on_run = {},
                     Link::Decode stage_decode = decode, Link::Decode driver_decode = decode,
                     Link::Write driver_write = SSL_write, uint32_t chunk1 = kReuseChunk)
      : st0(0, 0, std::max(chunk1, kReuseChunk)) {
    s1 = std::make_unique<Stage1>(k1, k0, 0, chunk1, false, std::chrono::microseconds{}, budget1, kReuseStride,
                                  std::move(drafter1), std::move(on_run), stage_decode);
    l0 = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()), std::move(driver_write), driver_decode);
    l0->wait_up(Ms(3000));
  }
  Code send(Kind kind, uint32_t session, uint64_t step, uint32_t flags, std::vector<uint8_t> payload = {},
            uint32_t rows = 0) {
    if (!session) return Code::kPeerLost;  // the link refused the OPEN: there is no conversation to send for
    Header h;
    h.kind = kind;
    h.session = session;
    h.step = step;
    h.flags = flags;
    h.rows = rows;
    return l0->send(l0->epoch(), h, std::move(payload), Ms(1000));
  }
  void open(uint32_t session, uint32_t flags, uint64_t step, const std::string& json) {
    send(Kind::Open, session, step, flags, std::vector<uint8_t>(json.begin(), json.end()));
  }
  // The next answer for `session` within `wait`; false if none came.
  bool answer(uint32_t session, Ms wait, Message* m) {
    const auto until = std::chrono::steady_clock::now() + wait;
    while (true) {
      auto& q = inbox[session];
      if (!q.empty()) {
        *m = q.front();
        q.erase(q.begin());
        return true;
      }
      const auto left = std::chrono::duration_cast<Ms>(until - std::chrono::steady_clock::now());
      Event ev;
      if (left.count() <= 0 || !l0->next(&ev, left)) return false;
      if (ev.type == Event::Type::kMessage) inbox[ev.msg.h.session].push_back(ev.msg);
    }
  }
  // Stage 0's rows of prompt[pos, pos + n) for `session` (computed here), sent as one ROWS frame.
  void rows(uint32_t session, const std::vector<uint32_t>& prompt, uint64_t pos, uint32_t n, bool send_it) {
    st0.run_tokens(session, prompt.data() + pos, n);
    std::vector<uint8_t> out(size_t(n) * kModel.row_bytes);
    st0.read_rows(out.data());
    if (send_it) send(Kind::Rows, session, pos, pos + n == prompt.size() ? flag::kFinal : 0, std::move(out), n);
  }
};

std::string offer(size_t prompt_tokens, const std::vector<uint32_t>& have, const std::vector<uint32_t>& tokens,
                  uint32_t stride = kReuseStride) {
  return nlohmann::json{{"prompt_tokens", prompt_tokens},
                        {"reuse", {{"stride", stride}, {"have", have}, {"tokens", tokens}}}}
      .dump();
}

// The same with drafts: `draft` a step, the driver's context.
std::string drafted_offer(size_t prompt_tokens, const std::vector<uint32_t>& have, const std::vector<uint32_t>& tokens,
                          uint32_t draft, uint64_t context = 4096) {
  nlohmann::json j = nlohmann::json::parse(offer(prompt_tokens, have, tokens));
  j["draft"] = draft;
  j["context"] = context;
  return j.dump();
}

uint32_t error_code(const Message& m) {
  uint32_t c = 0;
  if (m.h.kind == Kind::Error && m.payload.size() >= 4) std::memcpy(&c, m.payload.data(), 4);
  return c;
}

// A stage 1 without reuse still answers an OPEN that carries the reuse fields (resume from 0) instead of leaving
// stage 0 waiting; the pair tool's manifest keeps such a pair from connecting at all. A RESUME OPEN whose drafts are
// not exactly the offer's two members is refused there too (ERROR protocol, opening nothing), as by a stage with a store.
void test_reuse_stage1_off() {
  {
    ReusePair r(1 << 20, 0, false);
    const auto a = prompt_of(30, 41);
    r.run(a, 0, "reuse, stage 1 without: a");
    r.run(spliced(a, 27, 40, 42), 0, "reuse, stage 1 without: resumes from 0, right");
  }
  RawStage0 r(0);
  const auto p = prompt_of(30, 43);
  nlohmann::json j = nlohmann::json::parse(offer(30, {}, p));
  j["draft"] = 3;
  const std::string with_draft = j.dump();
  const std::vector<uint8_t> drafted = open_payload(p, 3, 4096);  // the drafted OPEN's payload, ids after the JSON
  struct Try {
    uint32_t session;
    std::vector<uint8_t> payload;
    std::string what;
  };
  const auto bytes = [](const std::string& x) { return std::vector<uint8_t>(x.begin(), x.end()); };
  const std::string reuse_tail = R"("reuse":{"stride":8,"have":[],"tokens":[]}})";
  const Try tries[] = {
      {300, bytes(with_draft), "the offer with \"draft\":3 and no \"context\""},
      {301, drafted, "a drafted OPEN's payload (K = 3, the ids after the JSON)"},
      {303, bytes(R"({"prompt_tokens":30.0,"draft":3,)" + reuse_tail), "\"draft\" after \"prompt_tokens\":30.0"},
      {304, bytes(R"({"context":"x","draft":3})"), "\"draft\" after \"context\":\"x\""},
      {305, bytes(R"({"prompt_tokens":1,"prompt_tokens":1,"draft":3})"), "\"draft\" after a repeated key"}};
  for (const Try& t : tries) {
    r.send(Kind::Open, t.session, 0, flag::kResume, t.payload);
    Message m;
    const bool got = r.answer(t.session, Ms(2000), &m);
    const std::string why = got && m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : "";
    expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol &&
               why.find("not exactly") != std::string::npos && r.s1->model.open_count() == 0,
           std::string("reuse, stage 1 without: a RESUME OPEN with drafts in another form is refused by ERROR protocol, opening "
                       "nothing: ") + t.what + " (" + why + ")");
  }
  r.open(306, flag::kResume, 0, offer(30, {}, p));
  Message m;
  const bool acked = r.answer(306, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
  expect(acked && r.s1->model.open_count() == 1, "reuse, stage 1 without: the offer without drafts is answered by ACK 0");
  r.send(Kind::Close, 306, 0, 0);
}

// Stage 1 admits an OPEN only when its RESUME flag, payload and step agree: a flagged OPEN with missing or
// inconsistent reuse fields gets ERROR at once and holds nothing; an unflagged OPEN is the old exchange whatever its
// payload holds (no answer, no restore).
void test_reuse_open_checks() {
  g_context = 4096;
  {
    RawStage0 r(1 << 20);
    const auto p = prompt_of(30, 91);
    struct Bad {
      const char* what;
      uint64_t step;
      std::string json;
    };
    const std::vector<uint32_t> long_ids(5000, 7);
    std::vector<Bad> bad = {
        {"no reuse fields", 0, "{\"prompt_tokens\":30}"},
        {"not JSON", 0, "{\"prompt_tokens\":"},
        {"29 ids for 30 tokens", 0, offer(30, {}, std::vector<uint32_t>(p.begin(), p.end() - 1))},
        {"step 8 with nothing named", 8, offer(30, {}, p)},
        {"a point off the grid (6)", 6, offer(30, {6}, p)},
        {"points not largest first", 8, offer(30, {8, 16}, p)},
        {"a point not below the prompt (32)", 32, offer(30, {32}, p)},
        {"step 16 against the largest point 8", 16, offer(30, {8}, p)},
        {"another stride (16)", 0, offer(30, {}, p, 16)},
    };
    // Wire values by JSON type and range, checked before conversion: a fraction or a number past 32 bits would
    // otherwise convert into a valid stride, id or point (8.5 -> 8, 2^32 + 8 -> 8, -1 -> 2^32 - 1).
    const auto edited = [&](uint64_t step, const std::vector<uint32_t>& have,
                            const std::function<void(nlohmann::json&)>& edit) {
      nlohmann::json j = nlohmann::json::parse(offer(30, have, p));
      edit(j);
      return Bad{"", step, j.dump()};
    };
    const uint64_t past32 = uint64_t(1) << 32;
    std::vector<std::pair<const char*, Bad>> typed = {
        {"a fractional stride (8.5)", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["stride"] = 8.5; })},
        {"a stride of 8.0", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["stride"] = 8.0; })},
        {"a stride of 2^32 + 8", edited(0, {}, [&](nlohmann::json& j) { j["reuse"]["stride"] = past32 + 8; })},
        {"prompt_tokens 30.0", edited(0, {}, [](nlohmann::json& j) { j["prompt_tokens"] = 30.0; })},
        {"prompt_tokens -30", edited(0, {}, [](nlohmann::json& j) { j["prompt_tokens"] = -30; })},
        {"an id of 2^32 + id", edited(0, {}, [&](nlohmann::json& j) { j["reuse"]["tokens"][3] = past32 + p[3]; })},
        {"an id of -1", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"][3] = -1; })},
        {"an id of 7.5", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"][3] = 7.5; })},
        {"a point of 2^32 + 8", edited(8, {8}, [&](nlohmann::json& j) { j["reuse"]["have"][0] = past32 + 8; })},
        {"a point of 8.0", edited(8, {8}, [](nlohmann::json& j) { j["reuse"]["have"][0] = 8.0; })},
        {"tokens not an array", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["tokens"] = "abc"; })},
        {"have not an array", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["have"] = 8; })},
        {"an extra top-level field", edited(0, {}, [](nlohmann::json& j) { j["model"] = "x"; })},
        {"an extra reuse field", edited(0, {}, [](nlohmann::json& j) { j["reuse"]["chunk"] = 4; })},
        {"more points than the grid holds", edited(0, {}, [](nlohmann::json& j) {
           j["reuse"]["have"] = std::vector<uint32_t>(1000, 8);
         })},
    };
    for (auto& [what, b] : typed) {
      b.what = what;
      bad.push_back(b);
    }
    uint32_t session = 100;
    for (const Bad& b : bad) {
      r.open(++session, flag::kResume, b.step, b.json);
      Message m;
      const bool got = r.answer(session, Ms(2000), &m);
      expect(got && Code(error_code(m)) == Code::kProtocol,
             std::string("reuse OPEN checks: ") + b.what + ": ERROR protocol (got " +
                 (got ? kind_name(m.h.kind) : "nothing") + ")");
      if (got && m.h.kind != Kind::Error) r.send(Kind::Close, session, 0, 0);  // each case starts with nothing open
    }
    // A prompt longer than stage 1's context: ERROR context_limit, nothing opened.
    r.open(++session, flag::kResume, 0, offer(5000, {}, long_ids));
    Message over;
    expect(r.answer(session, Ms(2000), &over) && Code(error_code(over)) == Code::kContextLimit,
           "reuse OPEN checks: 5,000 tokens against a context of 4,096: ERROR context_limit");
    // Unflagged, with reuse fields naming 8: the old exchange, no answer to the OPEN; its first chunk runs at 0.
    r.open(++session, 0, 0, offer(30, {8}, p));
    Message m;
    const bool early = r.answer(session, Ms(300), &m);
    r.st0.open(session);
    r.rows(session, p, 0, kReuseChunk, true);
    const bool acked = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    expect(!early && acked, std::string("reuse OPEN checks: an unflagged OPEN is not answered") +
                                (early ? " (it was)" : "") + " and its first chunk at 0 runs");
    r.send(Kind::Close, session, 0, 0);
    // A consistent flagged OPEN: ACK at 0.
    r.open(++session, flag::kResume, 0, offer(30, {}, p));
    const bool ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    for (int i = 0; i < 100 && r.s1->model.open_count() != 1; ++i) std::this_thread::sleep_for(Ms(10));
    expect(ok && r.s1->model.open_count() == 1,
           "reuse OPEN checks: a consistent OPEN gets ACK 0; refused OPENs hold nothing (" +
               std::to_string(r.s1->model.open_count()) + " open, want 1)");
  }
  g_context = 1 << 20;
}

// Two live conversations on stage 1, their chunks interleaved, in a store that holds about one of them: each
// evicts the other's older points while it runs. Both answers equal the uncached run, and a third conversation
// resumes from what is left, right.
void test_reuse_interleaved() {
  g_kv_sensitive = true;
  {
    const size_t budget = 4096;  // a 40-position prompt stores 4 states and 32 positions: 3,072 bytes
    RawStage0 r(budget);
    Standin whole(0, 1, kReuseChunk);
    Driver one(whole, nullptr);
    const auto a = prompt_of(40, 95), b = prompt_of(40, 96);
    const std::vector<uint32_t> ids[2] = {a, b};
    for (uint32_t s : {1u, 2u}) {
      r.open(s, flag::kResume, 0, offer(40, {}, ids[s - 1]));
      r.st0.open(s);
    }
    bool acks = true;
    Message m;
    for (uint32_t s : {1u, 2u}) acks = acks && r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    Pick last[2];
    bool right = acks;
    for (uint64_t pos = 0; pos < 40; pos += kReuseChunk) {
      for (uint32_t s : {1u, 2u}) {
        r.rows(s, ids[s - 1], pos, kReuseChunk, true);
        const bool final_chunk = pos + kReuseChunk == 40;
        std::vector<Pick> picks;
        right = right && r.answer(s, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
        if (right && final_chunk) right = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1;
        if (right && final_chunk) last[s - 1] = picks[0];
      }
    }
    const bool within = r.s1->reuse->bytes() <= budget && r.s1->reuse->region_in_use() <= budget;
    for (uint32_t s : {1u, 2u}) {
      const Answer u = one.generate(ids[s - 1], gen(1));
      right = right && !u.picks.empty() && u.picks[0].token == last[s - 1].token &&
              u.picks[0].digest == last[s - 1].digest;
      r.send(Kind::Close, s, 0, 0);
      r.st0.close(s);
    }
    expect(right && within, "reuse interleaved: two live conversations through evictions equal the uncached run, "
                            "the store within " + std::to_string(budget) + " bytes");
    // A third resumes b's prefix from the largest point stage 1 still holds.
    const auto c = spliced(b, 37, 40, 97);
    r.open(3, flag::kResume, 32, offer(40, {32, 24, 16, 8}, c));
    r.st0.open(3);
    const bool ack = r.answer(3, Ms(2000), &m) && m.h.kind == Kind::Ack;
    const uint64_t at = ack ? m.h.step : 0;
    bool third = ack && at >= kReuseStride;
    for (uint64_t pos = 0; third && pos < 40; pos += kReuseChunk) {
      r.rows(3, c, pos, kReuseChunk, pos >= at);
      if (pos < at) continue;
      const bool final_chunk = pos + kReuseChunk == 40;
      std::vector<Pick> picks;
      third = r.answer(3, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
      if (third && final_chunk) {
        const Answer u = one.generate(c, gen(1));
        third = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1 && picks[0].digest == u.picks[0].digest;
      }
    }
    expect(third, "reuse interleaved: a third conversation resumes from " + std::to_string(at) + ", right");
  }
  g_kv_sensitive = false;
}

// Eviction while two conversations are live: a's points, stored before b's OPEN, are pushed out by b's points while a
// is still open (b's OPEN starts a later epoch, so a's leaves are no longer protected); both answers equal the
// uncached run. Budget 3,072 bytes: one 40-token prompt's four points (768 bytes each), a's two must go.
void test_reuse_live_evict() {
  g_kv_sensitive = true;
  {
    RawStage0 r(3072);
    Standin whole(0, 1, kReuseChunk);
    Driver one(whole, nullptr);
    const auto a = prompt_of(40, 101), b = prompt_of(40, 102);
    Message m;
    const auto open = [&](uint32_t s, const std::vector<uint32_t>& p) {
      r.open(s, flag::kResume, 0, offer(40, {}, p));
      r.st0.open(s);
      return r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
    };
    Pick last[2];
    const auto run = [&](uint32_t s, const std::vector<uint32_t>& p, uint64_t from, uint64_t to) {
      bool ok = true;
      for (uint64_t pos = from; ok && pos < to; pos += kReuseChunk) {
        r.rows(s, p, pos, kReuseChunk, true);
        const bool final_chunk = pos + kReuseChunk == p.size();
        std::vector<Pick> picks;
        ok = r.answer(s, Ms(2000), &m) && m.h.kind == (final_chunk ? Kind::Token : Kind::Ack);
        if (ok && final_chunk) ok = decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1;
        if (ok && final_chunk) last[s - 1] = picks[0];
      }
      return ok;
    };
    bool right = open(1, a) && run(1, a, 0, 16);
    const std::vector<uint32_t> held_a = r.s1->reuse->have(a);
    expect(right && held_a == std::vector<uint32_t>{16, 8}, "reuse live evict: a's points 16 and 8 are held, a open");
    right = right && open(2, b) && run(2, b, 0, 40);
    const std::vector<uint32_t> after_b = r.s1->reuse->have(a), held_b = r.s1->reuse->have(b);
    expect(right && after_b.empty() && held_b == std::vector<uint32_t>{32, 24, 16, 8},
           "reuse live evict: b's points pushed a's out while a is open (a holds " + std::to_string(after_b.size()) +
               ", b " + std::to_string(held_b.size()) + ")");
    right = right && run(1, a, 16, 40);
    const bool within = r.s1->reuse->bytes() <= 3072 && r.s1->reuse->region_in_use() <= 3072;
    for (uint32_t s : {1u, 2u}) {
      const Answer u = one.generate(s == 1 ? a : b, gen(1));
      right = right && !u.picks.empty() && u.picks[0].token == last[s - 1].token &&
              u.picks[0].digest == last[s - 1].digest;
      r.send(Kind::Close, s, 0, 0);
      r.st0.close(s);
    }
    expect(right && within, "reuse live evict: both live answers equal the uncached run, the store within budget");
  }
  g_kv_sensitive = false;
}

// A reused prompt's prefill ROWS end at the offered length: a full chunk that crosses it is refused before it runs,
// the exact remainder runs.
void test_reuse_rows_bound() {
  RawStage0 r(1 << 20);
  const auto p32 = prompt_of(32, 103);
  const std::vector<uint32_t> p30(p32.begin(), p32.begin() + 30);
  uint32_t session = 200;
  for (const uint32_t last_rows : {4u, 2u}) {
    ++session;
    r.open(session, flag::kResume, 0, offer(30, {}, p30));
    r.st0.open(session);
    Message m;
    bool ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack;
    for (uint64_t pos = 0; ok && pos < 28; pos += kReuseChunk) {
      r.rows(session, p30, pos, kReuseChunk, true);
      ok = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack;
    }
    r.rows(session, last_rows == 4 ? p32 : p30, 28, last_rows, true);
    const bool got = ok && r.answer(session, Ms(2000), &m);
    if (last_rows == 4) {
      expect(got && Code(error_code(m)) == Code::kProtocol,
             std::string("reuse rows bound: rows [28, 32) of a 30-token prompt: ERROR protocol (got ") +
                 (got ? kind_name(m.h.kind) : "nothing") + ")");
    } else {
      expect(got && m.h.kind == Kind::Token, "reuse rows bound: rows [28, 30) end the prompt and answer a token");
    }
    r.send(Kind::Close, session, 0, 0);
    r.st0.close(session);
  }
}

// A copy into the store that fails fails its answer, and leaves the store as if it had not been tried: the retry
// equals the uncached run (no half-copied point is offered) and the region holds what the store accounts.
void test_reuse_copy_fail() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 71);
    r.st0.fail_state_in = 0;
    const Answer f = r.pair->generate(a, gen(12));
    std::this_thread::sleep_for(Ms(100));
    expect(f.end == Answer::End::kFailed && r.r0->region_in_use() == r.r0->bytes(),
           "reuse copy fail: a failed state copy fails the answer (" + f.why + "); region " +
               std::to_string(r.r0->region_in_use()) + " = store " + std::to_string(r.r0->bytes()) + " bytes");
    r.run(a, 0, "reuse copy fail: the retry after a failed state copy");
    const auto c = prompt_of(30, 72);
    r.st0.fail_kv_in = 0;
    const Answer g = r.pair->generate(c, gen(12));
    std::this_thread::sleep_for(Ms(100));
    expect(g.end == Answer::End::kFailed && r.r0->region_in_use() == r.r0->bytes(),
           "reuse copy fail: a failed cache copy fails the answer and gives its space back; region " +
               std::to_string(r.r0->region_in_use()) + " = store " + std::to_string(r.r0->bytes()) + " bytes");
    r.run(c, 0, "reuse copy fail: the retry after a failed cache copy");
  }
  g_kv_sensitive = false;
}

// A restore that fails, on either stage or on a single process, costs the consult its reuse and nothing else: the same
// generate() reads the whole prompt and gives the uncached answer, and the next one resumes again.
void test_reuse_restore_fail() {
  g_kv_sensitive = true;
  {
    ReusePair r;
    const auto a = prompt_of(30, 81);
    r.run(a, 0, "reuse restore fail: a");
    // Both hold 8, 16 and 24: a failure at 24 goes to 0, not to 16.
    r.s1->model.fail_restores = 1;
    r.run(spliced(a, 27, 40, 82), 0, "reuse restore fail: stage 1 fails");
    r.run(spliced(a, 27, 40, 83), 24, "reuse restore fail: the consult after stage 1's failure");
    r.st0.fail_restores = 1;
    r.run(spliced(a, 27, 40, 84), 0, "reuse restore fail: stage 0 fails, stage 1 already resumed");
    r.run(spliced(a, 27, 40, 85), 24, "reuse restore fail: the consult after stage 0's failure");
    // More in a row than stage 1 holds conversations: an abandoned one left open there would refuse the rest.
    for (uint32_t i = 0; i < StageServer::kMaxSessions + 2; ++i) {
      r.st0.fail_restores = 1;
      r.run(spliced(a, 27, 40, 90 + i), 0, "reuse restore fail: stage 0's failure " + std::to_string(i + 1) + " in a row");
    }
    r.run(a, 24, "reuse restore fail: a resumes after all of them");
    for (int i = 0; i < 100 && (r.st0.open_count() || r.s1->model.open_count()); ++i) std::this_thread::sleep_for(Ms(5));
    expect(r.st0.open_count() == 0 && r.s1->model.open_count() == 0,
           "reuse restore fail: no conversation is left behind (stage 0 holds " + std::to_string(r.st0.open_count()) +
               ", stage 1 " + std::to_string(r.s1->model.open_count()) + ")");
    Standin solo(0, 1, kReuseChunk);
    PrefixReuse rs(solo, 1 << 20, kReuseStride);
    Driver d(solo, nullptr, &rs);
    d.generate(a, gen(12));
    const auto b = spliced(a, 27, 40, 86);
    solo.fail_restores = 1;
    const Answer f = d.generate(b, gen(12)), again = d.generate(b, gen(12)), plain = r.one->generate(b, gen(12));
    expect(f.end == Answer::End::kMaxNew && f.reused == 0 && same_digests(f, plain) && again.reused == 32 &&
               same_digests(again, plain) && solo.open_count() == 0,
           "reuse restore fail: a single process reads the prompt again (" + f.why + "), then resumes at " +
               std::to_string(again.reused));
  }
  g_kv_sensitive = false;
}

// Work that failed after its answer's last read belongs to that request: it ends with oom and the next one gives the
// whole answer. Each stage waits for it once a request, not once a step: the driver's at the end, the head's only in an
// answer without room for a draft, before that answer leaves.
void test_end_oom() {
  const uint32_t K = 3;
  const OwnKey k0 = key(), k1 = key();
  const auto p = prompt_of(9, 41);
  const auto ref = standin::reference(kModel, p, 12);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), ref.begin(), ref.end());
  for (const bool paired : {false, true}) {
    for (const uint32_t draft : {0u, K}) {
      for (const uint32_t max_new : {1u, 12u}) {
        for (const bool full : {false, true}) {  // the answer's last token takes the context's last position
          const std::string what = std::string("end oom, ") + (paired ? "pair" : "one process") + ", " +
                                   std::to_string(draft) + " drafts, " + std::to_string(max_new) + " tokens" +
                                   (full ? ", to the context's end" : "");
          const uint64_t limit = full ? p.size() + max_new - 1 : 1000;
          Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, mixed(truth));
          s1.model.set_max_context(limit);
          std::unique_ptr<Link> link;
          if (paired) link = std::make_unique<Link>(config(0, false, k0, k1, s1.link->port()));
          expect(!paired || link->wait_up(Ms(3000)), what + ": the link comes up");
          Standin st(0, paired ? 0 : 1, 4, false, {}, paired ? Drafter{} : mixed(truth));
          st.set_max_context(limit);
          Driver d(st, link.get());
          const GenerateConfig g = drafted(max_new, draft);
          const std::vector<uint32_t> want(ref.begin(), ref.begin() + max_new);
          const auto good = [&](const Answer& a) { return a.end == Answer::End::kMaxNew && a.tokens == want; };
          const Answer first = d.generate(p, g);
          const int head = paired ? s1.model.settles.load() : st.settles - st.ends;
          expect(good(first) && st.ends == 1 && (full && draft ? head == 1 || head == 2 : head == 0),
                 what + ": the driver's stage waits once, the head's " + std::to_string(head) + " times");
          st.fail_ends = 1;
          const Answer lost = d.generate(p, g);
          const Answer next = d.generate(p, g);
          expect(lost.end == Answer::End::kFailed && lost.code == Code::kOom && good(next),
                 what + ": the driver's failure is its own request's: " + lost.why + ", then " + next.why);
          if (full && draft) {
            Standin& m = paired ? s1.model : st;
            m.fail_settles = 1;
            const Answer early = d.generate(p, g);
            const Answer after = d.generate(p, g);
            expect(early.end == Answer::End::kFailed && early.code == Code::kOom && early.tokens.size() < max_new &&
                       good(after),
                   what + ": the head's failure is its own request's: " + early.why + ", then " + after.why);
          }
          expect(observed([&] { return !st.open_count() && !s1.model.open_count(); }), what + ": all closed");
        }
      }
    }
  }
}

// This thread gets no memory from here to allow_memory().
void refuse_memory() { g_fail_fired = 0, g_fail_nth = 1, g_fail_on = true, g_fail_thread = std::this_thread::get_id(); }
void allow_memory() { g_fail_thread = std::thread::id{}, g_fail_on = false, g_fail_nth = 0; }

// What a stage's program has to say when no memory can be had at its very end: every line arrives or is counted, by
// ~Driver, by ~StageServer, by the queue and by StageOutput::end. A conversation is left to those two when what its run
// throws is no std::exception, which leaves generate() and run().
void test_last_words_without_memory() {
  const auto p = prompt_of(9, 41);
  const std::string lost = "program: messages left out because too many were unread or memory ran out: ";
  const auto without = [](const std::string& what, const std::function<void()>& f) {
    bool threw = false;
    refuse_memory();
    try {
      f();
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    allow_memory();
    expect(!threw, what + ": no memory is no exception");
  };
  // A driver (stage 0) or a stage's server (1) that ends with a failed close nobody was told of; `say` is its Say.
  const auto ends = [&](int stage, const std::string& what, const Say& say, const std::function<void()>& then) {
    Standin first(0, stage ? 0 : 1, 4), last(1, 1, 4);
    Standin& failing = stage ? last : first;
    failing.fail_closes = 1;
    if (stage == 0) {
      first.before_tokens = [&] {
        if (first.rows_run() > p.size() + 2) throw 1;
      };
      auto d = std::make_unique<Driver>(first, nullptr, nullptr, say);
      try {
        d->generate(p, gen(12));
        expect(false, what + ": the fault leaves generate()");
      } catch (int) {
      }
      without(what, [&] { d.reset(), then(); });
    } else {
      const OwnKey k0 = key(), k1 = key();
      Link listen(config(1, true, k1, k0, 0));
      last.set_on_run([] { throw 1; });
      auto server = std::make_unique<StageServer>(last, listen, StageServer::kMaxSessions, nullptr, nullptr, say);
      bool left = false;
      std::thread serving([&] {
        try {
          server->run();
        } catch (int) {
          left = true;
        }
      });
      Link link(config(0, false, k0, k1, listen.port()));
      Driver d(first, &link, nullptr, to_the_log);
      expect(link.wait_up(Ms(3000)), what + ": the link comes up");
      auto g = gen(12);
      g.chunk_deadline = g.decode_deadline = Ms(300);
      const Answer a = d.generate(p, g);
      server->stop();
      serving.join();
      expect(left && a.end == Answer::End::kFailed, what + ": the fault leaves run()");
      without(what, [&] { server.reset(), then(); });
    }
    expect(!failing.fail_closes && !failing.open_count(), what + ": the conversation is closed");
  };
  for (const int stage : {0, 1}) {
    const std::string who = stage ? "last words, the stage's end" : "last words, the driver's end";
    {
      Caller answers, caller;
      std::ostream out(&answers), err(&caller);
      StageOutput output("program", out, err);
      int code = -1;
      ends(stage, who, [&](const auto& l) { output.note(l); }, [&] { code = output.end(3); });
      expect(code == 3 && caller.text() == "glm53 stage " + std::to_string(stage) + ": conversation 1: its last work failed (no release)\n",
             who + ": the line arrives: \"" + caller.text() + "\"");
    }
    {  // The queue itself needs memory for a line larger than its limit.
      Caller caller;
      std::ostream err(&caller);
      AnswerStream stream(err, reader_reads, {32, Ms(5000)});
      ends(stage, who + ", in the queue", [&](const auto& l) { stream.offer(l); }, [] {});
      expect(stream.left_out() == 1 && stream.finish() && caller.text().empty(), who + ": the queue counts the line it left out");
    }
  }
  {
    Caller answers, caller;
    std::ostream out(&answers), err(&caller);
    StageOutput output("program", out, err);
    const std::string record(stream_limits().bytes, 'r'), next = "next";
    int code = -1;
    without("last words, a large message", [&] { output.note(record); });
    without("last words, the next message", [&] { output.note(next); });
    without("last words, the end", [&] { code = output.end(3); });
    expect(code == 3 && caller.text() == "next\n" + lost + "1\n",
           "last words: a message without memory is counted: \"" + caller.text().substr(0, 200) + "\"");
  }
  {
    Caller caller;
    std::ostream out(nullptr), err(&caller);
    StageOutput output("program", out, err);
    output.answer("an answer");
    int code = -1;
    without("last words, no reader of the answers", [&] { code = output.end(0); });
    expect(code == StageOutput::kLostExit && caller.text() == "program: the caller stopped reading before the end\n",
           "last words: a lost answer is said: \"" + caller.text() + "\"");
  }
}

#ifndef _WIN32
// A release that fails is one line of the stage it failed on, through the queue of its program's messages. While the
// log's reader is paused and another message fills the pipe, the conversation is gone on every stage, links are lost and
// made anew, the next answers are whole and drivers and stages end. Once the reader goes on, every line is there.
void test_release_log() {
  const auto p = prompt_of(9, 41);
  const auto ref = standin::reference(kModel, p, 12);
  const auto good = [&](const Answer& a) { return a.end == Answer::End::kMaxNew && a.tokens == ref; };
  const auto line = [](int stage, uint32_t id) {
    return "glm53 stage " + std::to_string(stage) + ": conversation " + std::to_string(id) +
           ": its last work failed (no release)";
  };
  const auto is = [](const std::string& got, const std::string& want, const std::string& what) {
    expect(got == want, what + ": the log says \"" + got + "\"");
  };
  const auto to = [](LogPipe& log) { return Say([&log](const auto& l) { log.say(l); }); };
  const auto stage1 = [&](const OwnKey& k1, const OwnKey& k0, const Say& say) {
    return std::make_unique<Stage1>(k1, k0, 0, 4, false, std::chrono::microseconds{}, 0, 0, Drafter{},
                                    std::function<void(const StageServer&)>{}, decode, say);
  };
  // `end` returns while the reader is paused; one that waits is a failure, and the reader lets it go on.
  const auto in_time = [&](LogPipe& log, const std::function<void()>& end, const std::string& what) {
    auto done = std::async(std::launch::async, end);
    expect(done.wait_for(Ms(3000)) == std::future_status::ready, what + " does not wait for the log's reader");
    while (done.wait_for(Ms(5)) != std::future_status::ready) log.line(Ms(5));
    done.get();
  };
  const OwnKey k0 = key(), k1 = key();
  for (const int failed : {1, 3})
  for (const bool lost : {false, true}) {  // the conversation ends by its CLOSE, or on the link's thread with the link
    const std::string what = "release log, " + std::to_string(failed) + (lost ? " with a lost link" : " by CLOSE");
    LogPipe log;
    const auto s1 = stage1(k1, k0, to(log));
    Standin st(0, 0, 4);
    auto link = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
    auto d = std::make_unique<Driver>(st, link.get(), nullptr, to(log));
    expect(link->wait_up(Ms(3000)), what + ": the link comes up");
    log.pause();
    s1->model.fail_closes = failed;
    if (lost) st.before_tokens = [&] {
      if (st.rows_run() > p.size() + 2) link->abort_epoch(link->epoch());
    };
    const Answer a = d->generate(p, gen(12));
    st.before_tokens = {};
    expect(lost ? a.end == Answer::End::kFailed && a.code == Code::kPeerLost : good(a), what + ": the answer " + a.why);
    expect(observed([&] { return !s1->model.open_count() && s1->model.fail_closes == failed - 1; }),
           what + ", the reader paused: the conversation is gone");
    d.reset();
    link = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
    expect(link->wait_up(Ms(3000)), what + ", the reader paused: a new link comes up");
    d = std::make_unique<Driver>(st, link.get(), nullptr, to(log));
    for (int i = 0; i < 2; ++i) expect(good(d->generate(p, gen(12))), what + ", the reader paused: the next answer is whole");
    expect(observed([&] { return !s1->model.open_count() && !s1->model.fail_closes; }), what + ": all closed");
    expect(log.full(), what + ": the reader was paused all the time");
    is(log.line(), line(1, 1), what);
    for (uint32_t id = 1; id < uint32_t(failed); ++id) is(log.line(), line(1, id), what + ", on the new link");
    expect(good(d->generate(p, gen(12))), what + ": the answer after the line is whole");
    is(log.rest(), "", what + ", the next answers");
  }
  {
    // The link's thread closes them: it may not allocate, so the server's says the line, and there is one for all.
    const std::string what = "release log, three conversations with their link";
    LogPipe log;
    std::atomic<std::thread::id> by{};
    const auto s1 = stage1(k1, k0, [&](const auto& l) { by = std::this_thread::get_id(), log.say(l); });
    auto link = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
    expect(link->wait_up(Ms(3000)), what + ": the link comes up");
    s1->model.fail_closes = 3;
    for (int i = 0; i < 3; ++i) {
      Header open;
      open.kind = Kind::Open;
      uint32_t id = 0;
      expect(link->open(link->epoch(), open, {}, &id) == Code::kNone, what + ": OPEN " + std::to_string(i + 1));
    }
    expect(observed([&] { return s1->model.open_count() == 3; }), what + ": all are open");
    link.reset();
    is(log.line(), line(1, 1) + " (and 2 more)", what);
    expect(by.load() == s1->thread.get_id(), what + ": the server's thread says it");
    is(log.rest(), "", what + ", nothing more");
  }
  {
    const std::string what = "release log, a middle stage";
    LogPipe log;
    Chain chain(3, 0, {}, false, to(log));
    ChainStage &middle = *chain.nodes[1], &last = *chain.nodes[2];
    const auto want = standin::reference({kModel.row_bytes, 3, kModel.vocab}, p, 6);
    log.pause();
    middle.model.fail_closes = 1;
    const Answer a = chain.generate(p, 6);
    expect(a.tokens == want && chain.released() && !middle.model.fail_closes && !last.model.open_count(),
           what + ", the reader paused: the CLOSE has reached the last stage");
    expect(chain.generate(p, 6).tokens == want, what + ", the reader paused: the next answer is whole");
    is(log.line(), line(1, 1), what);
    is(log.rest(), "", what + ", the next answer");
  }
  {
    const std::string what = "release log, the driver's stage";
    LogPipe log;
    Standin st(0, 1, 4);
    Driver d(st, nullptr, nullptr, to(log));
    log.pause();
    st.fail_closes = 1;
    st.before_tokens = [&] {
      if (st.rows_run() > p.size() + 2) throw std::runtime_error("a fault");
    };
    in_time(log, [&] {
      const Answer a = d.generate(p, gen(12));
      st.before_tokens = {};
      expect(a.end == Answer::End::kFailed && a.why == "stage 0: a fault", what + ": the failed answer: " + a.why);
      expect(good(d.generate(p, gen(12))), what + ": the next answer is whole");
    }, what + ", both answers");
    is(log.line(), line(0, 1), what + ", without another request");
    // The release at an answer's end can still fail it: that is the answer's failure, not a line.
    st.fail_closes = 1;
    const Answer b = d.generate(p, gen(12));
    expect(b.end == Answer::End::kFailed && b.why == "stage 0: a request's work: no release",
           what + ": a release that fails before the answer leaves: " + b.why);
    expect(good(d.generate(p, gen(12))), what + ": the next answer is whole");
    is(log.rest(), "", what + ", the next answers");
  }
  {
    const std::string what = "release log, a stage that stops";
    LogPipe log;
    auto s1 = stage1(k1, k0, to(log));
    Link link(config(0, false, k0, k1, s1->link->port()));
    Standin st(0, 0, 4);
    Driver d(st, &link, nullptr, to(log));
    expect(link.wait_up(Ms(3000)), what + ": the link comes up");
    s1->model.fail_closes = 1;
    st.before_tokens = [&] {
      if (st.rows_run() > p.size() + 2) s1.reset();
    };
    expect(d.generate(p, gen(12)).end == Answer::End::kFailed, what + ": the answer fails");
    is(log.line(), line(1, 1), what);
    is(log.rest(), "", what + ", nothing more");
  }
  // A driver that ends, or is made anew after a lost link, before the reader goes on.
  for (const bool paired : {false, true}) {
    const std::string what = std::string("release log, a driver that ends, ") + (paired ? "its link lost" : "one process");
    LogPipe log;
    const auto s1 = stage1(k1, k0, to(log));
    std::unique_ptr<Link> link;
    if (paired) link = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
    expect(!paired || link->wait_up(Ms(3000)), what + ": the link comes up");
    Standin st(0, paired ? 0 : 1, 4);
    auto d = std::make_unique<Driver>(st, link.get(), nullptr, to(log));
    log.pause();
    st.fail_closes = 1;
    st.before_tokens = [&] {
      if (st.rows_run() <= p.size() + 2) return;
      if (!paired) throw std::runtime_error("a fault");
      link->abort_epoch(link->epoch());
    };
    Answer a;
    in_time(log, [&] { a = d->generate(p, gen(12)); }, what + ": the failed answer");
    st.before_tokens = {};
    expect(a.end == Answer::End::kFailed && !st.open_count() && !st.fail_closes, what + ": the answer fails, " + a.why);
    in_time(log, [&] { d.reset(); }, what + ": its end");
    expect(log.full(), what + ": the reader was paused all the time");
    is(log.line(), line(0, 1), what + ", the reader goes on after it");
    expect(!paired || link->wait_up(Ms(3000)), what + ": the link comes up again");
    d = std::make_unique<Driver>(st, link.get(), nullptr, to(log));
    expect(good(d->generate(p, gen(12))), what + ": the next driver's answer is whole");
    d.reset();
    is(log.rest(), "", what + ", the next driver");
  }
  enum class Stop { kReads, kPaused, kNoMemory };
  for (const Stop stop : {Stop::kReads, Stop::kPaused, Stop::kNoMemory}) {
    const std::string what = std::string("release log, run() after stop(), ") +
                             (stop == Stop::kReads ? "the reader reads" : stop == Stop::kPaused ? "the reader paused"
                                                                                               : "no memory for the line");
    LogPipe log;
    Link listen(config(1, true, k1, k0, 0));
    Standin last(1, 1, 4), st(0, 0, 4);
    auto server = std::make_unique<StageServer>(last, listen, StageServer::kMaxSessions, nullptr, nullptr, to(log));
    std::thread serving([&] { server->run(); });
    Link link(config(0, false, k0, k1, listen.port()));
    Driver d(st, &link, nullptr, to(log));
    expect(link.wait_up(Ms(3000)), what + ": the link comes up");
    if (stop == Stop::kPaused) log.pause();
    if (stop == Stop::kNoMemory) last.on_failed_close = refuse_memory;
    last.fail_closes = 1;
    st.before_tokens = [&] {
      if (st.rows_run() <= p.size() + 2 || !serving.joinable()) return;
      server->stop();
      serving.join();
    };
    Answer a;
    in_time(log, [&] { a = d.generate(p, gen(12)); }, what + ": the stop");
    if (serving.joinable()) server->stop(), serving.join();
    expect(a.end == Answer::End::kFailed && !last.open_count() && !last.fail_closes, what + ": the stop ends the answer");
    expect(stop != Stop::kNoMemory || g_fail_on, what + ": there was none");
    allow_memory();
    is(log.rest(), line(1, 1) + "\n", what + ", at its return");
    in_time(log, [&] { server.reset(); }, what + ": the stage's end");
    is(log.rest(), "", what + ", at the stage's end");
  }
  {  // From the failed close on the thread has no memory at all.
    const std::string what = "release log, no memory for the line";
    LogPipe log;
    Standin st(0, 1, 4);
    st.on_failed_close = refuse_memory;
    auto d = std::make_unique<Driver>(st, nullptr, nullptr, to(log));
    st.fail_closes = 1;
    st.before_tokens = [&] {
      if (st.rows_run() > p.size() + 2) throw std::runtime_error("a fault");
    };
    const Answer a = d->generate(p, gen(12));
    const bool denied = g_fail_on;
    allow_memory();
    st.before_tokens = {};
    expect(a.end == Answer::End::kFailed && a.why == "stage 0: a fault" && denied,
           what + ": the answer keeps its own failure: " + a.why);
    is(log.rest(), line(0, 1) + "\n", what);
    expect(good(d->generate(p, gen(12))), what + ": the next answer is whole");
    d.reset();
    is(log.rest(), "", what + ", the next answer and the driver's end");
  }
  for (const int stage : {0, 1}) {  // the session whose restore failed is closed too, and its release may fail
    const std::string what = "release log, stage " + std::to_string(stage) + "'s failed restore";
    LogPipe log;
    std::function<void()> take_model;
    std::future<void> probe;
    ReusePair r(1 << 20, 1 << 20, true, false, [&](std::string_view text) {
      if (text.starts_with("context reuse: restoring")) {
        probe = std::async(std::launch::async, take_model);
        expect(probe.wait_for(Ms(3000)) == std::future_status::ready, what + ": model is free before reporting");
      }
      log.say(text);
    });
    take_model = [&] {
      if (stage) {
        std::lock_guard lock((*r.s1->server).*Private<std::mutex StageServer::*>::get());
      } else {
        std::lock_guard lock((*r.pair).*Private<Turns Driver::*>::get());
      }
    };
    const auto a = prompt_of(30, 81);
    r.run(a, 0, what + ": the first prompt");
    expect(observed([&] { return !r.s1->model.open_count(); }), what + ": it is closed");
    Standin& m = stage ? r.s1->model : r.st0;
    m.fail_closes = 1;
    m.fail_restores = 1;
    r.run(spliced(a, 27, 40, 82), 0, what);
    expect(log.line().rfind("context reuse: restoring 24 positions failed", 0) == 0, what + ": the restore's line");
    if (probe.valid()) probe.get();
    is(log.line(), line(stage, 2), what);
    r.run(spliced(a, 27, 40, 83), 24, what + ": the next prompt");
    is(log.rest(), "", what + ", the next prompt");
  }
}
#endif

// A stage without device memory for a session answers oom on either stage, at the conversation's start as after a failed
// restore, with the device's text; the next request resumes from the same store. Without a store (the default) too: the
// next request reads its whole prompt.
void test_open_oom() {
  ReusePair r;
  const auto p = prompt_of(24, 5);
  r.run(p, 0, "open oom: the first answer");
  Standin solo(0, 1, kReuseChunk);
  PrefixReuse store(solo, 1 << 20, kReuseStride);
  Driver alone(solo, nullptr, &store);
  alone.generate(p, gen(12));
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1(k1, k0, 0, kReuseChunk);
  Link link(config(0, false, k0, k1, s1.link->port()));
  expect(link.wait_up(Ms(3000)), "open oom: the pair without a store is up");
  Standin first(0, 0, kReuseChunk);
  Driver plain(first, &link), plain_alone(r.whole, nullptr);
  struct {
    const char* name;
    Standin& model;
    Driver& driver;
    bool stored;
  } stages[] = {{"stage 1", r.s1->model, *r.pair, true},
                {"stage 0", r.st0, *r.pair, true},
                {"one process", solo, alone, true},
                {"stage 1 without a store", s1.model, plain, false},
                {"stage 0 without a store", first, plain, false},
                {"one process without a store", r.whole, plain_alone, false}};
  for (auto& s : stages) {
    for (const bool again : {false, true}) {
      if (again && !s.stored) continue;  // nothing to restore
      if (again) s.model.fail_reopen = true, s.model.fail_restores = 1;
      else s.model.fail_opens = 1;
      const Answer a = s.driver.generate(p, gen(12));
      const bool freed = observed([&] { return !r.st0.open_count() && !r.s1->model.open_count() && !solo.open_count() &&
                                              !s1.model.open_count() && !first.open_count() && !r.whole.open_count(); });
      const Answer next = s.driver.generate(p, gen(12));
      expect(a.end == Answer::End::kFailed && a.code == Code::kOom && a.tokens.empty() &&
                 a.why.find("open: session state: out of device memory") != std::string::npos && freed &&
                 next.end == Answer::End::kMaxNew && next.reused == (s.stored ? 16 : 0) && next.tokens == standin::reference(kModel, p, 12),
             std::string("open oom: ") + s.name + (again ? ", after a failed restore: " : ", at the start: ") +
                 ragon::link::code_name(a.code) + " (" + a.why + "), the next answer resumes at " + std::to_string(next.reused));
    }
  }
}

// Stage 1 takes a prompt with reuse in chunks shorter than its own, as they come while two conversations are under way,
// and stores its points from them. A chunk over a line of its grid would pass a point by: refused.
void test_reuse_chunk_change() {
  ReusePair r;
  const auto a = prompt_of(30, 81);
  r.run(a, 0, "reuse chunk: a, chunk 4");
  {
    Standin other(0, 0, 2);
    PrefixReuse ro(other, 1 << 20, kReuseStride);
    Driver d(other, r.l0.get(), &ro);
    const auto b = spliced(a, 27, 40, 82);
    const Answer x = d.generate(b, gen(12));
    expect(x.tokens == standin::reference(kModel, b, 12), "reuse chunk: chunks of 2 at a stage 1 of 4 (" + x.why + ")");
    // A stride that both chunks divide, so the OPEN passes and the second chunk, [3, +3), is what stage 1 refuses.
    const OwnKey k0 = key(), k1 = key();
    Stage1 s1(k1, k0, 0, kReuseChunk, false, {}, 1 << 20, 24);
    Link link(config(0, false, k0, k1, s1.link->port()));
    expect(link.wait_up(Ms(3000)), "reuse chunk: the pair of 3 and 4 is up");
    Standin odd(0, 0, 3);
    PrefixReuse r3(odd, 1 << 20, 24);
    Driver d3(odd, &link, &r3);
    const Answer y = d3.generate(b, gen(12));
    expect(y.end == Answer::End::kFailed && y.code == Code::kProtocol &&
               y.why.find("rows [3, +3) cross a line of this stage's chunk grid of 4") != std::string::npos,
           "reuse chunk: chunks of 3 cross the lines of 4 and are refused (" + y.why + ")");
  }
  std::this_thread::sleep_for(Ms(100));
  r.run(spliced(a, 27, 40, 83), 24, "reuse chunk: the chunk-4 stage 0 still resumes from 24");
}

// A stage of recurrent layers only (no per-position cache, GLM-5.3 cut inside its KDA layers): the store keeps
// states alone. Prompts that share prefixes and diverge anywhere (splits), through constant eviction: every answer
// equals the uncached run and each region holds exactly the bytes its store accounts.
void test_reuse_state_only() {
  g_kv_bytes = 0;
  {
    const size_t budget = 4 * 256;  // four states
    ReusePair r(budget, budget);
    std::mt19937 rng(11);
    std::vector<std::vector<uint32_t>> seen;
    bool right = true, held = true;
    int resumed = 0;
    for (int i = 0; i < 80; ++i) {
      std::vector<uint32_t> p;
      if (!seen.empty() && rng() % 4) {
        const auto& h = seen[rng() % seen.size()];
        const size_t keep = 1 + rng() % h.size();
        p = spliced(h, keep, keep + 1 + rng() % 24, 200 + uint32_t(i));
      } else {
        p = prompt_of(9 + rng() % 40, 300 + uint32_t(i));
      }
      seen.push_back(p);
      const Answer x = r.pair->generate(p, gen(4));
      const Answer y = r.one->generate(p, gen(4));
      right = right && x.end == Answer::End::kMaxNew && same_digests(x, y);
      resumed += x.reused > 0;
      for (int k = 0; k < 100 && r.s1->model.open_count(); ++k) std::this_thread::sleep_for(Ms(2));
      held = held && r.r0->region_in_use() == r.r0->bytes() && r.s1->reuse->region_in_use() == r.s1->reuse->bytes() &&
             r.r0->bytes() <= budget && r.s1->reuse->bytes() <= budget;
    }
    expect(right, "reuse, states only: 80 prompts sharing prefixes, every answer equals the uncached run (" +
                      std::to_string(resumed) + " resumed)");
    expect(held && resumed >= 10, "reuse, states only: each region holds exactly what its store accounts, within " +
                                      std::to_string(budget) + " bytes");
  }
  g_kv_bytes = 64;
}

// A stage of recurrent layers only: a state copy that fails stores no run for its prefix. Such a run would hold no
// budget bytes, so no eviction would ever take it; 20 failed first consults of distinct prompts leave stage 0's tree
// at its 3 runs. Earlier states stay usable, and a retry stores and resumes.
void test_reuse_state_only_copy_fail() {
  g_kv_bytes = 0;
  {
    ReusePair r;
    const auto a = prompt_of(30, 91);
    r.run(a, 0, "reuse state-only copy fail: first prompt (stores 8, 16, 24)");
    const int stored = r.r0->nodes();
    bool failed = true;
    for (uint32_t i = 0; i < 20; ++i) {
      r.st0.fail_state_in = 0;
      const Answer f = r.pair->generate(prompt_of(30, 400 + i), gen(4));
      std::this_thread::sleep_for(Ms(100));
      failed = failed && f.end == Answer::End::kFailed;
    }
    expect(failed && stored == 3 && r.r0->nodes() == stored && r.r0->region_in_use() == r.r0->bytes(),
           "reuse state-only copy fail: 20 failed state copies of distinct prompts leave stage 0's tree at " +
               std::to_string(stored) + " runs (holds " + std::to_string(r.r0->nodes()) + ")");
    // Sharing a's first 20 positions: resumes from 16, its copy at 24 fails; a's run [16, 24) stays, cut at 20.
    r.st0.fail_state_in = 0;
    const Answer s = r.pair->generate(spliced(a, 20, 30, 92), gen(4));
    std::this_thread::sleep_for(Ms(100));
    expect(s.end == Answer::End::kFailed && r.r0->nodes() == stored + 1,
           "reuse state-only copy fail: a failed copy after a shared prefix keeps only the cut (" +
               std::to_string(r.r0->nodes()) + " runs)");
    r.run(a, 24, "reuse state-only copy fail: the earlier prompt still resumes from 24");
    const auto f0 = prompt_of(30, 400);
    r.run(f0, 0, "reuse state-only copy fail: the retry of a failed prompt");
    r.run(f0, 24, "reuse state-only copy fail: the retried prompt resumes from 24");
  }
  g_kv_bytes = 64;
}

// --reuse-mb: a whole non-negative decimal number of MiB whose bytes fit; the plan plus the budget must fit too.
void test_reuse_budget_input() {
  expect(reuse_budget_bytes("0") == 0 && reuse_budget_bytes("4096") == (size_t(4096) << 20),
         "reuse budget: 0 and 4096 MiB are read");
  for (const char* bad : {"", "-1", "12abc", " 12", "+5", "0x10", "1e3", "18446744073709551615", "17592186044416"}) {
    bool refused = false;
    try {
      reuse_budget_bytes(bad);
    } catch (const std::exception&) {
      refused = true;
    }
    expect(refused, std::string("reuse budget: --reuse-mb '") + bad + "' is refused");
  }
  bool over = false;
  try {
    plan_with_reuse(std::numeric_limits<size_t>::max() - 5, size_t(1) << 20);
  } catch (const std::overflow_error&) {
    over = true;
  }
  expect(over, "reuse budget: a plan plus a budget past the largest size is refused");
  // The admission decision itself: the largest budget plus a 1-byte plan lies in size_t's last MiB, where rounding
  // up by adding 1 MiB - 1 wraps to 0 MiB and would load. It must refuse even with a huge MemAvailable.
  const size_t biggest = reuse_budget_bytes(std::to_string(std::numeric_limits<size_t>::max() >> 20));
  const size_t total = plan_with_reuse(1, biggest);
  expect(!refuse_load(long(1) << 40, total).empty(), "reuse budget: the guard refuses a plan in size_t's last MiB");
  expect(refuse_load(10240 + 5121, (size_t(5120) << 20) + 1).empty() &&
             !refuse_load(10240 + 5120, (size_t(5120) << 20) + 1).empty(),
         "reuse budget: the guard rounds a partial MiB up (5 GiB + 1 byte needs 5,121 MiB)");
}

int open_count(RawStage0& r, int want);

// The truths of a test's prompts (prompt + answer): the draft model proposes the next tokens of the one it is in.
struct Truths {
  std::mutex mu;
  std::vector<std::vector<uint32_t>> all;
  void add(std::vector<uint32_t> t) {
    std::lock_guard<std::mutex> l(mu);
    all.push_back(std::move(t));
  }
};
Drafter known(std::shared_ptr<Truths> truths) {
  return [truths](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    std::fill(out, out + k, 0u);
    std::lock_guard<std::mutex> l(truths->mu);
    for (const auto& t : truths->all) {
      if (t.size() <= seen.size() || !std::equal(seen.begin(), seen.end(), t.begin() + 1)) continue;
      for (uint32_t i = 0; i < k && seen.size() + 1 + i < t.size(); ++i) out[i] = t[seen.size() + 1 + i];
      return;
    }
  };
}

// Drafts and reuse together, on a pair or in one process, against a cold drafted run and an undrafted one.
struct DraftReuse {
  std::shared_ptr<Truths> truths = std::make_shared<Truths>();
  uint32_t chunk, K;
  Standin plain, cold, st0;
  std::unique_ptr<Stage1> s1;
  std::unique_ptr<Link> l0;
  std::unique_ptr<PrefixReuse> r0;
  std::unique_ptr<Driver> d, d_plain, d_cold;
  DraftReuse(bool pair, uint32_t chunk, uint32_t K, bool reuse1 = true)
      : chunk(chunk), K(K), plain(0, 1, chunk), cold(0, 1, chunk, false, {}, known(truths)),
        st0(0, pair ? 0 : 1, chunk, false, {}, pair ? Drafter{} : known(truths)) {
    if (pair) {
      const OwnKey k0 = key(), k1 = key();
      s1 = std::make_unique<Stage1>(k1, k0, 0, chunk, false, std::chrono::microseconds{}, reuse1 ? 1 << 20 : 0, kReuseStride,
                                    known(truths));
      l0 = std::make_unique<Link>(config(0, false, k0, k1, s1->link->port()));
      l0->wait_up(Ms(3000));
    }
    r0 = std::make_unique<PrefixReuse>(st0, 1 << 20, kReuseStride);
    d = std::make_unique<Driver>(st0, l0.get(), r0.get());
    d_plain = std::make_unique<Driver>(plain, nullptr);
    d_cold = std::make_unique<Driver>(cold, nullptr);
  }
  Standin& head() { return s1 ? s1->model : st0; }
  // The answer to `p` with k drafts equals the undrafted one, its proposals the cold run's, and the head's draft layer
  // the cold run's at every point from the resumed one on.
  void run(const std::vector<uint32_t>& p, uint32_t want_reused, const std::string& what, uint32_t k) {
    const Answer u = d_plain->generate(p, gen(12));
    std::vector<uint32_t> t = p;
    t.insert(t.end(), u.tokens.begin(), u.tokens.end());
    truths->add(t);
    const Answer a = d->generate(p, drafted(12, k)), c = d_cold->generate(p, drafted(12, k));
    const uint32_t sa = head().last_opened, sc = cold.last_opened;
    std::string wrong;
    for (uint64_t n = std::max(want_reused, kReuseStride); k && n <= p.size(); n += kReuseStride) {
      const auto x = head().layer_at(sa, n), y = cold.layer_at(sc, n);
      if (!x || !y || !(*x == *y)) wrong += " " + std::to_string(n);
    }
    expect(a.end == Answer::End::kMaxNew && a.tokens == u.tokens && same_digests(a, u),
           what + ": the undrafted run's tokens and digests" + (a.why.empty() ? "" : " (" + a.why + ")"));
    expect(a.reused == want_reused, what + ": resumed at " + std::to_string(a.reused) + " (want " +
                                        std::to_string(want_reused) + ")");
    expect(a.proposed == c.proposed && a.proposed.size() == (k ? size_t(a.steps) + 1 : 0) && wrong.empty(),
           what + ": the cold run's proposals and draft layer" + (wrong.empty() ? "" : " (another layer at" + wrong + ")"));
  }
  void run(const std::vector<uint32_t>& p, uint32_t want_reused, const std::string& what) { run(p, want_reused, what, K); }
};

struct Sensitive {
  Sensitive() { g_kv_sensitive = g_draft_sensitive = true; }
  ~Sensitive() { g_kv_sensitive = g_draft_sensitive = false; }
};

struct DraftShape {
  uint32_t chunk, K;
};
constexpr DraftShape kDraftShapes[] = {{2, 1}, {4, 3}, {8, 3}};

std::string shape_name(const char* test, bool pair, const DraftShape& x) {
  return std::string(test) + (pair ? ", pair" : ", one process") + ", chunk " + std::to_string(x.chunk) + ", K " +
         std::to_string(x.K) + ": ";
}

// A drafted prompt resumes, and its draft layer is then the one that read the whole prompt, wherever the prompt parts
// from the stored one.
void test_draft_reuse() {
  const Sensitive on;
  for (const bool pair : {true, false}) {
    for (const DraftShape& x : kDraftShapes) {
      const std::string at = shape_name("draft reuse", pair, x);
      DraftReuse r(pair, x.chunk, x.K);
      const auto a = prompt_of(30, 7);
      r.run(a, 0, at + "a new prompt");
      r.run(a, 24, at + "the same again");
      r.run(spliced(a, 27, 40, 11), 24, at + "parts inside the group after the point");
      r.run(spliced(a, 28, 40, 12), 24, at + "parts a group after the point");
      r.run(spliced(a, 24, 33, 13), 24, at + "parts at the point: the last row reads another token");
      r.run(spliced(a, 20, 33, 14), 16, at + "parts a group before the point");
      r.run(spliced(a, 23, 33, 15), 16, at + "parts inside the group before the point");
      // Its rows 0 to 14 come from a, row 15 reads another token: the longer prompt after it must not get a's row 15.
      const auto b = spliced(a, 16, 30, 16);
      r.run(b, 16, at + "parts at the point 8 before");
      r.run(spliced(b, 28, 40, 17), 24, at + "a longer prompt after that one");
      // The drafts of a step stand past the prompt when its last point is stored: they do not count.
      const auto c = prompt_of(24, 50);
      r.run(c, 0, at + "a new prompt that ends at a point");
      r.run(c, 16, at + "the same again: its last position always runs");
      r.run(spliced(c, 24, 40, 51), 24, at + "a longer one resumes at the end of the shorter");
      r.run(a, 24, at + "one draft a step", 1);
      r.run(a, 24, at + "without drafts", 0);
      expect(observed([&] { return r.st0.open_count() == 0 && r.head().open_count() == 0; }),
             at + "no conversation is left behind");
    }
  }
}

// A point is stored on the head's stage only with a draft layer that read the prompt up to it.
void test_draft_reuse_undrafted() {
  const Sensitive on;
  for (const bool pair : {true, false}) {
    for (const DraftShape& x : kDraftShapes) {
      const std::string at = shape_name("draft reuse after undrafted", pair, x);
      DraftReuse r(pair, x.chunk, x.K);
      const auto a = prompt_of(30, 21), b = prompt_of(30, 22);
      r.run(a, 0, at + "a without drafts", 0);
      r.run(a, 0, at + "the first with drafts reads all of a");
      r.run(a, 24, at + "the next one resumes");
      r.run(std::vector<uint32_t>(b.begin(), b.begin() + 12), 0, at + "b's first 12 with drafts");
      r.run(b, 8, at + "b without drafts resumes there", 0);
      r.run(b, 8, at + "b with drafts gets the drafted point, not a later one");
      r.run(b, 24, at + "then its last point");
    }
  }
}

// A restore that fails at any of its steps answers 0 and the prompt is read from its start; one that finds no memory, or
// whose conversation does not reopen, is oom. The store serves the next conversation either way.
void test_draft_reuse_restore_fail() {
  const Sensitive on;
  for (const bool pair : {true, false}) {
    for (const DraftShape& x : kDraftShapes) {
      DraftReuse r(pair, x.chunk, x.K);
      const auto a = prompt_of(30, 31);
      const std::string at = shape_name("draft reuse restore fail", pair, x);
      r.run(a, 0, at + "a new prompt");
      for (const RestoreStep step : {RestoreStep::kCache, RestoreStep::kState, RestoreStep::kReplay, RestoreStep::kDevice}) {
        const std::string where = at + "step " + std::to_string(int(step));
        r.head().fail_step = step;
        r.run(a, 0, where);
        r.run(a, 24, where + ", the next conversation");
        for (const bool memory : {true, false}) {
          (memory ? r.head().fail_memory : r.head().fail_reopen) = true;
          r.head().fail_step = step;
          const Answer f = r.d->generate(a, drafted(12, x.K));
          expect(f.end == Answer::End::kFailed && f.code == Code::kOom && f.tokens.empty(),
                 where + (memory ? ", no memory" : ", no reopening") + ": oom (" + code_name(f.code) + ", " + f.why + ")");
          r.head().fail_reopen = r.head().fail_memory = false;
          r.run(a, 24, where + (memory ? ", after no memory" : ", after no reopening"));
        }
      }
    }
  }
}

// The receiving stage's device runs out of memory while it restores or stores: the reply on the wire is ERROR oom, a
// restore is never acknowledged, a store that failed is empty, and the next conversation meets none of it.
void test_draft_reuse_device_oom() {
  const Sensitive on;
  for (const DraftShape& x : kDraftShapes) {
    const std::string at = shape_name("draft reuse device oom", true, x);
    const auto truths = std::make_shared<Truths>();
    RawStage0 r(1 << 20, known(truths), {}, decode, decode, SSL_write, x.chunk);
    const auto p = prompt_of(20, 71);
    uint32_t id = 0;
    const auto offered = [&](const std::vector<uint32_t>& ids, const std::vector<uint32_t>& have) {
      Message m;
      r.open(++id, flag::kResume, have.empty() ? 0 : have[0], drafted_offer(ids.size(), have, ids, x.K));
      return r.answer(id, Ms(5000), &m) ? m : Message{};
    };
    // The whole prompt in the receiver's chunks: the last reply.
    const auto read = [&](const std::vector<uint32_t>& ids, uint32_t from) {
      Message m;
      r.st0.open(id);
      for (uint32_t pos = 0; pos < ids.size(); pos += x.chunk) {
        const uint32_t n = std::min<uint32_t>(x.chunk, uint32_t(ids.size()) - pos);
        r.rows(id, ids, pos, n, pos >= from);
        if (pos < from) continue;
        if (!r.answer(id, Ms(5000), &m)) return Message{};
        if (m.h.kind == Kind::Error) break;
      }
      r.st0.close(id);
      return m;
    };
    const auto said = [](const Message& m) {
      return m.h.kind == Kind::Error ? std::string("ERROR ") + code_name(Code(error_code(m)))
                                     : std::string(kind_name(m.h.kind)) + " " + std::to_string(m.h.step);
    };
    const auto oom = [](const Message& m) { return m.h.kind == Kind::Error && Code(error_code(m)) == Code::kOom; };
    const auto fill = [&](const std::string& what) {
      const Message ack = offered(p, {}), last = read(p, 0);
      expect(ack.h.kind == Kind::Ack && ack.h.step == 0 && last.h.kind == Kind::Token,
             at + what + ": the prompt is read and answered (" + said(ack) + ", " + said(last) + ")");
      r.send(Kind::Close, id, 0, 0);
    };
    fill("before");
    for (const RestoreStep step : {RestoreStep::kCache, RestoreStep::kState, RestoreStep::kReplay, RestoreStep::kDevice}) {
      const std::string where = at + "restore step " + std::to_string(int(step));
      r.s1->model.fail_device = true;
      r.s1->model.fail_step = step;
      const Message failed = offered(p, {16});
      expect(oom(failed), where + ": ERROR oom, no ACK (" + said(failed) + ")");
      if (!oom(failed)) r.send(Kind::Close, id, 0, 0);
      const Message ack = offered(p, {16}), last = read(p, 16);
      expect(ack.h.kind == Kind::Ack && ack.h.step == 16 && last.h.kind == Kind::Token,
             where + ": the next conversation resumes and is answered (" + said(ack) + ", " + said(last) + ")");
      r.send(Kind::Close, id, 0, 0);
    }
    for (const bool state : {false, true}) {
      const std::string where = at + (state ? "store of a state" : "store of cache rows");
      const auto q = prompt_of(20, state ? 73 : 72);
      const Message start = offered(q, {});
      r.s1->model.fail_device = true;  // the server is idle: it has answered the OPEN and waits for rows
      (state ? r.s1->model.fail_state_in : r.s1->model.fail_kv_in) = 0;
      const Message failed = read(q, 0);
      expect(start.h.kind == Kind::Ack && oom(failed), where + ": ERROR oom (" + said(failed) + ")");
      if (!oom(failed)) r.send(Kind::Close, id, 0, 0);
      const Message cold = offered(p, {16});
      expect(cold.h.kind == Kind::Ack && cold.h.step == 0 && r.s1->reuse->region_in_use() == 0,
             where + ": the store is empty, the next offer starts at 0 (" + said(cold) + ", " +
                 std::to_string(r.s1->reuse->region_in_use()) + " bytes)");
      r.send(Kind::Close, id, 0, 0);
      fill(state ? ", after the state's" : ", after the rows'");
    }
  }
}

// The offer carries K and the prompt whether stage 1 resumes, holds nothing or has no store at all.
void test_draft_reuse_offer() {
  const Sensitive on;
  {
    DraftReuse r(true, kReuseChunk, 3, false);
    const auto a = prompt_of(30, 41);
    r.run(a, 0, "draft reuse offer, stage 1 without a store: a");
    r.run(a, 0, "draft reuse offer, stage 1 without a store: a again");
    r.run(a, 0, "draft reuse offer, stage 1 without a store: one draft a step", 1);
  }
  DraftReuse r(true, kReuseChunk, 3);
  const auto a = prompt_of(30, 42);
  r.run(a, 0, "draft reuse offer: one draft a step on a stage that drafts 3", 1);
  const Answer one = r.d->generate(a, drafted(12, 1));
  bool each = one.reused == 24 && !one.proposed.empty();
  for (const auto& p : one.proposed) each = each && p.size() == 1;
  expect(each, "draft reuse offer: K = 1 gets one proposal a step after a resume at " + std::to_string(one.reused));
  const Answer four = r.d->generate(a, drafted(12, 4));
  expect(four.end == Answer::End::kFailed && four.code == Code::kUnsupported,
         std::string("draft reuse offer: K = 4 on a stage that drafts 3: unsupported (") + code_name(four.code) + ")");
  r.run(a, 24, "draft reuse offer: the next conversation after the refusal");
  // An id the draft layer cannot read ends the OPEN, on a stage that holds the prompt as on one that does not.
  auto outside = a;
  outside[29] = kModel.vocab;
  const Answer id = r.d->generate(outside, drafted(1, 3));
  expect(id.end == Answer::End::kFailed && id.code == Code::kProtocol,
         std::string("draft reuse offer: an id outside the vocabulary: protocol_error (") + code_name(id.code) + ")");
}

// Two drafted conversations on stage 1 with their chunks interleaved: each stores its own draft layer and last rows.
// Chunks of 2, so the four rows kept for a point come from two chunks.
void test_draft_reuse_interleaved() {
  const Sensitive on;
  const auto truths = std::make_shared<Truths>();
  RawStage0 r(1 << 20, known(truths), {}, decode, decode, SSL_write, 2);
  Standin whole(0, 1, 2, false, {}, known(truths));
  Driver cold(whole, nullptr);
  const std::vector<uint32_t> ids[2] = {prompt_of(24, 61), prompt_of(24, 62)};
  Message m;
  bool ok = true;
  for (uint32_t s : {1u, 2u}) {
    r.open(s, flag::kResume, 0, drafted_offer(24, {}, ids[s - 1], 1));
    r.st0.open(s);
    ok = ok && r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0;
  }
  for (uint64_t pos = 0; pos < 24; pos += 2) {
    for (uint32_t s : {1u, 2u}) {
      r.rows(s, ids[s - 1], pos, 2, true);
      ok = ok && r.answer(s, Ms(2000), &m) && m.h.kind == (pos + 2 == 24 ? Kind::Token : Kind::Ack);
    }
  }
  for (uint32_t s : {1u, 2u}) r.send(Kind::Close, s, 0, 0);
  open_count(r, 0);
  for (uint32_t s : {1u, 2u}) {
    const auto longer = spliced(ids[s - 1], 24, 32, 63 + s);
    r.open(s + 2, flag::kResume, 24, drafted_offer(32, {24}, longer, 1));
    const bool acked = r.answer(s + 2, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 24;
    cold.generate(longer, drafted(1, 1));
    const auto x = r.s1->model.layer_at(s + 2, 24), y = whole.layer_at(whole.last_opened, 24);
    expect(ok && acked && x && y && *x == *y,
           "draft reuse interleaved: conversation " + std::to_string(s) + "'s point gives its own draft layer");
    r.send(Kind::Close, s + 2, 0, 0);
  }
}

// One number of places for the plan and the admission: two where stage 1 both drafts and keeps a store, whatever the
// conversations ask for, four in every other mode. The one past them is refused at once and admitted after a CLOSE.
void test_places() {
  const auto p = prompt_of(30, 71);
  for (const bool drafts : {false, true}) {
    for (const bool reuse : {false, true}) {
      const uint32_t want = drafts && reuse ? 2 : 4;
      const std::string at = std::string("places, ") + (drafts ? "drafts" : "no drafts") + (reuse ? " and reuse: " : ", no reuse: ");
      RawStage0 r(reuse ? 1 << 20 : 0, drafts ? never(p) : Drafter{});
      expect(r.s1->places() == want && StageServer::sessions_for(drafts, reuse) == want,
             at + std::to_string(r.s1->places()) + " planned (want " + std::to_string(want) + ")");
      // The first and every later odd one drafts where it can, the others ask for nothing.
      const auto open = [&](uint32_t s) {
        const bool k = drafts && s % 2;
        if (reuse) r.open(s, flag::kResume, 0, k ? drafted_offer(30, {}, p, 3) : offer(30, {}, p));
        else r.send(Kind::Open, s, 0, 0, open_payload(p, k ? 3 : 0, 4096));
      };
      for (uint32_t s = 1; s <= want; ++s) open(s);
      Message m;
      bool admitted = open_count(r, int(want)) == int(want);
      for (uint32_t s = 1; reuse && s <= want; ++s) admitted = admitted && r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Ack;
      open(want + 1);
      const bool refused = r.answer(want + 1, Ms(2000), &m) && Code(error_code(m)) == Code::kOom;
      expect(admitted && refused && r.s1->model.open_count() == int(want),
             at + std::to_string(want) + " live conversations, the next one is refused with oom");
      r.send(Kind::Close, 1, 0, 0);
      open(want + 2);
      const bool retried = open_count(r, int(want)) == int(want) && (!reuse || (r.answer(want + 2, Ms(2000), &m) && m.h.kind == Kind::Ack));
      r.st0.open(2);
      r.rows(2, p, 0, kReuseChunk, true);
      expect(retried && r.answer(2, Ms(2000), &m) && m.h.kind == Kind::Ack && m.h.step == 0,
             at + "after a CLOSE the retry is admitted and another conversation still answers");
    }
  }
}

std::vector<uint8_t> bytes_of(const std::string& s) { return std::vector<uint8_t>(s.begin(), s.end()); }

std::string error_text(const Message& m) {
  return m.payload.size() > 4 ? std::string(m.payload.begin() + 4, m.payload.end()) : std::string();
}

// Waits up to 2 s for stage 1 to hold `want` open conversations; returns what it holds.
int open_count(RawStage0& r, int want) {
  for (int i = 0; i < 200 && r.s1->model.open_count() != want; ++i) std::this_thread::sleep_for(Ms(10));
  return r.s1->model.open_count();
}

// Count actual CREDIT frames after TLS delivery. A second full window must be usable and every byte
// must be returned exactly once, including rows queued on a conversation that has already ended.
std::atomic<uint64_t> returned_bytes{};
bool count_returned(const uint8_t* bytes, Header* h) {
  if (!decode(bytes, h)) return false;
  if (h->kind == Kind::Credit && h->session == 2) returned_bytes += h->step;
  return true;
}

bool sibling_step(RawStage0& r, uint64_t step) {
  Message m;
  return r.send(Kind::Rows, 1, step, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1) == Code::kNone &&
         r.answer(1, Ms(2000), &m) && m.h.kind == Kind::Token && m.h.step == step;
}

void test_retired_credit() {
  const size_t window = 4 * kModel.row_bytes;
  for (const std::string mode : {"refuse", "rows", "close", "cancel"}) {
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<bool> in_sibling{false};
    g_window = window;
    RawStage0 r(0, {}, [&](const StageServer&) {
      if (!in_sibling.exchange(true)) gate.wait();
    }, decode, count_returned);
    g_window = 0;
    const auto epoch = r.l0->epoch();
    returned_bytes = 0;
    r.open(1, 0, 0, "{}");
    r.send(Kind::Rows, 1, 0, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
    expect(observed([&] { return in_sibling.load(); }), mode + ": sibling in its first run");
    const std::string open = mode == "refuse" ? "[]" : "{}";
    r.open(2, 0, 0, open);
    uint64_t total = open.size();
    if (mode == "rows") {
      r.send(Kind::Rows, 2, 1, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
      total += kModel.row_bytes;
    } else if (mode != "refuse") {
      r.send(mode == "close" ? Kind::Close : Kind::Cancel, 2, 0, 0);
    }
    for (int i = 0; i < 2; ++i) {
      expect(r.send(Kind::Rows, 2, i, 0, std::vector<uint8_t>(kModel.row_bytes), 1) == Code::kNone,
             mode + ": queued a row before retirement");
      total += kModel.row_bytes;
    }
    release.set_value();
    Message m;
    expect(r.answer(1, Ms(2000), &m) && m.h.kind == Kind::Token, mode + ": sibling receives first token");
    if (mode == "refuse" || mode == "rows")
      expect(r.answer(2, Ms(2000), &m) && Code(error_code(m)) == Code::kProtocol, mode + ": one protocol error");
    expect(observed([&] { return returned_bytes.load() == total; }), mode + ": queued bytes fully credited");
    expect(r.send(Kind::Rows, 2, 0, 0, std::vector<uint8_t>(window), 4) == Code::kNone,
           mode + ": the full window is available on the retired ID");
    expect(observed([&] { return returned_bytes.load() == total + window; }), mode + ": exact second credit");
    expect(sibling_step(r, 1) && !r.answer(2, Ms(80), &m) && r.s1->model.rows_run() == 2 &&
               open_count(r, 1) == 1 && r.l0->epoch() == epoch, mode + ": silent discard and sibling completion");
  }
}

// Model a repeated delivery inside the receiving fixture. The public sender always issues increasing OPEN IDs.
bool repeat_open(const uint8_t* bytes, Header* h) {
  if (!decode(bytes, h)) return false;
  if (h->kind == Kind::Open && h->session == 4) h->session = 2;
  return true;
}

bool serves(RawStage0& r, uint32_t not_epoch);

// Each kind of message against each state of its conversation, beside a sibling that has run. An OPEN that repeats a
// number ends the connection, fresh or RESUME, while the conversation lives and after it ended.
void test_session_table() {
  enum class Phase { Absent, Prefill, Decode, Ended };
  enum class Outcome { Silent, Ack, Token, SessionError, EpochError };
  const FaultsOnly quiet(Ms(100));
  for (auto phase : {Phase::Absent, Phase::Prefill, Phase::Decode, Phase::Ended}) {
    for (auto kind : {Kind::Open, Kind::Rows, Kind::Close, Kind::Cancel}) {
      for (bool other : {false, true}) {
        if (other && kind == Kind::Rows) continue;
        const bool resume = other && kind == Kind::Open, malformed = other && !resume;
        RawStage0 r(0, {}, {}, repeat_open);
        const auto epoch = r.l0->epoch();
        r.open(1, 0, 0, "{}");
        bool ok = sibling_step(r, 0);
        const bool live = phase == Phase::Prefill || phase == Phase::Decode;
        if (phase != Phase::Absent) {
          r.open(2, 0, 0, "{}");
          ok &= open_count(r, 2) == 2;
        }
        Message m;
        if (phase == Phase::Decode) {
          r.send(Kind::Rows, 2, 0, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
          ok &= r.answer(2, Ms(2000), &m) && m.h.kind == Kind::Token;
        }
        if (phase == Phase::Ended) {
          r.send(Kind::Close, 2, 0, 0);
          ok &= open_count(r, 1) == 1;
        }
        Outcome expected = Outcome::Silent;
        if (kind == Kind::Open) {
          if (resume) r.open(4, flag::kResume, 0, offer(3, {}, prompt_of(3, 85)));
          else r.open(4, 0, 0, "{}");
          expected = phase != Phase::Absent ? Outcome::EpochError : resume ? Outcome::Ack : Outcome::Silent;
        } else if (kind == Kind::Rows) {
          r.send(kind, 2, phase == Phase::Decode ? 1 : 0, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
          expected = phase == Phase::Absent ? Outcome::EpochError : live ? Outcome::Token : Outcome::Silent;
        } else {
          r.send(kind, 2, malformed ? 1 : 0, 0);
          if (malformed) expected = live ? Outcome::SessionError : Outcome::EpochError;
        }
        if (expected == Outcome::EpochError) {
          ok &= observed([&] { return r.s1->link->stats().releases && r.l0->epoch() != epoch; });
          // The reason stage 1 gives is the table's (Code::kProtocol), not a lost connection's.
          ok &= r.s1->link->stats().last_failure == "invalid session transition";
          ok &= open_count(r, 0) == 0;
          // Neither conversation got an ERROR of its own, and the next connection serves.
          ok &= serves(r, epoch) && r.inbox[1].empty() && r.inbox[2].empty();
          const auto s = r.s1->link->stats();
          ok &= s.releases == 1 && s.connections == 2;
        } else {
          const bool got = r.answer(2, expected == Outcome::Silent ? Ms(80) : Ms(2000), &m);
          if (expected == Outcome::Silent) ok &= !got;
          if (expected == Outcome::Ack) ok &= got && m.h.kind == Kind::Ack && m.h.step == 0;
          if (expected == Outcome::Token) ok &= got && m.h.kind == Kind::Token;
          if (expected == Outcome::SessionError) ok &= got && Code(error_code(m)) == Code::kProtocol;
          const int count = kind == Kind::Open || expected == Outcome::Token ? 2 : 1;
          ok &= open_count(r, count) == count && sibling_step(r, 1) && r.l0->epoch() == epoch;
        }
        expect(ok, "session table: state " + std::to_string(int(phase)) + ", " + kind_name(kind) +
                       (malformed ? " malformed" : resume ? " RESUME" : " valid"));
      }
    }
  }
}

// The OPEN header's reader keeps JSON's nesting to 32 (a value 33 deep stops it). A RESUME OPEN whose scan stops there
// cannot have "draft" ruled out, so every stage 1 refuses it (ERROR protocol, opening nothing), as it refuses one that
// is not JSON; a stage without a store answers by ACK 0 only an exact offer read to its end. An unflagged
// OPEN at the limit is unreadable (ERROR protocol); one at 32 is admitted.
void test_open_nesting() {
  g_context = 4096;
  const auto p = prompt_of(30, 47);
  // A value n deep: n arrays (or objects) inside each other, the innermost empty.
  const auto deep = [](int n, bool object) {
    std::string v = object ? "{}" : "[]";
    for (int i = 1; i < n; ++i) v = object ? "{\"a\":" + v + "}" : "[" + v + "]";
    return v;
  };
  const std::string reuse_tail = R"("reuse":{"stride":8,"have":[],"tokens":[]}})";
  struct Try {
    std::string what, json;
  };
  const std::vector<Try> refused = {
      {"\"draft\" after an array 32 deep", "{\"x\":" + deep(32, false) + ",\"draft\":3," + reuse_tail},
      {"\"draft\" after an array 33 deep", "{\"x\":" + deep(33, false) + ",\"draft\":3," + reuse_tail},
      {"\"draft\" after an object 33 deep", "{\"x\":" + deep(33, true) + ",\"draft\":3," + reuse_tail},
      {"an array 33 deep, no \"draft\"", "{\"prompt_tokens\":30,\"x\":" + deep(33, false) + "," + reuse_tail},
      {"text that is not JSON before the end", "{\"prompt_tokens\":30,\"x\":tru,\"draft\":3}"},
      {"an object that does not close", "{\"prompt_tokens\":30"},
      {"no JSON object at all (an empty payload)", ""}};
  for (const size_t budget : {size_t(0), size_t(1) << 20}) {
    const std::string stage = budget ? "stage 1 with a store: " : "stage 1 without a store: ";
    RawStage0 r(budget);
    uint32_t session = 500;
    for (const Try& t : refused) {
      r.open(++session, flag::kResume, 0, t.json);
      Message m;
      const bool got = r.answer(session, Ms(2000), &m);
      const std::string why = got ? error_text(m) : "";
      const bool reason = why.find("not exactly") != std::string::npos;
      expect(got && m.h.kind == Kind::Error && Code(error_code(m)) == Code::kProtocol && reason &&
                 open_count(r, 0) == 0,
             "open nesting, " + stage + "a RESUME OPEN with " + t.what + ": ERROR protocol, nothing opened (" +
                 (got ? kind_name(m.h.kind) : "nothing") + ": " + why + ")");
      if (got && m.h.kind != Kind::Error) r.send(Kind::Close, session, 0, 0);
    }
    // "draft" only inside a value (an object in 30 arrays, its 3 at depth 32) is not the OPEN's: every stage 1 then
    // refuses the extra field as in any offer with a member more.
    nlohmann::json j = nlohmann::json::parse(offer(30, {}, p));
    std::string nested = "{\"draft\":3}";
    for (int i = 0; i < 30; ++i) nested = "[" + nested + "]";
    const std::string inner = "{\"x\":" + nested + "," + j.dump().substr(1);
    r.open(++session, flag::kResume, 0, inner);
    Message m;
    bool got = r.answer(session, Ms(2000), &m);
    expect(got && Code(error_code(m)) == Code::kProtocol && error_text(m).find("not exactly") != std::string::npos,
           "open nesting, " + stage + "\"draft\" inside a nested value is not the OPEN's, the extra member is (" +
               (got ? kind_name(m.h.kind) : "nothing") + ")");
    if (got && m.h.kind == Kind::Ack) r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
    // The ordinary offer is still answered by ACK 0.
    r.open(++session, flag::kResume, 0, offer(30, {}, p));
    got = r.answer(session, Ms(2000), &m);
    expect(got && m.h.kind == Kind::Ack && m.h.step == 0 && open_count(r, 1) == 1,
           "open nesting, " + stage + "the ordinary offer after them is answered by ACK 0");
    r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
    // Unflagged: a value 33 deep is unreadable; 32 deep is admitted without drafts (no answer).
    r.send(Kind::Open, ++session, 0, 0, bytes_of("{\"prompt_tokens\":30,\"x\":" + deep(33, false) + "}"));
    got = r.answer(session, Ms(2000), &m);
    expect(got && Code(error_code(m)) == Code::kProtocol && open_count(r, 0) == 0,
           "open nesting, " + stage + "an unflagged OPEN with a value 33 deep: ERROR protocol, nothing opened");
    r.send(Kind::Open, ++session, 0, 0, bytes_of("{\"prompt_tokens\":30,\"x\":" + deep(32, true) + "}"));
    expect(open_count(r, 1) == 1 && !r.answer(session, Ms(200), &m),
           "open nesting, " + stage + "an unflagged OPEN with a value 32 deep is admitted");
    r.send(Kind::Close, session, 0, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// check_open(), the one admission check, called directly (no link): each OPEN's verdict against the one its fields
// call for, in the order admission.hpp gives. No call may allocate: g_check_allocs counts those that did.

int g_check_allocs = 0;

OpenVerdict checked(const Header& h, const std::vector<uint8_t>& p, const OpenLimits& lim) {
  const uint64_t before = t_allocs;
  const OpenVerdict v = check_open(h, p, lim);
  if (t_allocs != before) ++g_check_allocs;
  return v;
}

Header open_header(uint32_t flags, uint64_t step) {
  Header h;
  h.kind = Kind::Open;
  h.session = 1;
  h.flags = flags;
  h.step = step;
  return h;
}

OpenLimits limits(uint64_t context, uint32_t max_draft, uint32_t stride, size_t open = 0) {
  OpenLimits l;
  l.context = context;
  l.max_draft = max_draft;
  l.vocab = UINT32_MAX;  // the ids' bound has its own cases (tests/advisor_admission_tests.cpp)
  l.stride = stride;
  l.open = open;
  l.max_open = StageServer::kMaxSessions;
  return l;
}

std::vector<uint8_t> with_ids(const std::string& json, const std::vector<uint32_t>& ids) {
  std::vector<uint8_t> p(json.begin(), json.end());
  const size_t at = p.size();
  p.resize(at + ids.size() * 4);
  if (!ids.empty()) std::memcpy(p.data() + at, ids.data(), ids.size() * 4);
  return p;
}

std::string code_text(Code c) { return code_name(c); }

// The unflagged header's grammar (strings, numbers, whitespace, nesting, the tail after the object), on a stage
// whose limits admit every well-formed OPEN: what is not refused is admitted with the fields it names.
void test_admit_grammar() {
  const OpenLimits lim = limits(4096, 64, 0);
  OpenVerdict v;
  std::vector<uint32_t> ids;
  const auto read = [&](const std::vector<uint8_t>& p) {
    v = checked(open_header(0, 0), p, lim);
    if (v.code == Code::kNone) copy_prompt(p, v, &ids);
    return v.code == Code::kNone;
  };
  const auto with_n = [](const std::string& json, size_t n) {
    std::vector<uint8_t> p(json.begin(), json.end());
    for (size_t i = 0; i < n; ++i) p.insert(p.end(), {uint8_t(i), 0, 0, 0});
    return p;
  };
  const auto opened = [&](const std::string& json, size_t n) { return read(with_n(json, n)); };
  const auto refused = [&](const std::string& json, size_t n) {
    return !read(with_n(json, n)) && v.code == Code::kProtocol;
  };
  const std::vector<uint32_t> prompt{3, 1, 4, 1, 5};
  expect(read(open_payload(prompt, 0, 4096)) && v.k == 0 && v.prompt == 5 && ids.empty() &&
             open_payload(prompt, 0, 4096) == bytes_of("{\"prompt_tokens\":5}"),
         "admit grammar: without drafts the payload is {\"prompt_tokens\":N} and nothing is copied");
  expect(read(open_payload(prompt, 3, 4096)) && v.k == 3 && ids == prompt && v.context == 4096 && v.prompt == 5,
         "admit grammar: with drafts the head stage gets K, the driver's context and the prompt's ids");
  expect(read(open_payload(prompt, 3, uint64_t(1) << 40)) && v.context == 999999999,
         "admit grammar: a context past 9 digits is sent as 999,999,999");
  auto short_list = open_payload(prompt, 3, 4096);
  short_list.pop_back();
  expect(!read(short_list) && v.code == Code::kProtocol, "admit grammar: a short id list is refused");
  expect(refused("{\"prompt_tokens\":5,\"draft\":x}", 0), "admit grammar: a draft field that is not a number");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3x}\n", 5), "admit grammar: a numeric prefix");
  expect(refused("{\"prompt_tokens\":5x,\"draft\":3}\n", 5), "admit grammar: a prompt count with a suffix");
  expect(refused("{\"prompt_tokens\":4611686018427387909,\"draft\":3}\n", 5),
         "admit grammar: a count past 9 digits (and past the bytes received)");
  expect(refused("{\"draft\":3}\n", 0), "admit grammar: drafts without a prompt count");
  expect(opened("{\"prompt_tokens\":5,\"draft\":0}", 0) && v.k == 0,
         "admit grammar: \"draft\":0 is no drafts (an OPEN of a build before drafts)");
  expect(opened("{ \"prompt_tokens\" : 5 ,\t\"draft\" :3, \"context\"\r\n: 100 }\n", 5) && v.k == 3 &&
             v.context == 100 && ids.size() == 5 && ids[4] == 4,
         "admit grammar: whitespace where JSON allows it");
  expect(refused("{\"prompt_tokens\":5,\"draft\":0,\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"draft\":0,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":100,\"context\":100}\n", 5),
         "admit grammar: a field given twice is refused");
  expect(opened("{\"prompt_tokens\":5,\"sampling\":{\"draft\":3,\"context\":100}}", 0) && v.k == 0 &&
             opened("{\"note\":\"\\\"draft\\\":3,\",\"prompt_tokens\":5}", 0) && v.k == 0 &&
             opened("{\"prompt_tokens\":5,\"sampling\":{\"draft\":0},\"draft\":3,\"context\":100}\n", 5) && v.k == 3,
         "admit grammar: only the top-level draft field counts (not one nested or inside a string)");
  expect(opened("{\"dr\\u0061ft\":3,\"prompt_tokens\":5,\"context\":100}\n", 5) && v.k == 3,
         "admit grammar: an escaped key is the key it spells");
  expect(refused("{\"prompt_tokens\":5,\"draft\":\"3\",\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3.0,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":-1,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":03,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3e0,\"context\":100}\n", 5),
         "admit grammar: a draft field that is not a plain integer is refused, not read as no drafts");
  expect(opened("", 0) && v.k == 0 && v.prompt == 0, "admit grammar: an empty payload is the plain OPEN");
  expect(refused("{\"prompt_tokens\":5", 0) && refused("{\"prompt_tokens\":5,}", 0) && refused(" ", 0) &&
             refused("{\"prompt_tokens\":5,\"x\":[1,}", 0),
         "admit grammar: a header that is not a JSON object is refused");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":100} \n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":100}\r\n", 5),
         "admit grammar: with drafts the newline follows the object directly");
  expect(refused("{\"prompt_tokens\":5,\"draft\":3}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"draft\":3,\"context\":0}\n", 5),
         "admit grammar: drafts without the driver's context are refused");
  expect(opened("{}", 0) && opened("{\"prompt_tokens\":5} \r\n\t", 0) && opened("{\"prompt_tokens\":5,\"draft\":0}\n", 0),
         "admit grammar: without drafts JSON whitespace may follow the object");
  expect(refused("{}{\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5}{\"draft\":3}", 0) && refused("{\"prompt_tokens\":5}x", 0) &&
             refused("{\"prompt_tokens\":5}\n", 5),
         "admit grammar: without drafts nothing but whitespace follows the object");
  expect(opened("{\"note\":\"caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80 \xf4\x8f\xbf\xbf\",\"n\xc3\xb6te\":[\"\xed\x9f\xbf\"],"
                "\"e\":\"\\ud83d\\ude00\\u00e9\",\"prompt_tokens\":5,\"draft\":3,\"context\":100}\n",
                5) &&
             v.k == 3,
         "admit grammar: valid non-ASCII strings (2, 3, 4 bytes, U+10FFFF, a key, an escaped surrogate pair)");
  bool all_refused = true;
  for (const char* bad : {"\xff", "\x80", "\xc3", "\xc0\xaf", "\xe0\x80\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80",
                          "\xf5\x80\x80\x80", "\\ud800", "\\udc00", "\\ud800\\u0041"}) {
    const std::string x = bad;
    all_refused = all_refused && refused("{\"note\":\"a" + x + "b\",\"prompt_tokens\":5}", 0) &&
                  refused("{\"prompt_tokens\":5,\"x\":{\"y\":[\"" + x + "\"]},\"draft\":3,\"context\":100}\n", 5) &&
                  refused("{\"" + x + "\":1,\"prompt_tokens\":5}", 0);
  }
  expect(all_refused, "admit grammar: a string that is not valid UTF-8 or escapes a lone surrogate is refused");
  // Nesting: a value 32 deep below the object is read, 33 deep is not.
  const auto deep = [](int n) {
    std::string x = "[]";
    for (int i = 1; i < n; ++i) x = "[" + x + "]";
    return x;
  };
  expect(opened("{\"prompt_tokens\":5,\"x\":" + deep(32) + "}", 0) && refused("{\"prompt_tokens\":5,\"x\":" + deep(33) + "}", 0) &&
             opened("{\"prompt_tokens\":5,\"x\":" + deep(32) + ",\"draft\":3,\"context\":100}\n", 5) &&
             refused("{\"prompt_tokens\":5,\"x\":" + deep(33) + ",\"draft\":3,\"context\":100}\n", 5),
         "admit grammar: nesting 32 below the object is read, 33 is refused, with and without drafts");
  expect(g_check_allocs == 0, "admit grammar: check_open allocated in " + std::to_string(g_check_allocs) + " calls");
}

// Unflagged OPENs at and around every limit: K (0 .. 65 against a stage loaded for 0, 3 or 64, with or without a
// store), N (0, 1 and the smaller context -1, at, +1, with stage 1 or the driver the smaller), the ids received
// (one fewer, exact, one more), the step (0, 1) and the session cap (one below, at).
void test_admit_unflagged_grid() {
  int cases = 0, wrong = 0;
  std::string first_wrong;
  const std::vector<std::pair<uint64_t, uint64_t>> contexts = {{64, 40}, {40, 64}, {48, 48}};  // stage 1, driver
  for (uint32_t store : {0u, 8u}) {
    for (uint32_t cap : {0u, 3u, 64u}) {  // 64: the wire's largest K, admitted where the stage drafts that many
      if (store && cap) continue;  // a stage with a store loads no draft layer (the server refuses one)
      for (const auto& [S, C] : contexts) {
        const uint64_t ctx = std::min(S, C);
        for (uint32_t K : {0u, 1u, 2u, 3u, 4u, 64u, 65u}) {
          for (uint64_t N : {uint64_t(0), uint64_t(1), ctx - 1, ctx, ctx + 1, S + 1}) {
            for (int delta : {-1, 0, 1}) {
              if ((K == 0 && delta != 0) || int64_t(N) + delta < 0) continue;
              std::vector<uint32_t> ids(size_t(int64_t(N) + delta));
              for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(i * 2654435761u);
              const std::string json = K == 0 ? "{\"prompt_tokens\":" + std::to_string(N) + "}"
                                              : "{\"prompt_tokens\":" + std::to_string(N) + ",\"draft\":" +
                                                    std::to_string(K) + ",\"context\":" + std::to_string(C) + "}\n";
              const std::vector<uint8_t> p = K == 0 ? bytes_of(json) : with_ids(json, ids);
              for (uint64_t step : {uint64_t(0), uint64_t(1)}) {
                for (size_t open : {size_t(3), size_t(4)}) {
                  Code want = Code::kNone;
                  if (K > 64 || (K > 0 && delta != 0)) want = Code::kProtocol;
                  else if (step != 0) want = Code::kProtocol;
                  else if (N == 0) want = Code::kProtocol;
                  else if (N > (K > 0 ? ctx : S)) want = Code::kContextLimit;
                  else if (K > cap) want = Code::kUnsupported;
                  else if (open >= StageServer::kMaxSessions) want = Code::kOom;
                  const OpenVerdict v = checked(open_header(0, step), p, limits(S, cap, store, open));
                  bool ok = v.code == want;
                  if (ok && want == Code::kNone) {
                    std::vector<uint32_t> got;
                    copy_prompt(p, v, &got);
                    ok = !v.resume && v.k == K && v.prompt == N && v.context == (K > 0 ? C : 0) &&
                         got == (K > 0 ? ids : std::vector<uint32_t>{});
                  }
                  ++cases;
                  if (!ok && wrong++ == 0) {
                    first_wrong = "store " + std::to_string(store) + " cap " + std::to_string(cap) + " S " +
                                  std::to_string(S) + " C " + std::to_string(C) + " K " + std::to_string(K) +
                                  " N " + std::to_string(N) + " ids " + std::to_string(ids.size()) + " step " +
                                  std::to_string(step) + " open " + std::to_string(open) + ": want " +
                                  code_text(want) + ", got " + code_text(v.code) + " (" + v.why + ")";
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  expect(wrong == 0 && cases == 5184, "admit grid, unflagged: " + std::to_string(cases) + " OPENs, " +
                                          std::to_string(wrong) + " wrong" +
                                          (wrong ? " (first: " + first_wrong + ")" : std::string()));
  expect(g_check_allocs == 0, "admit grid, unflagged: check_open allocated in " + std::to_string(g_check_allocs) +
                                  " calls");
}

// The reuse offer as text, its members in the order given (so a test can repeat, reorder or add one).
std::string list_text(const std::vector<uint64_t>& v) {
  std::string t = "[";
  for (size_t i = 0; i < v.size(); ++i) t += (i ? "," : "") + std::to_string(v[i]);
  return t + "]";
}

// RESUME OPENs at and around every limit, on a stage with a store (stride 8) and without one: N (0, 1, 24, the
// context 64 -1, at, +1), the stride (0, 8, 16), the ids (one fewer, exact, one more; the largest 32-bit id, one
// past it), the points (none, on and off the grid, out of order, repeated, at N, more than N / stride, past 32
// bits), the step (the largest point, 8 past it) and the session cap.
void test_admit_resume_grid() {
  int cases = 0, wrong = 0;
  std::string first_wrong;
  const uint64_t S = 64, past32 = uint64_t(1) << 32;
  const std::vector<std::vector<uint64_t>> haves = {
      {}, {8}, {16, 8}, {8, 16}, {8, 8}, {24}, {7}, {0}, {56, 48, 40, 32, 24, 16, 8}, {past32 + 8}};
  for (uint32_t store : {0u, 8u}) {
    for (uint64_t N : {uint64_t(0), uint64_t(1), uint64_t(24), S - 1, S, S + 1}) {
      for (uint64_t stride : {uint64_t(0), uint64_t(8), uint64_t(16)}) {
        for (int delta : {-1, 0, 1}) {
          if (int64_t(N) + delta < 0) continue;
          for (int idv : {0, 1, 2}) {  // ids as made, the last one 2^32 - 1, the last one 2^32
            if (idv && (N == 0 || delta != 0)) continue;
            std::vector<uint64_t> tokens(size_t(int64_t(N) + delta));
            for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (i * 7919) % 50;
            if (idv == 1) tokens.back() = past32 - 1;
            if (idv == 2) tokens.back() = past32;
            for (const auto& have : haves) {
              const std::string json = "{\"prompt_tokens\":" + std::to_string(N) + ",\"reuse\":{\"stride\":" +
                                       std::to_string(stride) + ",\"have\":" + list_text(have) +
                                       ",\"tokens\":" + list_text(tokens) + "}}";
              const std::vector<uint8_t> p = bytes_of(json);
              const uint64_t largest = have.empty() ? 0 : have[0];
              for (uint64_t step : {largest, largest + 8}) {
                for (size_t open : {size_t(3), size_t(4)}) {
                  bool points_ok = true;
                  for (size_t i = 0; i < have.size(); ++i) {
                    const uint64_t at = have[i];
                    points_ok = points_ok && at != 0 && stride != 0 && at % stride == 0 && at < N &&
                                (i == 0 || at < have[i - 1]);
                  }
                  bool over32 = idv == 2;
                  for (uint64_t at : have) over32 = over32 || at >= past32;
                  Code want = Code::kNone;
                  if (over32) want = Code::kProtocol;
                  else if (N == 0) want = Code::kProtocol;
                  else if (stride == 0 || (store && stride != store)) want = Code::kProtocol;
                  else if (tokens.size() != N) want = Code::kProtocol;
                  else if (have.size() > N / stride) want = Code::kProtocol;
                  else if (!points_ok) want = Code::kProtocol;
                  else if (step != largest) want = Code::kProtocol;
                  else if (N > S) want = Code::kContextLimit;
                  else if (open >= StageServer::kMaxSessions) want = Code::kOom;
                  const OpenVerdict v = checked(open_header(flag::kResume, step), p, limits(S, 0, store, open));
                  bool ok = v.code == want;
                  if (ok && want == Code::kNone) {
                    std::vector<uint32_t> got_tokens, got_have;
                    copy_prompt(p, v, &got_tokens);
                    copy_points(p, v, &got_have);
                    ok = v.resume && v.k == 0 && v.prompt == N && v.stride == stride &&
                         std::vector<uint64_t>(got_tokens.begin(), got_tokens.end()) == tokens &&
                         std::vector<uint64_t>(got_have.begin(), got_have.end()) == have;
                  }
                  ++cases;
                  if (!ok && wrong++ == 0) {
                    first_wrong = "store " + std::to_string(store) + " " + json.substr(0, 120) + " step " +
                                  std::to_string(step) + " open " + std::to_string(open) + ": want " +
                                  code_text(want) + ", got " + code_text(v.code) + " (" + v.why + ")";
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  expect(wrong == 0 && cases > 3000, "admit grid, RESUME: " + std::to_string(cases) + " OPENs, " +
                                          std::to_string(wrong) + " wrong" +
                                          (wrong ? " (first: " + first_wrong + ")" : std::string()));
  expect(g_check_allocs == 0, "admit grid, RESUME: check_open allocated in " + std::to_string(g_check_allocs) +
                                  " calls");
}

// The RESUME offer's form: with drafts and without, nesting, each member given twice, another member, member order, whitespace,
// number forms; on a stage with a store and on one without.
void test_admit_resume_forms() {
  const std::string ids = list_text({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  const std::string reuse = "{\"stride\":8,\"have\":[16,8],\"tokens\":" + ids + "}";
  const std::string good = "{\"prompt_tokens\":24,\"reuse\":" + reuse + "}";
  const auto deep = [](int n) {
    std::string x = "{}";
    for (int i = 1; i < n; ++i) x = "{\"a\":" + x + "}";
    return x;
  };
  struct Form {
    const char* what;
    std::string json;
    bool admitted;
    const char* reason;  // in a refusal's text
  };
  const std::vector<Form> forms = {
      {"the offer", good, true, ""},
      {"\"reuse\" first, \"tokens\" before \"have\"",
       "{\"reuse\":{\"tokens\":" + ids + ",\"stride\":8,\"have\":[16,8]},\"prompt_tokens\":24}", true, ""},
      {"whitespace everywhere JSON allows it",
       " {\n\"prompt_tokens\" :24 ,\t\"reuse\":{ \"stride\": 8 ,\"have\" :[ 16 , 8 ] ,\"tokens\":" + ids + " } }\r\n", true,
       ""},
      {"an escaped member name", "{\"prompt_tok\\u0065ns\":24,\"reuse\":" + reuse + "}", true, ""},
      {"\"draft\" and \"context\"", "{\"prompt_tokens\":24,\"draft\":3,\"context\":64,\"reuse\":" + reuse + "}", true, ""},
      {"\"context\" first, \"draft\" last", "{\"context\":64,\"reuse\":" + reuse + ",\"prompt_tokens\":24,\"draft\":3}", true, ""},
      {"\"draft\" alone", "{\"prompt_tokens\":24,\"draft\":3,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"\"context\" alone", "{\"prompt_tokens\":24,\"context\":64,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"\"draft\" twice", "{\"prompt_tokens\":24,\"draft\":3,\"draft\":3,\"context\":64,\"reuse\":" + reuse + "}", false,
       "not exactly"},
      {"\"context\" twice", "{\"prompt_tokens\":24,\"draft\":3,\"context\":64,\"context\":64,\"reuse\":" + reuse + "}", false,
       "not exactly"},
      {"\"draft\" 3.0", "{\"prompt_tokens\":24,\"draft\":3.0,\"context\":64,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"\"draft\" 0", "{\"prompt_tokens\":24,\"draft\":0,\"context\":64,\"reuse\":" + reuse + "}", false, "0 drafts"},
      {"\"draft\" 65", "{\"prompt_tokens\":24,\"draft\":65,\"context\":64,\"reuse\":" + reuse + "}", false, "65 drafts"},
      {"\"context\" 0", "{\"prompt_tokens\":24,\"draft\":3,\"context\":0,\"reuse\":" + reuse + "}", false, "context of 0"},
      {"\"draft\" inside \"reuse\"",
       "{\"prompt_tokens\":24,\"reuse\":{\"draft\":3,\"context\":64,\"stride\":8,\"have\":[16,8],\"tokens\":" + ids + "}}", false,
       "not exactly"},
      {"\"draft\" after a value 32 deep", "{\"x\":" + deep(32) + ",\"draft\":3,\"prompt_tokens\":24,\"reuse\":" + reuse + "}",
       false, "not exactly"},
      {"\"draft\" after a value 33 deep", "{\"x\":" + deep(33) + ",\"draft\":3,\"prompt_tokens\":24,\"reuse\":" + reuse + "}",
       false, "not exactly"},
      {"a value 33 deep, no \"draft\"", "{\"x\":" + deep(33) + ",\"prompt_tokens\":24,\"reuse\":" + reuse + "}", false,
       "not exactly"},
      {"a value 32 deep, no \"draft\" (not the offer)", "{\"x\":" + deep(32) + ",\"prompt_tokens\":24,\"reuse\":" + reuse + "}",
       false, "not exactly"},
      {"\"prompt_tokens\" twice (5, then 24)", "{\"prompt_tokens\":5,\"prompt_tokens\":24,\"reuse\":" + reuse + "}", false,
       "not exactly"},
      {"\"reuse\" twice", "{\"prompt_tokens\":24,\"reuse\":{\"stride\":8,\"have\":[],\"tokens\":[1]},\"reuse\":" + reuse + "}",
       false, "not exactly"},
      {"\"stride\" twice (16, then 8)",
       "{\"prompt_tokens\":24,\"reuse\":{\"stride\":16,\"stride\":8,\"have\":[16,8],\"tokens\":" + ids + "}}", false,
       "not exactly"},
      {"\"have\" twice", "{\"prompt_tokens\":24,\"reuse\":{\"stride\":8,\"have\":[8],\"have\":[16,8],\"tokens\":" + ids + "}}",
       false, "not exactly"},
      {"\"tokens\" twice ([1], then 24 ids)",
       "{\"prompt_tokens\":24,\"reuse\":{\"stride\":8,\"have\":[16,8],\"tokens\":[1],\"tokens\":" + ids + "}}", false,
       "not exactly"},
      {"another top-level member", "{\"prompt_tokens\":24,\"model\":\"x\",\"reuse\":" + reuse + "}", false, "not exactly"},
      {"another reuse member", "{\"prompt_tokens\":24,\"reuse\":{\"chunk\":4,\"stride\":8,\"have\":[16,8],\"tokens\":" + ids + "}}",
       false, "not exactly"},
      {"no \"reuse\"", "{\"prompt_tokens\":24}", false, "not exactly"},
      {"an empty object", "{}", false, "not exactly"},
      {"an empty payload", "", false, "not exactly"},
      {"text after the object", good + "x", false, "not exactly"},
      {"a second object after it", good + "{}", false, "not exactly"},
      {"prompt_tokens 24.0", "{\"prompt_tokens\":24.0,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"prompt_tokens 2.4e1", "{\"prompt_tokens\":2.4e1,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"prompt_tokens -24", "{\"prompt_tokens\":-24,\"reuse\":" + reuse + "}", false, "not exactly"},
      {"prompt_tokens 024", "{\"prompt_tokens\":024,\"reuse\":" + reuse + "}", false, "not exactly"},  // not JSON
      {"prompt_tokens \"24\"", "{\"prompt_tokens\":\"24\",\"reuse\":" + reuse + "}", false, "not exactly"},
      {"tokens an object", "{\"prompt_tokens\":24,\"reuse\":{\"stride\":8,\"have\":[16,8],\"tokens\":{}}}", false,
       "not exactly"},
      {"an id of 20 digits",
       "{\"prompt_tokens\":1,\"reuse\":{\"stride\":8,\"have\":[],\"tokens\":[12345678901234567890]}}", false,
       "not exactly"},
  };
  for (uint32_t store : {0u, 8u}) {
    int wrong = 0;
    std::string first;
    for (const Form& f : forms) {
      const OpenVerdict v = checked(open_header(flag::kResume, 16), bytes_of(f.json), limits(64, 3, store));
      const bool ok = f.admitted ? v.code == Code::kNone && v.resume && v.prompt == 24
                                 : v.code == Code::kProtocol && std::string(v.why).find(f.reason) != std::string::npos;
      if (!ok && wrong++ == 0) first = std::string(f.what) + ": " + code_text(v.code) + " (" + v.why + ")";
    }
    expect(wrong == 0, std::string("admit forms, RESUME on a stage ") + (store ? "with" : "without") + " a store: " +
                           std::to_string(forms.size()) + " forms, " + std::to_string(wrong) + " wrong" +
                           (wrong ? " (first: " + first + ")" : std::string()));
  }
  expect(g_check_allocs == 0, "admit forms: check_open allocated in " + std::to_string(g_check_allocs) + " calls");
}

// ---------------------------------------------------------------------------------------------------------------
// Admission over the link, as stage 0 sends each OPEN: these need nothing but the wire, so they hold for any stage
// server, whatever its admission is made of.

// An OPEN's outcome on stage 1: its ERROR's code, an ACK ("ack <step>"), or, unflagged and not answered within
// 300 ms, "open" when stage 1 then holds `opens` conversations.
std::string open_outcome(RawStage0& r, uint32_t session, int opens) {
  Message m;
  if (r.answer(session, Ms(300), &m)) {
    if (m.h.kind == Kind::Error) return std::string("error ") + code_text(Code(error_code(m)));
    if (m.h.kind == Kind::Ack) return "ack " + std::to_string(m.h.step);
    return kind_name(m.h.kind);
  }
  return open_count(r, opens) == opens ? "open" : "nothing";
}

// K above the drafts stage 1 was loaded for, or any K on a stage without a draft model, is refused before
// anything opens; up to it, admitted.
void test_admit_draft_cap() {
  g_context = 4096;
  const auto p = prompt_of(30, 71);
  g_draft_cap = 3;
  {
    RawStage0 r(0, never(p));
    uint32_t session = 600;
    for (uint32_t k : {1u, 2u, 3u, 4u, 63u}) {
      r.send(Kind::Open, ++session, 0, 0, open_payload(p, k, 4096));
      const std::string got = open_outcome(r, session, k <= 3 ? 1 : 0);
      const std::string want = k <= 3 ? "open" : "error unsupported";
      expect(got == want && open_count(r, k <= 3 ? 1 : 0) == (k <= 3 ? 1 : 0),
             "admit draft cap: K = " + std::to_string(k) + " on a stage loaded for 3: " + want + " (got " + got + ")");
      if (got == "open") r.send(Kind::Close, session, 0, 0);
      open_count(r, 0);
    }
  }
  g_draft_cap = -1;
  {
    RawStage0 r(0);  // no draft model
    r.send(Kind::Open, 700, 0, 0, open_payload(p, 1, 4096));
    const std::string got = open_outcome(r, 700, 0);
    expect(got == "error unsupported" && open_count(r, 0) == 0,
           "admit draft cap: K = 1 on a stage without a draft model: ERROR unsupported, nothing opened (got " + got + ")");
    r.send(Kind::Open, 701, 0, 0, open_payload(p, 0, 4096));
    expect(open_outcome(r, 701, 1) == "open", "admit draft cap: K = 0 there is admitted");
  }
  g_context = 1 << 20;
}

// A prompt of 0 tokens, or longer than the smaller context (stage 1's or, with drafts, the driver's), is
// refused before its ids are copied; exactly the smaller context is admitted.
void test_admit_prompt_bounds() {
  g_context = 64;
  const auto big = prompt_of(65, 72);
  const auto ids = [&](size_t n) { return std::vector<uint32_t>(big.begin(), big.begin() + long(n)); };
  RawStage0 r(0, never(big));
  struct Try {
    const char* what;
    std::vector<uint8_t> payload;
    std::string want;
  };
  const std::vector<Try> tries = {
      {"K = 3, a prompt of 0", open_payload({}, 3, 4096), "error protocol_error"},
      {"K = 3, 64 ids, stage 1's context of 64 the smaller", open_payload(ids(64), 3, 4096), "open"},
      {"K = 3, 65 ids, one past stage 1's 64", open_payload(ids(65), 3, 4096), "error context_limit"},
      {"K = 3, 40 ids, the driver's context of 40 the smaller", open_payload(ids(40), 3, 40), "open"},
      {"K = 3, 41 ids, one past the driver's 40", open_payload(ids(41), 3, 40), "error context_limit"},
      {"no drafts, prompt_tokens 64", open_payload(ids(64), 0, 4096), "open"},
      {"no drafts, prompt_tokens 65", open_payload(ids(65), 0, 4096), "error context_limit"},
      {"no drafts, prompt_tokens 0", bytes_of("{\"prompt_tokens\":0}"), "error protocol_error"},
      {"the plain OPEN's empty payload", {}, "open"},
  };
  uint32_t session = 620;
  for (const Try& t : tries) {
    r.send(Kind::Open, ++session, 0, 0, t.payload);
    const int opens = t.want == "open" ? 1 : 0;
    const std::string got = open_outcome(r, session, opens);
    expect(got == t.want && open_count(r, opens) == opens,
           std::string("admit prompt bounds: ") + t.what + ": " + t.want + " (got " + got + ")");
    if (got == "open") r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
  }
  g_context = 1 << 20;
}

// A RESUME offer that gives a member twice is refused (a parser keeping the last of each would read a
// valid offer), on a stage with a store and on one without; the plain offer is then still admitted.
void test_admit_offer_repeats() {
  g_context = 4096;
  const auto p = prompt_of(30, 73);
  const std::string ids = nlohmann::json(p).dump();
  const std::string reuse = "{\"stride\":8,\"have\":[],\"tokens\":" + ids + "}";
  const std::vector<std::pair<const char*, std::string>> repeats = {
      {"prompt_tokens twice (5, then 30)", "{\"prompt_tokens\":5,\"prompt_tokens\":30,\"reuse\":" + reuse + "}"},
      {"reuse twice", "{\"prompt_tokens\":30,\"reuse\":{\"stride\":8,\"have\":[],\"tokens\":[1]},\"reuse\":" + reuse + "}"},
      {"stride twice (16, then 8)", "{\"prompt_tokens\":30,\"reuse\":{\"stride\":16,\"stride\":8,\"have\":[],\"tokens\":" + ids + "}}"},
      {"have twice ([8], then [])", "{\"prompt_tokens\":30,\"reuse\":{\"stride\":8,\"have\":[8],\"have\":[],\"tokens\":" + ids + "}}"},
      {"tokens twice ([1], then 30 ids)", "{\"prompt_tokens\":30,\"reuse\":{\"stride\":8,\"have\":[],\"tokens\":[1],\"tokens\":" + ids + "}}"},
  };
  for (const size_t budget : {size_t(0), size_t(1) << 20}) {
    const std::string stage = budget ? "with a store" : "without a store";
    RawStage0 r(budget);
    uint32_t session = 640;
    for (const auto& [what, json] : repeats) {
      r.open(++session, flag::kResume, 0, json);
      const std::string got = open_outcome(r, session, 0);
      expect(got == "error protocol_error" && open_count(r, 0) == 0,
             "admit offer repeats, " + stage + ": " + what + ": ERROR protocol, nothing opened (got " + got + ")");
      if (got.rfind("ack", 0) == 0) r.send(Kind::Close, session, 0, 0);
      open_count(r, 0);
    }
    r.open(++session, flag::kResume, 0, offer(30, {}, p));
    expect(open_outcome(r, session, 1) == "ack 0", "admit offer repeats, " + stage + ": the offer is answered by ACK 0");
  }
}

// An OPEN without RESUME starts a conversation at 0; one at another step is refused before it opens (the
// link would hold its first ROWS to that step, the stage to 0).
void test_admit_fresh_step() {
  g_context = 4096;
  const auto p = prompt_of(30, 76);
  RawStage0 r(0, never(p));
  uint32_t session = 660;
  for (const auto& [step, payload] : std::vector<std::pair<uint64_t, std::vector<uint8_t>>>{
           {1, open_payload(p, 0, 4096)}, {5, open_payload(p, 0, 4096)}, {4, open_payload(p, 3, 4096)}, {7, {}}}) {
    r.send(Kind::Open, ++session, step, 0, payload);
    const std::string got = open_outcome(r, session, 0);
    expect(got == "error protocol_error" && open_count(r, 0) == 0,
           "admit fresh step: an OPEN without RESUME at step " + std::to_string(step) +
               ": ERROR protocol, nothing opened (got " + got + ")");
    if (got == "open") r.send(Kind::Close, session, 0, 0);
    open_count(r, 0);
  }
  r.send(Kind::Open, ++session, 0, 0, open_payload(p, 0, 4096));
  r.st0.open(session);
  r.rows(session, p, 0, kReuseChunk, true);
  Message m;
  expect(r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Ack,
         "admit fresh step: at step 0 it is admitted and its first chunk runs");
}

// A run of rows the head cannot answer is refused before it runs: a drafted batch in a conversation without drafts,
// a prompt chunk past the prompt OPEN gave. The stage's rows-run count does not move.
void test_admit_rows_checked() {
  g_context = 4096;
  const auto p = prompt_of(30, 77);
  RawStage0 r(0, never(p));
  const auto send_rows = [&](uint32_t session, const std::vector<uint32_t>& tokens, uint32_t flags) {
    r.st0.open(session);
    r.st0.run_tokens(session, tokens.data(), uint32_t(tokens.size()));
    std::vector<uint8_t> out(tokens.size() * kModel.row_bytes);
    r.st0.read_rows(out.data());
    r.send(Kind::Rows, session, 0, flags, std::move(out), uint32_t(tokens.size()));
  };
  r.send(Kind::Open, 680, 0, 0, open_payload(p, 0, 4096));
  open_count(r, 1);
  uint64_t before = r.s1->model.rows_run();
  send_rows(680, {p[0]}, flag::kFinal | flag::kDraft);
  Message m;
  bool got = r.answer(680, Ms(2000), &m);
  expect(got && Code(error_code(m)) == Code::kProtocol && r.s1->model.rows_run() == before && open_count(r, 0) == 0,
         "admit rows: a drafted batch in a conversation without drafts: ERROR protocol before it runs (rows run " +
             std::to_string(r.s1->model.rows_run() - before) + ")");
  const std::vector<uint32_t> three(p.begin(), p.begin() + 3);
  r.send(Kind::Open, 681, 0, 0, open_payload(three, 3, 4096));
  open_count(r, 1);
  before = r.s1->model.rows_run();
  send_rows(681, std::vector<uint32_t>(p.begin(), p.begin() + 4), 0);
  got = r.answer(681, Ms(2000), &m);
  expect(got && Code(error_code(m)) == Code::kProtocol && r.s1->model.rows_run() == before && open_count(r, 0) == 0,
         "admit rows: a chunk of 4 past a prompt of 3 (K = 3): ERROR protocol before it runs (rows run " +
             std::to_string(r.s1->model.rows_run() - before) + ")");
}

// Which refusal wins, over the link: an OPEN wrong in two ways gets the code of the earlier pass.
void test_admit_order() {
  g_context = 64;
  g_draft_cap = 2;
  const auto long_p = prompt_of(65, 80), p = prompt_of(30, 81);
  const auto code_of = [](RawStage0& r, uint32_t session, uint64_t step, uint32_t flags, std::vector<uint8_t> payload) {
    r.send(Kind::Open, session, step, flags, std::move(payload));
    Message m;
    return r.answer(session, Ms(2000), &m) ? Code(error_code(m)) : Code::kNone;
  };
  {
    RawStage0 r(1 << 20);
    const uint32_t e = r.l0->epoch();
    const Code stride = code_of(r, 1, 0, flag::kResume, bytes_of(offer(65, {}, long_p, 16)));
    const Code point = code_of(r, 2, 6, flag::kResume, bytes_of(offer(65, {6}, long_p)));
    const Code step = code_of(r, 3, 16, flag::kResume, bytes_of(offer(65, {8}, long_p)));
    const Code only = code_of(r, 4, 8, flag::kResume, bytes_of(offer(65, {8}, long_p)));
    expect(stride == Code::kProtocol && point == Code::kProtocol && step == Code::kProtocol && only == Code::kContextLimit &&
               r.s1->model.open_count() == 0 && r.l0->epoch() == e,
           "admit order: 65 tokens against a context of 64 with a wrong stride, point or step: ERROR protocol (" +
               code_text(stride) + ", " + code_text(point) + ", " + code_text(step) + "); alone: " + code_text(only));
  }
  {
    RawStage0 r(1 << 20, never(p));  // two places
    auto outside = long_p;
    outside[64] = kModel.vocab;
    const Code id = code_of(r, 1, 0, flag::kResume, bytes_of(drafted_offer(65, {}, outside, 3)));
    const Code length = code_of(r, 2, 0, flag::kResume, bytes_of(drafted_offer(65, {}, long_p, 3)));
    const Code driver = code_of(r, 3, 0, flag::kResume, bytes_of(drafted_offer(30, {}, p, 2, 29)));
    for (uint32_t s : {4u, 5u}) r.send(Kind::Open, s, 0, 0, open_payload(p, 0, 4096));
    const bool full = open_count(r, 2) == 2;
    const Code depth = code_of(r, 6, 0, flag::kResume, bytes_of(drafted_offer(30, {}, p, 3)));
    const Code room = code_of(r, 7, 0, flag::kResume, bytes_of(drafted_offer(30, {}, p, 2)));
    expect(id == Code::kProtocol && length == Code::kContextLimit && driver == Code::kContextLimit && full &&
               depth == Code::kUnsupported && room == Code::kOom && r.s1->model.open_count() == 2,
           "admit order, drafted offers: an id outside the vocabulary " + code_text(id) + ", 65 tokens " + code_text(length) +
               ", 30 against the driver's 29 " + code_text(driver) + ", 3 drafts of 2 and no place " + code_text(depth) +
               ", no place " + code_text(room));
  }
  RawStage0 r(0, never(p));
  const Code both = code_of(r, 1, 0, 0, open_payload(long_p, 3, 4096));
  expect(both == Code::kContextLimit && r.s1->model.open_count() == 0,
         "admit order: 65 tokens against 64 and 3 drafts on a stage loaded for 2: ERROR context_limit (" + code_text(both) + ")");
  std::vector<uint32_t> outside = p;
  outside[29] = kModel.vocab;
  const Code id = code_of(r, 2, 0, 0, open_payload(outside, 2, 4096));
  expect(id == Code::kProtocol && r.s1->model.open_count() == 0,
         "admit order: a drafted prompt whose last id is the vocabulary's size: ERROR protocol (" + code_text(id) + ")");
  for (uint32_t s = 10; s < 10 + StageServer::kMaxSessions; ++s) r.send(Kind::Open, s, 0, 0, open_payload(p, 0, 4096));
  const int full = open_count(r, int(StageServer::kMaxSessions));
  const Code cap = code_of(r, 20, 0, 0, open_payload(p, 3, 4096)), room = code_of(r, 21, 0, 0, open_payload(p, 2, 4096));
  expect(full == int(StageServer::kMaxSessions) && cap == Code::kUnsupported && room == Code::kOom,
         "admit order: 3 drafts on a stage loaded for 2 with every place taken: ERROR unsupported (" + code_text(cap) +
             "); 2 drafts: " + code_text(room));
  g_draft_cap = -1;
  g_context = 1 << 20;
}

// ROWS and terminals against the conversation's state: each refused one is ERROR protocol with nothing run or rewound,
// and the connection stays.
void test_admit_rows_state() {
  g_context = 4096;
  const auto p = prompt_of(4, 82);
  RawStage0 r(0, never(p));
  const uint32_t e = r.l0->epoch();
  struct Try {
    const char* what;
    uint32_t k;         // drafts a step
    bool prompt_first;  // the prompt runs before it
    Kind kind;
    uint64_t step;
    uint32_t rows, flags;
  };
  const Try tries[] = {
      {"FINAL before the prompt's end", 0, false, Kind::Rows, 0, 2, flag::kFinal},
      {"the prompt's last chunk without FINAL", 0, false, Kind::Rows, 0, 4, 0},
      {"a chunk past the prompt", 0, false, Kind::Rows, 0, 5, flag::kFinal},
      {"two rows in a decode step without drafts", 0, true, Kind::Rows, 4, 2, flag::kFinal},
      {"a decode step without FINAL", 0, true, Kind::Rows, 4, 1, 0},
      {"a drafted batch one row short of the offer", 3, true, Kind::Rows, 4, 3, flag::kFinal | flag::kDraft},
      {"a decode step without DRAFT in a conversation with drafts", 3, true, Kind::Rows, 4, 1, flag::kFinal},
      {"a CLOSE at step 1", 0, true, Kind::Close, 1, 0, 0},
      {"a CANCEL with FINAL", 0, true, Kind::Cancel, 0, 0, flag::kFinal},
  };
  uint32_t session = 700;
  Message m;
  for (const Try& t : tries) {
    r.send(Kind::Open, ++session, 0, 0, open_payload(p, t.k, 4096));
    bool ready = true;
    if (t.prompt_first) {
      r.st0.open(session);
      r.rows(session, p, 0, 4, true);
      ready = r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Token;
      r.st0.close(session);
    }
    open_count(r, 1);
    const uint64_t run = r.s1->model.rows_run();
    r.send(t.kind, session, t.step, t.flags, std::vector<uint8_t>(size_t(t.rows) * kModel.row_bytes), t.rows);
    const bool got = r.answer(session, Ms(2000), &m);
    expect(ready && got && Code(error_code(m)) == Code::kProtocol && r.s1->model.rows_run() == run &&
               open_count(r, 0) == 0 && r.l0->epoch() == e,
           std::string("admit rows state: ") + t.what + ": ERROR protocol, nothing run");
  }
  // Every draft of the batch at 4 is wrong, so the committed position is 5: the link lets the next batch start
  // anywhere in [5, 8], stage 1 at 5 alone.
  for (const auto& [at, rewind_oom] : {std::pair{6u, false}, std::pair{5u, false}, std::pair{5u, true}}) {
    r.send(Kind::Open, ++session, 0, 0, open_payload(p, 3, 4096));
    r.st0.open(session);
    r.rows(session, p, 0, 4, true);
    std::vector<Pick> picks;
    bool ready = r.answer(session, Ms(2000), &m) && decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 4;
    std::vector<uint32_t> batch;
    for (const Pick& pick : picks) batch.push_back(pick.token);
    const auto send_batch = [&](uint64_t step) {
      r.st0.run_tokens(session, batch.data(), uint32_t(batch.size()));
      std::vector<uint8_t> rows(batch.size() * kModel.row_bytes);
      r.st0.read_rows(rows.data());
      r.send(Kind::Rows, session, step, flag::kFinal | flag::kDraft, std::move(rows), uint32_t(batch.size()));
    };
    const int rewinds = r.s1->model.rewinds();
    r.s1->model.fail_rewind = rewind_oom;
    if (ready) send_batch(4);
    if (rewind_oom) {
      expect(ready && r.answer(session, Ms(2000), &m) && Code(error_code(m)) == Code::kOom && open_count(r, 0) == 0 &&
                 r.s1->model.rewinds() == rewinds && r.l0->epoch() == e,
             "admit rows state: rewind allocation failure returns ERROR oom and releases the session");
      r.st0.close(session);
      continue;
    }
    ready = ready && r.answer(session, Ms(2000), &m) && m.h.kind == Kind::Token && m.h.rows == 7 &&
            r.s1->model.rewinds() == rewinds + 1;
    if (!ready) {
      expect(false, "admit rows state: a drafted batch at 4 is answered by its 4 picks and 3 drafts, its rejected rows dropped");
      return;
    }
    const uint64_t run = r.s1->model.rows_run();
    r.st0.rewind(session, 5);
    send_batch(at);
    const bool got = r.answer(session, Ms(2000), &m);
    const bool ok = at == 5 ? m.h.kind == Kind::Token && r.s1->model.rewinds() == rewinds + 2
                            : Code(error_code(m)) == Code::kProtocol && r.s1->model.rewinds() == rewinds + 1 &&
                                  r.s1->model.rows_run() == run;
    expect(got && ok && r.l0->epoch() == e,
           "admit rows state: after a batch that kept no draft, the next at " + std::to_string(at) +
               (at == 5 ? " runs" : ": ERROR protocol, no rewind and no run"));
    r.send(Kind::Close, session, 0, 0);
    r.st0.close(session);
    open_count(r, 0);
  }
  g_context = 1 << 20;
}

// Two conversations draft on stage 1, a batch of each in turn, every draft wrong. Rule: stage 1 drops a batch's rejected
// rows before it answers it, so one set of rollback states serves every conversation (205 MiB a set on a DGX Spark
// pair's second box).
void test_draft_in_turn() {
  g_context = 4096;
  const auto p = prompt_of(4, 82);
  RawStage0 r(0, never(p));
  const uint32_t e = r.l0->epoch();
  const uint32_t ids[] = {801, 802};
  std::map<uint32_t, std::vector<uint32_t>> batch;
  Message m;
  const auto take = [&](uint32_t id, uint32_t rows) {
    std::vector<Pick> picks;
    if (!r.answer(id, Ms(2000), &m) || m.h.kind != Kind::Token || m.h.rows != rows ||
        !decode_picks(m.payload, m.h.rows, &picks)) {
      return false;
    }
    // No draft is kept: the next batch is the first pick and the three new drafts.
    batch[id].assign(1, picks[0].token);
    for (size_t i = picks.size() - 3; i < picks.size(); ++i) batch[id].push_back(picks[i].token);
    return true;
  };
  bool ok = true;
  for (const uint32_t id : ids) {
    r.send(Kind::Open, id, 0, 0, open_payload(p, 3, 4096));
    r.st0.open(id);
    r.rows(id, p, 0, 4, true);
    ok = ok && take(id, 4);
  }
  expect(ok, "draft in turn: two drafted prompts are answered");
  for (uint32_t step = 4; ok && step < 8; ++step) {
    for (const uint32_t id : ids) {
      const int rewinds = r.s1->model.rewinds();
      r.st0.run_tokens(id, batch[id].data(), 4);
      std::vector<uint8_t> rows(4 * kModel.row_bytes);
      r.st0.read_rows(rows.data());
      r.st0.rewind(id, step + 1);
      r.send(Kind::Rows, id, step, flag::kFinal | flag::kDraft, std::move(rows), 4);
      ok = ok && take(id, 7);
      expect(ok && r.s1->model.rewinds() == rewinds + 1 && r.l0->epoch() == e,
             "draft in turn: conversation " + std::to_string(id) + "'s batch at " + std::to_string(step) +
                 " is answered with its rejected rows already dropped" + (ok ? "" : " (" + error_text(m) + ")"));
      if (!ok) break;
    }
  }
  for (const uint32_t id : ids) {
    r.send(Kind::Close, id, 0, 0);
    r.st0.close(id);
  }
  g_context = 1 << 20;
}

// A stage that drafts K a step runs K + 1 rows: the server refuses one whose chunk is smaller.
void test_admit_startup() {
  const OwnKey k0 = key(), k1 = key();
  const auto starts = [&](int cap) {
    g_draft_cap = cap;
    try {
      Stage1 s1(k1, k0, 0, 4, false, {}, 0, 0, never(prompt_of(4, 83)));
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  };
  const bool three = starts(3), four = starts(4);
  g_draft_cap = -1;
  expect(three && !four, "admit startup: chunks of 4 rows serve 3 drafts a step, not 4");
}

// Arm the allocator on the server thread after the model runs. rows_done advances just before send(),
// so a fault with that counter advanced exercises the actual link enqueue for the reply.
void test_rows_reply_oom() {
  std::atomic<int> nth{0};
  RawStage0 r(0, {}, [&](const StageServer&) {
    g_fail_thread = std::this_thread::get_id();
    g_fail_nth = nth.load();
  });
  const auto epoch = r.l0->epoch();
  for (Kind reply : {Kind::Ack, Kind::Token}) {
    const auto prompt = prompt_of(reply == Kind::Ack ? 2 : 1, 84);
    int enqueue_faults = 0;
    bool ok = true, delivered = false;
    for (int n = 1; n <= 32 && !delivered; ++n) {
      const uint32_t id = (reply == Kind::Ack ? 500 : 600) + n;
      r.open(id, 0, 0, "{\"prompt_tokens\":" + std::to_string(prompt.size()) + "}");
      r.st0.open(id);
      const auto before = r.s1->server->rows_done();
      g_fail_fired = 0;
      nth = n;
      r.rows(id, prompt, 0, 1, true);
      Message m;
      const bool got = r.answer(id, Ms(2000), &m);
      g_fail_nth = 0;
      if (g_fail_fired) {
        if (r.s1->server->rows_done() == before + 1) ++enqueue_faults;
        if (!got || Code(error_code(m)) != Code::kOom || open_count(r, 0) != 0) ok = false;
      } else {
        delivered = got && m.h.kind == reply;
        r.send(Kind::Close, id, 0, 0);
        if (!delivered || open_count(r, 0) != 0) ok = false;
      }
      r.st0.close(id);
    }
    expect(ok && delivered && enqueue_faults > 0 && r.l0->epoch() == epoch,
           std::string(reply == Kind::Ack ? "ACK" : "TOKEN") + " enqueue: " + std::to_string(enqueue_faults) +
               " allocation faults returned ERROR oom and released the session, then a healthy reply on the same epoch");
  }
}

// Every allocation from a message's delivery to its answer: for one OPEN of each kind (plain, drafted, RESUME on a stage
// without a store, RESUME that restores a stored point), the n-th allocation on stage 1's server thread fails, for
// n = 1, 2, ... until the OPEN is admitted untouched. The message's delivery (link next()) and every step that
// follows are on that thread. Each failure is that OPEN's ERROR oom with nothing open, the server goes on, and the
// session's window comes back: a chunk of the whole 32 KiB window goes on the failed session, which stage 1 drops
// without an answer.
void test_admit_oom_sweep() {
  g_context = 4096;
  g_window = 32u << 10;
  const auto p = prompt_of(3000, 78);
  struct Case {
    const char* what;
    size_t budget;
    bool drafter;
    uint32_t flags;
    uint64_t step;
    std::vector<uint8_t> payload;
    std::string admitted;  // open_outcome once admitted
  };
  const std::vector<Case> cases = {
      {"plain OPEN", 0, false, 0, 0, bytes_of("{\"prompt_tokens\":3000}"), "open"},
      {"drafted OPEN (K = 3, 3,000 ids)", 0, true, 0, 0, open_payload(p, 3, 4096), "open"},
      {"RESUME OPEN, stage without a store", 0, false, flag::kResume, 0, bytes_of(offer(3000, {}, p)), "ack 0"},
      {"RESUME OPEN restoring point 8", size_t(1) << 20, false, flag::kResume, 8, bytes_of(offer(3000, {8}, p)), "ack 8"},
      {"drafted RESUME OPEN restoring point 8", size_t(1) << 20, true, flag::kResume, 8, bytes_of(drafted_offer(3000, {8}, p, 3)),
       "ack 8"},
  };
  for (const Case& c : cases) {
    RawStage0 r(c.budget, c.drafter ? never(p) : Drafter{});
    if (c.budget) {  // stage 1 stores point 8 of p: a resumed conversation runs [0, 8) in two chunks
      r.open(900, flag::kResume, 0, c.drafter ? drafted_offer(3000, {}, p, 3) : offer(3000, {}, p));
      Message m;
      r.answer(900, Ms(2000), &m);
      r.st0.open(900);
      r.rows(900, p, 0, kReuseChunk, true);
      r.rows(900, p, kReuseChunk, kReuseChunk, true);
      r.answer(900, Ms(2000), &m);
      r.answer(900, Ms(2000), &m);
      r.send(Kind::Close, 900, 0, 0);
      open_count(r, 0);
    }
    uint32_t s = 900;
    int failed = 0;
    bool admitted = false, sends = true, each_oom = true;
    std::string bad;
    for (int n = 1; n <= 300 && !admitted; ++n) {
      ++s;
      g_fail_fired = 0;
      g_fail_thread = r.s1->thread.get_id();
      g_fail_nth = n;
      sends = sends && r.send(Kind::Open, s, c.step, c.flags, c.payload) == Code::kNone;
      std::string got = open_outcome(r, s, c.admitted == "open" ? 1 : 0);
      if (got == "open") std::this_thread::sleep_for(Ms(200));  // admission done; a fault after the open would show
      const bool fired = g_fail_fired > 0;
      g_fail_nth = 0;
      if (fired && got == "open") got = open_outcome(r, s, 0);
      if (!fired) {
        admitted = got == c.admitted;
        if (!admitted && bad.empty()) bad = "n " + std::to_string(n) + ": no fault and " + got;
        continue;
      }
      ++failed;
      if ((got != "error oom" || open_count(r, 0) != 0) && each_oom) {
        each_oom = false;
        bad = "n " + std::to_string(n) + ": " + got;
      }
      sends = sends && r.send(Kind::Rows, s, 0, 0, std::vector<uint8_t>(32u << 10), 128) == Code::kNone;
      r.send(Kind::Cancel, s, 0, 0);
    }
    expect(admitted && each_oom && sends && failed >= 1,
           std::string("admit oom sweep, ") + c.what + ": " + std::to_string(failed) +
               " allocations failed in turn, each ERROR oom with nothing open, then admitted (" + c.admitted +
               "); every send within the window" + (bad.empty() ? "" : " (" + bad + ")"));
    if (c.admitted.rfind("ack", 0) == 0 || c.admitted == "open") r.send(Kind::Close, s, 0, 0);
    open_count(r, 0);
    r.send(Kind::Open, 2000, 0, 0, bytes_of("{\"prompt_tokens\":30}"));
    expect(open_outcome(r, 2000, 1) == "open", std::string("admit oom sweep, ") + c.what + ": the server goes on");
  }
  g_window = 0;
  g_context = 1 << 20;
}

// The link judges no position between chunks, so stage 1 does: after a drafted batch the next one starts at the
// committed position (the first row and the drafts kept). Any other start, inside the batch or before it, ends that
// conversation alone, before anything is rewound or run.
void test_draft_position() {
  g_context = 4096;
  const auto p = prompt_of(3, 79);
  RawStage0 r(0, never(p));
  const std::vector<uint8_t> batch(4 * kModel.row_bytes);
  uint32_t s = 800;
  Message m;
  r.send(Kind::Open, 799, 0, 0, open_payload(p, 0, 4096));  // the sibling
  for (uint64_t at : {0ull, 3ull, 4ull, 5ull, 7ull, 8ull}) {
    r.send(Kind::Open, ++s, 0, 0, open_payload(p, 3, 4096));
    r.st0.open(s);
    r.rows(s, p, 0, 3, true);
    // The prompt's pick and three drafts, then the batch [3, 7): this draft model is never right, so 4 is committed.
    const bool first = r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Token && m.h.rows == 4;
    r.send(Kind::Rows, s, 3, flag::kFinal | flag::kDraft, batch, 4);
    const bool second = r.answer(s, Ms(2000), &m) && m.h.kind == Kind::Token && m.h.step == 3;
    const uint64_t before = r.s1->model.rows_run();
    r.send(Kind::Rows, s, at, flag::kFinal | flag::kDraft, batch, 4);
    const bool got = r.answer(s, Ms(2000), &m);
    const bool ran = r.s1->model.rows_run() != before;
    if (at == 4) {
      expect(first && second && got && m.h.kind == Kind::Token && m.h.step == 4 && ran,
             "draft position: after [3, 7) with every draft rejected, a batch at 4 runs");
    } else {
      expect(first && second && got && Code(error_code(m)) == Code::kProtocol && !ran && open_count(r, 1) == 1,
             "draft position: a batch at " + std::to_string(at) + " where 4 is due: ERROR protocol before it runs");
    }
    r.send(Kind::Close, s, 0, 0);
  }
  r.st0.open(799);
  r.rows(799, p, 0, 3, true);
  expect(r.answer(799, Ms(2000), &m) && m.h.kind == Kind::Token, "draft position: the sibling still answers");
  g_context = 1 << 20;
}

// The OPEN and ROWS frames stage 1 has read, in the order of the wire. A frame whose payload is still on its way is read
// again: it counts once.
std::mutex g_wire_mu;
std::vector<Header> g_wire;
bool wire_order(const uint8_t* bytes, Header* h) {
  if (!decode(bytes, h)) return false;
  if (h->kind != Kind::Open && h->kind != Kind::Rows) return true;
  std::lock_guard lock(g_wire_mu);
  if (g_wire.empty() || g_wire.back().seq != h->seq) g_wire.push_back(*h);
  return true;
}

// OPENs reach admission in the order of their numbers: with a conversation decoding, an OPEN of a thousand fragments
// and then one of a single fragment are queued at once; stage 1 opens both in that order and all three complete on the
// one connection. Fresh OPENs (a skipped member as padding) and RESUME ones (trailing space, the grammar's only slack),
// with drafts and with a store. The writer is held at the long OPEN's first fragment until the other messages are
// queued, and again inside its last one: the sibling's row has passed between them and the later OPEN has not begun.
void test_open_order() {
  const FaultsOnly quiet(Ms(100));  // the writer is held: no PING goes out
  g_fragment = 4096;
  const auto p = prompt_of(kReuseChunk, 81), q = prompt_of(kReuseChunk, 82), d = prompt_of(kReuseChunk, 83);
  struct Case {
    const char* what;
    size_t budget;
    uint32_t k, flags;
  };
  for (const Case& c : {Case{"fresh", 0, 0, 0}, Case{"fresh, drafted", 0, 3, 0},
                        Case{"RESUME, no store", 0, 0, flag::kResume}, Case{"RESUME, a store", size_t(1) << 20, 0, flag::kResume}}) {
    std::promise<void> first_go, last_go;
    std::atomic<bool> at_first{false}, in_last{false};
    const auto writer = [&, first = first_go.get_future().share(), last = last_go.get_future().share()](
                            SSL* ssl, const void* bytes, int size) {
      Header h;
      if (size <= int(kHeaderBytes) + 1 || !decode(static_cast<const uint8_t*>(bytes), &h) || h.kind != Kind::Open ||
          h.session != 2) {
        return SSL_write(ssl, bytes, size);
      }
      if (!at_first.exchange(true)) first.wait();
      if (h.flags & flag::kMore) return SSL_write(ssl, bytes, size);
      const int n = SSL_write(ssl, bytes, int(kHeaderBytes) + 1);  // the last fragment's header and one byte of it
      if (n > 0) {
        in_last = true;
        last.wait();
      }
      return n;
    };
    {
      std::lock_guard lock(g_wire_mu);
      g_wire.clear();
    }
    RawStage0 r(c.budget, c.k ? never(p) : Drafter{}, {}, wire_order, decode, writer);
    const uint32_t e = r.l0->epoch();
    // The place on the wire of the first frame `is` holds for; past the end: none yet.
    const auto place = [](const std::function<bool(const Header&)>& is) {
      std::lock_guard lock(g_wire_mu);
      return size_t(std::find_if(g_wire.begin(), g_wire.end(), is) - g_wire.begin());
    };
    const auto on_wire = [](const std::function<bool(const Header&)>& is) {
      std::lock_guard lock(g_wire_mu);
      return std::any_of(g_wire.begin(), g_wire.end(), is);
    };
    const auto payload = [&](const std::vector<uint32_t>& t, size_t pad) {
      if (c.flags) return bytes_of(offer(t.size(), {}, t) + std::string(pad, ' '));
      std::vector<uint8_t> out = open_payload(t, c.k, 4096);
      const std::string member = "\"x\":\"" + std::string(pad, 'a') + "\",";
      if (pad) out.insert(out.begin() + 1, member.begin(), member.end());
      return out;
    };
    std::vector<Pick> picks;  // the last TOKEN's: the pick, then the drafts
    const auto token = [&](uint32_t s, uint64_t at, uint32_t want) {
      Message m;
      return r.answer(s, Ms(5000), &m) && m.h.kind == Kind::Token && m.h.step == at &&
             decode_picks(m.payload, m.h.rows, &picks) && !picks.empty() && picks[0].token == want;
    };
    const auto acked = [&](uint32_t s) {
      Message m;
      return !c.flags || (r.answer(s, Ms(5000), &m) && m.h.kind == Kind::Ack);
    };
    const uint32_t n = kReuseChunk;
    // The sibling decodes: its prompt's pick is in, its next row goes out behind the two OPENs.
    r.send(Kind::Open, 1, 0, c.flags, payload(d, 0));
    r.st0.open(1);
    bool ok = acked(1);
    r.rows(1, d, 0, n, true);
    const auto want = standin::reference(kModel, d, 2);
    ok = ok && token(1, 0, want[0]);
    expect(ok, std::string("open order, ") + c.what + ": the sibling is decoding");
    std::vector<uint8_t> big = payload(p, 4u << 20), small = payload(q, 0);
    std::vector<uint32_t> batch{want[0]};
    for (size_t i = 1; i < picks.size(); ++i) batch.push_back(picks[i].token);
    r.st0.run_tokens(1, batch.data(), uint32_t(batch.size()));
    std::vector<uint8_t> row(batch.size() * kModel.row_bytes);
    r.st0.read_rows(row.data());
    const bool sent = r.send(Kind::Open, 2, 0, c.flags, std::move(big)) == Code::kNone &&
                      observed([&] { return at_first.load(); }) &&
                      r.send(Kind::Open, 3, 0, c.flags, std::move(small)) == Code::kNone &&
                      r.send(Kind::Rows, 1, n, flag::kFinal | (c.k ? flag::kDraft : 0), std::move(row),
                             uint32_t(batch.size())) == Code::kNone;
    first_go.set_value();
    const auto last_of_2 = [](const Header& h) { return h.session == 2 && !(h.flags & flag::kMore); };
    const auto row_of_1 = [&](const Header& h) { return h.session == 1 && h.kind == Kind::Rows && h.step == n; };
    const auto open_3 = [](const Header& h) { return h.session == 3; };
    const bool partial = observed([&] { return in_last && on_wire(last_of_2); }, Ms(20000));
    const size_t passed = place(row_of_1), behind = place(open_3), end = place(last_of_2);
    const int open = r.s1->model.open_count();  // neither OPEN is admitted before its last byte
    last_go.set_value();
    expect(sent && partial && passed > place([](const Header& h) { return h.session == 2; }) && passed < end,
           std::string("open order, ") + c.what + ": the decoding sibling's row passes between the fragments of OPEN 2");
    expect(partial && open == 1 && behind > end,
           std::string("open order, ") + c.what + ": OPEN 3 has not begun while the last fragment of OPEN 2 is half written (" +
               std::to_string(open) + " open, frames " + std::to_string(end) + " and " + std::to_string(behind) + ")");
    for (uint32_t s : {2u, 3u}) {
      r.st0.open(s);
      ok = acked(s) && ok;
      r.rows(s, s == 2 ? p : q, 0, n, true);
    }
    const bool t2 = token(2, 0, standin::reference(kModel, p, 1)[0]), t3 = token(3, 0, standin::reference(kModel, q, 1)[0]);
    const bool t1 = token(1, n, want[1]);
    expect(sent && ok && t1 && t2 && t3 && r.l0->epoch() == e && open_count(r, 3) == 3,
           std::string("open order, ") + c.what + ": all three conversations answer on one connection, no ERROR");
    expect(r.s1->model.opened == std::vector<uint32_t>{1, 2, 3},
           std::string("open order, ") + c.what + ": stage 1 opened 2 (4 MiB) before 3");
  }
  g_fragment = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Fault injection beside a live sibling (docs/stage-link.md section 7). Each case states what a failed allocation may
// leave behind: one conversation's ERROR oom with the sibling and the connection untouched, or a connection that ended,
// was released once at stage 1 and came back by itself. After either, every place of stage 1 can be filled again.

std::atomic<uint32_t> g_credit_of{0};
std::atomic<uint64_t> g_credit{0};
bool driver_reads(const uint8_t* bytes, Header* h) {
  g_io0 = std::this_thread::get_id();
  if (!decode(bytes, h)) return false;
  if (h->kind == Kind::Credit && h->session == g_credit_of) g_credit += h->step;
  return true;
}
bool stage_reads(const uint8_t* bytes, Header* h) {
  g_io1 = std::this_thread::get_id();
  return decode(bytes, h);
}

unsigned faults_on(std::thread::id t) {
  unsigned n = 0;
  for (unsigned i = 0; i < std::min(g_any_fired.load(), 4096u); ++i) n += g_any_at[i].load() == t;
  return n;
}

// observed() for the sweeps, which wait a few thousand times: a look every 0.2 ms.
template <class Predicate>
bool soon(Predicate ready, Ms timeout = Ms(3000)) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (!ready()) {
    if (std::chrono::steady_clock::now() >= until) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return true;
}
bool holds(RawStage0& r, int sessions) {
  return soon([&] { return r.s1->model.open_count() == sessions; });
}

// Both ends on one connection, with nothing sent or ended by the test to get there.
bool both_up(RawStage0& r, uint32_t not_epoch = 0) {
  return soon([&] {
    const uint32_t a = r.l0->epoch(), b = r.s1->link->epoch();
    return a && a == b && a != not_epoch;
  });
}

// A conversation of its own number behind every earlier one; 0: refused by the link.
uint32_t open_next(RawStage0& r, const std::vector<uint8_t>& payload = {}, uint32_t flags = 0, uint64_t step = 0) {
  Header h;
  h.kind = Kind::Open;
  h.flags = flags;
  h.step = step;
  uint32_t id = 0;
  return r.l0->open(r.l0->epoch(), h, payload, &id) == Code::kNone ? id : 0;
}

// The sibling: a plain conversation that decodes one row a step, on the connection it was opened on and no other.
struct Sibling {
  uint32_t id = 0, epoch = 0;
  uint64_t at = 0;
  bool open(RawStage0& r) {
    at = 0;
    epoch = r.l0->epoch();
    id = open_next(r);
    return id && step(r);
  }
  bool step(RawStage0& r) {
    if (!id) return false;  // its OPEN was refused
    Header h;
    h.kind = Kind::Rows;
    h.session = id;
    h.step = at;
    h.flags = flag::kFinal;
    h.rows = 1;
    if (r.l0->send(epoch, h, std::vector<uint8_t>(kModel.row_bytes), Ms(1000)) != Code::kNone) return false;
    Message m;
    const auto until = std::chrono::steady_clock::now() + Ms(3000);
    while (!r.answer(id, Ms(2), &m)) {
      if (r.l0->epoch() != epoch || std::chrono::steady_clock::now() >= until) return false;
    }
    return m.h.kind == Kind::Token && m.h.step == at++;
  }
};

// Why each end's last connection ended, in its own words (an end that was told to stop first ends, then says so).
std::string ends_say(RawStage0& r) {
  soon([&] { return r.l0->stats().epoch == r.l0->epoch(); });
  return "stage 0: " + r.l0->stats().last_failure + "; stage 1: " + r.s1->link->stats().last_failure;
}

// Every place of stage 1 is free but `held`: that many more conversations open, one past them is refused, all close.
// Returns what went wrong. An OPEN that the link itself refuses has no conversation: nothing is sent for it.
std::string refills(RawStage0& r, int held) {
  std::vector<uint32_t> ids;
  const int cap = int(r.s1->places());
  for (int i = held; i <= cap; ++i) {  // the last one is past the places
    if (i == cap && !holds(r, cap)) return "a place was lost: " + std::to_string(r.s1->model.open_count()) + " open";
    ids.push_back(open_next(r));
    if (!ids.back()) return "the link refused an OPEN, its connection had ended (" + ends_say(r) + ")";
  }
  const uint32_t extra = ids.back();
  ids.pop_back();
  Message m;
  if (!r.answer(extra, Ms(2000), &m) || Code(error_code(m)) != Code::kOom) return "no refusal past the last place";
  bool quiet = true;
  for (uint32_t id : ids) {
    quiet &= r.inbox[id].empty();
    r.send(Kind::Close, id, 0, 0);
  }
  if (!quiet) return "an answer nobody asked for";
  return holds(r, held) ? "" : "a closed conversation kept its place";
}

// The pair serves again by itself: a new conversation answers on a connection other than `not_epoch`.
bool serves(RawStage0& r, uint32_t not_epoch) {
  return soon([&] {
    Sibling s;
    if (!both_up(r, not_epoch) || !s.open(r)) return false;
    r.send(Kind::Close, s.id, 0, 0);
    return true;
  });
}

// What one sweep did: `points` runs of `sites` places failed, `trials` in all; `on`: those of each role's threads.
struct Swept {
  int sites = 0, points = 0, trials = 0;
  int together = 0;  // failures that kTries trials could not repeat without what follows them
  int on[kOther + 1] = {};
  int others = 0;  // the kinds of other threads that a failure reached (g_kind)
  std::string bad;  // the first trial that went wrong, or the places that were met and never failed
};

bool faulted() { return g_faults > 0; }

// Forgets every place. A sweep that does not call it adds its places to those of the sweeps before it.
void forget_sites() {
  for (AllocSite& s : g_sites) {
    s.key = 0;
    s.met = s.ever = false;
  }
}

// The places met since forget_sites() that no trial ever failed, whether or not a sweep counted them.
std::string unfailed(int* met) {
  std::string out;
  *met = 0;
  for (const AllocSite& s : g_sites) {
    if (!s.key || !s.met) continue;
    ++*met;
    if (!s.ever) out += "\n  never failed in any sweep: role " + std::to_string(s.role) + place_name(s.pc);
  }
  return out;
}

// A trial's allocations count, and fail, from here to Spared::calm().
void arm() {
  for (AllocSite& s : g_sites) s.runs = 0;
  for (SiteRun& f : g_failed) f.set(-1, 0);
  g_faults = 0;
  g_fail_fired = 0;
  g_sites_on = true;
}

// Fails every allocation `trial` makes between arm() and Spared::calm(). `trial` starts from the same state each time and
// returns what went wrong. What only a failure reaches (making an ERROR, dialing again) fails in the trial that first
// meets it, and the failure before it is then repeated until it was the only one. The sweep ends when kQuiet trials in a
// row met no new place; a place that was met and never failed is a failure of the sweep. `lasting`: from the fault on,
// that thread has no memory at all, so nothing counts behind it. `only`: that thread's allocations alone. `behind`: the
// role that g_behind_role names. A place that no sweep has failed yet fails behind another failure in every mode.
Swept sweep(bool lasting, const std::function<std::string()>& trial, std::thread::id only = {}, int behind = 0) {
  constexpr int kQuiet = 8, kTries = 40;
  for (AllocSite& s : g_sites) {
    s.done = 0;
    s.counts = false;
  }
  for (int i = 0; i < kSites; ++i) g_kind[i] = i;
  g_sites_thread = only;
  g_lasting = lasting;
  g_behind_role = behind;
  Swept out;
  std::map<std::pair<int, unsigned>, int> again;  // failures to see alone, and how often each was tried
  for (int quiet = 0; out.bad.empty() && (quiet < kQuiet || int(again.size()) > out.together);) {
    auto it = std::find_if(again.begin(), again.end(), [](const auto& a) { return a.second < kTries; });
    if (it == again.end()) g_again.set(-1, 0);
    else g_again.set(it->first.first, it->first.second);
    ++out.trials;
    out.bad = trial();  // the one call: a place's name holds every return address
    const std::pair<int, unsigned> first{g_failed[0].site, g_failed[0].run};
    if (it != again.end()) ++it->second;
    if (g_faults > 1) again.try_emplace(first, 0);
    else again.erase(first);
    out.together = int(std::count_if(again.begin(), again.end(), [](const auto& a) { return a.second >= kTries; }));
    quiet = faulted() ? 0 : quiet + 1;
    if (out.bad.empty()) continue;
    std::string at = faulted() ? "" : "no fault";
    for (const SiteRun& f : g_failed) {
      if (f.site < 0) continue;
      at += (at.empty() ? "failing" : ", then") + place_name(g_sites[f.site].pc) + " (run " + std::to_string(f.run) + ")";
    }
    out.bad = at + ": " + out.bad;
  }
  g_again.set(-1, 0);
  std::string missed;
  std::set<int> kinds;
  for (const AllocSite& s : g_sites) {
    if (!s.counts) continue;
    ++out.sites;
    const int n = std::max(std::popcount(s.done & (kBehind - 1)), int(s.done != 0));
    out.points += n;
    out.on[s.role] += n;
    if (s.role == kOther && n) {
      kinds.insert(kind_of(int(&s - g_sites)));
    }
    if (!n) missed += "\n  never failed:" + place_name(s.pc);
  }
  if (out.bad.empty()) out.bad = missed;
  out.others = int(kinds.size());
  return out;
}

std::string counted(const Swept& w) {
  return std::to_string(w.points) + " runs of " + std::to_string(w.sites) + " allocation places failed in " +
         std::to_string(w.trials) + " trials (" + std::to_string(w.together) + " never alone), ";
}
std::string because(const std::string& bad) { return bad.empty() ? "" : " (" + bad + ")"; }

// Every connection stage 1 adopted but the one it has now was released, once.
bool released_once(RawStage0& r) {
  const auto s = r.s1->link->stats();
  return s.connections == s.releases + 1;
}

// ---------------------------------------------------------------------------------------------------------------
// A connection that ends while stage 1 holds two conversations that both ran on it.

// How long a candidate may keep its place, and until when `stage`'s present one may.
constexpr Ms kCandidate{5000};
std::chrono::steady_clock::time_point candidate_due(Link& stage) {
  std::lock_guard lock(stage.*Private<std::mutex Link::*>::get());
  return stage.*Private<std::chrono::steady_clock::time_point Link::*>::get();
}

// Another end for it, in the races that are not about the time: a slow machine must not run into it.
void candidate_until(Link& stage, std::chrono::steady_clock::time_point end) {
  std::lock_guard lock(stage.*Private<std::mutex Link::*>::get());
  stage.*Private<std::chrono::steady_clock::time_point Link::*>::get() = end;
}

// Stage 1 is inside a model run when its connection is lost, so the release of both sessions waits. Meanwhile a
// candidate waits for its place and a second one is refused, or its time runs out, or the stage is stopped. Whatever
// comes, nothing is adopted before both sessions are released, once. The time is the one the stage set itself, and the
// test waits for it: the dialer gives nothing up for an hour (FaultsOnly), so only that time can end the candidate.
void test_pending_sessions() {
  const FaultsOnly quiet(Ms(100));
  enum class Race { Second, Expiry, Stop };
  for (auto race : {Race::Second, Race::Expiry, Race::Stop}) {
    const std::string name = std::string("pending sessions, ") +
                             (race == Race::Second ? "second candidate: " : race == Race::Expiry ? "expiry: " : "stop: ");
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<bool> hold{false}, held{false};
    RawStage0 r(0, {}, [&](const StageServer&) {
      if (hold.exchange(false)) {
        held = true;
        gate.wait();
      }
    });
    Link& stage = *r.s1->link;
    Sibling a, b;
    expect(a.open(r) && b.open(r) && a.step(r) && holds(r, 2), name + "two conversations run");
    const auto start = stage.stats();
    hold = true;
    r.send(Kind::Rows, b.id, b.at, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
    expect(observed([&] { return held.load(); }), name + "one of them is inside its model run");
    r.l0->stop();
    expect(observed([&] { return !stage.epoch(); }), name + "the connection is lost");
    // What must not change until the run ends.
    const auto waits = [&] {
      const auto s = stage.stats();
      return !stage.epoch() && s.connections == start.connections && s.releases == start.releases &&
             r.s1->model.open_count() == 2;
    };
    const auto dial = config(0, false, r.k0, r.k1, stage.port());
    const auto dialled = std::chrono::steady_clock::now();
    Link first(dial);
    std::chrono::steady_clock::time_point due, seen;
    uint32_t candidate = 0;
    const bool pending = observed([&] {
      candidate = first.epoch();
      if (!candidate || stage.stats().pending != candidate) return false;
      due = candidate_due(stage);
      seen = std::chrono::steady_clock::now();
      if (race != Race::Expiry) candidate_until(stage, seen + std::chrono::hours(1));
      return stage.stats().pending == candidate;
    }, Ms(20000));
    expect(pending && waits(), name + "the candidate waits, both sessions are still there");
    expect(due >= dialled + kCandidate && due <= seen + kCandidate, name + "its time ends 5 s after it came");
    if (race == Race::Stop) {
      auto stopped = std::async(std::launch::async, [&] { r.s1->server->stop(); });
      expect(observed([&] { return first.epoch() != candidate; }) &&
                 stopped.wait_for(Ms(0)) == std::future_status::timeout && waits(),
             name + "the candidate is closed, the stop waits for the run");
      release.set_value();
      stopped.get();
      const auto s = stage.stats();
      expect(r.s1->model.open_count() == 0 && s.releases == start.releases + 1 && s.connections == start.connections &&
                 !s.pending && !stage.epoch(),
             name + "both sessions are released once, nothing is adopted");
      continue;
    }
    if (race == Race::Second) {
      Link second(dial);
      expect(observed([&] { return !second.stats().last_failure.empty(); }) && second.stats().connections == 0 &&
                 stage.stats().pending == candidate && first.epoch() == candidate && waits(),
             name + "it is refused, the first keeps its place");
      second.stop();
    } else {
      expect(observed([&] { return stage.stats().pending != candidate && first.epoch() != candidate; }, Ms(20000)) &&
                 std::chrono::steady_clock::now() >= due && waits(),
             name + "the candidate is closed, both sessions stay until the run ends");
    }
    release.set_value();
    uint32_t now = 0;
    const bool up = observed([&] { return (now = stage.epoch()) && first.epoch() == now; }, Ms(20000));
    const auto s = stage.stats();
    expect(up && r.s1->model.open_count() == 0 && s.releases == start.releases + 1 &&
               s.connections == start.connections + 1,
           name + "both sessions are released once, before the new connection");
    expect(now && now != start.epoch && (now == candidate) == (race == Race::Second),
           name + (race == Race::Second ? "the first candidate is adopted" : "a fresh candidate is adopted"));
    Standin model(0, 0, kReuseChunk);
    Driver driver(model, &first);
    const auto prompt = prompt_of(9, 86);
    const auto answer = driver.generate(prompt, gen(3));
    expect(answer.end == Answer::End::kMaxNew && answer.tokens == standin::reference(kModel, prompt, 3),
           name + "the next request answers (" + answer.why + ")");
  }
}

// Since `before` this end lost one connection, released it once and is on the one after it.
bool acknowledged_once(const LinkStats& before, const LinkStats& now) {
  return now.epoch && now.epoch != before.epoch && now.releases == before.releases + 1 &&
         now.connections == before.connections + 1;
}

// Threads blocked in the link's wait_up(). The count changes under the link's mutex, which the wait alone lets go of.
uint32_t waiting_up(Link& link) {
  std::lock_guard lock(link.*Private<std::mutex Link::*>::get());
  return link.*Private<uint32_t Link::*>::get();
}

// The connection is lost with two conversations that ran on it, while no request reads the driver's link: an idle
// driver whose thread is in wait_up(), and one that is blocked in a send while another waits for its answer.
void test_sibling_loss() {
  {
    const std::string name = "sibling loss, idle in wait_up: ";
    const FaultsOnly quiet(Ms(5));
    std::promise<void> release;
    std::atomic<bool> hold{false}, held{false};
    RawStage0 r(0, {}, {}, decode, decode,
                [&, gate = release.get_future().share()](SSL* ssl, const void* bytes, int size) {
      if (hold.exchange(false)) {
        held = true;
        gate.wait();
      }
      return SSL_write(ssl, bytes, size);
    });
    Standin model(0, 0, kReuseChunk);
    Driver driver(model, r.l0.get());
    Sibling a, b;
    expect(a.open(r) && b.open(r) && a.step(r) && b.step(r) && holds(r, 2), name + "two conversations run");
    // The link's own thread is held at its next PING: the loss is asked for, and a thread is in wait_up() before any
    // end acts on it.
    hold = true;
    expect(observed([&] { return held.load(); }), name + "the link's thread is held");
    const auto driver_was = r.l0->stats(), stage_was = r.s1->link->stats();
    r.l0->abort_epoch(a.epoch);
    auto up = std::async(std::launch::async, [&] { return r.l0->wait_up(Ms(20000)) ? r.l0->epoch() : 0; });
    expect(observed([&] { return waiting_up(*r.l0) == 1; }, Ms(10000)) &&
               up.wait_for(Ms(0)) == std::future_status::timeout &&
               r.l0->stats().releases == driver_was.releases && r.s1->link->stats().releases == stage_was.releases &&
               r.s1->model.open_count() == 2,
           name + "a thread is blocked in wait_up(), nothing is released yet");
    release.set_value();
    // The new connection wakes it, not the end of its own 20 s.
    const bool woke = up.wait_for(Ms(10000)) == std::future_status::ready;
    const uint32_t now = up.get();
    expect(woke && now && now != a.epoch, name + "the waiting thread gets the new connection");
    const auto once = [&] {
      return acknowledged_once(driver_was, r.l0->stats()) && acknowledged_once(stage_was, r.s1->link->stats()) &&
             both_up(r, a.epoch);
    };
    expect(observed(once) && r.l0->epoch() == now, name + "each end acknowledges the loss once");
    expect(model.open_count() == 0 && r.s1->model.open_count() == 0, name + "both models are empty");
    Header h;
    h.kind = Kind::Rows;
    h.rows = 1;
    h.flags = flag::kFinal;
    bool lost = true;
    for (const Sibling* s : {&a, &b}) {
      h.session = s->id;
      h.step = s->at;
      lost &= r.l0->send(s->epoch, h, std::vector<uint8_t>(kModel.row_bytes), Ms(100)) == Code::kPeerLost;
    }
    expect(lost, name + "both old conversations end with peer_lost");
    const auto prompt = prompt_of(9, 87);
    const auto answer = driver.generate(prompt, gen(3));
    expect(answer.end == Answer::End::kMaxNew && answer.tokens == standin::reference(kModel, prompt, 3) && once(),
           name + "the next request answers on that connection (" + answer.why + ")");
  }
  const std::string name = "sibling loss, blocked in send: ";
  const FaultsOnly quiet(Ms(100));
  std::promise<void> release;
  auto gate = release.get_future().share();
  std::atomic<bool> held{false};
  std::atomic<Standin*> stage1{nullptr};
  uint64_t ran = 0;
  g_window = kModel.row_bytes * kReuseChunk;
  // Stage 1 stops at the end of the first full chunk: the long prompt's, the other conversation runs single rows.
  RawStage0 r(0, {}, [&](const StageServer&) {
    const uint64_t rows = stage1.load()->rows_run() - ran;
    ran += rows;
    if (rows == kReuseChunk && !held.exchange(true)) gate.wait();
  });
  g_window = 0;
  stage1 = &r.s1->model;
  Standin sibling_model(0, 0, kReuseChunk), model(0, 0, kReuseChunk);
  Driver sibling(sibling_model, r.l0.get()), driver(model, r.l0.get());
  GenerateConfig endless = gen(1000000), few = gen(3);
  endless.chunk_deadline = endless.decode_deadline = few.chunk_deadline = few.decode_deadline = Ms(20000);
  auto answering = std::async(std::launch::async, [&] { return sibling.generate(prompt_of(1, 88), endless); });
  expect(observed([&] { return sibling_model.rows_run() > 4; }), name + "a conversation is decoding");
  const auto prompt = prompt_of(32, 89);
  auto sending = std::async(std::launch::async, [&] { return driver.generate(prompt, few); });
  // Three chunks computed, the window full of the second: the third cannot be sent before stage 1 goes on.
  expect(observed([&] { return held && model.rows_run() == 3 * kReuseChunk && r.l0->stats().blocked_sends == 1; }) &&
             r.s1->model.open_count() == 2,
         name + "the other one waits for credit, both ran on stage 1");
  const auto driver_was = r.l0->stats(), stage_was = r.s1->link->stats();
  r.l0->abort_epoch(driver_was.epoch);
  const bool woke = sending.wait_for(Ms(10000)) == std::future_status::ready &&
                    answering.wait_for(Ms(10000)) == std::future_status::ready;
  expect(woke && r.s1->link->stats().releases == stage_was.releases && r.s1->model.open_count() == 2,
         name + "the loss ends both requests while stage 1 is still inside its run");
  release.set_value();
  for (auto* request : {&sending, &answering}) {
    const auto a = request->get();
    expect(a.end == Answer::End::kFailed && a.code == Code::kPeerLost,
           name + (request == &sending ? "the blocked" : "the waiting") + " request ends with peer_lost (" + a.why + ")");
  }
  const auto once = [&] {
    return acknowledged_once(driver_was, r.l0->stats()) && acknowledged_once(stage_was, r.s1->link->stats()) &&
           both_up(r, driver_was.epoch);
  };
  expect(observed(once), name + "each end acknowledges the loss once");
  expect(sibling_model.open_count() == 0 && model.open_count() == 0 && r.s1->model.open_count() == 0,
         name + "every model is empty");
  const auto answer = driver.generate(prompt, few);
  expect(answer.end == Answer::End::kMaxNew && answer.tokens == standin::reference(kModel, prompt, 3) && once(),
         name + "the next request answers on that connection (" + answer.why + ")");
}

// Stage 1 has taken a conversation's rows from the link when the connection is lost, and has not looked at them: they
// are of a connection that ended, so they are not run, although both sessions are still there. Nothing public stands
// between the two steps, so the test holds the lock that stage 1 takes next.
void test_stale_epoch() {
  const FaultsOnly quiet(Ms(100));
  PausedCleanup before;  // called ahead of the stage's own release, which then cannot come first
  auto entered = before.entered.get_future();
  RawStage0 r(0, {}, {}, stage_reads, driver_reads);
  Link& stage = *r.s1->link;
  Sibling a, b;
  expect(a.open(r) && b.open(r) && a.step(r) && b.step(r) && holds(r, 2), "stale epoch: two conversations run");
  stage.attach(before);
  auto& owners = stage.*link_owners();
  std::rotate(owners.begin(), owners.end() - 1, owners.end());
  const auto start = stage.stats();
  const uint64_t rows = r.s1->model.rows_run();
  const int rewinds = r.s1->model.rewinds();
  std::unique_lock busy((*r.s1->server).*Private<std::mutex StageServer::*>::get());
  g_credit = 0;
  g_credit_of = b.id;
  r.send(Kind::Rows, b.id, b.at, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
  expect(observed([&] { return g_credit == kModel.row_bytes; }), "stale epoch: stage 1 has taken the rows");
  g_credit_of = 0;
  r.l0->abort_epoch(a.epoch);
  expect(entered.wait_for(Ms(20000)) == std::future_status::ready && !stage.epoch(), "stale epoch: their connection is lost");
  busy.unlock();
  // An event that means nothing: once it is gone, stage 1 is done with the rows and asks its link for more.
  std::mutex& mu = stage.*Private<std::mutex Link::*>::get();
  std::list<Event>& events = stage.*Private<std::list<Event> Link::*>::get();
  {
    std::lock_guard lock(mu);
    events.emplace_back().type = Event::Type::kUp;
  }
  expect(observed([&] {
    std::lock_guard lock(mu);
    return events.empty();
  }), "stale epoch: stage 1 went on");
  expect(r.s1->model.rows_run() == rows && r.s1->model.rewinds() == rewinds && r.s1->model.open_count() == 2,
         "stale epoch: the old rows are neither run nor rewound");
  before.resume.set_value();
  expect(both_up(r, a.epoch) && holds(r, 0) && stage.stats().releases == start.releases + 1,
         "stale epoch: both sessions are released once");
  expect(serves(r, a.epoch) && r.inbox[a.id].empty() && r.inbox[b.id].empty(),
         "stale epoch: no answer to the old rows, the new connection serves");
  stage.detach(before);
}

bool last(const Header& h) { return !(h.flags & flag::kMore); }  // its message ends with this frame

// One rule of the link broken in a frame of a second conversation, as stage 1 reads it.
std::atomic<bool (*)(Header&)> g_break{nullptr};
bool broken_frame(const uint8_t* bytes, Header* h) {
  if (!decode(bytes, h)) return false;
  const auto change = g_break.load();
  return !change || h->session < 2 || change(*h);
}

// The DOWN record of the connection that `lose` ends: its code and its reason. A link with owners discards the record
// in the step that writes it, so `stage` keeps this one as a link without owners does; they stay registered and release
// as ever. The caller holds that release back: until then no other connection comes and stage 1 takes no event.
template <class Lose>
Event down_record(Link& stage, Lose lose) {
  std::mutex& mu = stage.*Private<std::mutex Link::*>::get();
  std::list<Event>& events = stage.*Private<std::list<Event> Link::*>::get();
  size_t& owners = stage.*Private<size_t Link::*>::get();
  std::unique_lock lock(mu);
  const size_t before = std::exchange(owners, 0);
  lock.unlock();
  lose();
  Event down;
  observed([&] {
    std::lock_guard look(mu);
    const auto is_down = [](const Event& e) { return e.type == Event::Type::kDown; };
    const auto it = std::find_if(events.begin(), events.end(), is_down);
    if (it == events.end()) return false;
    down = std::move(*it);
    events.clear();  // what the link itself discards for its owners
    return true;
  }, Ms(10000));
  lock.lock();
  owners = before;
  return down;
}

// Every rule a frame can break ends the connection with protocol_error, so both conversations end with it: the one that
// broke it and its sibling, which is decoding: stage 1 is inside its row. No conversation gets an ERROR of its own, and
// the next connection serves.
void test_stage_violations() {
  const FaultsOnly quiet(Ms(100));
  g_fragment = kModel.row_bytes;  // one row a fragment
  g_window = 1000;                // the largest message: an OPEN of 1000 bytes crosses in four fragments
  enum class Say { Rows, Row, Open, Close };  // a chunk of two rows, of one; that OPEN; a CLOSE
  struct Case {
    const char* what;
    Say say;
    bool (*change)(Header&);
    std::string why;
  };
  const std::string rule = "protocol error: ";
  const std::vector<Case> cases = {
      {"a gap between a chunk's fragments", Say::Rows, [](Header& h) { h.step += last(h); return true; },
       rule + "ROWS fragment at 2, expected 1"},
      {"a position that changes inside an OPEN", Say::Open, [](Header& h) { h.step += last(h); return true; },
       rule + "OPEN fragment at 1, expected 0"},
      {"another kind inside a message", Say::Open, [](Header& h) { if (last(h)) h.kind = Kind::Close; return true; },
       rule + "a fragment of another kind inside a message"},
      {"flags changed inside a message", Say::Open, [](Header& h) { if (last(h)) h.flags |= flag::kResume; return true; },
       rule + "flags changed inside a message"},
      {"rows changed inside a message", Say::Open, [](Header& h) { h.rows += last(h); return true; },
       rule + "rows changed inside a message"},
      // The 24 bytes more are the start of the next frame.
      {"a message above the largest", Say::Open, [](Header& h) { h.bytes = kModel.row_bytes; return true; },
       rule + "message above the largest allowed"},
      {"ROWS without rows", Say::Row, [](Header& h) { h.rows = 0; return true; }, rule + "ROWS of 0 rows in 256 bytes"},
      {"ROWS bytes that are not its rows", Say::Row, [](Header& h) { h.rows = 2; return true; },
       rule + "ROWS of 2 rows in 256 bytes"},
      {"ROWS past the largest position", Say::Row, [](Header& h) { h.step = UINT64_MAX; return true; },
       rule + "ROWS past the largest position"},
      {"a TOKEN to stage 1", Say::Close, [](Header& h) { h.kind = Kind::Token; return true; },
       rule + "TOKEN in the wrong direction"},
      {"an ACK to stage 1", Say::Close, [](Header& h) { h.kind = Kind::Ack; return true; },
       rule + "ACK in the wrong direction"},
      {"an ERROR to stage 1", Say::Close, [](Header& h) { h.kind = Kind::Error; return true; },
       rule + "ERROR in the wrong direction"},
      {"session 0", Say::Close, [](Header& h) { h.session = 0; return true; }, rule + "CLOSE for session 0"},
      {"a second HELLO", Say::Close, [](Header& h) { h.kind = Kind::Hello; return true; },
       rule + "a second HELLO on a connection"},
      {"a PING in fragments", Say::Close, [](Header& h) { h.kind = Kind::Ping; h.flags = flag::kMore; return true; },
       rule + "PING cannot be fragmented"},
      {"a lost frame", Say::Close, [](Header& h) { ++h.seq; return true; }, "was due (lost or reordered)"},
      {"another connection's number", Say::Close, [](Header& h) { ++h.epoch; return true; }, ", connection is "},
      {"an unknown flag", Say::Close, [](Header& h) { h.flags = 1u << 9; return true; }, rule + "unknown flags"},
      {"an unknown kind", Say::Close, [](Header& h) { h.kind = Kind(99); return true; }, rule + "unknown kind 99"},
      {"another wire version", Say::Close, [](Header& h) { h.ver = 99; return true; }, rule + "wire version 99"},
      {"a frame above one fragment", Say::Close, [](Header& h) { h.bytes = kModel.row_bytes + 1; return true; },
       "frame of 257 bytes"},
      {"bytes that are no frame", Say::Close, [](Header&) { return false; }, "bad magic"},
  };
  for (const Case& c : cases) {
    std::promise<void> release;
    std::atomic<bool> hold{false}, held{false};
    RawStage0 r(0, {}, [&, gate = release.get_future().share()](const StageServer&) {
      if (hold.exchange(false)) {
        held = true;
        gate.wait();
      }
    }, broken_frame);
    Sibling s;
    bool ok = s.open(r) && s.step(r);
    const uint32_t other = open_next(r);
    ok &= other && holds(r, 2);
    hold = true;
    ok &= r.send(Kind::Rows, s.id, s.at, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1) == Code::kNone &&
          observed([&] { return held.load(); });
    const Event down = down_record(*r.s1->link, [&] {
      g_break = c.change;
      if (c.say == Say::Open) {
        ok &= open_next(r, std::vector<uint8_t>(1000, ' ')) != 0;
      } else {
        const uint32_t rows = c.say == Say::Rows ? 2 : c.say == Say::Row ? 1 : 0;
        std::vector<uint8_t> bytes(rows * kModel.row_bytes);
        ok &= r.send(rows ? Kind::Rows : Kind::Close, other, 0, 0, std::move(bytes), rows) == Code::kNone;
      }
    });
    g_break = nullptr;
    ok &= down.type == Event::Type::kDown && down.epoch == s.epoch && down.code == Code::kProtocol &&
          down.why.find(c.why) != std::string::npos && r.s1->model.open_count() == 2;
    release.set_value();
    ok &= observed([&] { return r.s1->link->stats().releases == 1 && r.l0->epoch() != s.epoch; }) && holds(r, 0) &&
          serves(r, s.epoch) && released_once(r) && r.s1->link->stats().releases == 1;
    for (const auto& [id, answers] : r.inbox) ok &= answers.empty();
    expect(ok, std::string("stage violations, ") + c.what + ": both conversations end with the connection, the next one " +
                   "serves (" + code_name(down.code) + ", " + down.why + ")");
  }
  g_fragment = 0;
  g_window = 0;
}

// One allocation behind a chain of calls that `path` names bit by bit, one place a path: whether it failed. The two
// functions are called through a volatile table and end differently, so no compiler inlines, merges or skips a call.
int left_call(unsigned path, int calls);
int right_call(unsigned path, int calls);
int (*volatile g_step[2])(unsigned, int) = {left_call, right_call};
int fails_behind(unsigned path, int calls) {
  if (calls > 0) return g_step[path & 1](path >> 1, calls - 1);
  try {
    ::operator delete(::operator new(1));
    return 0;
  } catch (const std::bad_alloc&) {
    return 1;
  }
}
int left_call(unsigned path, int calls) { return fails_behind(path, calls) ? 1 : 0; }
int right_call(unsigned path, int calls) { return fails_behind(path, calls) ? 2 : 0; }

// The sweep's own rule: no place is met and left out, however many one trial meets, and whichever thread fails first.
void test_sweep_places() {
  Spared spared;
  forget_sites();
  constexpr unsigned kPlaces = 200, kRounds = 256, kThreads = 4;
  bool first = true;  // only the first trial meets the places
  Swept w = sweep(false, [&]() -> std::string {
    arm();
    if (std::exchange(first, false)) {
      std::thread([&] { for (unsigned i = 0; i < kPlaces; ++i) fails_behind(i, 8); }).join();
    }
    Spared::calm();
    return "";
  });
  expect(w.sites == int(kPlaces) && w.bad.empty(), "sweep places: one trial met " + std::to_string(w.sites) +
                                                       " new places and failed each" + because(w.bad));
  for (const bool lasting : {false, true}) {
    bool handled = true;
    w = sweep(lasting, [&]() -> std::string {
      std::atomic<bool> done{false};
      arm();
      std::thread t([&] {
        try {
          ::operator delete(::operator new(1));
        } catch (const std::bad_alloc&) {
          std::this_thread::sleep_for(Ms(20));
          done = true;
        }
      });
      soon([] { return faulted(); }, Ms(50));
      Spared::calm();
      handled &= done || !faulted();
      t.join();
      return "";
    });
    expect(w.sites > 0 && handled, "sweep places: a trial's failures are handled before it looks");
  }
  // One failure that never ends, kept here: the wait for it ends and names it.
  std::exception_ptr kept;
  g_any_all = true;
  std::thread([&] {
    try {
      ::operator delete(::operator new(1));
    } catch (...) {
      kept = std::current_exception();
    }
  }).join();
  g_any_all = false;
  const std::string left = unhandled(std::chrono::steady_clock::now() + Ms(50));
  kept = nullptr;
  // The place names this program's own frames (" +offset"). The first frame may be a library's: a sanitizer's
  // backtrace() is its own interceptor, which returns from there (#2140).
  const size_t place = left.find("; the last failure was at ");
  expect(left.find("failures still alive: 1, allocations still being decided: 0;") == 0 && place != std::string::npos &&
             left.find(" +", place) != std::string::npos &&
             unhandled(std::chrono::steady_clock::now() + Ms(50)).empty(),
         "sweep places: a failure that never ends is named" + because(left));
  // Four threads allocate at the same moment, each round at places of its own that failed before; then with the first
  // failure's thread out of memory, where one of the four fails and what the others met behind it does not count.
  forget_sites();
  for (const bool lasting : {false, true}) {
    unsigned round = 0;
    w = sweep(lasting, [&]() -> std::string {
      std::atomic<unsigned> ready{0};
      arm();
      if (round < kRounds) {
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < kThreads; ++t) {
          threads.emplace_back([&, path = round * kThreads + t] {
            for (++ready; ready < kThreads;) {}
            fails_behind(path, 10);
          });
        }
        for (std::thread& t : threads) t.join();
        ++round;
      }
      Spared::calm();
      return "";
    });
    expect(w.sites >= int(kRounds) && w.bad.empty(),
           std::string("sweep places: threads that allocate at once, ") +
               (lasting ? "out of memory from there on: " : "one fault: ") +
               std::to_string(w.sites) + " places count and each failed" + because(w.bad));
  }
  forget_sites();
}

std::atomic<int> g_stall_ms{0};
bool stalled_reads(const uint8_t* bytes, Header* h) {
  if (const int ms = g_stall_ms.exchange(0)) std::this_thread::sleep_for(Ms(ms));
  return decode(bytes, h);
}

// What a sweep reads from its pair is true: a link thread that got no processor for a while ends no connection there,
// and where a connection has ended, that is what the check says.
void test_sweep_pair() {
  Spared spared;
  {
    const FaultsOnly faults(Ms(5));
    RawStage0 r(0, {}, {}, stalled_reads);
    const bool up = both_up(r);
    const uint32_t e = r.l0->epoch();
    g_stall_ms = 900;
    const bool stalled = soon([] { return g_stall_ms == 0; });
    std::this_thread::sleep_for(Ms(1000));
    const std::string lost = refills(r, 0);
    expect(up && stalled && r.l0->epoch() == e && lost.empty(),
           "sweep pair: a stalled thread ends no connection" + because(lost));
  }
  RawStage0 r(0);
  const bool up = both_up(r);
  r.s1->link->stop();  // for good: no new connection comes up before the look
  const bool down = soon([&] { return r.l0->epoch() == 0; });
  const std::string lost = refills(r, 0);
  expect(up && down && lost.find("the link refused an OPEN") == 0 && lost.find("(stage 0: ;") == std::string::npos,
         "sweep pair: an ended connection is named" + because(lost));
}

// Every allocation on any link or server thread while one request crosses beside a sibling: a drafted OPEN, an OPEN with
// reuse of a prompt stage 1 does not hold (it stores a point and evicts another), and one that resumes at a stored point.
// Then the same with the thread out of memory from there on, so that the ERROR cannot be made either. Behind a failure
// only the server's work counts here: one on an I/O thread ends the connection, and the reconnect sweep fails what follows.
// A place that neither has failed yet fails here all the same: the two sweeps see different ends of a connection.
void test_fault_sweep() {
  Spared spared;
  forget_sites();
  const FaultsOnly faults(Ms(5));
  struct Mode {
    const char* name;
    size_t budget;
    bool stored;
    bool drafts = false;  // with the store
  };
  constexpr size_t kPoint = 8 * 64 + 256;  // the stand-in's cache of 8 positions and a state
  for (const Mode& mode : {Mode{"drafted OPEN", 0, false}, Mode{"RESUME of a new prompt", 3 * kPoint, false},
                           Mode{"RESUME at a stored point", size_t(1) << 20, true},
                           Mode{"drafted RESUME of a new prompt", 3 * kPoint, false, true},
                           Mode{"drafted RESUME at a stored point", size_t(1) << 20, true, true}}) {
    for (const bool lasting : {false, true}) {
      const std::string name = std::string("fault sweep, ") + mode.name +
                               (lasting ? ", out of memory from there on: " : ", one fault: ");
      const bool resume = mode.budget != 0;
      const auto prompt = prompt_of(12, 91);
      const uint32_t want = standin::reference(kModel, prompt, 1)[0];
      // One request; its ROWS follow the OPEN at once, as the driver's do.
      const auto request = [&](RawStage0& r, const std::vector<uint32_t>& p, uint64_t from, uint32_t e, uint64_t* bytes) {
        const std::vector<uint32_t> have(from ? 1 : 0, 8);
        const auto payload = !resume ? open_payload(p, 3, 4096)
                                     : bytes_of(mode.drafts ? drafted_offer(p.size(), have, p, 3) : offer(p.size(), have, p));
        Header h;
        h.kind = Kind::Open;
        h.flags = resume ? flag::kResume : 0;
        h.step = from;
        uint32_t id = 0;
        r.l0->open(e, h, payload, &id);
        *bytes = payload.size();
        if (!id) return id;
        r.st0.open(id);
        for (uint64_t pos = 0; pos < p.size(); pos += kReuseChunk) {
          r.rows(id, p, pos, kReuseChunk, false);
          if (pos < from) continue;
          std::vector<uint8_t> out(kReuseChunk * kModel.row_bytes);
          r.st0.read_rows(out.data());
          *bytes += out.size();
          h.kind = Kind::Rows;
          h.session = id;
          h.step = pos;
          h.rows = kReuseChunk;
          h.flags = pos + kReuseChunk == p.size() ? flag::kFinal : 0;
          r.l0->send(e, h, std::move(out), Ms(1000));
        }
        r.st0.close(id);
        return id;
      };
      const auto last = [](RawStage0& r, uint32_t id, uint32_t e, Message* m) {  // its TOKEN or ERROR; false: the connection ended
        const auto until = std::chrono::steady_clock::now() + Ms(3000);
        while (r.l0->epoch() == e && std::chrono::steady_clock::now() < until) {
          if (r.answer(id, Ms(2), m) && m->h.kind != Kind::Ack) return true;
        }
        return false;
      };
      int alone = 0, ended = 0;
      const Swept w = sweep(lasting, [&]() -> std::string {
        // A pair of its own for each trial: buffers that grew in an earlier one would not allocate again.
        // Each run waits 2 ms: the answer before it has left the queue, so the next one allocates its entry every time.
        RawStage0 r(mode.budget, resume && !mode.drafts ? Drafter{} : never(prompt), [](const StageServer&) { std::this_thread::sleep_for(Ms(2)); },
                    stage_reads, driver_reads);
        g_server = r.s1->thread.get_id();
        std::string bad;
        const auto check = [&](bool ok, const std::string& what) {
          if (!ok && bad.empty()) bad = what;
        };
        Message m;
        uint64_t bytes = 0;
        // The starting state: the store holds the prompt's point 8, or is full with three other prompts' points.
        check(both_up(r), "the pair is down");
        for (int i = 0; resume && i < (mode.stored ? 1 : 3); ++i) {
          const uint32_t id = request(r, mode.stored ? prompt : prompt_of(12, 201 + i), 0, r.l0->epoch(), &bytes);
          check(last(r, id, r.l0->epoch(), &m) && m.h.kind == Kind::Token, "no answer before the fault");
          r.send(Kind::Close, id, 0, 0);
          check(holds(r, 0), "a session stayed before the fault");
        }
        Sibling s;
        const bool started = s.open(r);
        check(started, "the sibling did not start (" + ends_say(r) + ")");
        const uint32_t e = r.l0->epoch();
        const uint64_t releases = r.s1->link->stats().releases;
        const uint64_t ran = r.s1->model.rows_run() - s.at;
        g_credit = 0;
        g_credit_of = s.id + 1;
        arm();
        const uint32_t id = request(r, prompt, mode.stored ? 8 : 0, e, &bytes);
        const bool answered = last(r, id, e, &m);
        soon([] { return faulted(); }, Ms(12));  // two PINGs
        Spared::calm();
        const bool fired = faulted();
        // A fault after the answer (a PING's or a credit's entry) still ends the connection: seen by a sibling that fails.
        if (answered && s.step(r) && s.step(r)) {
          const bool error = m.h.kind == Kind::Error;
          std::vector<Pick> picks;
          if (error) {
            ++alone;
            check(fired && Code(error_code(m)) == Code::kOom, "an ERROR that is not one fault's oom");
          } else {
            check(m.h.step == 8 && decode_picks(m.payload, m.h.rows, &picks) && picks[0].token == want, "a wrong TOKEN");
            r.send(Kind::Close, id, 0, 0);
          }
          check(holds(r, 1), "the request left its session open");
          check(soon([&] { return g_credit == bytes; }), "the request's bytes did not all come back as credit");
          check(s.step(r) && r.inbox[id].empty(), "the sibling stopped, or a second answer came");
          check(r.s1->model.rows_run() - s.at - ran <= prompt.size(), "rows ran after the request had failed");
          check(r.l0->epoch() == e && r.s1->link->stats().releases == releases, "the connection did not stay");
          const std::string lost = refills(r, 1);
          check(lost.empty(), lost);
          r.send(Kind::Close, s.id, 0, 0);
          check(holds(r, 0), "the sibling did not close");
        } else {
          ++ended;
          check(fired, "the connection ended without a fault (" + ends_say(r) + ")");
          check(both_up(r, e), "the pair did not reconnect by itself");
          check(r.s1->link->stats().releases > releases && released_once(r) && holds(r, 0),
                "the ended connection's sessions were not released once");
          const std::string lost = refills(r, 0);
          check(lost.empty(), "with the connection: " + lost);
        }
        if (r.s1->reuse) {  // read while stage 1 has nothing to do
          check(r.s1->reuse->region_in_use() == r.s1->reuse->bytes(), "the store lost a part of its memory");
        }
        return bad;
      }, {}, kServer);
      expect(w.bad.empty(), name + counted(w) + std::to_string(alone) + " trials ended the request alone, " +
                                std::to_string(ended) + " with its connection" + because(w.bad));
      if (lasting) {
        expect(ended > 0, name + "an ERROR that cannot be made ends the connection");
      } else {
        expect(alone > 0 && w.on[kServer] && w.on[kIo0] && w.on[kIo1],
               name + "faults reached the server (" + std::to_string(w.on[kServer]) + ") and both I/O threads (" +
                   std::to_string(w.on[kIo0]) + ", " + std::to_string(w.on[kIo1]) + ")");
      }
    }
  }
  int met = 0;
  const std::string never = unfailed(&met);
  expect(met > 0 && never.empty(), "fault sweep: each of the " + std::to_string(met) + " places met failed" + because(never));
}

// Every allocation on any link thread while a lost connection is replaced (dialing, both handshakes, the handoff,
// adoption, the first PINGs): the pair comes back with nothing from outside, whatever thread it hit.
void test_reconnect_sweep() {
  Spared spared;
  const FaultsOnly faults(Ms(5));
  const Swept w = sweep(false, [&]() -> std::string {
    RawStage0 r(0, {}, {}, stage_reads, driver_reads);
    g_server = r.s1->thread.get_id();
    Sibling s;
    if (!both_up(r) || !s.open(r)) return "the sibling did not start";
    const uint32_t e = r.l0->epoch();
    const uint64_t releases = r.s1->link->stats().releases;
    arm();
    r.l0->abort_epoch(e);
    bool up = false;
    for (int failed = -1; !up && failed != g_faults;) {
      failed = g_faults;
      up = both_up(r, e);
    }
    soon([] { return faulted(); }, Ms(12));  // two PINGs
    Spared::calm();
    if (!up) return "no new connection within 3 s of the last failed allocation";
    if (!serves(r, e)) return "the new connection did not serve";
    if (!holds(r, 0) || r.s1->link->stats().releases == releases || !released_once(r)) return "the old session stayed";
    return refills(r, 0);
  });
  expect(w.bad.empty(), "reconnect sweep: " + counted(w) + "each time the pair came back" + because(w.bad));
  expect(w.others == 2 && w.on[kIo0] && w.on[kIo1],
         "reconnect sweep: faults reached the dialer and the acceptor (" + std::to_string(w.others) + " threads, " +
             std::to_string(w.on[kOther]) + ") and both I/O threads (" + std::to_string(w.on[kIo0]) + ", " +
             std::to_string(w.on[kIo1]) + ")");
  int met = 0;  // with the fault sweep's places, when it ran before
  const std::string never = unfailed(&met);
  expect(met >= w.sites && never.empty(), "reconnect sweep: each of the " + std::to_string(met) +
                                              " places this and the fault sweep met failed" + because(never));
}

// Stage 1 is inside a model run when its connection is lost, and the dialer comes back twelve times before the run ends:
// nothing is adopted, the old sessions stay until the run is over, and the one release that is due still happens, with
// every link thread out of memory by then. Once memory is back the pair connects with nothing from outside.
void test_sustained_oom() {
  Spared spared;
  std::promise<void> release;
  auto gate = release.get_future().share();
  std::atomic<bool> hold{false}, held{false};
  constexpr size_t kStore = size_t(1) << 20;
  auto r = std::make_unique<RawStage0>(kStore, Drafter{}, [&](const StageServer&) {
    if (hold.exchange(false)) {
      held = true;
      gate.wait();
    }
  }, stage_reads, driver_reads);
  Sibling s;
  expect(both_up(*r) && s.open(*r) && open_next(*r) && open_count(*r, 2) == 2, "sustained oom: two sessions open");
  const auto start = r->s1->link->stats();
  hold = true;
  r->send(Kind::Rows, s.id, s.at, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1);
  expect(observed([&] { return held.load(); }), "sustained oom: stage 1 is inside a run");
  int dials = 0;
  uint32_t last = r->l0->epoch();
  for (; dials < 12; ++dials) {
    r->l0->abort_epoch(last);
    if (!observed([&] { return r->l0->epoch() && r->l0->epoch() != last; })) break;
    last = r->l0->epoch();
  }
  auto now = r->s1->link->stats();
  expect(dials == 12 && now.connections == start.connections && now.releases == start.releases &&
             r->s1->model.open_count() == 2,
         "sustained oom: " + std::to_string(dials) + " new connections while the run holds the sessions, none adopted");
  g_any_fired = 0;
  g_any_all = true;
  r->l0->abort_epoch(last);
  const auto helper_faults = [&] {  // the server is held: what is not an I/O thread's is the dialer's or the acceptor's
    return g_any_fired - faults_on(g_io0) - faults_on(g_io1);
  };
  expect(observed([&] { return helper_faults() >= 18; }, Ms(8000)),  // an attempt fails at most once at each end
         "sustained oom: at least " + std::to_string(helper_faults() / 2) + " attempts to connect failed");
  release.set_value();
  expect(observed([&] { return r->s1->link->stats().releases == start.releases + 1; }) && open_count(*r, 0) == 0,
         "sustained oom: the sessions are released once, without memory");
  now = r->s1->link->stats();
  expect(now.connections == start.connections && !r->s1->link->epoch(), "sustained oom: still nothing adopted");
  Spared::calm();
  expect(both_up(*r) && r->s1->link->stats().releases == start.releases + 1,
         "sustained oom: memory is back and so is the pair");
  Sibling t;
  const std::string lost = refills(*r, 0);
  expect(lost.empty() && t.open(*r) && t.step(*r), "sustained oom: every place serves again" + because(lost));
  // The end of both links, of a live session and of both stages' filled stores needs no memory either, on whatever
  // thread they end: this one is not spared now.
  auto store = std::make_unique<PrefixReuse>(r->st0, kStore, kReuseStride);
  auto driver = std::make_unique<Driver>(r->st0, r->l0.get(), store.get());
  bool filled = true;
  for (uint32_t seed : {94u, 95u, 96u}) filled &= driver->generate(prompt_of(20, seed), gen(2)).end == Answer::End::kMaxNew;
  filled &= driver->generate(spliced(prompt_of(20, 94), 12, 20, 97), gen(2)).reused == 8;
  // Stage 1's store belongs to its server's thread, which is idle once this answered.
  filled &= t.step(*r) && store->region_in_use() > 0 && r->s1->reuse->region_in_use() > 0;
  expect(filled, "sustained oom: a session is open and both stores are filled");
  t_spared = false;
  const uint64_t before = t_allocs;
  g_any_all = true;
  driver.reset();
  store.reset();
  r->l0.reset();
  r->s1.reset();
  g_any_all = false;
  t_spared = true;
  const bool none = t_allocs == before;
  expect(none, "sustained oom: both ends and their filled stores stop without memory");
}

// Every allocation of Driver::generate, alone and then with all after it: never an exception, never a finished answer
// after a fault, and neither stage keeps the conversation (its CANCEL arrived or the connection ended). On a pair beside
// a sibling and in one process; with drafts, and with a store that is full (the prompt splits a stored run and evicts
// others) or holds the prompt. Whatever the fault left of the store, it then serves the prompt again and ends without
// memory.
void test_driver_sweep() {
  const FaultsOnly faults(g_ping);
  forget_sites();
  const auto p = prompt_of(10, 92);
  const auto want = standin::reference(kModel, p, 6);
  std::vector<uint32_t> truth = p;
  truth.insert(truth.end(), want.begin(), want.end());
  struct Mode {
    const char* name;
    bool pair;
    size_t budget;  // stage 0's store; 0: drafts
    bool stored;
    uint32_t others = 3;  // else this many other prompts are
    bool drafts = false;  // with the store
  };
  constexpr size_t kPoint = 8 * 64 + 256;
  for (const Mode& mode : {Mode{"drafts", true, 0, false}, Mode{"reuse, a full store", true, 3 * kPoint, false},
                           Mode{"reuse, a stored prompt", true, size_t(1) << 20, true}, Mode{"one process, drafts", false, 0, false},
                           Mode{"one process, a full store", false, 3 * kPoint, false},
                           Mode{"one process, an empty store", false, size_t(1) << 20, false, 0},
                           Mode{"drafts and reuse, a stored prompt", true, size_t(1) << 20, true, 3, true},
                           Mode{"one process, drafts and a full store", false, 3 * kPoint, false, 3, true}}) {
    for (const bool lasting : {false, true}) {
      const std::string name = std::string("driver sweep, ") + mode.name + (lasting ? ", out of memory from there on: " : ", one fault: ");
      const bool drafts = mode.drafts || !mode.budget;
      const Drafter drafter = drafts ? mixed(truth) : Drafter{};
      std::optional<RawStage0> r;
      std::optional<Standin> whole;
      if (mode.pair) r.emplace(mode.budget ? size_t(1) << 20 : 0, drafter);
      else whole.emplace(0, 1, kReuseChunk, false, std::chrono::microseconds{}, drafter);
      Standin& stage = mode.pair ? r->st0 : *whole;
      GenerateConfig g = gen(6);
      g.draft = drafts ? 3 : 0;
      int alone = 0, ended = 0, closes = 0, partial = 0;
      const Swept w = sweep(lasting, [&]() -> std::string {
        std::string bad;
        const auto check = [&](bool ok, const std::string& what) {
          if (!ok && bad.empty()) bad = what;
        };
        Sibling s;
        if (r) check(both_up(*r), "the pair is down");
        std::unique_ptr<PrefixReuse> store;
        if (mode.budget) store = std::make_unique<PrefixReuse>(stage, mode.budget, kReuseStride);
        auto d = std::make_unique<Driver>(stage, r ? r->l0.get() : nullptr, store.get());
        if (mode.stored) check(d->generate(p, g).tokens == want, "no answer before the fault");
        for (uint32_t i = 0; store && !mode.stored && i < mode.others; ++i) {
          const auto other = i < 2 ? prompt_of(10, 93 + i) : spliced(p, 4, 10, 95);
          check(d->generate(other, g).end == Answer::End::kMaxNew, "no answer before the fault");
        }
        if (r) {
          const bool started = s.open(*r);
          check(started, "the sibling did not start (" + ends_say(*r) + ")");
        }
        const uint32_t e = r ? r->l0->epoch() : 0;
        const uint64_t releases = r ? r->s1->link->stats().releases : 0;
        Answer a;
        bool threw = false;
        arm();
        try {
          a = d->generate(p, g);
        } catch (const std::bad_alloc&) {
          threw = true;
        }
        Spared::calm();
        const bool fired = faulted();
        check(!threw, "a failed allocation left generate() as an exception");
        if (!fired) {
          check(a.end == Answer::End::kMaxNew && a.tokens == want, "no fault and not the reference answer");
        } else {
          check(a.end == Answer::End::kFailed && a.code == Code::kOom, "a fault and no failed answer with oom");
          check(a.tokens.size() <= want.size() && std::equal(a.tokens.begin(), a.tokens.end(), want.begin()),
                "a failed answer with tokens the reference does not have");
          check(!a.why.empty() && a.picks.size() == a.tokens.size(), "a failed answer without a reason or a token's pick");
          partial += !a.tokens.empty() && a.tokens.size() < want.size();
        }
        closes += a.why == "could not queue CLOSE" && a.tokens == want;
        check(stage.open_count() == 0, "stage 0 kept the session");
        if (!r) {
          alone += fired;
        } else if (s.step(*r)) {
          alone += fired;
          check(holds(*r, 1), "stage 1 kept the session");
          const std::string lost = refills(*r, 1);
          check(lost.empty(), lost);
          r->send(Kind::Close, s.id, 0, 0);
          check(holds(*r, 0), "the sibling did not close");
        } else {
          ++ended;
          check(fired && both_up(*r, e), "the pair did not reconnect by itself");
          check(r->s1->link->stats().releases == releases + 1 && holds(*r, 0), "the connection's sessions were not released once");
          const std::string lost = refills(*r, 0);
          check(lost.empty(), "with the connection: " + lost);
        }
        if (store) {
          check(store->region_in_use() == store->bytes(), "the store lost a part of its memory");
          for (uint32_t i = 0; i < 3; ++i) check(d->generate(prompt_of(10, 96 + i), g).end == Answer::End::kMaxNew, "no answer after the fault");
          check(d->generate(p, g).tokens == want, "another answer after the fault");
          check(store->region_in_use() == store->bytes() && store->bytes() > 0, "the store no longer fills");
        }
        // This thread has no memory now: a destructor that allocates ends the process here.
        g_fail_fired = 1;
        g_fail_on = true;
        g_fail_thread = std::this_thread::get_id();
        d.reset();
        store.reset();
        Spared::calm();
        return bad;
      }, std::this_thread::get_id());
      expect(w.bad.empty() && alone + ended > 0, name + counted(w) + std::to_string(alone) + " trials failed the answer alone, " +
                                                    std::to_string(ended) + " with the connection" + because(w.bad));
      expect(partial > 0, name + "answers failed with oom after their first tokens (" + std::to_string(partial) + ")");
      if (!lasting && mode.pair) expect(closes > 0, name + "a complete answer whose CLOSE was not queued fails (" + std::to_string(closes) + ")");
    }
  }
}

// An end that has no memory for the reason why its connection ended keeps the next one: what the lost connection left in
// the thread's TLS error queue is not the new one's. No PING ends the wait of the I/O thread, so its first allocation
// behind the end is the reason's.
void test_reason_oom() {
  const FaultsOnly quiet(std::chrono::hours(1));
  for (const bool dialer : {true, false}) {
    RawStage0 r(0, {}, {}, stage_reads, driver_reads);
    Link &end = dialer ? *r.l0 : *r.s1->link, &peer = dialer ? *r.s1->link : *r.l0;
    // Both PONGs are read: nothing is on its way, and both I/O threads are known.
    const auto pongs = [&](size_t n) {
      return observed([&] { return end.stats().ping_rtt_ms.size() >= n && peer.stats().ping_rtt_ms.size() >= n; });
    };
    const std::string name = std::string("no memory for the reason, ") + (dialer ? "dialer: " : "acceptor: ");
    expect(both_up(r) && pongs(1), name + "the pair is up");
    const uint32_t e = r.l0->epoch();
    g_fail_fired = 0;
    g_fail_nth = 1;
    g_fail_thread = dialer ? g_io0.load() : g_io1.load();
    peer.abort_epoch(e);
    const bool fired = observed([] { return g_fail_fired == 1; });
    Spared::calm();
    const bool back = pongs(2) && both_up(r, e);
    expect(fired && back && end.stats().connections == 2 && peer.stats().connections == 2,
           name + "the next connection stays (" + std::to_string(end.stats().connections) + " and " +
               std::to_string(peer.stats().connections) + " connections; " + ends_say(r) + ")");
  }
}

// Without a connection there is no conversation yet, and still no exception.
void test_driver_early_oom() {
  RawStage0 r(0);
  r.s1.reset();
  expect(observed([&] { return !r.l0->epoch(); }), "driver, early oom: the pair is down");
  Driver d(r.st0, r.l0.get());
  const auto p = prompt_of(10, 92);
  const GenerateConfig g = gen(6);
  bool threw = false;
  Answer a;
  g_fail_fired = 0;
  g_fail_on = true;
  g_fail_nth = 1;
  g_fail_thread = std::this_thread::get_id();
  try {
    a = d.generate(p, g);
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  Spared::calm();
  expect(g_fail_fired > 0 && !threw && a.end == Answer::End::kFailed && a.code == Code::kOom && a.tokens.empty(),
         "driver, early oom: a failed answer with oom, no exception");
}

// A model's error is reported with its text; without memory for that text the answer fails with oom, never without a
// reason.
void test_model_error_oom() {
  const auto p = prompt_of(10, 92);
  for (const bool failing : {false, true}) {
    Standin whole(0, 1, kReuseChunk);
    const std::runtime_error error("a model error with a text that no string holds in place");
    g_fail_fired = 0;
    whole.set_on_run([&] {
      if (failing) {
        g_fail_thread = std::this_thread::get_id();
        g_fail_nth = 1;
      }
      throw error;
    });
    Driver d(whole, nullptr);
    const Answer a = d.generate(p, gen(4));
    const bool fired = g_fail_fired > 0;
    Spared::calm();
    expect(a.end == Answer::End::kFailed && fired == failing && a.code == (failing ? Code::kOom : Code::kProtocol) &&
               (failing ? a.why == "out of memory" : a.why.find("a model error with a text") != std::string::npos) &&
               whole.open_count() == 0,
           std::string("model error") + (failing ? ", no memory for its text: oom and a reason" : ": protocol and its text") +
               " (" + ragon::link::code_name(a.code) + ", \"" + a.why + "\")");
  }
}

// A filled store ends without one allocation: its destructor could not report a failure.
void test_reuse_teardown() {
  Standin whole(0, 1, kReuseChunk);
  for (const bool failing : {false, true}) {
    auto store = std::make_unique<PrefixReuse>(whole, size_t(1) << 20, kReuseStride);
    {
      Driver d(whole, nullptr, store.get());
      const auto a = prompt_of(30, 98);
      d.generate(a, gen(2));
      d.generate(spliced(a, 12, 30, 99), gen(2));  // splits a stored run
      d.generate(prompt_of(20, 100), gen(2));
    }
    const int runs = store->nodes();
    const bool filled = runs > 3 && store->region_in_use() == store->bytes() && store->bytes() > 0;
    const uint64_t before = t_allocs;
    g_any_all = failing;
    store.reset();
    g_any_all = false;
    const uint64_t made = t_allocs - before;
    expect(filled && made == 0, std::string("reuse teardown") + (failing ? ", every allocation failing: " : ": ") +
                                    std::to_string(runs) + " stored runs end with " + std::to_string(made) + " allocations");
    std::fflush(stdout);
  }
}

// An arena that ran out of memory at any point of an allocation is as it was: once empty it is one free block again.
void test_arena_oom() {
  Spared spared;
  int points = 0;
  std::string bad;
  for (int nth = 1;; ++nth, ++points) {
    ragon::ArenaAlloc arena(4096, 64);
    size_t a = 0, b = 0, c = 0;
    arena.alloc(1024, &a);
    arena.alloc(1024, &b);
    arena.release(a);  // a hole before a block in use, and the rest behind it
    g_fail_fired = 0;
    g_fail_nth = nth;
    g_fail_thread = std::this_thread::get_id();
    bool threw = false, first = false;
    try {
      first = arena.alloc(256, &c);  // splits the hole
      arena.alloc(256, &a);          // and again
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    Spared::calm();
    if (!threw) break;
    if (arena.in_use() != 1024 + (first ? 256 : 0)) bad = "a failed allocation counts as used";
    if (first) arena.release(c);
    arena.release(b);
    if (!arena.alloc(4096, &a)) bad = "a block was lost at allocation " + std::to_string(nth);
  }
  expect(points == 2 && bad.empty(), "arena oom: " + std::to_string(points) + " allocations failed in turn" + because(bad));
}

// Random messages against the state table, beside a sibling. The model below is written from docs/stage-link.md alone:
// for every message it names the answer, its exact code, what runs and what is rewound, and who survives.
// `store`: stage 1 keeps a reuse store, and so no draft layer. Every prompt is a prefix of the one text, so the point a
// RESUME OPEN is answered at is the largest it names that any such conversation has run to.
void session_fuzz(bool store, int messages) {
  const std::string name = store ? "session fuzz, a store: " : "session fuzz: ";
  const FaultsOnly quiet(Ms(100));
  g_context = 24;
  g_fragment = 512;  // two rows: longer chunks and prompts cross in fragments
  // One greedy text: every prefix of it continues along it, so a conversation fed real rows keeps the right drafts.
  std::vector<uint32_t> truth = prompt_of(1, 93);
  const auto text = standin::reference(kModel, truth, 63);
  truth.insert(truth.end(), text.begin(), text.end());
  RawStage0 r(store ? size_t(1) << 20 : 0, store ? Drafter{} : mixed(truth), {}, stage_reads, driver_reads);
  constexpr uint32_t kChunk = kReuseChunk, kDrafts = kReuseChunk - 1;
  struct Conv {
    uint64_t n = 0, ctx = 24, pos = 0;  // n = 0: the prompt's length was not named
    uint32_t k = 0;
    bool resume = false, decode = false;
    std::vector<uint32_t> offered;
    uint64_t end = 0;  // where the last run stopped: past pos, rejected drafts
    uint32_t token = 0;  // decoding: the token at pos
  };
  std::mt19937 rng(20261222);
  const auto pick = [&](uint32_t n) { return uint32_t(rng() % n); };
  std::map<uint32_t, Conv> live;
  uint32_t greatest = 0, sibling = 0;
  uint64_t sib_at = 0;
  std::set<uint32_t> stored;  // the points stage 1's store holds of the text
  // The sibling's rows are zeros: its tokens, from a stage of its own.
  Standin twin(1, 1, kChunk);
  twin.open(1);
  std::vector<uint32_t> sib_text;
  for (uint64_t i = 0; i < g_context; ++i) {
    twin.run_rows(1, std::vector<uint8_t>(kModel.row_bytes).data(), 1);
    sib_text.push_back(twin.picks(1)[0].token);
  }
  std::map<std::string, int> seen;
  std::string bad;
  const std::vector<uint8_t> none;
  const auto sib_step = [&] {
    Message m;
    if (sibling && sib_at + 1 >= g_context) {  // its context is used up: a new one takes its place
      r.send(Kind::Close, sibling, 0, 0);
      live.erase(sibling);
      sibling = 0;
    }
    if (!sibling) {
      sibling = ++greatest;
      sib_at = 0;
      live[sibling] = {};
      if (r.send(Kind::Open, sibling, 0, 0) != Code::kNone) return false;
    }
    std::vector<Pick> picks;
    return r.send(Kind::Rows, sibling, sib_at, flag::kFinal, std::vector<uint8_t>(kModel.row_bytes), 1) == Code::kNone &&
           r.answer(sibling, Ms(3000), &m) && m.h.kind == Kind::Token && m.h.step == sib_at &&
           decode_picks(m.payload, m.h.rows, &picks) && picks.size() == 1 && picks[0].token == sib_text[sib_at++];
  };
  int sent = 0;
  while (sent < messages && bad.empty()) {
    if (!sib_step()) {
      bad = "the sibling stopped";
      break;
    }
    const uint32_t e = r.l0->epoch();
    // A target: mostly a live conversation, else an ended or an absent number.
    uint32_t id = 0;
    std::vector<uint32_t> others;
    for (const auto& kv : live) if (kv.first != sibling) others.push_back(kv.first);
    if (!others.empty() && pick(8)) id = others[pick(uint32_t(others.size()))];
    else id = pick(12) ? 1 + pick(greatest) : greatest + 1 + pick(3);
    if (id == sibling) continue;
    const bool is_live = live.count(id) != 0;
    std::string want;  // "silent", "ack", "token", "epoch" or an ERROR's code
    const auto runs = r.s1->model.rows_run();
    const int rewinds = r.s1->model.rewinds();
    uint64_t ran = 0;
    uint32_t resumed = 0;  // where an admitted RESUME OPEN is answered
    Header h;
    std::vector<uint8_t> payload;
    Conv next;
    const uint32_t what = pick(10);
    if (what < 3 || (what < 5 && others.empty())) {
      h.kind = Kind::Open;
      id = greatest + 1 + pick(2);
      const bool full = live.size() >= StageServer::kMaxSessions;
      greatest = id;
      if (!pick(3)) {
        // A RESUME OPEN: an exact offer, then perhaps one fault. The prompt may be above the context as well: every
        // fault but that one is ERROR protocol first.
        h.flags = flag::kResume;
        const uint32_t fault = pick(16);
        const bool above = fault == 0 || (fault < 9 && pick(2));
        const uint32_t n = above ? 25 + pick(16) : pick(2) ? 1 + pick(24) : 21 + pick(4);
        std::vector<uint32_t> have;
        for (uint32_t at = (n - 1) / kReuseStride * kReuseStride; at; at -= kReuseStride) {
          if (pick(3)) have.push_back(at);
        }
        h.step = have.empty() ? 0 : have[0];
        std::vector<uint32_t> ids(truth.begin(), truth.begin() + n);
        uint32_t stride = kReuseStride;
        if (fault == 1) stride = store ? 2 * kReuseStride : 0, have.clear(), h.step = 0;
        if (fault == 2) have = {6}, h.step = 6;                           // not a grid point
        if (fault == 3) have = {(n + 7) / 8 * 8}, h.step = have[0];       // not below the prompt's end
        if (fault == 4) have = {8, 16}, h.step = 8;                       // not largest first
        if (fault == 5) h.step += kReuseStride;                           // not the largest named
        if (fault == 6) ids.pop_back();
        if (fault == 7) h.rows = 1;
        nlohmann::json j = nlohmann::json::parse(offer(n, have, ids, stride));
        if (fault == 8) j["draft"] = 1 + pick(kDrafts);
        payload = bytes_of(j.dump());
        const Code code = fault >= 1 && fault <= 8 ? Code::kProtocol
                          : above                  ? Code::kContextLimit
                          : full                   ? Code::kOom
                                                   : Code::kNone;
        want = code == Code::kNone ? "ack" : code_name(code);
        if (code == Code::kNone) {
          for (uint32_t at : have) {
            if (stored.count(at)) {
              resumed = at;
              break;
            }
          }
          next.n = n;
          next.resume = true;
          next.pos = next.end = resumed;
          live[id] = next;
        }
        if (code == Code::kProtocol && above) ++seen["RESUME protocol_error above the context"];
        if (code == Code::kNone && resumed) ++seen["resumed at " + std::to_string(resumed)];
      } else {
        const uint32_t kind = pick(9);
        uint32_t n = 1 + pick(12), k = 0, c = 4096;
        Code code = Code::kNone;
        if (kind == 1 && !store) k = 1 + pick(kDrafts);  // a store: every one of these is refused, kind 2 shows it
        if (kind == 2) k = 1 + pick(kDrafts), c = n + pick(4);
        if (kind == 3) n = 25, code = Code::kContextLimit;
        if (kind == 4) k = kDrafts + 1, code = Code::kUnsupported;
        if (kind == 5) n = 25, k = kDrafts + 1, code = Code::kContextLimit;
        if (kind == 6) k = 1, code = Code::kProtocol;
        if (kind == 7) h.step = 1 + pick(5), n = 1 + pick(40), code = Code::kProtocol;
        std::vector<uint32_t> ids(truth.begin(), truth.begin() + n);
        if (kind == 6) ids[pick(n)] = kModel.vocab;  // at any position
        if (kind == 1 && k) ids[pick(n)] = kModel.vocab - 1;
        if (kind != 8) payload = open_payload(ids, k, c);
        if (kind == 0 && !pick(3)) payload = bytes_of("[]"), code = Code::kProtocol;
        next.n = kind == 8 ? 0 : n;
        next.k = k;
        if (k) next.ctx = std::min<uint64_t>(24, c);
        if (code == Code::kNone && k && store) code = Code::kUnsupported;
        if (code == Code::kNone && full) code = Code::kOom;
        want = code == Code::kNone ? "silent" : code_name(code);
        if (code == Code::kNone) live[id] = next;
      }
    } else if (what < 9) {
      h.kind = Kind::Rows;
      Conv c = is_live ? live[id] : Conv{};
      // The message that is due, then perhaps one fault.
      h.step = c.pos;
      h.flags = flag::kFinal;
      h.rows = 1;
      if (is_live && c.decode && c.k) h.flags |= flag::kDraft, h.rows += uint32_t(c.offered.size());
      const bool grid = c.resume && store;  // no chunk of its prompt crosses a multiple of kChunk
      if (is_live && !c.decode) {
        h.rows = 1 + pick(grid && pick(8) ? kChunk - c.pos % kChunk : kChunk);
        if (c.n) h.rows = uint32_t(std::min<uint64_t>(h.rows, c.n - c.pos));
        if (c.n ? c.pos + h.rows < c.n : pick(2) != 0) h.flags = 0;
      }
      switch (pick(14)) {
        case 0: h.step += 1; break;
        case 1: h.step -= h.step ? 1 : 0; break;
        case 2: h.flags ^= flag::kFinal; break;
        case 3: h.flags ^= flag::kDraft; break;
        case 4: h.rows += 1; break;
        case 5: h.rows = kChunk + 1; break;
        case 6: h.step = c.end; break;
        default: break;
      }
      payload.assign(size_t(h.rows) * kModel.row_bytes, 0);
      const bool final = h.flags & flag::kFinal, draft = h.flags & flag::kDraft;
      const uint64_t end = h.step + h.rows;
      if (!is_live) want = id > greatest ? "epoch" : "silent";
      else if (h.step != c.pos) want = code_name(Code::kProtocol);
      else if (!c.decode && (draft || (c.n && (end > c.n || final != (end == c.n))))) want = code_name(Code::kProtocol);
      else if (!c.decode && grid && h.rows <= kChunk && h.step % kChunk + h.rows > kChunk) want = code_name(Code::kProtocol);
      else if (c.decode && (!final || draft != (c.k > 0) || h.rows != 1 + c.offered.size())) want = code_name(Code::kProtocol);
      else if (end > c.ctx) want = code_name(Code::kContextLimit);
      else if (h.rows > kChunk) want = code_name(Code::kUnsupported);
      else {
        want = final ? "token" : "ack";
        ran = h.rows;
        if (grid && end % kReuseStride == 0 && end <= c.n) stored.insert(uint32_t(end));
      }
    } else {
      h.kind = pick(2) ? Kind::Close : Kind::Cancel;
      const uint32_t fault = pick(6);
      if (fault == 0) h.step = 1;
      if (fault == 1) h.rows = 1;
      if (fault == 2) payload.assign(4, 0);
      want = fault > 2 ? "silent" : is_live ? code_name(Code::kProtocol) : "epoch";
      if (is_live && fault > 2) live.erase(id);
    }
    if (ran && (live[id].k || live[id].resume)) {  // a drafted or resumed conversation's rows are stage 0's own
      const Conv& c = live[id];
      std::vector<uint32_t> fed;
      if (c.decode) {
        fed = {c.token};
        fed.insert(fed.end(), c.offered.begin(), c.offered.end());
      } else {
        fed.assign(truth.begin() + long(c.pos), truth.begin() + long(c.pos + h.rows));
      }
      if (!r.st0.knows(id)) r.st0.open(id);
      if (r.st0.position(id) > c.pos) r.st0.rewind(id, c.pos);
      for (uint64_t at = r.st0.position(id); at < c.pos; at += kChunk) r.st0.run_tokens(id, truth.data() + at, kChunk);
      r.st0.run_tokens(id, fed.data(), h.rows);
      r.st0.read_rows(payload.data());
    }
    h.session = id;
    if (r.l0->send(e, h, payload, Ms(1000)) != Code::kNone) {
      bad = "not sent";
      break;
    }
    ++sent;
    const std::string kind_said = h.kind == Kind::Open && h.flags ? "RESUME" : kind_name(h.kind);
    ++seen[kind_said + " " + want];
    const std::string said = kind_said + " on " + std::to_string(id) + " at " + std::to_string(h.step) + ", " +
                             std::to_string(h.rows) + " rows, flags " + std::to_string(h.flags) + ": " + want + " due, got ";
    if (want == "epoch") {
      if (!both_up(r, e) || open_count(r, 0) != 0 || r.s1->link->stats().last_failure != "invalid session transition") {
        bad = said + "a connection that stayed";
      }
      for (const auto& kv : live) if (r.st0.knows(kv.first)) r.st0.close(kv.first);
      live.clear();
      r.inbox.clear();
      greatest = sibling = 0;
      continue;
    }
    // An answer is queued before the sibling's, and the second of these steps goes out after the first came back: what
    // stage 1 had to say about this message is here by then.
    Message m;
    const bool answers = want != "silent";
    const bool got = answers && r.answer(id, Ms(3000), &m);
    std::string is = !got ? "silent" : m.h.kind == Kind::Ack ? "ack" : m.h.kind == Kind::Token ? "token" : code_name(Code(error_code(m)));
    if (!answers && (!sib_step() || !sib_step())) bad = said + "a sibling that stopped";
    const uint64_t after = r.s1->model.rows_run();
    if (!r.inbox[id].empty()) is = "one answer too many";
    if (is != want) bad = said + is + (got && m.h.kind == Kind::Error ? " (" + error_text(m) + ")" : "");
    else if (after - runs != ran + (answers ? 0 : 2)) bad = said + std::to_string(after - runs) + " rows run";  // 2: the sibling's
    else if (want != "token" && r.s1->model.rewinds() != rewinds) bad = said + "a rewind";
    else if (r.l0->epoch() != e) bad = said + "another connection";
    if (bad.empty() && want == "token") {
      Conv& c = live[id];
      std::vector<Pick> picks;
      uint32_t kept = 0;
      const size_t fed = c.decode ? c.offered.size() : 0;
      if (!decode_picks(m.payload, m.h.rows, &picks) || picks.size() < fed + 1) {
        bad = said + "an unreadable TOKEN";
        break;
      }
      while (kept < fed && picks[kept].token == c.offered[kept]) ++kept;
      // Rejected rows are dropped before the answer goes out.
      if (r.s1->model.rewinds() - rewinds != int(kept < fed)) bad = said + "another rewind count";
      c.end = h.step + h.rows;
      c.token = picks[kept].token;
      c.pos = c.decode ? c.pos + kept + 1 : c.end;
      if ((c.k || c.resume) && c.token != truth[c.pos]) bad = said + "another token than the text's";
      const uint64_t room = c.ctx > c.pos ? c.ctx - c.pos - 1 : 0;
      c.offered.clear();
      for (size_t i = fed + 1; i < picks.size(); ++i) c.offered.push_back(picks[i].token);
      if (c.offered.size() != std::min<uint64_t>(c.k, room)) bad = said + std::to_string(c.offered.size()) + " drafts offered";
      if (fed) ++seen[kept ? "a draft kept" : "no draft kept"];
      if (c.k && c.offered.empty()) ++seen["no draft offered"];
      c.decode = true;
    } else if (want == "ack" && h.kind == Kind::Open) {
      if (m.h.step != resumed) bad = said + "ack at " + std::to_string(m.h.step) + ", not " + std::to_string(resumed);
    } else if (want == "ack") {
      live[id].pos = live[id].end = h.step + h.rows;
    } else if (answers) {
      live.erase(id);
    }
    if (!live.count(id) && r.st0.knows(id)) r.st0.close(id);
    if (bad.empty() && open_count(r, int(live.size())) != int(live.size())) bad = said + "another number of sessions";
  }
  std::string kinds;
  for (const auto& kv : seen) kinds += " " + kv.first + " " + std::to_string(kv.second) + ",";
  expect(bad.empty() && sent == messages, name + std::to_string(sent) + " messages answered as the table says" +
                                          (bad.empty() ? "" : " (" + bad + ")"));
  bool all = true;
  std::vector<std::string> cells = {"OPEN silent", "OPEN protocol_error", "OPEN context_limit", "OPEN unsupported",
                                    "OPEN oom", "RESUME ack", "RESUME protocol_error", "RESUME context_limit",
                                    "RESUME oom", "RESUME protocol_error above the context", "ROWS ack", "ROWS token",
                                    "ROWS silent", "ROWS epoch", "ROWS protocol_error", "ROWS context_limit",
                                    "ROWS unsupported", "CLOSE silent", "CLOSE protocol_error", "CLOSE epoch",
                                    "CANCEL silent"};
  if (store) cells.insert(cells.end(), {"resumed at 8", "resumed at 16"});
  else cells.insert(cells.end(), {"a draft kept", "no draft kept", "no draft offered"});
  for (const std::string& k : cells) {
    if (!seen.count(k)) {
      all = false;
      kinds += " MISSING " + k;
    }
  }
  expect(all, name + "every cell came up:" + kinds);
  g_fragment = 0;
  g_context = 1 << 20;
}

void test_session_fuzz() {
  session_fuzz(false, 8000);
  session_fuzz(true, 4000);
}

// Several conversations at once on one driver (Driver's `conversations`): each answer is the one the question has
// alone, and the conversations really take turns, run by run.
struct Question {
  std::vector<uint32_t> prompt;
  uint32_t max_new = 0, draft = 0;
  const std::atomic<bool>* cancel = nullptr;
};

// Each conversation's drafts from its own text, right and wrong ones (mixed()), found by the tokens it has seen.
Drafter mixed_of(const std::vector<Question>& all) {
  std::vector<std::vector<uint32_t>> truths;
  for (const Question& q : all) {
    truths.push_back(q.prompt);
    const auto answer = standin::reference(kModel, q.prompt, q.max_new);
    truths.back().insert(truths.back().end(), answer.begin(), answer.end());
  }
  return [truths](const std::vector<uint32_t>& seen, uint32_t k, uint32_t* out) {
    for (const auto& t : truths) {
      if (seen.size() < t.size() && std::equal(seen.begin(), seen.end(), t.begin() + 1)) return mixed(t)(seen, k, out);
    }
    std::fill(out, out + k, 0u);
  };
}

std::atomic<bool> g_hold_writes{false};  // while set, stage 0's link writes nothing: what it sends stays queued
std::atomic<bool> g_held{false};  // a write waits for that: all that is sent from now on stays behind it

struct Together {
  static constexpr uint32_t kChunk = 4;
  const OwnKey k0 = key(), k1 = key();
  Stage1 s1;
  Link dial;
  Standin model;
  std::unique_ptr<PrefixReuse> reuse;
  Driver driver;
  Together(uint32_t places, Drafter drafter = {}, size_t reuse_bytes = 0, std::chrono::microseconds per_run = {},
           std::function<void()> on_run = {}, std::chrono::microseconds per_run1 = {},
           std::function<void(const StageServer&)> on_back_run = {})
      : s1(k1, k0, 0, kChunk, false, per_run1.count() ? per_run1 : per_run, reuse_bytes ? size_t(1) << 20 : 0,
           reuse_bytes ? kReuseStride : 0, std::move(drafter), std::move(on_back_run), decode, to_the_log, places),
        dial(config(0, false, k0, k1, s1.link->port()),
             [](SSL* ssl, const void* p, int n) {
               while (g_hold_writes) {
                 g_held = true;
                 std::this_thread::sleep_for(Ms(1));
               }
               return SSL_write(ssl, p, n);
             }),
        model(0, 0, kChunk, false, per_run),
        reuse(reuse_bytes ? std::make_unique<PrefixReuse>(model, reuse_bytes, kReuseStride) : nullptr),
        driver(model, &dial, reuse.get(), to_the_log, places) {
    model.log_runs = true;
    model.set_on_run(std::move(on_run));
    expect(dial.wait_up(Ms(3000)) && s1.link->wait_up(Ms(3000)), "together: the pair is up");
  }
  std::future<Answer> ask(const Question& q) {
    return std::async(std::launch::async, [this, q] {
      GenerateConfig g = gen(q.max_new);
      g.chunk_deadline = g.decode_deadline = Ms(30000);
      g.draft = q.draft;
      g.cancel = q.cancel;
      return driver.generate(q.prompt, g);
    });
  }
  std::vector<Answer> all(const std::vector<Question>& qs) {
    std::vector<std::future<Answer>> f;
    for (const Question& q : qs) f.push_back(ask(q));
    std::vector<Answer> out;
    for (auto& x : f) out.push_back(x.get());
    return out;
  }
  // How often stage 0 went from one conversation to another.
  size_t turns() const {
    size_t n = 0;
    for (size_t i = 1; i < model.runs.size(); ++i) n += model.runs[i] != model.runs[i - 1];
    return n;
  }
  bool empty() {
    return model.open_count() == 0 && observed([&] { return s1.model.open_count() == 0; });
  }
};

bool same_answer(const Answer& a, const Answer& b) {
  return a.end == b.end && a.end != Answer::End::kFailed && a.tokens == b.tokens && same_digests(a, b) &&
         a.steps == b.steps && a.drafted == b.drafted && a.accepted == b.accepted;
}

// A long answer, a long prompt, a short question and one in between.
std::vector<Question> four_questions(uint32_t draft) {
  return {{prompt_of(6, 41), 300, draft}, {prompt_of(203, 42), 60, draft},
          {prompt_of(3, 43), 9, draft},   {prompt_of(34, 44), 90, draft}};
}

std::vector<Answer> alone(const std::vector<Question>& qs) {
  std::vector<Answer> out;
  for (const Question& q : qs) {
    Together one(1, q.draft ? mixed_of(qs) : Drafter{});
    out.push_back(one.ask(q).get());
  }
  return out;
}

constexpr std::chrono::microseconds kRun{200};

void test_together() {
  for (const uint32_t draft : {0u, 3u}) {
    const auto four = four_questions(draft);
    const auto want = alone(four);
    for (size_t i = 0; i < four.size(); ++i) {
      expect(want[i].tokens == standin::reference(kModel, four[i].prompt, four[i].max_new), "together: the single run is right");
    }
    expect(!draft || (want[0].accepted > 0 && want[0].accepted < want[0].drafted), "together: drafts are kept and dropped");
    for (const uint32_t n : {2u, 4u}) {
      const std::string name = "together, " + std::to_string(n) + " at once" + (draft ? ", drafts: " : ": ");
      Together t(n, draft ? mixed_of(four) : Drafter{}, 0, kRun);
      const auto got = t.all({four.begin(), four.begin() + n});
      for (size_t i = 0; i < n; ++i) expect(same_answer(got[i], want[i]), name + "answer " + std::to_string(i) + " as alone");
      expect(t.turns() >= 20, name + "they take turns run by run (" + std::to_string(t.turns()) + ")");
      expect(t.empty(), name + "both stages closed every session");
    }
    // One place: today's order, a whole answer after the other.
    Together serial(1, draft ? mixed_of(four) : Drafter{}, 0, kRun);
    const auto got = serial.all(four);
    for (size_t i = 0; i < 4; ++i) expect(same_answer(got[i], want[i]), "one place: answer " + std::to_string(i) + " as alone");
    expect(serial.turns() == 3, "one place: one whole answer after the other");
  }
}

// A question starts and ends while a long one is written; then one starts that outlives it.
void test_together_middle() {
  for (const uint32_t draft : {0u, 3u}) {
    const std::string name = draft ? "in the middle, drafts: " : "in the middle: ";
    const std::vector<Question> qs{{prompt_of(6, 41), 1500, draft}, {prompt_of(30, 45), 12, draft}, {prompt_of(9, 46), 1500, draft}};
    const auto want = alone(qs);
    Together t(2, draft ? mixed_of(qs) : Drafter{}, 0, kRun);
    auto a = t.ask(qs[0]);
    expect(observed([&] { return t.s1.model.rows_run() >= 30; }), name + "the first one writes");
    const Answer b = t.ask(qs[1]).get();
    expect(a.wait_for(Ms(0)) == std::future_status::timeout, name + "the second starts and ends while the first writes");
    auto c = t.ask(qs[2]);
    const Answer first = a.get();
    expect(c.wait_for(Ms(0)) == std::future_status::timeout, name + "the third goes on after the first ended");
    expect(same_answer(first, want[0]) && same_answer(b, want[1]) && same_answer(c.get(), want[2]), name + "each as alone");
    expect(t.empty(), name + "both stages closed every session");
  }
}

void test_together_cancel() {
  for (const uint32_t draft : {0u, 3u}) {
    for (const bool reading : {true, false}) {
      const std::string name = std::string("one cancelled ") + (reading ? "while its prompt is read" : "while it is written") +
                               (draft ? ", drafts: " : ": ");
      std::atomic<bool> cancel{false};
      auto qs = four_questions(draft);
      qs.push_back({prompt_of(reading ? 4000 : 5, 47), 4000, draft, &cancel});
      const auto want = alone({qs.begin(), qs.begin() + 4});
      Together* self = nullptr;
      Together t(4, draft ? mixed_of(qs) : Drafter{}, 0, kRun, [&] {  // cancelled once the fourth one has started
        if (self->model.opened.size() == 4) cancel = true;
      });
      self = &t;
      auto gone = t.ask(qs[4]);
      expect(observed([&] { return t.s1.model.rows_run() >= 24; }), name + "it runs");
      std::vector<std::future<Answer>> others;
      for (size_t i = 0; i < 3; ++i) others.push_back(t.ask(qs[i]));
      const Answer c = gone.get();
      others.push_back(t.ask(qs[3]));  // into its place
      const auto full = standin::reference(kModel, qs[4].prompt, reading ? 1 : 2000);
      expect(c.end == Answer::End::kFailed && c.code == Code::kCancelled, name + "it ends as cancelled");
      expect(reading == c.tokens.empty() && c.tokens.size() < full.size() &&
                 std::equal(c.tokens.begin(), c.tokens.end(), full.begin()), name + "its tokens until then are right");
      for (size_t i = 0; i < 4; ++i) expect(same_answer(others[i].get(), want[i]), name + "answer " + std::to_string(i) + " as alone");
      expect(t.empty(), name + "both stages closed every session");
    }
  }
}

// Stage 1 holds four sessions. The place of a question cancelled with rows still queued is taken at once: its CANCEL
// must reach stage 1 before the new OPEN.
void test_together_cancel_queued() {
  const FaultsOnly quiet(Ms(100));
  std::atomic<bool> cancel{false};
  Together* self = nullptr;
  Together t(4, {}, 0, kRun, [&] {  // cancelled once the fourth conversation's first chunk is computed
    const Standin& m = self->model;
    if (m.opened.size() == 4 && m.runs.back() == m.opened[3]) cancel = true;
  });
  self = &t;
  std::vector<std::future<Answer>> longer;
  const auto p = prompt_of(5, 48);
  for (int i = 0; i < 3; ++i) longer.push_back(t.ask({p, 2500}));
  expect(observed([&] { return t.s1.model.open_count() == 3; }), "cancelled with rows queued: three others run");
  g_held = false;
  g_hold_writes = true;
  expect(observed([&] { return g_held.load(); }), "cancelled with rows queued: the link holds what is sent");
  auto gone = t.ask({prompt_of(4000, 49), 5, 0, &cancel});
  expect(observed([&] { return cancel.load(); }), "cancelled with rows queued: its first chunk is computed");
  auto next = t.ask({p, 5});  // waits for a place
  std::this_thread::sleep_for(Ms(100));
  g_hold_writes = false;
  expect(gone.get().code == Code::kCancelled, "cancelled with rows queued: it ends as cancelled");
  const Answer a = next.get();
  expect(a.tokens == standin::reference(kModel, p, 5), "cancelled with rows queued: the next one takes its session (" + a.why + ")");
  const auto want = standin::reference(kModel, p, 2500);
  for (auto& f : longer) expect(f.get().tokens == want, "cancelled with rows queued: the others as alone");
}

constexpr size_t kPackedPromptWindow = 3;

// Other conversations get their turn behind at most two prompt chunks. A single cancellable prompt uses its own window.
void test_together_chunks_ahead() {
  for (uint32_t places : {1u, 2u}) {
    size_t most = 0, sent = 0;
    std::atomic<size_t> finished{0};
    Together t(places, {}, 0, {}, [&] {
      ++sent;
      most = std::max(most, sent - finished.load());
    }, std::chrono::microseconds(2000), [&](const StageServer&) { ++finished; });
    std::atomic<bool> cancel{false};
    const auto p = prompt_of(160, 50);
    expect(t.ask({p, 1, 0, places == 1 ? &cancel : nullptr}).get().tokens == standin::reference(kModel, p, 1),
           "chunks ahead: the answer");
    expect(most >= 1 && most <= (places == 1 ? kPackedPromptWindow : 2), "chunks ahead: " + std::to_string(most) + " outstanding for " +
                                           std::to_string(places) + " places");
  }
}

// Hold the first peer ACK and cancel at the last front chunk allowed into the window.
void test_cancellable_prompt_overlap() {
  std::promise<void> first_back, last_front, release;
  auto gate = release.get_future().share();
  std::atomic<bool> cancel{false};
  size_t front_runs = 0, back_runs = 0, front_after = 0;
  std::atomic<size_t> back_after{0};
  Together t(1, {}, 0, {}, [&] { if (cancel) ++front_after; }, {}, [&](const StageServer&) {
    if (++back_runs == 1) {
      first_back.set_value();
      gate.wait();
    }
    if (cancel) ++back_after;
  });
  t.model.before_tokens = [&] {
    if (++front_runs == kPackedPromptWindow) {
      last_front.set_value();
      gate.wait();
    }
  };
  const auto prompt = prompt_of(40 * Together::kChunk, 50);
  auto running = t.ask({prompt, 1, 0, &cancel});
  const bool back = first_back.get_future().wait_for(Ms(3000)) == std::future_status::ready;
  const bool front = last_front.get_future().wait_for(Ms(3000)) == std::future_status::ready;
  cancel = true;
  release.set_value();
  const Answer answer = running.get();
  expect(front && back, "overlap: front filled its window before the back acknowledged chunk 1");
  expect(answer.code == Code::kCancelled && answer.tokens.empty(), "overlap: the prompt was cancelled");
  cancel = false;
  expect(t.ask({prompt, 1}).get().tokens == standin::reference(kModel, prompt, 1), "overlap: next answer is exact");
  expect(front_after == 1 && back_after == kPackedPromptWindow,
         "overlap: chunk completions after cancel: front " + std::to_string(front_after) +
             ", back " + std::to_string(back_after.load()));
}

// Manual measurement on an established pair. Print only the prompt time, with 40 chunks and equal cost on both stages.
void time_cancellable_prompt() {
  Together t(1, {}, 0, Ms(20));
  std::atomic<bool> cancel{false};
  const auto prompt = prompt_of(40 * Together::kChunk, 50);
  const Answer answer = t.ask({prompt, 1, 0, &cancel}).get();
  expect(answer.tokens == standin::reference(kModel, prompt, 1), "timed prompt: reference token");
  std::printf("prefill_ms=%.3f\n", double(answer.prefill_ms));
}

// A prompt read alone goes in full pieces. While another conversation is under way it goes in the smaller ones, and a full
// piece after them begins where full pieces begin. The answers and the stored points are those of full pieces.
void shared_pieces(uint32_t shared) {
  Together t(2, {}, size_t(64) << 20, std::chrono::microseconds(500));
  t.model.shared = shared;
  const auto rp = prompt_of(1600, 61), wp = prompt_of(5, 62);
  const auto first = standin::reference(kModel, rp, 1);
  auto reader = t.ask({rp, 1});
  expect(observed([&] { return t.model.rows_run() >= 200; }), "shared pieces: the prompt is under way alone");
  const Answer other = t.ask({wp, 100}).get(), read = reader.get();
  expect(other.tokens == standin::reference(kModel, wp, 100), "shared pieces: the other's answer (" + other.why + ")");
  expect(read.tokens == first, "shared pieces: the prompt's answer (" + read.why + ")");
  const uint32_t r = t.model.opened[0], w = t.model.opened[1];
  const auto& all = t.model.pieces;
  const auto of = [](uint32_t s) { return [s](const Standin::Piece& p) { return p.session == s; }; };
  const auto begins = std::find_if(all.begin(), all.end(), of(w));
  const auto ends = std::find_if(all.rbegin(), all.rend(), of(w)).base();
  size_t before = 0, during = 0, after = 0, wrong = 0;
  for (auto p = all.begin(); p != all.end(); ++p) {
    if (p->session != r) continue;
    // The other one is under way a little before its first run and a little after its last.
    if (p < begins) ++before, wrong += p->rows != 4 && p + 8 < begins;
    else if (p < ends) ++during, wrong += p->rows > shared && p > begins + 8;
    else ++after, wrong += p->rows != 4 && p > ends + 8;
    wrong += p->pos % 4 + p->rows > 4;  // no piece crosses a line of the full ones
  }
  expect(before && during > 4 && after > 4 && wrong == 0,
         "shared pieces: " + std::to_string(before) + " before, " + std::to_string(during) + " during, " +
             std::to_string(after) + " after, " + std::to_string(wrong) + " of the wrong size or place");
  const Answer again = t.ask({rp, 1}).get();
  expect(again.tokens == first && again.reused == (rp.size() - 1) / kReuseStride * kReuseStride,
         "shared pieces: every stored point is there (" + std::to_string(again.reused) + " positions reused)");
}

void test_together_shared_pieces() {
  shared_pieces(2);
  shared_pieces(3);  // no divisor of the full piece of 4: 3 and 1 rows in turn
}

// While a long prompt is read on a stage 0 slower than its next stage, whose answers are always there, another
// conversation's steps still get their turn: about 280 during 400 chunks, fewer on a loaded machine. The lock itself goes
// to the thread that waits, also when the one that gives it back asks again at once.
void test_together_order() {
  for (int i = 0; i < 5; ++i) {
    Turns turns;
    std::atomic<bool> asks{false}, had{false};
    turns.lock();
    std::thread other([&] {
      asks = true;
      std::lock_guard mine(turns);
      had = true;
    });
    expect(observed([&] { return asks.load(); }), "order: another thread asks");
    std::this_thread::sleep_for(Ms(50));
    turns.unlock();
    turns.lock();
    expect(had, "order: it had the lock before the first one had it again");
    turns.unlock();
    other.join();
  }
  Together t(2, {}, 0, std::chrono::microseconds(1000), {}, std::chrono::microseconds(1));
  const auto wp = prompt_of(5, 58), rp = prompt_of(1600, 59);
  auto writer = t.ask({wp, 1200});
  expect(observed([&] { return t.s1.model.rows_run() >= 24; }), "order: the first one writes");
  auto reader = t.ask({rp, 1});
  expect(reader.get().tokens == standin::reference(kModel, rp, 1), "order: the prompt's answer");
  expect(writer.get().tokens == standin::reference(kModel, wp, 1200), "order: the other's answer");
  const auto& runs = t.model.runs;
  const uint32_t w = t.model.opened[0], r = t.model.opened[1];
  const auto first = std::find(runs.begin(), runs.end(), r);
  const auto last = std::find(runs.rbegin(), runs.rend(), r).base();
  const auto chunks = std::count(first, last, r), steps = std::count(first, last, w);
  expect(chunks == 400 && steps >= chunks / 10,
         "order: " + std::to_string(steps) + " steps during " + std::to_string(chunks) + " chunks");
}

// More questions than places: the rest wait and are answered, none fails.
// A reads the shared link for both requests. Only B loses an ACK when its unread queue must grow.
void test_mailbox_lost_reply() {
  const OwnKey k0 = key(), k1 = key();
  Link peer(config(1, true, k1, k0, 0));
  Link reader(config(0, false, k0, k1, peer.port()));
  if (!reader.wait_up(Ms(3000))) return expect(false, "mailbox: link up");
  const auto epoch = reader.epoch();
  Mailboxes boxes(reader);
  uint32_t a, b;
  Header open;
  open.kind = Kind::Open;
  if (boxes.open(epoch, open, {}, &a) != Code::kNone || boxes.open(epoch, open, {}, &b) != Code::kNone)
    return expect(false, "mailbox: both requests opened");
  {
    std::lock_guard lock(reader.*Private<std::mutex Link::*>::get());
    auto& events = reader.*Private<std::list<Event> Link::*>::get();
    auto queue = [&](uint32_t session, Kind kind, uint64_t step) {
      auto& event = events.emplace_back();
      event.epoch = epoch;
      event.msg.h.session = session;
      event.msg.h.kind = kind;
      event.msg.h.step = step;
    };
    for (unsigned i = 0; i < 128; ++i) queue(b, Kind::Ack, i);
    queue(b, Kind::Token, 128);
    queue(a, Kind::Token, 0);
  }
  Message msg;
  const auto until = Mailboxes::Clock::now() + Ms(3000);
  const int before = g_fail_fired;
  g_fail_thread = std::this_thread::get_id();
  g_fail_nth = 1;
  const bool received = boxes.take(a, epoch, until, &msg);
  Spared::calm();
  expect(received && msg.h.session == a && msg.h.kind == Kind::Token && g_fail_fired == before + 1,
         "mailbox: sibling gets its own reply despite a failed allocation");
  unsigned prefix = 0;
  try {
    while (boxes.take(b, epoch, until, &msg)) {
      if (msg.h.kind != Kind::Ack || msg.h.step != prefix++)
        return expect(false, "mailbox: delivered a reply after losing an ACK");
    }
    expect(false, "mailbox: did not report the lost ACK");
  } catch (const std::bad_alloc&) {
    expect(prefix < 128, "mailbox: only ACKs preceding the loss may be delivered");
  }
}

void test_together_places() {
  std::atomic<int> most{0};
  Together* self = nullptr;
  Together t(2, {}, 0, kRun, [&] { most = std::max(most.load(), self->model.open_count()); });
  self = &t;
  std::vector<Question> qs;
  for (uint32_t i = 0; i < 6; ++i) qs.push_back({prompt_of(5 + i, 51 + i), 40});
  const auto got = t.all(qs);
  for (size_t i = 0; i < qs.size(); ++i) {
    expect(got[i].tokens == standin::reference(kModel, qs[i].prompt, 40), "places: answer " + std::to_string(i));
  }
  expect(most == 2 && t.empty(), "places: two at once, never more");
}

// What fails one conversation leaves the others alone; a lost link fails all of them at once.
void test_together_failures() {
  const auto four = four_questions(0);
  const auto want = alone(four);
  std::promise<void> go_on;
  const auto resumed = go_on.get_future().share();
  std::atomic<bool> pause{false}, paused{false};
  Together t(4, {}, 0, kRun, [&] {
    if (pause.exchange(false)) {
      paused = true;
      resumed.wait();
    }
  });
  auto a = t.ask(four[0]);
  expect(observed([&] { return t.s1.model.rows_run() >= 24; }), "one fails: the first one writes");
  t.model.fail_opens = 1;
  const Answer none = t.ask(four[1]).get();
  expect(none.end == Answer::End::kFailed && none.code == Code::kOom, "one fails: no memory for its session");
  expect(same_answer(t.ask(four[2]).get(), want[2]) && same_answer(a.get(), want[0]), "one fails: the others as alone");
  std::vector<std::future<Answer>> lost;
  for (uint32_t i = 0; i < 4; ++i) lost.push_back(t.ask({prompt_of(5 + i, 60 + i), 20000}));
  expect(observed([&] { return t.s1.model.open_count() == 4; }), "link lost: four at once");
  const auto epoch = t.dial.epoch();
  const auto releases = t.dial.stats().releases;
  pause = true;
  expect(observed([&] { return paused.load(); }), "link lost: one is in the middle of a run");
  t.dial.abort_epoch(epoch);
  std::this_thread::sleep_for(Ms(100));
  expect(t.dial.stats().releases == releases && !t.dial.epoch(), "link lost: no new connection while the model runs for the old one");
  go_on.set_value();
  for (auto& f : lost) {
    expect(f.wait_for(Ms(3000)) == std::future_status::ready && f.get().code == Code::kPeerLost, "link lost: every answer fails at once");
  }
  expect(observed([&] { return t.dial.epoch() && t.dial.epoch() != epoch; }) && t.dial.stats().releases == releases + 1,
         "link lost: one release for all of them, then a new connection");
  const auto again = t.all(four);
  for (size_t i = 0; i < 4; ++i) expect(same_answer(again[i], want[i]), "link lost: afterwards answer " + std::to_string(i) + " as alone");
}

// Two at once with the reuse store: both resume, also when a store of three points drops a point between the offer and
// the restore.
void test_together_reuse() {
  constexpr size_t kPoint = 8 * 64 + 256;
  for (const size_t budget : {size_t(1) << 20, 3 * kPoint}) {
    const std::string name = budget > 3 * kPoint ? "together, reuse: " : "together, a full reuse store: ";
    Together t(2, {}, budget, kRun);
    const auto base = prompt_of(40, 61);
    t.ask({base, 3}).get();
    uint32_t reused = 0;
    for (uint32_t round = 0; round < 6; ++round) {
      std::vector<Question> qs;
      for (uint32_t i = 0; i < 2; ++i) {
        auto p = base;
        const auto tail = prompt_of(9 + 8 * i + round, 62 + 2 * round + i);
        p.insert(p.end(), tail.begin(), tail.end());
        qs.push_back({p, 30});
      }
      const auto got = t.all(qs);
      for (size_t i = 0; i < 2; ++i) {
        expect(got[i].tokens == standin::reference(kModel, qs[i].prompt, 30), name + "the full read's tokens");
        if (round == 0) reused += got[i].reused == 40;
      }
    }
    expect(budget == 3 * kPoint || reused == 2, name + "both resume at the shared prefix");
    expect(t.empty(), name + "both stages closed every session");
  }
}

// Drafts and the store together, two and four at once: stage 1 holds two conversations by itself then, and as many as
// both stages were told to answer. Each answer is the undrafted one, with drafts kept and dropped, from the shared prefix.
void test_together_drafts_reuse() {
  const auto base = prompt_of(40, 71);
  std::vector<Question> qs;
  for (uint32_t i = 0; i < 4; ++i) {
    auto p = base;
    const auto tail = prompt_of(9 + 8 * i, 72 + i);
    p.insert(p.end(), tail.begin(), tail.end());
    qs.push_back({p, 60 + 20 * i, 3});
  }
  for (const uint32_t n : {2u, 4u}) {
    const std::string name = "together, drafts and reuse, " + std::to_string(n) + " at once: ";
    Together t(n, mixed_of(qs), size_t(1) << 20, kRun);
    expect(t.s1.places() == n, name + "stage 1 holds them all");
    t.ask({base, 3, 3}).get();  // drafted: a point without the draft layer's state serves no drafted answer
    const auto got = t.all({qs.begin(), qs.begin() + n});
    for (size_t i = 0; i < n; ++i) {
      const std::string at = name + "answer " + std::to_string(i);
      expect(got[i].tokens == standin::reference(kModel, qs[i].prompt, qs[i].max_new),
             at + " has the undrafted tokens (" + got[i].why + ")");
      expect(got[i].reused == 40 && got[i].accepted > 0 && got[i].accepted < got[i].drafted,
             at + " resumes at the shared prefix, and keeps and drops drafts");
    }
    expect(t.empty(), name + "both stages closed every session");
  }
}

// One process that holds every layer: no link, the same turns.
void test_together_single() {
  for (const uint32_t draft : {0u, 3u}) {
    const auto four = four_questions(draft);
    const auto want = alone(four);
    Standin whole(0, 1, 4, false, kRun, draft ? mixed_of(four) : Drafter{});
    whole.before_picks = [] { std::this_thread::sleep_for(kRun); };  // time for another one's run, were the model free
    Driver driver(whole, nullptr, nullptr, to_the_log, 4);
    std::vector<std::future<Answer>> f;
    for (const Question& q : four) {
      f.push_back(std::async(std::launch::async, [&driver, q] { return driver.generate(q.prompt, drafted(q.max_new, q.draft)); }));
    }
    for (size_t i = 0; i < 4; ++i) expect(same_answer(f[i].get(), want[i]), "together, one process: answer " + std::to_string(i));
    expect(whole.open_count() == 0, "together, one process: every session closed");
  }
}

// Sending and cancelling more than kMostSessions requests quickly through the working callers (packed_chain's per-job
// cancel stream, including 320 cancels while stage 1 is inside one run and 320 jittered back-to-back cancels, and the
// four-place pair loop's reader-gone cancel) never drops an honest connection or leaks a session count.
void test_rapid_cancel() {
  const FaultsOnly quiet(Ms(100));
  struct PipeBuf : std::streambuf {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<char> q;
    bool closed = false;
    char buf[4096]{};
    void push(std::string_view s) {
      std::lock_guard lk(mu);
      q.insert(q.end(), s.begin(), s.end());
      cv.notify_all();
    }
    void close() {
      std::lock_guard lk(mu);
      closed = true;
      cv.notify_all();
    }
    int_type underflow() override {
      if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
      std::unique_lock lk(mu);
      cv.wait(lk, [&] { return !q.empty() || closed; });
      if (q.empty()) return traits_type::eof();
      const size_t n = std::min(q.size(), sizeof(buf));
      for (size_t i = 0; i < n; ++i) buf[i] = q.front(), q.pop_front();
      setg(buf, buf, buf + n);
      return traits_type::to_int_type(*gptr());
    }
  };

  {
    const OwnKey k0 = key(), k1 = key();
    Link l1(config(1, true, k1, k0, 0));
    Link l0(config(0, false, k0, k1, l1.port()));
    expect(l0.wait_up(Ms(3000)) && l1.wait_up(Ms(3000)), "rapid cancel, packed chain: connected");

    std::promise<void> in_stage1_run, release_stage1_run;
    const auto resume_stage1 = release_stage1_run.get_future().share();
    std::atomic<bool> hold_once{true};
    Standin m0(0, 0, 4, false);
    Standin m1(1, 1, 4, false);
    m1.set_on_run([&] {
      if (hold_once.exchange(false)) {
        in_stage1_run.set_value();
        resume_stage1.wait();
      }
    });

    PipeBuf p0, p1;
    std::istream in0(&p0), in1(&p1);
    std::ostringstream out_text;
    packed::ChainLines lines(out_text);

    std::thread back([&] { packed::serve_until_closed(m1, l1, in1); });
    std::thread front([&] { packed::answer_jobs(m0, &l0, {}, nullptr, in0, lines, Ms(5000)); });

    // Start job 0 and hold stage 1 inside its first run while 320 (> kMostSessions) requests are sent and cancelled.
    p0.push("{\"id\":0,\"tokens\":[1,2,3,4,5,6,7,8,9,10,11,12],\"max_new\":4}\n");
    expect(in_stage1_run.get_future().wait_for(Ms(5000)) == std::future_status::ready,
           "rapid cancel, packed chain: stage 1 held inside one run");
    std::string burst = "{\"cancel\":0}\n";
    for (int id = 1; id <= 320; ++id) {
      burst += "{\"id\":" + std::to_string(id) + ",\"tokens\":[1,2,3,4,5],\"max_new\":2}\n";
      burst += "{\"cancel\":" + std::to_string(id) + "}\n";
    }
    p0.push(burst);
    std::this_thread::sleep_for(Ms(30));
    release_stage1_run.set_value();

    // Then 320 more back-to-back requests cancelled at microsecond offsets across queueing, OPEN and chunk 0.
    for (int id = 1001; id <= 1320; ++id) {
      p0.push("{\"id\":" + std::to_string(id) + ",\"tokens\":[2,3,4,5,6,7,8,9],\"max_new\":2}\n");
      if (id % 5 != 0) std::this_thread::sleep_for(std::chrono::microseconds((id % 5) * 25));
      p0.push("{\"cancel\":" + std::to_string(id) + "}\n");
    }

    const auto final_prompt = prompt_of(9, 88);
    nlohmann::ordered_json last_job{{"id", 9999}, {"tokens", final_prompt}, {"max_new", 4}};
    p0.push(last_job.dump() + "\n");
    p0.close();
    front.join();
    p1.close();
    back.join();

    int burst_cancelled = 0;
    std::vector<uint32_t> final_ids;
    std::istringstream replies(out_text.str());
    for (std::string line; std::getline(replies, line);) {
      if (line.empty()) continue;
      const auto j = nlohmann::json::parse(line);
      const int id = j.at("id").get<int>();
      if (id >= 0 && id <= 320 && j.value("error", "") == "cancelled") ++burst_cancelled;
      if (id == 9999 && !j.contains("error")) final_ids = j.at("ids").get<std::vector<uint32_t>>();
    }
    expect(burst_cancelled == 321,
           "rapid cancel, packed chain: burst of 321 cancelled during one stage-1 run (" + std::to_string(burst_cancelled) + ")");
    expect(final_ids == standin::reference(kModel, final_prompt, 4),
           "rapid cancel, packed chain: final uncancelled answer matches reference");
    expect(l0.stats().connections == 1 && l1.stats().connections == 1,
           "rapid cancel, packed chain: one connection throughout 641 rapid cancellations");
    expect(observed([&] { return pair_held_in(l0).empty() && pair_held_in(l1).empty(); }),
           "rapid cancel, packed chain: zero sessions and waiting bytes left in either link");
  }

  // Four-conversation driver loop (as ragon-glm53-pair drives it with reader_gone): cancelling during a slow stage-1 run
  // stops the queue without opening 256 sessions or dropping the connection.
  {
    std::atomic<bool> gone{false};
    Together t(4, {}, 0, std::chrono::microseconds(100), {}, std::chrono::microseconds(4000));
    std::mutex q_mu;
    size_t next = 0;
    constexpr size_t kJobs = 320;
    const auto worker = [&] {
      GenerateConfig g = gen(20);
      g.chunk_deadline = g.decode_deadline = Ms(30000);
      g.cancel = &gone;
      for (;;) {
        size_t idx = 0;
        {
          std::lock_guard lk(q_mu);
          if (next >= kJobs || gone.load()) return;
          idx = next++;
        }
        (void)t.driver.generate(prompt_of(16, uint32_t(90 + (idx % 7))), g);
      }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) threads.emplace_back(worker);
    expect(observed([&] { return t.s1.model.open_count() == 4; }), "rapid cancel, 4 places: all four running on stage 1");
    gone = true;
    for (auto& th : threads) th.join();
    expect(t.empty() && t.model.opened.size() <= 8, "rapid cancel, 4 places: loop stops without piling up sessions");
    expect(t.dial.stats().connections == 1 && t.s1.link->stats().connections == 1,
           "rapid cancel, 4 places: connection stays up");
    const auto check_p = prompt_of(10, 99);
    expect(t.ask({check_p, 4}).get().tokens == standin::reference(kModel, check_p, 4),
           "rapid cancel, 4 places: next honest answer matches reference");
    expect(observed([&] { return pair_held_in(t.dial).empty() && pair_held_in(*t.s1.link).empty(); }),
           "rapid cancel, 4 places: zero sessions and waiting bytes left in either link");
  }
}

int main(int argc, char** argv) {
  void* pc[1];
  call_stack(pc, 1);  // loads its library now, not inside an allocation
  const std::string only = argc > 1 ? argv[1] : "";
  if (only == "time-cancellable-prompt") {
    time_cancellable_prompt();
    return failures ? 1 : 0;
  }
  struct Case {
    const char* name;
    void (*fn)();
  } cases[] = {{"chain-order", test_chain_order}, {"chain-refuse", test_chain_refuse},
               {"chain-loss", test_chain_loss}, {"chain-relay", test_chain_relay}, {"chain-restart", test_chain_restart},
               {"chain-loss-oom", test_chain_loss_oom}, {"chain-points", test_chain_points},
               {"chain-disconnected", test_chain_disconnected}, {"server-attach-oom", test_server_attach_oom},
               {"silent-peer", test_silent_peer}, {"listen-in-use", test_listen_in_use},
               {"dial-oom", test_dial_oom}, {"open-oom", test_open_oom}, {"end-oom", test_end_oom},
               {"chain-wake", test_chain_wake}, {"stage-wait", test_stage_wait},
               {"stage-wait-oom", test_stage_wait_oom}, {"outage-wait", test_outage_wait},
#ifndef _WIN32
               {"release-log", test_release_log},
#endif
               {"last-words", test_last_words_without_memory},
               {"chain-backpressure", test_chain_backpressure}, {"dedicated-admission", test_dedicated_admission},
               {"payload", test_picks_payload}, {"single", test_single},   {"pair", test_pair},
               {"quiescent-adoption", test_quiescent_adoption},
               {"epoch-release", test_epoch_release}, {"pending-cleanup", test_pending_cleanup},
               {"pending-sessions", test_pending_sessions}, {"sibling-loss", test_sibling_loss},
               {"stale-epoch", test_stale_epoch}, {"stage-violations", test_stage_violations},
               {"wrong", test_wrong},           {"kill", test_kill},       {"pick", test_pick},
               {"answer-line", test_answer_line}, {"run", test_run_record},        {"weights", test_weights_setting},
               {"cap", test_session_cap}, {"release", test_release},
               {"stream", test_stream}, {"stream-reader", test_stream_reader},
               {"forced", test_forced},         {"forced-jobs", test_forced_jobs},
               {"reuse", test_reuse_hit_miss_partial}, {"reuse-bound", test_reuse_bound},
               {"reuse-pair-stores", test_reuse_pair_stores}, {"reuse-engine-step", test_reuse_engine_step},
               {"reuse-restart", test_reuse_restart}, {"reuse-stage1-off", test_reuse_stage1_off},
               {"reuse-fragmented", test_reuse_fragmented_open}, {"reuse-kv-oracle", test_reuse_kv_oracle},
               {"reuse-open-checks", test_reuse_open_checks}, {"reuse-interleaved", test_reuse_interleaved},
               {"reuse-copy-fail", test_reuse_copy_fail}, {"reuse-restore-fail", test_reuse_restore_fail},
               {"reuse-chunk", test_reuse_chunk_change},
               {"reuse-state-only", test_reuse_state_only}, {"reuse-budget-input", test_reuse_budget_input},
               {"reuse-live-evict", test_reuse_live_evict},   {"reuse-rows-bound", test_reuse_rows_bound},
               {"reuse-state-only-copy-fail", test_reuse_state_only_copy_fail},
               {"kept", test_kept}, {"draft-single", test_draft_single}, {"draft-pair", test_draft_pair},
               {"draft-context", test_draft_context}, {"draft-states", test_draft_states},
               {"draft-in-turn", test_draft_in_turn}, {"draft-reuse", test_draft_reuse}, {"draft-reuse-undrafted", test_draft_reuse_undrafted},
               {"draft-reuse-restore-fail", test_draft_reuse_restore_fail},
               {"draft-reuse-device-oom", test_draft_reuse_device_oom}, {"draft-reuse-offer", test_draft_reuse_offer},
               {"draft-reuse-interleaved", test_draft_reuse_interleaved}, {"places", test_places},
               {"open-nesting", test_open_nesting},
               {"admit-grammar", test_admit_grammar}, {"admit-grid", test_admit_unflagged_grid},
               {"admit-resume-grid", test_admit_resume_grid}, {"admit-resume-forms", test_admit_resume_forms},
               {"admit-draft-cap", test_admit_draft_cap},
               {"admit-prompt-bounds", test_admit_prompt_bounds}, {"admit-offer-repeats", test_admit_offer_repeats},
               {"admit-fresh-step", test_admit_fresh_step}, {"admit-rows", test_admit_rows_checked},
               {"admit-order", test_admit_order}, {"admit-rows-state", test_admit_rows_state},
               {"admit-startup", test_admit_startup},
               {"rows-reply-oom", test_rows_reply_oom}, {"admit-oom-sweep", test_admit_oom_sweep},

               {"sweep-places", test_sweep_places}, {"sweep-pair", test_sweep_pair},
               {"fault-sweep", test_fault_sweep}, {"reconnect-sweep", test_reconnect_sweep},
               {"sustained-oom", test_sustained_oom}, {"driver-sweep", test_driver_sweep}, {"arena-oom", test_arena_oom},
               {"reason-oom", test_reason_oom},
               {"driver-early-oom", test_driver_early_oom}, {"model-error-oom", test_model_error_oom}, {"reuse-teardown", test_reuse_teardown},
               {"session-fuzz", test_session_fuzz},
               {"session-table", test_session_table}, {"retired-credit", test_retired_credit},
               {"draft-position", test_draft_position}, {"open-order", test_open_order},
               {"together", test_together}, {"together-middle", test_together_middle},
               {"together-cancel", test_together_cancel}, {"together-cancel-queued", test_together_cancel_queued},
               {"together-order", test_together_order},
               {"cancellable-prompt-overlap", test_cancellable_prompt_overlap},
               {"together-chunks-ahead", test_together_chunks_ahead},
               {"together-shared-pieces", test_together_shared_pieces}, {"together-places", test_together_places},
               {"mailbox-lost-reply", test_mailbox_lost_reply},
               {"together-failures", test_together_failures}, {"together-reuse", test_together_reuse},
               {"together-drafts-reuse", test_together_drafts_reuse},
               {"together-single", test_together_single},
               {"rapid-cancel", test_rapid_cancel}};
  if (only == "--list") {
    for (const Case& c : cases) std::puts(c.name);
    return 0;
  }
  int ran = 0;
  for (const Case& c : cases) {
    if (only.empty() || only == c.name) {
      c.fn();
      ++ran;
    }
  }
  if (ran == 0) {  // a misspelt case must not pass for a green run
    std::printf("no case named %s\n", only.c_str());
    return 2;
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
