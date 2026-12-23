// What a prefill chunk that fails counts as read (Engine::chunk_end), and with it the log line of a lost prompt cache
// (serve/cache_break.hpp): nothing, wherever the chunk fails, on the serial, the side and the joint path. The steps are
// the server's own, cut out of src/core/engine.cpp by cmake/cut_prefill.cmake; the Engine around them has no GPU and
// fails where a test says. Host only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/checkpoint_plan.hpp"
#include "core/joint_cut.hpp"
#include "serve/cache_break.hpp"

namespace {

using namespace ragon;

// Where a chunk of one session fails. The passes themselves, then what chunk_end does after them, in its order.
enum class Fault { kNone, kPass, kLogits, kStateCopy, kCheckpoint, kKvStore, kSync };
Fault fault = Fault::kNone;
int fault_session = 0;
int active_session = -1;  // the engine's, for the GPU calls that know no session
bool fails(Fault f) { return fault == f && active_session == fault_session; }

void check(int rc, const char* what) {
  if (rc) throw std::runtime_error(what);
}
struct NonFiniteLogits : std::runtime_error {
  NonFiniteLogits() : std::runtime_error("logits") {}
};
bool all_finite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

namespace gpu {
int stream_sync(int) { return fails(Fault::kSync); }
int event_record(int, int) { return 0; }
int event_sync(int) { return 0; }
int stream_wait_event(int, int, int) { return 0; }
}  // namespace gpu
namespace kernels {
constexpr int kMaxSeqs = 8;
}

constexpr int kResumeAlign = 32, kChunk = 2048;

struct Engine {
  struct StateSlot {};
  struct Session {
    std::vector<int> history;
    size_t prompt_len = 0;
    int prefilled = 0, turn_start = 0, snap_pos = -1, pos = 0, lora_slot = -1;
    uint64_t scope = 0;
    StateSlot snap;
  };
  struct PrefillCursor {
    int session = -1;
    std::vector<int> prompt;
    int next = 0, snap_at = 0, branch_at = 0, window = 0;
    CheckpointPlan ckpt;
    int kv_q = 0;
    uint64_t ckpt_epoch = 0;
    std::chrono::steady_clock::time_point t0;
    struct {
      int chunks = 0;
      double compute_seconds = 0, prefill_seconds = 0;
    } stats;
    bool done() const { return next >= static_cast<int>(prompt.size()); }
    bool has_images() const { return false; }
  };
  struct ChunkRun {
    int i = 0, end = 0, keep_at = -1, n = 0, pos0 = 0, soft_at = -1;
    const StateSlot* branch_state = nullptr;
    int cap0 = 0;
    std::chrono::steady_clock::time_point t;
  };
  enum class Pass { Prefill };
  struct Seg {
    Session* s;
    int row0, rows, keep_at = -1, branch_keep = -1;
  };

  explicit Engine(int sessions) : sessions_(sessions) {}

  bool prefill_chunk(PrefillCursor& cur, int max_tokens = 0);
  bool joint_eligible(const PrefillCursor& cur) const;
  int joint_chunk_end(const PrefillCursor& cur) const;
  std::vector<std::exception_ptr> prefill_joint(std::span<PrefillCursor* const> curs);
  bool chunk_end(PrefillCursor& cur, const ChunkRun& run);
  void prefill_chunk_launch(PrefillCursor& cur, int max_tokens);
  bool prefill_chunk_finish();

  // The parts around them that need a GPU.
  void bind_session(Session* s) {
    s_ = s;
    active_session = s ? static_cast<int>(s - sessions_.data()) : -1;
  }
  void select_session(int i) { bind_session(&sessions_.at(i)); }
  void settle_tail() {}
  void side_join() {}
  void swap_side() {  // the side stream keeps its own session, as in RAGON_SIDE_SET
    std::swap(s_, side_.s_);
    bind_session(s_);
  }
  ChunkRun chunk_begin(PrefillCursor& cur, int max_tokens) {
    ChunkRun r;
    r.i = cur.next;
    r.end = std::min(cur.next + (max_tokens > 0 ? max_tokens : opts_.prefill_chunk), static_cast<int>(cur.prompt.size()));
    if (cur.next < cur.snap_at) r.end = std::min(r.end, cur.snap_at);
    for (int b : cur.ckpt.bounds)
      if (b > cur.next) r.end = std::min(r.end, b);
    r.n = r.end - r.i;
    r.pos0 = s_->pos;
    pass(*s_, r.n, logits_.data());
    std::copy(logits_.begin(), logits_.end(), logits_host_);
    return r;
  }
  void forward_rows(const int*, int, Pass, int, std::span<const Seg> segs) {
    for (size_t k = 0; k < segs.size(); ++k) {
      active_session = static_cast<int>(segs[k].s - sessions_.data());
      pass(*segs[k].s, segs[k].rows, joint_dst_ + k * logits_.size());
    }
  }
  void pass(Session& s, int rows, float* logits) {
    check(fails(Fault::kPass), "pass");
    s.pos += rows;
    std::fill_n(logits, logits_.size(), fails(Fault::kLogits) ? std::numeric_limits<float>::quiet_NaN() : 1.f);
  }
  void draft_materialize(int, int, int) {}
  void copy_state(const StateSlot&, bool) { check(fails(Fault::kStateCopy), "state copy"); }
  void save_checkpoint(int, uint64_t, const StateSlot*, bool) { check(fails(Fault::kCheckpoint), "checkpoint"); }
  void kv_insert(const PrefillCursor&) { check(fails(Fault::kKvStore), "kv store"); }

  std::vector<Session> sessions_;
  Session* s_ = nullptr;
  struct {
    int prefill_chunk = kChunk, boundary_token = -1;
  } opts_;
  struct {
    int stream_ = 1;
    Session* s_ = nullptr;
  } side_;
  std::vector<float> logits_ = std::vector<float>(4), joint_logits_;
  float logits_host_[4] = {};
  float* joint_dst_ = nullptr;
  std::vector<int> joint_sessions_;
  std::vector<bool> joint_shared_;
  StateSlot soft_slot_;
  PrefillCursor* side_cur_ = nullptr;
  ChunkRun side_run_;
  int stream_ = 0, side_after_main_ = 0, side_done_ = 0;
  bool draft_ = false, kv_tree_ = true, prefill_bf16_ = false, inpass_ = true, joint_lm_rows_ = false;
};

#include "cut_prefill.inc"

using serve::CacheBreak;
using serve::CacheBreaks;

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    ++failures;
  }
}

enum class Path { kSerial, kSide, kJoint };

// One unit of the scheduler for the cursors: a chunk of each. What each one's chunk threw.
std::vector<std::exception_ptr> unit(Engine& e, Path path, std::vector<Engine::PrefillCursor>& curs) {
  std::vector<std::exception_ptr> out(curs.size());
  if (path == Path::kJoint) {
    std::vector<Engine::PrefillCursor*> p;
    for (auto& c : curs) p.push_back(&c);
    return e.prefill_joint(p);
  }
  for (size_t k = 0; k < curs.size(); ++k) try {
      if (path == Path::kSerial) {
        e.prefill_chunk(curs[k]);
      } else {
        e.prefill_chunk_launch(curs[k], 0);
        e.prefill_chunk_finish();
      }
    } catch (...) {
      out[k] = std::current_exception();
    }
  return out;
}

Engine::PrefillCursor cursor(int session, const std::vector<int>& prompt) {
  Engine::PrefillCursor c;
  c.session = session;
  c.prompt = prompt;
  c.snap_at = static_cast<int>(prompt.size()) / kResumeAlign * kResumeAlign;
  c.kv_q = c.snap_at;
  return c;
}

// Two conversations whose prompts changed at the first token; the first one's chunk fails, the other's never does.
void a_failed_first_chunk_reads_nothing(Path path, Fault f, const std::string& name) {
  const std::vector<int> before(1024, 7), edited(1024, 8);
  const std::string keys[] = {"a", "b"};
  CacheBreaks breaks(kResumeAlign, -1);
  Engine e(2);
  std::vector<Engine::PrefillCursor> curs;
  std::vector<CacheBreak> lost;
  for (int k = 0; k < 2; ++k) {
    breaks.read(keys[k], "", before);
    curs.push_back(cursor(k, edited));
    lost.push_back(breaks.check(keys[k], "", edited, 0, true));
  }
  fault = f;
  fault_session = 0;
  const auto errors = unit(e, path, curs);
  fault = Fault::kNone;
  const bool failed = f != Fault::kNone;
  expect(bool(errors[0]) == failed && !errors[1], name + ": the fault reaches its own request only");
  expect(curs[0].next == (failed ? 0 : 1024) && curs[1].next == 1024, name + ": the cursor stands behind finished chunks");
  // As the scheduler does (log_cache_break in main.cpp), then the client's retry a second later.
  const CacheBreak first = breaks.commit("a", lost[0], curs[0].next, 10);
  const CacheBreak other = breaks.commit("b", lost[1], curs[1].next, 10);
  const CacheBreak retry = breaks.commit("a", breaks.check("a", "", edited, 0, true), 1024, 11);
  expect(other.log && other.read_again == 992, name + ": the other request has its line");
  expect(first.log == !failed && first.read_again == (failed ? 0 : 992), name + ": a failed first chunk has no line");
  expect(retry.log == failed, name + ": and does not hold back its retry's");
}

// Two prompts of two chunks each, the first of which saves a checkpoint at its end (the joint path runs each pair in one
// pass). The first one's checkpoint fails in its first chunk, or its second chunk fails: the line counts whole chunks.
void a_failed_later_chunk_counts_the_earlier(Path path, Fault f, const std::string& name) {
  constexpr int kFirst = 512;
  const std::vector<int> before(1024, 7), edited(1024, 8);
  CacheBreaks breaks(kResumeAlign, -1);
  breaks.read("a", "", before);
  const CacheBreak lost = breaks.check("a", "", edited, 0, true);
  Engine e(2);
  std::vector<Engine::PrefillCursor> curs{cursor(0, edited), cursor(1, edited)};
  for (auto& c : curs) c.ckpt.bounds = {kFirst};
  const bool in_first = f == Fault::kCheckpoint;
  if (!in_first) {
    const auto errors = unit(e, path, curs);
    expect(!errors[0] && !errors[1] && curs[0].next == kFirst && curs[1].next == kFirst, name + ": the first chunks finished");
  }
  expect(path != Path::kJoint || in_first || (e.joint_shared_[0] && e.joint_shared_[1]), name + ": in one pass");
  fault = f;
  const auto errors = unit(e, path, curs);
  fault = Fault::kNone;
  const int done = in_first ? 0 : kFirst;
  expect(errors[0] && curs[0].next == done, name + ": a failed chunk leaves the cursor behind the one before");
  // A pass is one for both of a joint pair, so its failure is, too.
  const bool both = f == Fault::kPass && path == Path::kJoint;
  expect(bool(errors[1]) == both && curs[1].next == (both ? kFirst : done + kFirst), name + ": the other prompt goes on");
  const CacheBreak b = breaks.commit("a", lost, curs[0].next, 10);
  expect(b.log == !in_first && b.read_again == done, name + ": the line counts finished chunks alone");
}

}  // namespace

int main() {
  for (const auto& [path, way] : {std::pair{Path::kSerial, "serial"}, {Path::kSide, "side"}, {Path::kJoint, "joint"}}) {
    const std::string p = std::string(way) + ", ";
    a_failed_first_chunk_reads_nothing(path, Fault::kNone, p + "no fault");
    a_failed_first_chunk_reads_nothing(path, Fault::kLogits, p + "logits not finite");
    a_failed_first_chunk_reads_nothing(path, Fault::kStateCopy, p + "state copy");
    a_failed_first_chunk_reads_nothing(path, Fault::kKvStore, p + "prefix store");
    a_failed_first_chunk_reads_nothing(path, Fault::kSync, p + "last sync");
    a_failed_later_chunk_counts_the_earlier(path, Fault::kCheckpoint, p + "checkpoint");
    a_failed_later_chunk_counts_the_earlier(path, Fault::kPass, p + "later pass");
    a_failed_later_chunk_counts_the_earlier(path, Fault::kStateCopy, p + "later state copy");
    a_failed_later_chunk_counts_the_earlier(path, Fault::kSync, p + "later last sync");
  }
  if (failures) return 1;
  std::puts("chunk end: ok");
  return 0;
}
