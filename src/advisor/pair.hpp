// The advisor pair: a model split over stages joined by the stage link (docs/stage-link.md), and the greedy loop that
// turns a prompt into tokens over it. Engine layer, host only: a stage's model sits behind StageModel
// (GLM-5.3-Flash: advisor/glm53_stage.hpp; tests/pair_tests.cpp: integer arithmetic), so the loop and the stage
// server are tested without weights or a GPU.
//
// Stage 0 holds the embedding, its layers and the loop; the last stage holds the head and answers each finished chunk
// with the pick of its last row. A middle stage runs its layers, forwards the rows and relays the answers back over
// the same connections, so the last stage needs no link to stage 0.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/prefix_kv.hpp"
#include "link/link.hpp"

namespace ragon::advisor {

class PrefixReuse;

// What the head answers for one position (the TOKEN frame's payload, link/frame.hpp): the greedy token (the first of
// equal maxima), its top-2 logit gap and the digest of the whole logit row.
using link::Pick;

// FNV-1a 64 over bytes: the logit row's digest.
uint64_t fnv1a(const void* data, size_t bytes);

// The greedy pick of a logit row of n: the first of equal maxima, its gap to the runner-up and the row's digest.
// Any non-finite logit throws std::domain_error naming it: with a NaN in the row the maximum means nothing, so the
// answer fails instead of going on with an arbitrary token.
Pick pick_of(const float* logits, size_t n);

// One stage's model, per conversation. A run takes up to max_rows() positions at the conversation's position and
// advances it; its output rows stay in the stage until read_rows() or pick().
class StageModel {
 public:
  virtual ~StageModel() = default;
  virtual uint32_t row_bytes() const = 0;
  virtual uint32_t max_rows() const = 0;
  virtual bool has_embed() const = 0;
  virtual bool has_head() const = 0;
  virtual void open(uint32_t session) = 0;   // a new conversation at position 0
  virtual void close(uint32_t session) = 0;  // frees its state; an unknown session is ignored
  virtual bool knows(uint32_t session) const = 0;
  virtual uint64_t position(uint32_t session) const = 0;
  // The stage with the embedding: n tokens through the embedding and the stage's layers.
  virtual void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) = 0;
  // Every other stage: n rows of the previous stage through the stage's layers.
  virtual void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) = 0;
  virtual void read_rows(uint8_t* rows) = 0;  // the last run's rows [n][row_bytes()]
  virtual Pick pick() = 0;                    // the stage with the head: the last run's last row

  // Context reuse (advisor/reuse.hpp); a stage without it keeps the defaults and PrefixReuse refuses it. The cache of
  // one position and the state after a prefix, in bytes; positions a state may be taken at are multiples of
  // reuse_align().
  virtual size_t reuse_kv_bytes() const { return 0; }
  // The most positions a conversation holds (no limit known: the largest value).
  virtual uint64_t max_context() const { return UINT64_MAX; }
  virtual size_t reuse_state_bytes() const { return 0; }
  virtual uint32_t reuse_align() const { return 1; }
  // The store's memory, taken once (the stage frees it with itself).
  virtual void* reuse_region(size_t bytes) { (void)bytes; throw std::logic_error("this stage has no context reuse"); }
  // Copies the session's cache of positions [from, to) into `buf`, which holds buf_len positions from buf_start.
  virtual void reuse_store_kv(uint32_t session, void* buf, int buf_start, int buf_len, int from, int to) {
    (void)session, (void)buf, (void)buf_start, (void)buf_len, (void)from, (void)to;
  }
  // Copies the session's state (at its position) into `dst` of reuse_state_bytes().
  virtual void reuse_store_state(uint32_t session, void* dst) { (void)session, (void)dst; }
  // A session just opened (position 0) takes the cache of [0, n) from `segments` and the state after it, and is
  // then at position n, exactly as if it had run those n positions. If it throws, the session is only good to close,
  // and the stage's next run does not see the error.
  virtual void reuse_restore(uint32_t session, const std::vector<PrefixKvTree::Segment>& segments, int n,
                             const void* state) {
    (void)session, (void)segments, (void)n, (void)state;
    throw std::logic_error("this stage has no context reuse");
  }
};

inline constexpr link::Ms kPrefillDeadline{60000};
inline constexpr link::Ms kReplyDeadline{30000};

struct GenerateConfig {
  uint32_t max_new = 0;
  std::vector<uint32_t> stop;  // a generated token in this set ends the answer; it is kept (compare.py counts it)
  // The forced-prefix probe (rung f's f5): the answer's first forced.size() tokens are these instead of the picks,
  // each run as a decode step, exactly as a free run reaches that position (prefill and decode use different kernels,
  // so a prefix appended to the prompt would not reproduce the engine's state). Their picks are still recorded: with
  // max_new = forced.size() + 1 the last pick is the engine's choice after a capture's prefix. A stop id inside the
  // forced tokens does not end the answer.
  std::vector<uint32_t> forced;
  link::Ms chunk_deadline{kPrefillDeadline};
  link::Ms decode_deadline{kReplyDeadline};
  bool confirm_admission = false;  // wait for the last stage before computing the first row
};

struct Answer {
  enum class End { kStop, kMaxNew, kFailed };
  std::vector<uint32_t> tokens;  // generated, the stop token included (the first g.forced.size() are the forced ones)
  std::vector<Pick> picks;       // picks[i] chose tokens[i] (was the pick at a forced one); picks[0] answers the prompt
  End end = End::kFailed;
  link::Code code = link::Code::kNone;  // kFailed: why, in the link's codes (kPeerLost: advisor_peer_lost)
  std::string why;
  double prefill_ms = 0, decode_ms = 0;
  uint32_t reused = 0;  // prompt positions taken from the reuse store instead of computed (both stages agreed)
};

// Stage 0 and the greedy loop: prefill in max_rows() chunks sent back to back (stage 0 computes chunk k+1 while
// stage 1 computes chunk k), then one token per step until a stop token or max_new. With `link` == nullptr the stage
// holds every layer and the head: the single-process run the pair must equal bit for bit. One conversation at a
// time per Driver; a lost link fails the answer at once (no retry: Ragon never waits on the pair), and the next
// generate() runs once the link is back.
//
// With `reuse`, a prompt resumes from the longest prefix both stages hold (advisor/reuse.hpp): the OPEN names the
// points stage 0 can resume from and the token ids, stage 1 answers ACK at the point it resumed from (0: none), and
// only the positions after it run. If this stage then fails to restore that point, the prompt starts over from 0 on
// both stages as a new conversation that names no points. Stage 1 must then run with reuse too (the pair tool puts it in the link manifest,
// so a pair that differs does not connect); without it the OPEN and everything after it are as before.
class Driver {
 public:
  Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse = nullptr);
  Answer generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g);

 private:
  bool wait_answer(uint32_t session, uint32_t epoch, link::Ms deadline, link::Message* m, Answer* a);
  StageModel& stage_;
  link::Link* link_;
  PrefixReuse* reuse_;
  uint32_t next_session_ = 1;
};

// A receiving stage takes OPEN, ROWS, CANCEL and CLOSE on its upstream link. An intermediate runs
// its layers and forwards the new rows. Replies travel back over the same connections. The final stage
// answers a chunk without FINAL by ACK and a FINAL chunk by TOKEN with the pick of its last row. A chunk that does
// not start at the conversation's position, or a run that throws, ends that conversation with ERROR; a lost
// connection drops every conversation that crossed it. The RESUME flag alone asks for reuse: an OPEN without it is
// handled as before (payload not read, no answer, nothing stored). With `reuse`, a flagged OPEN is checked first
// (PrefixReuse::check_offer; ERROR protocol and nothing opened if it fails), resumes from the largest point named that
// this stage holds (0 if restoring it fails) and is answered by an empty ACK at it; its prefill chunks must then sit on this stage's chunk grid.
// Without `reuse` a flagged OPEN is answered by ACK 0, its payload not read.
class StageServer {
 public:
  // A connection holds at most this many open conversations: each holds its cache on the GPU, and an OPEN beyond
  // it is answered by ERROR oom and opens nothing. Four is the pair's first several-at-once target; the loop holds
  // one at a time.
  static constexpr size_t kMaxSessions = 4;
  StageServer(StageModel& stage, link::Link& link, size_t max_sessions = kMaxSessions, PrefixReuse* reuse = nullptr,
              link::Link* downstream = nullptr);
  void run();   // until stop()
  void stop();  // from another thread
  uint64_t rows_done() const { return rows_done_; }

 private:
  void fail(uint32_t session, uint32_t epoch, link::Code code, const std::string& why);
  void downstream_event(link::Event& event);
  void forget(uint32_t session, link::Kind end = link::Kind::Cancel);  // closes it and drops its prompt
  StageModel& stage_;
  link::Link& link_;
  size_t max_sessions_;
  PrefixReuse* reuse_;
  std::map<uint32_t, std::vector<uint32_t>> prompt_of_;  // with reuse: the open conversations' prompts
  struct Hop {
    uint32_t epoch;       // upstream connection
    uint32_t next_epoch;  // pinned at OPEN, never reuse a replacement connection
    uint32_t next_id;     // upstream session numbers can repeat after reconnect
  };
  link::Link* downstream_;
  std::shared_ptr<link::EventSignal> events_;
  uint32_t next_id_ = 0;
  std::map<uint32_t, Hop> epoch_of_;  // open conversations and the connection they came on
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> rows_done_{0};
};

}  // namespace ragon::advisor
