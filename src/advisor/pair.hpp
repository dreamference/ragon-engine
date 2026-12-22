// The advisor pair: a model split over stages joined by the stage link (docs/stage-link.md), and the greedy loop that
// turns a prompt into tokens over it. Engine layer, host only: a stage's model sits behind StageModel
// (GLM-5.3-Flash: advisor/glm53_stage.hpp; tests/pair_tests.cpp: integer arithmetic), so the loop and the stage
// server are tested without weights or a GPU.
//
// Two stages for now (design note section 4): stage 0 holds the embedding, its layers and the loop; stage 1 holds
// the remaining layers and the head and answers each finished chunk with the pick of its last row. The wire format
// is the link's (N stages); a middle stage that forwards rows is the step after the pair.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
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
  virtual uint64_t max_context() const = 0;  // the positions a conversation holds; a run past them throws length_error
  // The stage with the embedding: n tokens through the embedding and the stage's layers.
  virtual void run_tokens(uint32_t session, const uint32_t* tokens, uint32_t n) = 0;
  // Every other stage: n rows of the previous stage through the stage's layers.
  virtual void run_rows(uint32_t session, const uint8_t* rows, uint32_t n) = 0;
  virtual void read_rows(uint8_t* rows) = 0;  // the last run's rows [n][row_bytes()]
  // The stage with the head: the picks of the last run's last n rows, in order.
  virtual std::vector<Pick> picks(uint32_t n) = 0;
  Pick pick() { return picks(1)[0]; }  // the last run's last row

  // Speculation (docs/stage-link.md sections 3 and 5). Drops the conversation's state past `pos`, the rejected drafts
  // of its last run: last run's start < pos <= the conversation's position.
  virtual void rewind(uint32_t session, uint64_t pos) = 0;
  // The most drafts a step this stage verifies and drafts: 0 without a draft model (stage 1 admits an OPEN with K
  // drafts only up to it).
  virtual uint32_t max_draft() const { return 0; }
  // The stage with the head and a draft model. The draft model reads the first `rows` rows of the last run, whose
  // next tokens are next[0 .. rows) (the token at each row's position + 1), after dropping its own state past the
  // run's start; then it drafts k tokens after next[rows - 1] into out[0 .. k). k = 0 only extends its state (a
  // prompt chunk that is not the last). A stage without a draft model throws.
  virtual void draft(uint32_t session, uint32_t rows, const uint32_t* next, uint32_t k, uint32_t* out) = 0;

  // Context reuse (advisor/reuse.hpp); a stage without it keeps the defaults and PrefixReuse refuses it. The cache of
  // one position and the state after a prefix, in bytes; positions a state may be taken at are multiples of
  // reuse_align().
  virtual size_t reuse_kv_bytes() const { return 0; }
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
  // then at position n, exactly as if it had run those n positions.
  virtual void reuse_restore(uint32_t session, const std::vector<PrefixKvTree::Segment>& segments, int n,
                             const void* state) {
    (void)session, (void)segments, (void)n, (void)state;
    throw std::logic_error("this stage has no context reuse");
  }
};

struct GenerateConfig {
  uint32_t max_new = 0;
  std::vector<uint32_t> stop;  // a generated token in this set ends the answer; it is kept (compare.py counts it)
  // The forced-prefix probe (rung f's f5): the answer's first forced.size() tokens are these instead of the picks,
  // each run as a decode step, exactly as a free run reaches that position (a free run feeds each pick back as the
  // next step's token; the probe takes that same path with its own tokens). Their picks are still recorded: with
  // max_new = forced.size() + 1 the last pick is the engine's choice after a capture's prefix. A stop id inside the
  // forced tokens does not end the answer.
  std::vector<uint32_t> forced;
  // Drafted tokens per step (0: off, one token a step). With k > 0 every decode step runs the committed token and
  // the head stage's drafts as one batch; the head stage keeps draft i while it equals the pick before it, so the
  // tokens and picks are the ones of k = 0. The head drafts fewer than k only where the next batch would run past the
  // smaller max_context() of the two stages (OPEN carries the driver's), none at its end: there the answer ends as
  // with k = 0. Not with `forced`.
  uint32_t draft = 0;
  link::Ms chunk_deadline{60000};
  link::Ms decode_deadline{30000};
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
  uint32_t steps = 0;     // decode steps (round trips after the prompt's)
  uint32_t drafted = 0;   // drafts sent for verification
  uint32_t accepted = 0;  // of them kept
};

// The head stage's speculation state of one conversation with drafts (k > 0): the prompt (the draft model's next
// tokens over the prompt), the driver's context (a batch runs on both stages, so drafts stop at the smaller one) and
// the last answer's drafts.
struct DraftState {
  uint32_t k = 0;
  uint64_t context = 0;
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> drafts;
  uint64_t next = 0;  // stage 1: the committed position, where the next batch starts (past it: rejected drafts)
};

// The head stage's answer to a run of `rows` rows at `step` (decode_head): FINAL picks the last row, or every row of a
// drafted batch; with st.k > 0 the draft model then reads the run's kept rows and drafts st.k tokens, or fewer so
// that the next batch (the committed token and the drafts) fits in min(stage.max_context(), st.context). Returns the
// picks; `kept` is
// the number of drafts the batch kept (0 without one); `drafts` the new drafts.
std::vector<Pick> head_answer(StageModel& stage, uint32_t session, DraftState& st, uint64_t step, uint32_t rows,
                              bool final, bool drafted, uint32_t* kept, std::vector<uint32_t>* drafts);
// The number of drafts a batch keeps: draft i (fed at row i + 1) while it equals pick i.
uint32_t kept_drafts(const std::vector<Pick>& picks, const std::vector<uint32_t>& drafts);
// Whether a run of `rows` rows at `step` with these flags is one the head can answer for the conversation `st`: a
// drafted batch only with drafts on (K > 0), FINAL, and one row more than the drafts it verifies; with drafts on, a
// plain chunk only inside the prompt OPEN gave (its last row the prompt's last only with FINAL). nullptr when it is,
// else why not. Stage 1 checks it before it runs the rows; head_answer() throws std::logic_error with it.
const char* batch_fault(const DraftState& st, uint64_t step, uint32_t rows, bool final, bool drafted);
// OPEN's payload: {"prompt_tokens":N} and, with drafts, {"prompt_tokens":N,"draft":K,"context":C} then a newline and
// the N prompt ids (u32 LE); C is the sender's max_context(), sent as at most 999,999,999.
std::vector<uint8_t> open_payload(const std::vector<uint32_t>& prompt, uint32_t draft, uint64_t context);

// Stage 1's admission of an OPEN: everything an OPEN may be checked against before anything of it is kept.
struct OpenLimits {
  uint64_t context = 0;    // the stage's max_context()
  uint32_t max_draft = 0;  // the stage's max_draft()
  uint32_t stride = 0;     // the reuse store's grid; 0: no store
  size_t open = 0;         // conversations open on the OPEN's connection
  size_t max_open = 0;     // the most a connection holds
};
// The verdict on one OPEN: refused (`code` and `why`), or admitted with where its parts sit in the payload.
struct OpenVerdict {
  link::Code code = link::Code::kNone;  // kNone: admitted
  char why[192] = {};
  bool resume = false;     // flagged RESUME: answered by ACK at the point it resumes from
  uint32_t k = 0;          // drafts a step (unflagged only)
  uint64_t context = 0;    // with k > 0: the driver's context
  uint64_t prompt = 0;     // prompt_tokens (0 when the OPEN names none)
  size_t ids_at = 0;       // with k > 0: the prompt's first id (u32 LE)
  uint32_t stride = 0;     // RESUME: the offer's grid
  size_t tokens_at = 0;    // RESUME: the offer's "tokens" array ('[')
  size_t have_at = 0;      // RESUME: its "have" array ('[')
  uint64_t have = 0;       // RESUME: the points it names
};
// The one check of an OPEN (docs/stage-link.md sections 2 and 7), its header `h` and payload read in place: it
// allocates nothing, so a refused OPEN costs no memory and an admitted one allocates only after it is admitted, where
// a failure ends that OPEN alone. In order:
// - RESUME: the leading JSON object must not name "draft" at its top level and must read by JSON's grammar to its
//   closing brace (nesting at most 32 below it); then it must be the reuse offer exactly: {"prompt_tokens": N,
//   "reuse": {"stride": S, "have": [...], "tokens": [...]}}, each member once and no other, JSON whitespace only
//   after it, every number an unsigned integer without fraction or exponent; 1 <= N <= the context (context_limit
//   above it); S > 0 and, with a store, the store's grid; N ids of 32 bits; at most N / S points, each on the grid,
//   below N, largest first; and the header's step the largest point (0 when none). A stage without a store answers
//   such an OPEN by ACK 0.
// - Unflagged: an empty payload (no drafts), or one JSON object whose top-level "prompt_tokens", "draft" and
//   "context" are each present at most once and are integers of 1 to 9 digits (other members skipped, nesting at
//   most 32 below it; every string valid UTF-8 whose escapes decode to Unicode). No "draft" or "draft":0: only JSON
//   whitespace follows. K > 0 (at most 64): "prompt_tokens" and a "context" above 0 present, one newline and exactly
//   N ids follow. Then the step must be 0 (a fresh conversation), K at most max_draft (unsupported above it: a
//   stage without a draft layer, or with a store, drafts none), and a named N at least 1 and at most the context,
//   with drafts the smaller of this stage's and the driver's (context_limit above it).
// - Last, the connection's conversations below max_open (oom at it).
OpenVerdict check_open(const link::Header& h, const std::vector<uint8_t>& payload, const OpenLimits& lim);
// After admission, the only copies: the drafted prompt's ids, and the offer's tokens and points.
void copy_prompt(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* ids);
void copy_offer(const std::vector<uint8_t>& payload, const OpenVerdict& v, std::vector<uint32_t>* tokens,
                std::vector<uint32_t>* have);

// Stage 0 and the greedy loop: prefill in max_rows() chunks sent back to back (stage 0 computes chunk k+1 while
// stage 1 computes chunk k), then one token per step until a stop token or max_new. With `link` == nullptr the stage
// holds every layer and the head: the single-process run the pair must equal bit for bit. One conversation at a
// time per Driver; a lost link fails the answer at once (no retry: Ragon never waits on the pair), and the next
// generate() runs once the link is back.
//
// With `reuse`, a prompt resumes from the longest prefix both stages hold (advisor/reuse.hpp): the OPEN names the
// points stage 0 can resume from and the token ids, stage 1 answers ACK at the point it resumed from (0: none), and
// only the positions after it run. Stage 1 must then run with reuse too (the pair tool puts it in the link manifest,
// so a pair that differs does not connect); without it the OPEN and everything after it are as before.
class Driver : private link::EpochOwner {
 public:
  Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse = nullptr);
  ~Driver();
  Answer generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g);

 private:
  void release_epoch(uint32_t epoch) override;
  std::mutex model_mu_;
  bool wait_answer(uint32_t session, uint32_t epoch, link::Ms deadline, link::Message* m, Answer* a);
  StageModel& stage_;
  link::Link* link_;
  PrefixReuse* reuse_;
  uint32_t next_session_ = 1;  // without a link; with one the link numbers the conversations
};

// The last stage of a pair: takes OPEN, ROWS, CANCEL and CLOSE from the link it listens on, runs its layers, and
// answers a chunk without FINAL by ACK and a FINAL chunk by TOKEN with the pick of its last row. A chunk that does
// not start at the conversation's position, or a run that throws, ends that conversation with ERROR; a lost
// connection drops every conversation that crossed it. The RESUME flag alone asks for reuse: an OPEN without it is
// the plain exchange (no answer, nothing stored). Every OPEN is admitted or refused by check_open() alone, before
// anything of it is copied or opened; a refused one is answered by ERROR with the verdict's code and opens nothing.
// An admitted flagged OPEN resumes, with `reuse`, from the largest point named that this stage holds (0 without
// `reuse`) and is answered by an empty ACK at it; its prefill chunks must then sit on this stage's chunk grid. After
// admission every allocation (the ids' copies, the session, its restore, the ACK) that fails ends that OPEN with ERROR
// oom; a run of rows is checked (batch_fault, the position, the chunk) before it runs; and any message whose handling
// throws ends its conversation with ERROR, never the server. A stage with `reuse` loads no draft layer (the
// constructor refuses one whose max_draft() is above 0): the store holds no draft-layer cache.
class StageServer : private link::EpochOwner {
 public:
  // A connection holds at most this many open conversations: each holds its cache on the GPU, and an OPEN beyond
  // it is answered by ERROR oom and opens nothing. Four is the pair's first several-at-once target; the loop holds
  // one at a time.
  static constexpr size_t kMaxSessions = 4;
  StageServer(StageModel& stage, link::Link& link, size_t max_sessions = kMaxSessions, PrefixReuse* reuse = nullptr);
  ~StageServer();
  void run();   // until stop()
  void stop();  // from another thread
  uint64_t rows_done() const { return rows_done_; }
  // Conversations holding speculation state. Not synchronized: read it on the server's thread (a model's run).
  size_t draft_states() const { return draft_of_.size(); }

 private:
  void release_epoch(uint32_t epoch) override;
  std::mutex model_mu_;
  void handle(const link::Event& e);  // one message; run() ends its conversation with ERROR if it throws
  void admit(const link::Event& e);   // one OPEN
  // Ends the conversation, aborting its epoch if ERROR cannot be queued.
  void fail(uint32_t session, uint32_t epoch, link::Code code, std::string_view why);
  void forget(uint32_t session);  // closes it and drops its prompt
  StageModel& stage_;
  link::Link& link_;
  size_t max_sessions_;
  PrefixReuse* reuse_;
  std::map<uint32_t, std::vector<uint32_t>> prompt_of_;  // with reuse: the open conversations' prompts
  std::map<uint32_t, uint32_t> epoch_of_;  // open conversations and the connection they came on
  std::map<uint32_t, DraftState> draft_of_;  // the speculation state of those with drafts; none for k = 0
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> rows_done_{0};
};

}  // namespace ragon::advisor
