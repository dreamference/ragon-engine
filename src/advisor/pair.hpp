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
#include <string_view>
#include <vector>

#include "advisor/admission.hpp"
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

  virtual uint32_t vocab() const = 0;  // the model's token ids are below it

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
  // Whether everything a restore gives back stands at the session's position. Not so on a stage with a draft model
  // whose conversation runs without drafts: its draft model read nothing, so a point stored there would hold no draft
  // state for a later conversation with drafts.
  virtual bool reuse_complete(uint32_t session) const { (void)session; return true; }
  // Copies the session's state (at its position) into `dst` of reuse_state_bytes().
  virtual void reuse_store_state(uint32_t session, void* dst) { (void)session, (void)dst; }
  // A session just opened (position 0) takes the cache of [0, n) from `segments` and the state after it, and is
  // then at position n, exactly as if it had run those n positions of `prompt` (longer than n: a draft model reads each
  // position's next token). If it throws, the session is only good to close, and the stage's next run does not see
  // the error.
  virtual void reuse_restore(uint32_t session, const std::vector<PrefixKvTree::Segment>& segments, int n,
                             const void* state, const std::vector<uint32_t>& prompt) {
    (void)session, (void)segments, (void)n, (void)state, (void)prompt;
    throw std::logic_error("this stage has no context reuse");
  }
};

// A session the stage did not open. Opening only takes memory, the device's or the host's, so whatever the model throws
// for it is memory that ran out, at a conversation's start as after a failed restore: the answer is oom. The text sits in
// the exception itself; nothing allocates.
class SessionOpenError : public std::bad_alloc {
 public:
  explicit SessionOpenError(const char* what) noexcept;
  const char* what() const noexcept override { return what_; }

 private:
  char what_[192];
};
// Opens `session`. Every caller opens by it; it throws std::bad_alloc or SessionOpenError and nothing else.
void open_session(StageModel& stage, uint32_t session);

inline constexpr link::Ms kPrefillDeadline{60000};
inline constexpr link::Ms kReplyDeadline{30000};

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
  uint32_t steps = 0;     // decode steps (round trips after the prompt's)
  uint32_t drafted = 0;   // drafts sent for verification
  uint32_t accepted = 0;  // of them kept
  std::vector<std::vector<uint32_t>> proposed;  // with drafts: what the head drafted with each answer, the prompt's first
};

// The head stage's speculation state of one conversation with drafts (k > 0): the prompt (the draft model's next
// tokens over the prompt), the driver's context (a batch runs on both stages, so drafts stop at the smaller one) and
// the last answer's drafts. On a stage with a reuse store the prompt is there without drafts too: it keys the store.
struct DraftState {
  uint32_t k = 0;
  uint64_t context = 0;
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> drafts;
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
// else why not. head_answer() throws std::logic_error with it; stage 1's admission (admit_rows) lets no
// such run through.
const char* batch_fault(const DraftState& st, uint64_t step, uint32_t rows, bool final, bool drafted);
// OPEN's payload: {"prompt_tokens":N} and, with drafts, {"prompt_tokens":N,"draft":K,"context":C} then a newline and
// the N prompt ids (u32 LE); C is the sender's max_context(), sent as at most 999,999,999.
std::vector<uint8_t> open_payload(const std::vector<uint32_t>& prompt, uint32_t draft, uint64_t context);

// Stage 0 and the greedy loop: prefill in max_rows() chunks sent back to back (stage 0 computes chunk k+1 while
// stage 1 computes chunk k), then one token per step until a stop token or max_new. With `link` == nullptr the stage
// holds every layer and the head: the single-process run the pair must equal bit for bit. One conversation at a
// time per Driver; a lost link fails the answer at once (no retry: Ragon never waits on the pair), and the next
// generate() runs once the link is back. An allocation that fails anywhere in it is an answer too: kFailed with kOom,
// never an exception.
//
// With `reuse`, a prompt resumes from the longest prefix both stages hold (advisor/reuse.hpp): the OPEN names the
// points stage 0 can resume from and the token ids, stage 1 answers ACK at the point it resumed from (0: none), and
// only the positions after it run. If this stage then fails to restore that point, the prompt starts over from 0 on
// both stages as a new conversation that names no points. Stage 1 must then run with reuse too (the pair tool puts it in the link manifest,
// so a pair that differs does not connect); without it the OPEN and everything after it are as before.
class Driver : private link::EpochOwner {
 public:
  Driver(StageModel& stage, link::Link* link, PrefixReuse* reuse = nullptr);
  ~Driver();
  Answer generate(const std::vector<uint32_t>& prompt, const GenerateConfig& g);

 private:
  void release_epoch(uint32_t epoch) override;
  std::mutex model_mu_;
  void converse(const std::vector<uint32_t>& prompt, const GenerateConfig& g, Answer& a);  // generate() into `a`
  bool wait_answer(uint32_t session, uint32_t epoch, link::Ms deadline, link::Message* m, Answer* a);
  StageModel& stage_;
  link::Link* link_;
  PrefixReuse* reuse_;
  uint32_t next_session_ = 1;  // without a link; with one the link numbers the conversations
};

// A receiving stage takes OPEN, ROWS, CANCEL and CLOSE on its upstream link. An intermediate (one with `downstream`)
// runs its layers and forwards the new rows; replies travel back over the same connections, and a failure on either
// side ends the conversation on both. The final stage answers a chunk without FINAL by ACK and a FINAL chunk by TOKEN
// with the pick of its last row. Every request is admitted or refused by its function of advisor/admission.hpp alone,
// before anything of it is copied, opened, restored, rewound, run or forwarded; a refused one ends its conversation
// with ERROR, the verdict's code. A lost connection drops every conversation that crossed it. The RESUME flag alone
// asks for reuse: an OPEN without it is the plain exchange (no answer, nothing stored). An admitted RESUME OPEN
// resumes, with `reuse`, from the largest point named that this stage holds (0 without `reuse`, or if restoring it
// fails for anything but memory) and is answered by an empty ACK at it; an intermediate refuses one that names points. After admission every allocation (the ids' copies, the session, its
// restore, the ACK) that fails ends that OPEN with ERROR oom, and any message whose handling throws ends its
// conversation with ERROR, never the server. The constructor refuses a stage whose max_draft() is above max_rows() - 1,
// and one that drafts at all with `downstream`. When it throws, neither link holds a registration.
class StageServer : private link::EpochOwner {
 public:
  // A connection holds at most this many open conversations: each holds its cache on the GPU, and an OPEN beyond
  // it is answered by ERROR oom and opens nothing. Four is the pair's first several-at-once target; the loop holds
  // one at a time.
  static constexpr size_t kMaxSessions = 4;
  // The conversations stage 1 of a pair plans its memory for and admits, whoever opens them: two where it both drafts
  // and keeps a reuse store. The draft layer and the store then take the memory of the other two (1.3 GiB).
  static constexpr size_t sessions_for(bool drafts, bool reuse) { (void)drafts, (void)reuse; return kMaxSessions; }
  StageServer(StageModel& stage, link::Link& link, size_t max_sessions = kMaxSessions, PrefixReuse* reuse = nullptr,
              link::Link* downstream = nullptr);
  ~StageServer();
  void run();   // until stop()
  void stop();  // from another thread
  uint64_t rows_done() const { return rows_done_; }
  // Conversations holding speculation state. Not synchronized: read it on the server's thread (a model's run).
  size_t draft_states() const;

 private:
  void release_epoch(uint32_t epoch) override;
  void release_downstream(uint32_t epoch);
  struct DownstreamOwner : link::EpochOwner {
    explicit DownstreamOwner(StageServer& s) : server(s) {}
    void release_epoch(uint32_t epoch) override { server.release_downstream(epoch); }
    StageServer& server;
  };
  std::mutex model_mu_;
  void handle(link::Event& e);  // one message; run() ends its conversation with ERROR if it throws
  void admit(link::Event& e);   // one OPEN
  void relay(link::Event& e);   // one reply of the next stage
  // Ends the conversation, aborting its epoch if ERROR cannot be queued.
  void fail(uint32_t session, uint32_t epoch, link::Code code, std::string_view why);
  // Closes it, drops its state and, on an intermediate, ends it on the next stage by `end`.
  void forget(uint32_t session, link::Kind end = link::Kind::Cancel);
  StageModel& stage_;
  link::Link& link_;
  size_t max_sessions_;
  PrefixReuse* reuse_;
  link::Link* downstream_;
  DownstreamOwner downstream_owner_{*this};
  std::shared_ptr<link::EventSignal> events_;
  struct Live {
    SessionState state;
    DraftState draft;
    uint32_t next_epoch = 0;  // the next stage's connection, pinned at OPEN: never a replacement's
    uint32_t next_id = 0;     // its number there; 0: not forwarded
  };
  std::map<uint32_t, Live> live_;
  uint32_t epoch_ = 0;
  uint32_t greatest_open_ = 0;  // includes refusals; inactive IDs up to this one are retired
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> rows_done_{0};
};

}  // namespace ragon::advisor
