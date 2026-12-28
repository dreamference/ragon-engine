// One stage's model as the advisor's runtime (pair.hpp) sees it, and the pick of a logit row. Apart from the runtime
// because its link needs OpenSSL and a stage's model does not: a Mac without it builds and runs its stage.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/prefix_kv.hpp"
#include "link/frame.hpp"

namespace ragon::advisor {

// What the head answers for one position (the TOKEN frame's payload, link/frame.hpp): the greedy token (the first of
// equal maxima), its top-2 logit gap and the digest of the whole logit row.
using link::Pick;

// FNV-1a 64 over bytes: the logit row's digest.
uint64_t fnv1a(const void* data, size_t bytes);

// The greedy pick of a logit row of n: the first of equal maxima, its gap to the runner-up and the row's digest.
// Any non-finite logit throws std::domain_error naming it: with a NaN in the row the maximum means nothing, so the
// answer fails instead of going on with an arbitrary token.
Pick pick_of(const float* logits, size_t n);

// Takes one line, without its end, for whoever runs the stage (StageOutput::note). The thread that computes calls it, also
// with the stage's lock held and in a destructor, so it neither waits for a reader nor throws.
using Say = std::function<void(std::string_view)>;

// The conversations whose close() failed and that nobody was told of yet: the first of them and how many followed.
// Neither noting one nor the line allocates.
class FailedReleases {
 public:
  // `error` is what close() returned: nullptr is no failure.
  void note(uint32_t session, const char* error) {
    if (!error) return;
    if (error_) ++more_;
    else session_ = session, error_ = error;
  }
  explicit operator bool() const { return error_ != nullptr; }
  // The line, with its 0 behind it. It allocates nothing, so it can be said when no memory is left: every part is a
  // number or an error's name, together under 150 characters.
  std::array<char, 256> line(uint32_t stage) const {
    std::array<char, 256> text;
    const int n = std::snprintf(text.data(), text.size(), "glm53 stage %u: conversation %u: its last work failed (%s)",
                                unsigned(stage), unsigned(session_), error_);
    if (more_ && n > 0 && size_t(n) < text.size())
      std::snprintf(text.data() + n, text.size() - size_t(n), " (and %u more)", unsigned(more_));
    return text;
  }

 private:
  const char* error_ = nullptr;
  uint32_t session_ = 0, more_ = 0;
};

// One stage's model, per conversation. A run takes up to max_rows() positions at the conversation's position and
// advances it; its output rows stay in the stage until read_rows() or pick().
class StageModel {
 public:
  virtual ~StageModel() = default;
  virtual uint32_t row_bytes() const = 0;
  virtual uint32_t max_rows() const = 0;
  // Rows of a prompt piece while another conversation is under way, at most max_rows(): that one's next token waits for
  // the pieces before it. The answers do not depend on it.
  virtual uint32_t shared_rows() const { return max_rows(); }
  virtual bool has_embed() const = 0;
  virtual bool has_head() const = 0;
  virtual void open(uint32_t session) = 0;   // a new conversation at position 0
  // Frees its state; an unknown session is ignored. Never throws: the conversation failed or its answer has left, so
  // there is no request to fail. Returns the name of the error its last work failed with, for the caller's one line to
  // whoever runs the stage (FailedReleases), else nullptr; the state is gone either way and the next request does not meet the
  // error. Says nothing itself.
  [[nodiscard]] virtual const char* close(uint32_t session) = 0;
  // Waits for the device work started so far and throws what it failed with.
  virtual void settle() {}
  // close() for a request that can still fail: also throws what its work failed with.
  virtual void end(uint32_t session) {
    settle();
    if (const char* error = close(session)) throw std::runtime_error(std::string("a request's work: ") + error);
  }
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

// A stage that dialed before its load told the next one its row's width from the files: it must be the loaded model's.
inline void check_row_bytes(uint32_t loaded, uint32_t named) {
  if (loaded != named)
    throw std::runtime_error("a row of the loaded model is " + std::to_string(loaded) + " bytes, not the " + std::to_string(named) +
                             " its files named before the load: were they changed meanwhile?");
}

}  // namespace ragon::advisor
