// Context reuse for the advisor pair: a stage keeps the state of prompt prefixes it has computed, so a later prompt
// that starts with one of them runs only its suffix. Engine layer, host only: the device side sits behind StageModel's
// reuse_* calls (advisor/pair.hpp), so the rules are tested without a GPU (tests/pair_tests.cpp).
//
// The store is the node's prefix KV tree (core/prefix_kv.hpp) in buffer mode, keyed by the prompt's token ids: the
// per-position cache (GLM-5.3's DSA latents and indexer keys) in buffers, the recurrent state (KDA states, conv
// windows, DSA tails) at node ends. A state is the costly part (about 81 MB on stage 0, 72 MB on stage 1, against
// 62.9 MB of per-position cache per 8,192 tokens), so states are taken on a fixed grid only: every kStride tokens of
// a prefill. A grid point is a chunk boundary of every prefill (the stride is a multiple of the chunk), and the answers do
// not depend on how a prompt is cut into chunks, so a resumed prompt gives the tokens of an uncached run, bit for bit.
//
// Both stages of a pair hold one each, filled by the same rule from the same tokens; stage 0 names the grid points
// it can resume a prompt from in its OPEN, stage 1 resumes from the largest one it also holds and answers it, and
// stage 0 resumes from that one (or from 0): a box that evicted, restarted or failed to restore costs a recomputation,
// never a wrong answer or a lost one. The memory is one region of budget bytes taken when the stage loads (it never grows while serving);
// least recently used prefixes are evicted to make room.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "advisor/stage_model.hpp"
#include "core/prefix_kv.hpp"

namespace ragon::advisor {


// --reuse-mb's text as bytes: only decimal digits, at most 2^44 - 1 MiB (the bytes must fit a size_t); throws
// std::invalid_argument otherwise, so a typo is refused before the memory guard reads the plan.
size_t reuse_budget_bytes(const std::string& mib);
// A stage's memory plan with the reuse store's budget added; throws std::overflow_error if the sum does not fit.
size_t plan_with_reuse(size_t planned, size_t budget);

class PrefixReuse {
 public:
  // Tokens between two state snapshots: while the shared prefix's points are held, a resume loses at most this many
  // of its tokens (about 24 s of prefill at 345 tokens a second); an evicted point costs one stride more. Halving it
  // doubles the state bytes per cached token (81 MB per point on stage 0): at 8,192 a conversation of 41,000 tokens takes
  // 686 MiB on stage 0 and 643 MiB on stage 1, and one step of positions more (60 MiB) after another that
  // begins alike.
  static constexpr uint32_t kStride = 8192;

  // Takes `budget_bytes` of the stage's memory now (StageModel::reuse_region). `stride` must be a multiple of the
  // stage's chunk (max_rows) and of its reuse_align(); throws std::invalid_argument otherwise. `say` gets a line
  // while a conversation holds the model.
  PrefixReuse(StageModel& stage, size_t budget_bytes, uint32_t stride = kStride, Say say = [](std::string_view) {});
  ~PrefixReuse();
  PrefixReuse(const PrefixReuse&) = delete;
  PrefixReuse& operator=(const PrefixReuse&) = delete;

  uint32_t stride() const { return stride_; }
  // Stage 0's OPEN payload: the prompt's length, with drafts K = `draft` a step and the driver's `context`, the
  // stride, the points `have` (largest first) and the token ids.
  static std::string offer(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& have, uint32_t stride,
                           uint32_t draft = 0, uint64_t context = 0);
  // A new conversation: what it uses or stores from now on is spared by the evictions of later inserts until a newer
  // conversation begins.
  void begin();
  // The grid points this stage can resume `prompt` from, largest first, each below prompt.size() (the prompt's last
  // token always runs: its row gives the first pick).
  std::vector<uint32_t> have(const std::vector<uint32_t>& prompt) const;
  // Puts the state after the largest of `points` (largest first) this stage holds into `session` (just opened, at
  // position 0) and returns that point; 0 if it holds none. A restore that fails, but for host memory, also returns 0
  // and leaves the session newly opened: the cache only saves time, so its failure costs a full read (166 s for 21,928
  // tokens on the pair), never the answer. Throws std::bad_alloc when memory is
  // out, and SessionOpenError (one too) if the session cannot be opened again. A failed restore closes the session once:
  // a close that fails then is noted in `unreleased`.
  // Declare this before taking the model lock. Its line is delivered after unlock, including on a failed reopen.
  struct RestoreReport {
    PrefixReuse* store;
    std::string line{};
    ~RestoreReport() noexcept;
  };
  uint32_t resume(uint32_t session, const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& points,
                  FailedReleases* unreleased, std::string& report);
  // After a run of `session` that ended at position `end`: a grid point within the prompt is stored (its cache from
  // the last stored point on, and its state), evicting older prefixes when the budget is full. Nothing is stored, or
  // looked up, while the stage's state is not complete there (StageModel::reuse_complete). Out of memory it
  // empties the store and throws: a prefix lost costs a recomputation, a half-made entry would be read later.
  void after_run(uint32_t session, const std::vector<uint32_t>& prompt, uint64_t end);

  size_t budget() const { return tree_->budget(); }
  size_t bytes() const { return tree_->bytes(); }     // held by the store: never above budget()
  size_t region_in_use() const;                         // the region's bytes in use: never above budget()
  int nodes() const { return tree_->nodes(); }          // the tree's live runs (their token ids are host memory)
  uint64_t restores() const { return restores_; }
  uint64_t restored_tokens() const { return restored_tokens_; }

 private:
  // Restores one point; false, with the session untouched, if this stage does not hold it.
  bool restore(uint32_t session, const std::vector<uint32_t>& prompt, uint32_t at);
  StageModel& stage_;
  uint32_t stride_;
  Say say_;
  uint8_t* region_ = nullptr;
  std::unique_ptr<ArenaAlloc> arena_;
  std::unique_ptr<PrefixKvTree> tree_;
  uint32_t session_ = 0;  // the session the tree's store op copies from
  uint64_t epoch_ = 0;
  uint64_t restores_ = 0, restored_tokens_ = 0;
};

}  // namespace ragon::advisor
