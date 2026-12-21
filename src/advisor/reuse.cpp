#include "advisor/reuse.hpp"

#include <stdexcept>
#include <string>

#include "advisor/pair.hpp"

namespace ragon::advisor {
namespace {

std::vector<int> ids_of(const std::vector<uint32_t>& prompt, size_t n) {
  return std::vector<int>(prompt.begin(), prompt.begin() + std::min(n, prompt.size()));
}

}  // namespace

PrefixReuse::PrefixReuse(StageModel& stage, size_t budget_bytes, uint32_t stride) : stage_(stage), stride_(stride) {
  const uint32_t align = stage.reuse_align();
  if (stride == 0 || stride % stage.max_rows() != 0 || stride % align != 0) {
    throw std::invalid_argument("reuse stride " + std::to_string(stride) + " is not a multiple of the chunk (" +
                                std::to_string(stage.max_rows()) + ") and of " + std::to_string(align));
  }
  if (stage.reuse_state_bytes() == 0 && stage.reuse_kv_bytes() == 0) {
    throw std::invalid_argument("this stage keeps no state to reuse");
  }
  if (budget_bytes < stage.reuse_state_bytes()) {
    throw std::invalid_argument("a reuse budget of " + std::to_string(budget_bytes >> 20) +
                                " MiB holds no state of " + std::to_string(stage.reuse_state_bytes() >> 20) + " MiB");
  }
  // 256: the device copies' natural alignment; every allocation is rounded up to it.
  constexpr size_t kAlign = 256;
  region_ = static_cast<uint8_t*>(stage.reuse_region(budget_bytes));
  arena_ = std::make_unique<ArenaAlloc>(budget_bytes, kAlign);
  PrefixKvTree::Ops ops;
  ops.alloc = [this](size_t bytes) -> void* {
    size_t off = 0;
    return arena_->alloc(bytes, &off) ? region_ + off : nullptr;
  };
  ops.release = [this](void* p) { arena_->release(size_t(static_cast<uint8_t*>(p) - region_)); };
  ops.store = [this](void* buf, int buf_start, int buf_len, int from, int to) {
    stage_.reuse_store_kv(session_, buf, buf_start, buf_len, from, to);
  };
  tree_ = std::make_unique<PrefixKvTree>(budget_bytes, stage.reuse_kv_bytes(), stage.reuse_state_bytes(), ops);
}

PrefixReuse::~PrefixReuse() {
  tree_.reset();  // gives every buffer back to the arena before the region goes with the stage
}

size_t PrefixReuse::region_in_use() const { return arena_->in_use(); }

void PrefixReuse::begin() { ++epoch_; }

std::vector<uint32_t> PrefixReuse::have(const std::vector<uint32_t>& prompt) const {
  std::vector<uint32_t> out;
  if (prompt.size() < 2) return out;
  const PrefixKvTree::Match m = tree_->match(ids_of(prompt, prompt.size()));
  int limit = std::min<int>(m.len, int(prompt.size()) - 1);
  while (limit > 0) {
    const void* state = nullptr;
    const int at = tree_->best_state(m, limit, &state);
    if (at <= 0) break;
    if (uint32_t(at) % stride_ == 0) out.push_back(uint32_t(at));
    limit = at - 1;
  }
  return out;
}

bool PrefixReuse::restore(uint32_t session, const std::vector<uint32_t>& prompt, uint32_t at) {
  if (at == 0 || at % stride_ != 0 || at >= prompt.size()) return false;
  const PrefixKvTree::Match m = tree_->match(ids_of(prompt, at));
  if (m.len < int(at)) return false;
  const void* state = nullptr;
  if (tree_->best_state(m, int(at), &state) != int(at) || !state) return false;
  stage_.reuse_restore(session, tree_->segments(m, int(at)), int(at), state);
  tree_->touch(m, epoch_);
  ++restores_;
  restored_tokens_ += at;
  return true;
}

void PrefixReuse::after_run(uint32_t session, const std::vector<uint32_t>& prompt, uint64_t end) {
  if (end == 0 || end % stride_ != 0 || end > prompt.size()) return;
  session_ = session;
  const int e = int(end);
  for (const auto& [node, at] : tree_->insert(ids_of(prompt, end), e, {e}, epoch_)) {
    if (at != e) continue;
    if (void* p = tree_->add_state(node, epoch_)) stage_.reuse_store_state(session, p);
  }
}

}  // namespace ragon::advisor
