#include "advisor/reuse.hpp"

#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "advisor/pair.hpp"

namespace ragon::advisor {
namespace {

std::vector<int> ids_of(const std::vector<uint32_t>& prompt, size_t n) {
  return std::vector<int>(prompt.begin(), prompt.begin() + std::min(n, prompt.size()));
}

}  // namespace

size_t reuse_budget_bytes(const std::string& mib) {
  constexpr size_t kMax = std::numeric_limits<size_t>::max() >> 20;
  if (mib.empty()) throw std::invalid_argument("--reuse-mb needs a number of MiB");
  size_t n = 0;
  for (char c : mib) {
    if (c < '0' || c > '9') throw std::invalid_argument("--reuse-mb " + mib + ": only decimal digits");
    if (n > (kMax - size_t(c - '0')) / 10) throw std::invalid_argument("--reuse-mb " + mib + ": too large");
    n = n * 10 + size_t(c - '0');
  }
  return n << 20;
}

size_t plan_with_reuse(size_t planned, size_t budget) {
  if (budget > std::numeric_limits<size_t>::max() - planned) {
    throw std::overflow_error("the memory plan plus the reuse budget does not fit in a size_t");
  }
  return planned + budget;
}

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

std::string PrefixReuse::offer(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& have) const {
  return nlohmann::json{{"prompt_tokens", prompt.size()},
                        {"reuse", {{"stride", stride_}, {"have", have}, {"tokens", prompt}}}}
      .dump();
}

std::string PrefixReuse::check_offer(const std::vector<uint8_t>& payload, uint64_t step, std::vector<uint32_t>* tokens,
                                     std::vector<uint32_t>* have) const {
  using nlohmann::json;
  // Every number is checked by its JSON type and range before it is converted: the library's conversions would turn
  // 8.5 into 8, -1 into 2^32 - 1 and 2^32 + 8 into 8, each a valid-looking stride, id or point.
  const auto u64 = [](const json& v, uint64_t* out) {
    if (!v.is_number_unsigned()) return false;
    *out = v.get<uint64_t>();
    return true;
  };
  const auto u32s = [&](const json& v, size_t most, std::vector<uint32_t>* out) {
    if (!v.is_array() || v.size() > most) return false;
    out->clear();
    out->reserve(v.size());
    for (const json& x : v) {
      uint64_t u = 0;
      if (!u64(x, &u) || u > std::numeric_limits<uint32_t>::max()) return false;
      out->push_back(uint32_t(u));
    }
    return true;
  };
  const json j = json::parse(payload.begin(), payload.end(), nullptr, false);
  if (!j.is_object() || j.size() != 2 || !j.contains("prompt_tokens") || !j.contains("reuse") ||
      !j["reuse"].is_object()) {
    return "a RESUME OPEN whose JSON is not exactly {prompt_tokens, reuse}";
  }
  const json& r = j["reuse"];
  if (r.size() != 3 || !r.contains("stride") || !r.contains("have") || !r.contains("tokens")) {
    return "a RESUME OPEN whose reuse is not exactly {stride, have, tokens}";
  }
  uint64_t n = 0, stride = 0;
  if (!u64(j["prompt_tokens"], &n) || n == 0) return "prompt_tokens " + j["prompt_tokens"].dump() + ": not a count";
  if (n > stage_.max_context()) {
    return "a prompt of " + std::to_string(n) + " tokens, above the context of " + std::to_string(stage_.max_context());
  }
  if (!u64(r["stride"], &stride) || stride != stride_) {
    return "reuse stride " + r["stride"].dump() + " against this stage's " + std::to_string(stride_);
  }
  // n is at most the context here, so the arrays are bounded before they are copied: n ids, one point per grid step.
  if (!u32s(r["tokens"], n, tokens) || tokens->size() != n) {
    return "reuse.tokens: not " + std::to_string(n) + " ids of 32 bits";
  }
  if (!u32s(r["have"], n / stride_, have)) return "reuse.have: not at most " + std::to_string(n / stride_) + " points";
  for (size_t i = 0; i < have->size(); ++i) {
    const uint32_t p = (*have)[i];
    if (p == 0 || p % stride_ != 0 || p >= n || (i > 0 && p >= (*have)[i - 1])) {
      return "reuse point " + std::to_string(p) + ": not a grid point below " + std::to_string(n) + ", largest first";
    }
  }
  if (step != (have->empty() ? 0 : (*have)[0])) {
    return "OPEN step " + std::to_string(step) + " is not the largest point named";
  }
  return "";
}

uint32_t PrefixReuse::resume(uint32_t session, const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& points) {
  for (uint32_t at : points) {
    try {
      if (restore(session, prompt, at)) return at;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "context reuse: restoring %u positions failed (%s): the prompt is read from its start\n", at,
                   e.what());
      // The session may hold a part of the copy at position 0: only a new one is empty.
      stage_.close(session);
      stage_.open(session);
      return 0;
    }
  }
  return 0;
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
    // The node holds the state only once its copy succeeded: a failed copy is never offered, and on a stage with no
    // per-position bytes the tree also removes the new run it would have closed (an empty leaf no eviction reaches).
    tree_->add_state(node, epoch_, [&](void* p) { stage_.reuse_store_state(session, p); });
  }
}

}  // namespace ragon::advisor
