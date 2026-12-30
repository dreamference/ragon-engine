// pick_room_tests: which queued job the scheduler admits, and which idle conversations it gives up for it, without a GPU.
//
// Scheduler::pick and the functions that make room in the page pool are the text of src/serve/main.cpp, which
// tests/route_text.py copies into this build. The engine is a fake that counts pages (none shared); the slots, the
// adapters' slots and the pool's policy are the real ones.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/lora.hpp"
#include "core/session_slots.hpp"
#include "serve/kv_policy.hpp"

namespace ragon::serve {

int checks = 0, failures = 0;

void expect(bool ok, const char* rule) {
  ++checks;
  if (!ok) {
    std::fprintf(stderr, "%s\n", rule);
    ++failures;
  }
}

constexpr int kPage = 64, kGrowth = 2, kForkPages = 3;

int pages_for(int tokens) { return (tokens + kPage - 1) / kPage; }

class Engine {
 public:
  struct KvSource {
    int donor = -1;
    std::vector<int> store_path;
    int cold = 0;
  };
  struct KvGone {
    std::vector<int> sessions;
    bool store = false;
    std::vector<int> store_keep;
  };
  struct Session {
    std::string key;
    int history = 0, pages = 0;
    double idle_s = 0;
  };

  Engine(int pages, std::vector<Session> sessions) : total_(pages), sessions_(std::move(sessions)) {}

  int sessions() const { return static_cast<int>(sessions_.size()); }
  int max_context() const { return 2048; }
  int draft_block() const { return 12; }
  Session& at(int s) { return sessions_.at(s); }
  const std::string& session_key(int s) const { return sessions_.at(s).key; }
  int session_history(int s) const { return sessions_.at(s).history; }
  int match_session(const std::vector<int>&, const std::string&, uint64_t) const { return -1; }
  // Every queued prompt here goes on from session 0's conversation.
  int fork_source(const std::vector<int>&, const std::string&, uint64_t, int, const std::vector<bool>& busy) const {
    return sessions_[0].history > 0 && !busy[0] ? 0 : -1;
  }
  std::vector<SlotState> slot_states() const {
    std::vector<SlotState> out;
    for (const Session& s : sessions_) out.push_back({s.history > 0, false, s.idle_s});
    return out;
  }

  bool kv_paged() const { return true; }
  int kv_pages_total() const { return total_; }
  int kv_pages_pending() const { return pending_; }
  int kv_pages_free() const {
    int held = pending_;
    for (const Session& s : sessions_) held += s.pages;
    return total_ - held;
  }
  int kv_admit_pages(size_t prompt) const { return pages_for(static_cast<int>(prompt) + kGrowth * kPage); }
  int kv_admit_need(int, const std::vector<int>& prompt, uint64_t, KvSource* src, const KvGone*, bool, int) const {
    if (src) src->cold = kv_admit_pages(prompt.size());
    return kv_admit_pages(prompt.size());
  }
  int kv_fork_admit_need(int from, int to, const std::vector<int>& prompt, uint64_t scope, const KvGone* gone) const {
    if (sessions_.at(from).history == 0) return 0;
    if (gone && std::find(gone->sessions.begin(), gone->sessions.end(), from) != gone->sessions.end())
      return kv_admit_need(to, prompt, scope, nullptr, gone, true, 0);
    return kForkPages;
  }
  int kv_grow_need(int s, int to) const { return std::max(0, pages_for(to) - sessions_.at(s).pages); }
  int kv_session_pages(int s) const { return sessions_.at(s).pages; }
  int kv_reclaimable(const std::vector<int>& idle, bool, const std::vector<int>&) const {
    int pages = 0;
    for (int s : idle) pages += sessions_.at(s).pages;
    return pages;
  }
  int kv_lru_idle(const std::vector<bool>& busy) const {
    int best = -1;
    for (int s = 0; s < sessions(); ++s)
      if (!busy[s] && sessions_[s].pages > 0 && (best < 0 || sessions_[s].idle_s > sessions_[best].idle_s)) best = s;
    return best;
  }
  bool kv_store_evict(const std::vector<int>&) { return false; }
  void kv_evict(int s) {
    pending_ += sessions_.at(s).pages;
    sessions_[s] = Session{};
  }
  void kv_retire(bool) { pending_ = 0; }

 private:
  int total_, pending_ = 0;
  std::vector<Session> sessions_;
};

struct Job {
  std::chrono::steady_clock::time_point received = std::chrono::steady_clock::now();
  struct {
    std::string session_key;
    uint64_t share_scope = 0;
    int drafter = 0, max_tokens = 480;
  } req;
  std::vector<int> prompt;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
  int session = -1;
  bool fresh = false, fork = false;
  std::shared_ptr<const LoraAdapter> lora;
  int lora_slot = -1;
  bool lora_upload = false;
  int fork_from = -1;
};

struct Stray {
  int held() const { return 0; }
};

struct Running {
  Job job;
  bool prefilling = false;
  int limit = 0, produced = 0;
  std::optional<Stray> stray;
};

struct Context {
  Engine* engine;
  LoraSlots* lora_slots;
  struct {
    std::mutex mu;
    double queued = 0, session_protect_lifts = 0, kv_evictions = 0;
  } metrics;
};

class Scheduler {
 public:
  Scheduler(Engine& engine, LoraSlots& slots) : ctx_{&engine, &slots, {}} {}

  using KvNeed = std::function<int(const Engine::KvGone*, bool)>;
#include "pick.hpp"

  Context ctx_;
  double protect_seconds_ = 0;
  bool fork_admission_ = true, kv_wait_ = false;
  std::deque<Job> queue_;
  std::vector<std::unique_ptr<Running>> running_;
};

std::shared_ptr<const LoraAdapter> adapter(uint64_t id) {
  auto a = std::make_shared<LoraAdapter>();
  a->id = id;
  return a;
}

// 32 pages: an idle parent holds 12 in session 0, a runner of `prompt` tokens and 480 to write its first pages in
// session 1, and a child of the parent waits for session 2. The child needs 3 pages as a fork and 12 from the start.
struct Pool {
  Engine engine;
  LoraSlots slots{1};
  Scheduler s;

  explicit Pool(int prompt)
      : engine(32, {{"parent", 637, 12, 9}, {"runner", prompt, pages_for(prompt + kGrowth * kPage), 0}, {}}), s(engine, slots) {
    auto r = std::make_unique<Running>();
    r->job.prompt.assign(prompt, 1);
    r->job.session = 1;
    r->limit = 480;
    s.running_.push_back(std::move(r));
    Job child;
    child.prompt.assign(638, 1);
    child.req.session_key = "child";
    s.queue_.push_back(std::move(child));
  }
  // The runner wrote its whole answer: its conversation is idle, its adapter's slot given back.
  void finish() {
    engine.at(1).pages = pages_for(static_cast<int>(s.running_[0]->job.prompt.size()) + 480);
    if (s.running_[0]->job.lora) slots.release(s.running_[0]->job.lora_slot);
    s.running_.clear();
  }
  bool parent_stays() const { return engine.session_history(0) == 637 && engine.kv_session_pages(0) == 12; }
};

void a_fork_waits_for_its_adapter() {
  Pool p(765);  // 14 pages, 6 still to come, 6 free: with the parent gone a start from nothing would fit exactly
  bool upload = false;
  const auto a = adapter(1), b = adapter(2);
  p.slots.release(p.slots.acquire(a->id, &upload));  // the parent ran on a
  Running& runner = *p.s.running_[0];
  runner.job.lora = b;
  runner.job.lora_slot = p.slots.acquire(b->id, &upload);
  p.s.queue_[0].lora = a;
  expect(p.engine.kv_pages_free() == 6 && p.s.run_reserve() == 6, "adapter: the pool is laid out as described");

  Job out;
  expect(!p.s.pick(out) && p.s.queue_.size() == 1, "a job whose adapter has no slot stays queued");
  expect(p.parent_stays() && p.s.ctx_.metrics.kv_evictions == 0, "its idle parent stays while it waits for the slot");
  expect(p.slots.id(0) == b->id && p.slots.refs(0) == 1, "asking for a slot changes none");
  expect(!p.s.kv_wait_, "it does not wait for pages, so it holds up no job behind it");

  p.finish();
  expect(p.s.pick(out) && out.fork_from == 0 && out.session == 2, "with the slot free the child forks its parent");
  expect(p.parent_stays(), "the parent stays when the child forks");
  expect(out.lora_slot == 0 && out.lora_upload && p.slots.id(0) == a->id && p.slots.refs(0) == 1,
         "the job picked takes the slot, once");
}

void a_fork_leaves_the_running_reserve() {
  Pool p(828);  // 15 pages, 6 still to come, 5 free
  expect(p.engine.kv_pages_free() == 5 && p.s.run_reserve() == 6, "reserve: the pool is laid out as described");
  Job out;
  expect(!p.s.pick(out) && p.s.kv_wait_, "a fork waits while its pages would come out of the running reserve");
  expect(p.parent_stays(), "its parent stays: not even a start from nothing would fit");
  p.engine.at(0) = {};  // the pool gave the parent up for the runner's last page
  p.finish();
  expect(p.s.pick(out) && out.fork_from == -1, "after the runner the child is admitted");
}

void a_fork_that_fits_goes_ahead() {
  Pool p(300);  // 7 pages, 6 still to come, 13 free
  Job out;
  expect(p.s.pick(out) && out.fork_from == 0 && out.lora_slot == -1, "a fork that leaves the reserve enters at once");
  expect(p.parent_stays() && p.s.ctx_.metrics.kv_evictions == 0, "and nothing is evicted for it");
}

}  // namespace ragon::serve

int main() {
  ragon::serve::a_fork_waits_for_its_adapter();
  ragon::serve::a_fork_leaves_the_running_reserve();
  ragon::serve::a_fork_that_fits_goes_ahead();
  std::printf("pick_room: %d passed, %d failed\n", ragon::serve::checks - ragon::serve::failures, ragon::serve::failures);
  return ragon::serve::failures != 0;
}
