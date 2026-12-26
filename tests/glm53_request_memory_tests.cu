// One device call without memory ends one request. A whole answer with three drafts a round, on one stage with the
// embedding, a layer, the head and the draft layer (tests/glm53/synth_ckpt.py --mtp --small), is made once for each of
// its device calls, from the conversation's reset to the wait for its last work: that call finds no memory, the
// answer ends with oom, the conversation's close finds no error of it, and the same request at once again gives the
// answer of the run without a failure, tokens, gaps and digests. In both weight forms, with room in the context and
// with an answer that fills it: no draft is read there, so nothing but the request's end waits for its last kernels.
// A close that fails on the receiving stage of a pair comes after the answer has left: the answer stays right, the
// stage says one line, and the next two requests are exact. Each device call of a close fails once, while the log is
// a full pipe: the two requests come before its reader goes on, the line after.
// Usage: CKPT_DIR
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "advisor/glm53_stage.hpp"
#include "advisor/pair.hpp"
#include "device_faults.hpp"
#include "link/link.hpp"
#include "log_pipe.hpp"

using namespace ragon::advisor;

namespace {

bool same(const Answer& a, const Answer& b) {
  bool ok = a.end == b.end && a.tokens == b.tokens && a.steps == b.steps && a.drafted == b.drafted &&
            a.accepted == b.accepted && a.picks.size() == b.picks.size();
  for (size_t i = 0; ok && i < a.picks.size(); ++i)
    ok = a.picks[i].token == b.picks[i].token && a.picks[i].digest == b.picks[i].digest &&
         std::memcmp(&a.picks[i].gap, &b.picks[i].gap, 4) == 0;
  return ok;
}

// Stage 0 without a model: a row carries its token. With it the receiving stage below, which has every layer of the
// checkpoint, gives the answer of one process.
class TokenRows final : public StageModel {
 public:
  TokenRows(const Glm53StageModel& next, uint64_t context) : next_(next), context_(context) {}
  uint32_t row_bytes() const override { return next_.row_bytes(); }
  uint32_t max_rows() const override { return next_.max_rows(); }
  bool has_embed() const override { return true; }
  bool has_head() const override { return false; }
  void open(uint32_t id) override { at_[id] = 0; }
  const char* close(uint32_t id) override {
    at_.erase(id);
    return nullptr;
  }
  bool knows(uint32_t id) const override { return at_.count(id) != 0; }
  uint64_t position(uint32_t id) const override { return at_.at(id); }
  uint64_t max_context() const override { return context_; }
  uint32_t vocab() const override { return next_.vocab(); }
  void run_tokens(uint32_t id, const uint32_t* tokens, uint32_t n) override {
    last_.assign(tokens, tokens + n);
    at_.at(id) += n;
  }
  void read_rows(uint8_t* rows) override {
    std::memset(rows, 0, last_.size() * row_bytes());
    for (size_t i = 0; i < last_.size(); ++i) std::memcpy(rows + i * row_bytes(), &last_[i], 4);
  }
  void rewind(uint32_t id, uint64_t pos) override { at_.at(id) = pos; }
  void run_rows(uint32_t, const uint8_t*, uint32_t) override { throw std::logic_error("stage 0 takes tokens"); }
  std::vector<Pick> picks(uint32_t) override { throw std::logic_error("stage 0 has no head"); }
  void draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) override { throw std::logic_error("no drafts"); }

 private:
  const Glm53StageModel& next_;
  uint64_t context_;
  std::map<uint32_t, uint64_t> at_;
  std::vector<uint32_t> last_;
};

// Whether a failed call's error still waits for the next check of launches. Only looks.
bool error_left() {
#ifdef RAGON_FAIL_DEVICE_CALLS
  return g_pending || cudaPeekAtLastError() != cudaSuccess;
#else
  return false;
#endif
}

// The one stage: the shipped one, which counts the closes that find an error left behind. A close may take that error
// itself, so the next request's right answer does not show it.
class Stage final : public Glm53StageModel {
 public:
  using Glm53StageModel::Glm53StageModel;
  const char* close(uint32_t id) override {
    if (error_left()) ++left;
    return Glm53StageModel::close(id);
  }
  int left = 0;
};

// The receiving stage: the shipped one, whose close fails at the device call `fail_at` names.
class Receiver final : public Glm53StageModel {
 public:
  using Glm53StageModel::Glm53StageModel;
  bool has_embed() const override { return false; }
  void run_rows(uint32_t id, const uint8_t* rows, uint32_t n) override {
    std::vector<uint32_t> tokens(n);
    for (uint32_t i = 0; i < n; ++i) std::memcpy(&tokens[i], rows + size_t(i) * row_bytes(), 4);
    run_tokens(id, tokens.data(), n);
  }
  const char* close(uint32_t id) override {
    const bool open = knows(id);
    int calls = -1;
    if (open) {
      const std::lock_guard<std::mutex> lock(mu);
      calls = std::exchange(fail_at, -1);
    }
    const char* error;  // `mu` is free meanwhile: a close that does not return is a failure, not a wait without end
    if (calls >= 0) {
      const Failing f(calls);
      error = Glm53StageModel::close(id);
    } else {
      error = Glm53StageModel::close(id);
    }
    if (!open) return error;
    const std::lock_guard<std::mutex> lock(mu);
    if (error_left()) ++pending;
    last = id, ++closed;
    cv.notify_all();
    return error;
  }
  std::mutex mu;
  std::condition_variable cv;
  int fail_at = -1, closed = 0, pending = 0;
  uint32_t last = 0;
};

ragon::link::LinkConfig config(uint32_t stage, uint16_t port, uint32_t row_bytes) {
  ragon::link::Ed25519Key own{}, peer{};
  own[0] = uint8_t(stage), peer[0] = uint8_t(1 - stage);
  ragon::link::LinkConfig c;
  c.listen = stage == 1, c.host = "127.0.0.1", c.port = port;
  c.key = ragon::link::key_from_seed(own), c.pinned = {ragon::link::key_from_seed(peer).pub};
  c.me.build = "test", c.me.manifest = "test", c.me.row_bytes = row_bytes, c.me.stage = stage;
  c.dead_after = ragon::link::Ms(30000);
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int failures = 0;
  const auto fail = [&](const std::string& what) { ++failures, std::printf("FAIL: %s\n", what.c_str()); };
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8})
  for (const bool full : {false, true}) {
    const std::string name = std::string(ragon::glm53_weight_format_name(form)) + (full ? ", context filled" : "");
    Stage st(argv[1], 0, 0, 4, full ? 8 : 4096, form, -1, std::vector<std::string>{}, 3);
    Driver driver(st, nullptr);
    GenerateConfig g;
    g.max_new = full ? 1 : 6, g.draft = 3;
    // Two chunks; seven tokens leave no room for a draft in a context of eight.
    const std::vector<uint32_t> prompt = full ? std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7}
                                              : std::vector<uint32_t>{5, 17, 200, 311, 42};
    const Answer want = driver.generate(prompt, g);
    if (want.end == Answer::End::kFailed) {
      fail(name + ": the run without a failure: " + want.why);
      continue;
    }
    int open_waits = g_failed_waits;  // the waits of an open: it fails at each of its device calls
    for (int i = 0, before = -1; before != g_failed; ++i) {
      before = g_failed;
      int calls = i;
      const Failing f(calls);
      try {
        st.open(1u << 30);
      } catch (const std::bad_alloc&) {
      }
      g_calls = -1;
      if (st.knows(1u << 30) != (before == g_failed)) fail(name + ": an open that failed stays open");
      (void)st.close(1u << 30);
    }
    open_waits = g_failed_waits - open_waits;
    const int launches = g_failed_launches, memsets = g_failed_memsets, checks = g_failed_checks,
              waits = g_failed_waits;
    int n = 0;
    for (;; ++n) {
      const int before = g_failed;
      Answer a;
      {
        int calls = n;
        const Failing f(calls);
        a = driver.generate(prompt, g);
      }
      if (g_failed == before) {
        if (!same(a, want)) fail(name + ": another answer without a failure");
        break;
      }
      const std::string call = name + ", device call " + std::to_string(n);
      if (a.end != Answer::End::kFailed || a.code != ragon::link::Code::kOom)
        fail(call + ": " + ragon::link::code_name(a.code) + " (" + a.why + "), want oom");
      if (std::exchange(st.left, 0) || error_left()) fail(call + ": the failed call left its error behind");
      const Answer next = driver.generate(prompt, g);
      if (!same(next, want)) fail(call + ": the next request: " + (next.why.empty() ? "another answer" : next.why));
    }
    const int l = g_failed_launches - launches, m = g_failed_memsets - memsets, c = g_failed_checks - checks,
              w = g_failed_waits - waits;
#ifdef RAGON_FAIL_DEVICE_CALLS
    // One wait a request, not one a round; the head's second is before an answer without a draft. The others are the
    // open's.
    if (w - open_waits != (full ? 2 : 1))
      fail(name + ": " + std::to_string(w - open_waits) + " waits for the request's work");
    if (n < (full ? 40 : 100) || l < (full ? 20 : 50) || !m || !c || n <= l + m + c + w)
      fail(name + ": too few device calls to fail");
#endif
    std::printf("%s: %zu tokens in %u rounds, out of memory at each of %d device calls (%d launches, %d resets, %d checks, "
                "%d waits)\n", name.c_str(), want.tokens.size(), want.steps, n, l, m, c, w);
    // A close hands its failure back and leaves nothing of it.
    st.open(1u << 30);
    {
      const int before = g_failed;
      int calls = 0;
      const Failing f(calls);
      const char* error = st.close(1u << 30);
      if (bool(error) != (g_failed > before)) fail(name + ", a failed close: " + (error ? error : "no error"));
    }
    const Answer next = driver.generate(prompt, g);
    if (!same(next, want))
      fail(name + ", a failed close: the next request: " + (next.why.empty() ? "another answer" : next.why));
#ifdef RAGON_FAIL_DEVICE_CALLS
    Receiver last(argv[1], 0, 0, 4, full ? 8 : 4096, form, 1, std::vector<std::string>{}, 3);
    TokenRows first(last, full ? 8 : 4096);
    ragon::link::Link listen(config(1, 0, last.row_bytes()));
    LogPipe log;  // before the server: its end says a line too
    auto server = std::make_unique<StageServer>(last, listen, StageServer::kMaxSessions, nullptr, nullptr,
                                                [&log](const std::string& line) { log.say(line); });
    std::thread serving([&] { server->run(); });
    int lost = 0;
    {
      ragon::link::Link dial(config(0, listen.port(), last.row_bytes()));
      Driver pair(first, &dial);
      GenerateConfig paired = g;
      paired.chunk_deadline = paired.decode_deadline = ragon::link::Ms(20000);
      if (!dial.wait_up(ragon::link::Ms(8000))) fail(name + ": the pair's link does not come up");
      // One answer with its conversation closed on both stages.
      const auto request = [&](int fail_at) {
        std::unique_lock<std::mutex> lock(last.mu);
        const int before = last.closed;
        last.fail_at = fail_at;
        lock.unlock();
        const Answer a = pair.generate(prompt, paired);
        lock.lock();
        if (!last.cv.wait_for(lock, std::chrono::seconds(10), [&] { return last.closed > before; }))
          fail(name + ": the receiving stage does not close");
        return a;
      };
      if (const Answer a = request(-1); !same(a, want))
        fail(name + ", the pair without a failure: " + (a.why.empty() ? "another answer" : a.why));
      for (;; ++lost) {
        const int before = g_failed;
        log.pause();
        const Answer a = request(lost);
        if (g_failed == before) break;  // a close has no such call
        const std::string call = name + ", the receiving stage's close, device call " + std::to_string(lost);
        const std::string line = "glm53 stage 1: conversation " + std::to_string(last.last) +
                                 ": its last work failed (cudaErrorMemoryAllocation)";
        if (!same(a, want)) fail(call + ": " + (a.why.empty() ? "another answer" : a.why));
        for (int i = 1; i <= 2; ++i) {
          if (const Answer after = request(-1); !same(after, want))
            fail(call + ": request " + std::to_string(i) + " after it: " +
                 (after.why.empty() ? "another answer" : after.why));
        }
        if (const std::string text = log.line(); text != line) fail(call + ": the log says \"" + text + "\"");
      }
      if (last.pending) fail(name + ": " + std::to_string(last.pending) + " closes left an error behind");
      if (lost != 2) fail(name + ": a close has its wait and its check, not " + std::to_string(lost) + " device calls");
    }
    server->stop();
    serving.join();
    server.reset();
    if (const std::string text = log.rest(); !text.empty()) fail(name + ": the log says more: \"" + text + "\"");
    std::printf("%s: %d closes failed on the receiving stage\n", name.c_str(), lost);
#endif
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
