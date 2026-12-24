// One device call without memory ends one request. A whole answer with three drafts a round, on one stage with the
// embedding, a layer, the head and the draft layer (tests/glm53/synth_ckpt.py --mtp --small), is made once for each of
// its device calls after the conversation opened, up to the release of its memory: that call finds no memory, the
// answer ends with oom, and the same request at once again gives the answer of the run without a failure, tokens, gaps
// and digests. In both weight forms, with room in the context and with an answer that fills it: no draft is read there, so
// nothing but the request's end waits for its last kernels.
// A release that fails on the receiving stage of a pair comes after the answer has left: the answer stays right, the
// stage writes one line, and the next two requests are exact. Each release of a conversation fails once.
// Usage: CKPT_DIR
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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
  void close(uint32_t id) override { at_.erase(id); }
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

// The receiving stage: the shipped one, whose release fails at the device call `fail_at` names.
class Receiver final : public Glm53StageModel {
 public:
  using Glm53StageModel::Glm53StageModel;
  bool has_embed() const override { return false; }
  void run_rows(uint32_t id, const uint8_t* rows, uint32_t n) override {
    std::vector<uint32_t> tokens(n);
    for (uint32_t i = 0; i < n; ++i) std::memcpy(&tokens[i], rows + size_t(i) * row_bytes(), 4);
    run_tokens(id, tokens.data(), n);
  }
  void close(uint32_t id) override {
    const bool open = knows(id);
    const std::lock_guard<std::mutex> lock(mu);
    if (open && fail_at >= 0) {
      int calls = std::exchange(fail_at, -1);
      const Failing f(calls);
      Glm53StageModel::close(id);
    } else {
      Glm53StageModel::close(id);
    }
    if (!open) return;
#ifdef RAGON_FAIL_DEVICE_CALLS
    if (g_pending || cudaPeekAtLastError() != cudaSuccess) ++pending;  // both only look
#endif
    last = id, ++closed;
    cv.notify_all();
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

// What the process writes to stderr while this lives.
class Stderr {
 public:
  Stderr() : file_(std::tmpfile()), old_(dup(2)) {
    if (!file_ || old_ < 0 || dup2(fileno(file_), 2) < 0) std::abort();
  }
  ~Stderr() { dup2(old_, 2), ::close(old_), std::fclose(file_); }
  std::string text() {
    std::string s;
    char b[512];
    std::rewind(file_);
    for (size_t n; (n = std::fread(b, 1, sizeof b, file_)) > 0;) s.append(b, n);
    return s;
  }

 private:
  std::FILE* file_;
  int old_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int failures = 0;
  const auto fail = [&](const std::string& what) { ++failures, std::printf("FAIL: %s\n", what.c_str()); };
  for (const auto form : {ragon::Glm53WeightFormat::kBf16, ragon::Glm53WeightFormat::kW8})
  for (const bool full : {false, true}) {
    const std::string name = std::string(ragon::glm53_weight_format_name(form)) + (full ? ", context filled" : "");
    Glm53StageModel st(argv[1], 0, 0, 4, full ? 8 : 4096, form, -1, {}, 3);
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
    const int launches = g_failed_launches, memsets = g_failed_memsets, checks = g_failed_checks,
              waits = g_failed_waits, frees = g_failed_frees;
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
      const Answer next = driver.generate(prompt, g);
      if (!same(next, want)) fail(call + ": the next request: " + (next.why.empty() ? "another answer" : next.why));
    }
    const int l = g_failed_launches - launches, m = g_failed_memsets - memsets, c = g_failed_checks - checks,
              w = g_failed_waits - waits, r = g_failed_frees - frees;
#ifdef RAGON_FAIL_DEVICE_CALLS
    // One wait a request, not one a round; the head's second is before an answer without a draft. The others are the
    // open's: one for the fill of each block that the end releases.
    if (w - r != (full ? 2 : 1)) fail(name + ": " + std::to_string(w - r) + " waits for the request's work");
    if (n < (full ? 40 : 100) || l < (full ? 20 : 50) || !m || !c || r < 5 || n <= l + m + c + w + r)
      fail(name + ": too few device calls to fail");
#endif
    std::printf("%s: %zu tokens in %u rounds, out of memory at each of %d device calls (%d launches, %d resets, %d checks, "
                "%d waits, %d releases)\n", name.c_str(), want.tokens.size(), want.steps, n, l, m, c, w, r);
    // A close that nobody waits for keeps its failure to itself.
    st.open(1u << 30);
    {
      int calls = 0;
      const Failing f(calls);
      st.close(1u << 30);
    }
    const Answer next = driver.generate(prompt, g);
    if (!same(next, want))
      fail(name + ", a failed close: the next request: " + (next.why.empty() ? "another answer" : next.why));
#ifdef RAGON_FAIL_DEVICE_CALLS
    Receiver last(argv[1], 0, 0, 4, full ? 8 : 4096, form, 1, std::vector<std::string>{}, 3);
    TokenRows first(last, full ? 8 : 4096);
    ragon::link::Link listen(config(1, 0, last.row_bytes()));
    StageServer server(last, listen);
    std::thread serving([&] { server.run(); });
    int lost = 0;
    {
      ragon::link::Link dial(config(0, listen.port(), last.row_bytes()));
      Driver pair(first, &dial);
      if (!dial.wait_up(ragon::link::Ms(8000))) fail(name + ": the pair's link does not come up");
      // One answer with its conversation closed on both stages; `text` is what the log says meanwhile.
      const auto request = [&](int fail_at, std::string* text) {
        Stderr log;
        std::unique_lock<std::mutex> lock(last.mu);
        const int before = last.closed;
        last.fail_at = fail_at;
        lock.unlock();
        const Answer a = pair.generate(prompt, g);
        lock.lock();
        if (!last.cv.wait_for(lock, std::chrono::seconds(10), [&] { return last.closed > before; }))
          fail(name + ": the receiving stage does not close");
        *text = log.text();
        return a;
      };
      std::string text;
      if (const Answer a = request(-1, &text); !same(a, want) || !text.empty())
        fail(name + ", the pair without a failure: " + (a.why.empty() ? "another answer" : a.why) + ", log: " + text);
      for (;; ++lost) {
        const int before = g_failed_frees;
        const Answer a = request(lost, &text);
        if (g_failed_frees == before) break;  // a release has no such call
        const std::string call = name + ", the receiving stage's release " + std::to_string(lost);
        const std::string line = "glm53 stage 1: conversation " + std::to_string(last.last) +
                                 ": release failed (cudaErrorMemoryAllocation): its memory may not be back\n";
        if (!same(a, want)) fail(call + ": " + (a.why.empty() ? "another answer" : a.why));
        if (text != line) fail(call + ": the log says \"" + text + "\"");
        for (int i = 1; i <= 2; ++i) {
          const Answer after = request(-1, &text);
          if (!same(after, want) || !text.empty())
            fail(call + ": request " + std::to_string(i) + " after it: " + (after.why.empty() ? "" : after.why) + text);
        }
      }
      if (last.pending) fail(name + ": " + std::to_string(last.pending) + " closes left an error behind");
      if (lost < 5) fail(name + ": too few releases to fail");
    }
    server.stop();
    serving.join();
    std::printf("%s: %d releases failed on the receiving stage\n", name.c_str(), lost);
#endif
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
