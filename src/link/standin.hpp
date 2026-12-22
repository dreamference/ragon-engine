// A stand-in for the model's stages (docs/stage-link.md): integer arithmetic in float rows instead of layers, so the
// link can be tested and measured without weights or a GPU. Like a model it keeps state per position (a KV cache's
// role): every row depends on the rows before it, so a stage that forgot to drop rejected drafts, lost a row or got
// rows in the wrong order produces different tokens, and the tests compare against one process computing alone.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "link/link.hpp"

namespace ragon::link::standin {

using Us = std::chrono::microseconds;

struct Model {
  uint32_t row_bytes = 32768;  // a row is row_bytes / 4 floats
  uint32_t stages = 2;
  uint32_t vocab = 50;         // small, so a conversation repeats itself and drafts get accepted

  void embed(uint32_t token, float* row) const;
  uint32_t sample(const float* row) const;
  size_t floats() const { return row_bytes / 4; }
};

// One stage's per-position state of one conversation: prefix[p] sums the checksums of rows before position p.
struct History {
  std::vector<uint64_t> prefix{0};
  uint64_t base = 0;  // positions before a resumed prefix have zero checksum
  uint64_t end() const { return base + (prefix.size() - 1); }
  void rewind(uint64_t pos) {
    if (pos > end()) throw std::logic_error("rewind past history");
    if (pos < base) base = pos;
    prefix.resize(size_t(pos - base) + 1);
  }
};

// Stage `stage` adds (stage + 1 + its history's sum mod 13) to every element of rows at [pos, pos + n). The stage's
// history must end at `pos` (rewind it first).
void apply_stage(const Model& m, uint32_t stage, History& h, uint64_t pos, float* rows, uint32_t n);

// The tokens one process computes alone (all stages in order, no drafts): what every link run must reproduce.
std::vector<uint32_t> reference(const Model& m, const std::vector<uint32_t>& prompt, uint32_t max_new);

// Stages 1..N-1. Takes messages from `in`, runs its stage and forwards to `out`; the last stage answers stage 0
// (on `in` when N = 2, on `out`, which dials stage 0, when N > 2). One thread: a stage is one GPU.
class StageNode {
 public:
  StageNode(const Model& m, uint32_t stage, Link& in, Link* out, Us compute_per_row);
  ~StageNode();
  void stop();
  uint64_t rows_done() const { return rows_done_; }

 private:
  struct Session {
    History hist;
    uint32_t in_epoch = 0;
    uint32_t out_epoch = 0;
    uint32_t out_id = 0;
    uint64_t earliest = 0;  // inclusive lower bound for the next chunk
  };
  void loop();
  void drain_out();
  Code forward(const Session& s, Header h, std::vector<uint8_t> payload);

  Model m_;
  uint32_t stage_;
  Link& in_;
  Link* out_;
  Us compute_;
  bool last_;
  std::map<uint32_t, Session> sessions_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> rows_done_{0};
  std::thread thread_;
};

struct FrontConfig {
  uint32_t chunk_rows = 1024;  // prefill chunk (32 MiB of GLM-5.3-Flash rows)
  uint32_t draft = 1;          // rows per decode step: 1 = no drafting, 4 = one row and three drafts
  Ms decode_deadline{5000};
  Ms chunk_deadline{30000};
  Us compute_per_row{0};
};

struct Result {
  std::vector<uint32_t> tokens;
  Code code = Code::kNone;
  std::string why;
};

// Stage 0: the front. generate() runs one conversation; several threads may call it at once.
class Front {
 public:
  // `out` dials stage 1; `in` is where stage N-1's answers arrive (the same link when N = 2).
  Front(const Model& m, Link& out, Link& in, FrontConfig cfg);
  ~Front();
  Result generate(const std::vector<uint32_t>& prompt, uint32_t max_new);
  uint64_t drafted() const { return drafted_; }
  uint64_t accepted() const { return accepted_; }

 private:
  struct Mailbox {
    std::deque<Message> inbox;
    uint32_t out_epoch = 0;
    uint32_t in_epoch = 0;
    Code lost = Code::kNone;
    std::string why;
  };
  void dispatch(Link& link, bool answers);
  bool wait_message(uint32_t session, Ms deadline, Message* m, Result* r);

  Model m_;
  Link& out_;
  Link& in_;
  FrontConfig cfg_;
  std::mutex gpu_;  // stage 0's one GPU: conversations take turns computing
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint32_t, Mailbox> boxes_;
  std::atomic<uint64_t> drafted_{0}, accepted_{0};
  std::atomic<bool> stop_{false};
  std::thread in_thread_, out_thread_;
};

}  // namespace ragon::link::standin
