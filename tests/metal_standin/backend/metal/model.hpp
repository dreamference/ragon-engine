// A stand-in for backend/metal/model.hpp, so that src/serve/metal_serve.mm compiles and serves on Linux without a GPU or a
// model (cmake/metal_serve_log_test.cmake): the answer to every prompt is that of tests/server/tiny_checkpoint.py's model,
// "OK", or its tool call, whose pieces are the tokenizer's added tokens that are not special; to a prompt with the byte 3
// it is "OK123456". A drafter (--draft) is always right: a block is as many tokens as the server asks for. A slot remembers
// how many tokens it holds and refuses a forward, a block or a snapshot from anywhere else, so a server that resumes at a
// wrong place fails its request. A forward or a prefill that contains <|endoftext|> fails.
// A slot's KV rows are its token ids, so the drive tier (--reopen DIR) writes and reads real bytes: a state restored over
// the wrong rows is refused. Two prompts cannot be saved: with <|image_pad|> in it the snapshot keeps no logits row, and
// with the byte 1 the KV rows cannot be read (it throws). Each forward of a slot that holds the byte 2 takes a second.
// A row also keeps the three positions it was written at: a forward or a block over rows whose ids or positions are not
// where the prompt's pictures put them is refused.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "../../../load_gate.hpp"
#include "backend/metal/slot_plan.hpp"
#include "core/picture_rope.hpp"
#define read_mac_memory read_mac_memory_host_os  // macOS has its own
#include "core/mac_memory.hpp"
#undef read_mac_memory

namespace ragon {
// The free memory: the MB in the file that RAGON_STANDIN_AVAILABLE_MB names, read again each time; else 256 GiB.
inline MacMemory read_mac_memory() {
  uint64_t mb = 256 << 10;
  if (const char* path = std::getenv("RAGON_STANDIN_AVAILABLE_MB"))
    if (std::ifstream in(path); !(in >> mb)) throw std::runtime_error("stand-in: no number in RAGON_STANDIN_AVAILABLE_MB");
  return {16384, mb << 6, 0, 0, 0, 0};
}
}  // namespace ragon

namespace ragon::metal {

struct View {};

struct Queue {
  void open() {}
  View alloc(size_t) { return {}; }
  static inline size_t wire_refused_bytes = 0;
};

class RowMasks {
 public:
  virtual ~RowMasks() = default;
  virtual int words() const = 0;
  virtual int chain(const int* drafts, int E, int32_t* masks) = 0;
  virtual bool tree(const std::vector<int>& token, const std::vector<std::vector<int>>& children, int E, int32_t* masks,
                    std::vector<char>& dead) = 0;
};

class Model {
 public:
  static constexpr int kVocab = 384, kEnd = 257, kNoLogits = 260, kFails = 261, kNoRows = 1, kSlow = 2, kLong = 3,
                       kBlock = 8;
  std::vector<int> eos_ids{kEnd};

  static SlotShape plan_shape(const std::string&, const std::string& draft_dir, int chunk) {
    SlotShape s;
    s.full_layers = 1, s.kv_heads = 1, s.head_dim = 256, s.vocab = kVocab;  // 1024 bytes of KV a token
    if (!draft_dir.empty()) s.draft_layers = 1, s.draft_kv_heads = 1, s.draft_ring = std::max(chunk, 2048) + 32;
    return s;
  }
  SlotShape slot_shape() const { return plan_shape("", has_draft_ ? "draft" : "", chunk_); }
  void load(Queue&, const std::string& dir, int max_ctx, int chunk) {
    load_gate();
    max_ctx_ = size_t(max_ctx), chunk_ = chunk;
    std::ifstream file(dir + "/tokenizer.json");
    std::vector<int> call;
    const nlohmann::json tokenizer = nlohmann::json::parse(file);
    for (const auto& token : tokenizer.at("added_tokens"))
      if (!token.at("special").get<bool>()) call.push_back(token.at("id").get<int>());
    if (!call.empty()) answer_ = call;
    answer_.push_back(kEnd);
    const char* ane = std::getenv("RAGON_METAL_ANE");
    ane_channels_ = !ane || std::atoi(ane) != 0 ? 2048 : 0;
  }
  void slots_init(int n, int snaps, bool) {
    slots_.assign(size_t(n), Slot{{}, std::vector<State>(size_t(snaps)), std::vector<uint32_t>(max_ctx_), std::vector<Turn>(max_ctx_), {}});
    nsnap_ = snaps;
  }
  int slots() const { return int(slots_.size()); }
  int snaps() const { return nsnap_; }
  int vocab() const { return kVocab; }
  size_t slot_bytes() const { return metal::slot_bytes(slot_shape(), int(max_ctx_)); }
  size_t snap_bytes() const { return metal::snap_bytes(slot_shape()); }

  void use_slot(int s) { cur_ = size_t(s); }
  void reset() { at() = {}; }
  void pictures(std::vector<PictureSpan> spans) { slots_[cur_].pictures = std::move(spans); }
  using Dump = std::function<void()>;
  using PictureRows = std::function<View(const PictureSpan&)>;
  void forward(const uint32_t* ids, int T, int pos0, bool, const Dump& = nullptr, const PictureRows& rows = nullptr) {
    if (at().tokens != pos0) throw std::logic_error("stand-in: a forward does not go on from the slot's state");
    for (int i = 0; i < T; ++i) {
      if (ids[i] == uint32_t(kFails)) throw std::runtime_error("stand-in: a failed forward");
      write(pos0 + i, ids[i]);
      if (i + 1 == within_) slots_[cur_].snaps[size_t(within_k_)] = {pos0 + i + 1, int(ids[i]), 0};
    }
    if (holds(cur_, pos0 + T, kSlow)) {
      std::fprintf(stderr, "stand-in: slow forward\n");
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    for (const PictureSpan& s : slots_[cur_].pictures)
      if (s.start < pos0 + T && s.end() > pos0) rows(s);  // none given: std::bad_function_call
    right(pos0 + T);
    within_ = 0;
    at() = {pos0 + T, int(ids[T - 1]), 0};
    pick();
  }
  bool prefill(const uint32_t* ids, int P, const std::atomic<bool>* cancelled = nullptr) {
    return prefill_rows(ids, P, cancelled) == P;
  }
  int prefill_rows(const uint32_t* ids, int P, const std::atomic<bool>* cancelled) {
    if (!slots_[cur_].pictures.empty()) throw std::logic_error("stand-in: a prompt with pictures read layer by layer");
    for (int pos = 0; pos < P; pos += chunk_) {
      if (cancelled && cancelled->load()) return pos;
      forward(ids + pos, std::min(chunk_, P - pos), pos, false);
    }
    return P;
  }
  const float* logits() const { return logits_.data(); }

  void copy_kv(int src, int rows) {
    const std::vector<uint32_t>& from = slots_[size_t(src)].rows;
    std::copy(from.begin(), from.begin() + rows, slots_[cur_].rows.begin());
    const std::vector<Turn>& turns = slots_[size_t(src)].turns;
    std::copy(turns.begin(), turns.begin() + rows, slots_[cur_].turns.begin());
  }
  void snap_save(int k, bool logits = false) {
    State& p = slots_[cur_].snaps[size_t(k)];
    p = at();
    p.logits = logits && !holds(cur_, p.tokens, kNoLogits);
  }
  void snap_within(int row, int k) { within_ = row, within_k_ = k; }
  void snap_load(int src, int k, bool = false) {
    const State& p = slots_[size_t(src)].snaps[size_t(k)];
    if (p.tokens < 1 || slots_[cur_].rows[size_t(p.tokens - 1)] != uint32_t(p.last))
      throw std::logic_error("stand-in: a state restored over other KV rows");
    at() = p;
    pick();
  }

  // The drive tier, with the model's rule: snap_state of a snapshot that lacks something ends the process.
  struct Bytes {
    uint8_t* p;
    size_t n;
  };
  std::vector<Bytes> kv_bytes(int s, int row0, int rows) {
    if (holds(size_t(s), row0 + rows, kNoRows)) throw std::runtime_error("stand-in: the KV rows cannot be read");
    return {{reinterpret_cast<uint8_t*>(slots_[size_t(s)].rows.data() + row0), size_t(rows) * kv_row_bytes()}};
  }
  size_t kv_row_bytes() const { return sizeof(uint32_t); }
  const char* snap_lacks(int s, int k) const {
    return slots_[size_t(s)].snaps[size_t(k)].logits ? nullptr : "the snapshot kept no logits";
  }
  std::vector<Bytes> snap_state(int s, int k, bool make) {
    State& p = slots_[size_t(s)].snaps[size_t(k)];
    if (make) {  // from the drive, where no conversation with a picture goes
      p.logits = 1;
      std::vector<Turn>& turns = slots_[size_t(s)].turns;
      for (size_t r = 0; r < turns.size(); ++r) turns[r] = {int(r), int(r), int(r)};
    }
    if (const char* why = snap_lacks(s, k)) {
      std::fprintf(stderr, "stand-in: snap_state: %s\n", why);
      std::exit(2);
    }
    return {{reinterpret_cast<uint8_t*>(&p), sizeof p}};
  }
  size_t snap_state_bytes() const { return sizeof(State); }
  std::array<int32_t, 8> snap_scalars(int, int) const { return {}; }
  void snap_set_scalars(int, int, const std::array<int32_t, 8>&) {}

  struct SpecSampling {
    float temperature = 1.f, top_p = 1.f, min_p = 0.f;
    int top_k = 20;
    std::mt19937_64* rng = nullptr;
  };
  void set_ane_room_mb(long) {}
  int ane_channels() const { return ane_channels_; }
  std::string ane_note() const { return ""; }
  bool has_draft() const { return has_draft_; }
  void spec_drop() { block_.clear(); }
  void mem_log(const char*) const {}
  void draft_load(const std::string&) { has_draft_ = true; }
  long lookup_steps = 0, lookup_accepted = 0, tree_steps = 0, tree_side = 0, sh_sparse_steps = 0, sh_fallbacks = 0;
  double spec_s[3] = {};
  int last_verify_rows = 0;
  int draft_block() const { return kBlock; }
  void sparse_head_load(const std::string&) {}
  // The server calls none of these four: it runs with RAGON_METAL_SERVE_HOST_LOOP=1.
  void greedy_begin(uint32_t, const std::vector<int>&, int) { none(); }
  void greedy_step(int) { none(); }
  void greedy_wait(int) { none(); }
  const uint32_t* greedy_out(int) const { return none(), nullptr; }
  // The last token and the B-1 behind it go in, the token behind each comes out; spec_commit keeps the first k rows.
  int speculate(uint32_t last, int pos, int B, const std::vector<int>& banned, uint32_t* out, const SpecSampling*, bool defer,
                const std::vector<uint32_t>*, RowMasks* masks) {
    if (!has_draft_ || masks || !defer || at().tokens != pos || B < 2 || B > kBlock)
      throw std::logic_error("stand-in: a block that the server does not ask for");
    right(pos);
    const bool longer = last == uint32_t(kLong) || holds(cur_, pos, kLong);
    logits_.assign(size_t(B) * size_t(kVocab), 0.f);
    block_.clear();
    for (int r = 0; r < B; ++r) {
      block_.push_back(last);
      int id = next(int(last), longer);
      if (std::find(banned.begin(), banned.end(), id) != banned.end()) id = answer_.front();
      logits_[size_t(r) * size_t(kVocab) + size_t(id)] = 1.f;
      out[r] = last = uint32_t(id);
    }
    last_verify_rows = B;
    return B;
  }
  void spec_commit(int k) {
    if (k < 1 || size_t(k) > block_.size()) throw std::logic_error("stand-in: a commit of rows that no block has");
    for (int i = 0; i < k; ++i) write(at().tokens + i, block_[size_t(i)]);
    at() = {at().tokens + k, int(block_[size_t(k - 1)]), 0};
    block_.clear();
    pick();
  }
  int spec_row(int i) const { return i; }
  static std::vector<uint32_t> lookup(const std::vector<uint32_t>&, uint32_t) { return {}; }

 private:
  static int none() { throw std::logic_error("not in the stand-in model"); }
  struct State {
    int tokens = 0, last = 0;  // how many tokens the state holds, and the last of them
    int logits = 0;            // a snapshot with its logits row
  };
  using Turn = std::array<int, 3>;
  struct Slot {
    State state;
    std::vector<State> snaps;
    std::vector<uint32_t> rows;  // the KV cache: the token id of each position
    std::vector<Turn> turns;     // and the three rotary positions it was written at
    std::vector<PictureSpan> pictures;
  };
  Turn turn(int row) const {
    std::vector<int> t;
    rope_rows(slots_[cur_].pictures, row, row + 1, t);
    return {t[0], t[1], t[2]};
  }
  void write(int row, uint32_t id) {
    slots_[cur_].rows.at(size_t(row)) = id;
    slots_[cur_].turns.at(size_t(row)) = turn(row);
  }
  void right(int n) const {
    const Slot& s = slots_[cur_];
    for (int r = 0; r < n; ++r) {
      bool in = false;
      for (const PictureSpan& p : s.pictures) in = in || (r >= p.start && r < p.end());
      if (in != (s.rows[size_t(r)] >= uint32_t(kVocab)) || s.turns[size_t(r)] != turn(r))
        throw std::logic_error("stand-in: row " + std::to_string(r) + " is not where the prompt's pictures put it");
    }
  }
  bool holds(size_t s, int n, int id) const {
    const auto from = slots_[s].rows.begin();
    return std::find(from, from + n, uint32_t(id)) != from + n;
  }
  State& at() { return slots_[cur_].state; }
  int next(int last, bool longer) const {  // the token of the answer behind the last one; behind any other token its first
    const std::vector<int>& answer = longer ? long_answer_ : answer_;
    const auto found = std::find(answer.begin(), answer.end() - 1, last);
    return found == answer.end() - 1 ? answer.front() : *(found + 1);
  }
  void pick() {
    logits_.assign(size_t(kVocab), 0.f);
    logits_[size_t(next(at().last, holds(cur_, at().tokens, kLong)))] = 1.f;
  }
  std::vector<int> answer_{'O', 'K'};  // and kEnd, from load() on
  const std::vector<int> long_answer_{'O', 'K', '1', '2', '3', '4', '5', '6', kEnd};
  std::vector<Slot> slots_;
  std::vector<float> logits_;
  std::vector<uint32_t> block_;  // the tokens of the last block's rows, until spec_commit
  bool has_draft_ = false;
  size_t cur_ = 0, max_ctx_ = 0;
  int chunk_ = 0, nsnap_ = 0, within_ = 0, within_k_ = 0, ane_channels_ = 0;
};

}  // namespace ragon::metal
