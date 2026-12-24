// A stand-in for backend/metal/model.hpp, so that src/serve/metal_serve.mm compiles and serves on Linux without a GPU or a
// model (cmake/metal_serve_log_test.cmake): the answer to every prompt is "OK" of tests/server/tiny_checkpoint.py's byte
// tokenizer. A slot remembers how many tokens it holds and refuses a forward or a snapshot from anywhere else, so a server
// that resumes at a wrong place fails its request. A forward or a prefill that contains <|endoftext|> fails.
#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/metal/slot_plan.hpp"
#include "core/mac_memory.hpp"

namespace ragon {
inline MacMemory read_mac_memory() { return {16384, 1 << 24, 0, 0, 0, 0}; }  // 256 GiB free
}  // namespace ragon

namespace ragon::metal {

struct Queue {
  void open() {}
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
  static constexpr int kVocab = 384, kEnd = 257, kFails = 261;
  std::vector<int> eos_ids{kEnd};

  static SlotShape plan_shape(const std::string&, const std::string&, int) {
    SlotShape s;
    s.vocab = kVocab;
    return s;
  }
  SlotShape slot_shape() const { return plan_shape("", "", 0); }
  void load(Queue&, const std::string&, int, int) {}
  void slots_init(int n, int snaps, bool) { slots_.assign(size_t(n), Slot{{}, std::vector<State>(size_t(snaps))}), nsnap_ = snaps; }
  int slots() const { return int(slots_.size()); }
  int snaps() const { return nsnap_; }
  int vocab() const { return kVocab; }
  size_t slot_bytes() const { return metal::slot_bytes(slot_shape(), 0); }
  size_t snap_bytes() const { return metal::snap_bytes(slot_shape()); }

  void use_slot(int s) { cur_ = size_t(s); }
  void reset() { at() = {}; }
  void forward(const uint32_t* ids, int T, int pos0, bool) {
    if (at().tokens != pos0) throw std::logic_error("stand-in: a forward does not go on from the slot's state");
    for (int i = 0; i < T; ++i) {
      if (ids[i] == uint32_t(kFails)) throw std::runtime_error("stand-in: a failed forward");
      if (i + 1 == within_) slots_[cur_].snaps[size_t(within_k_)] = {pos0 + i + 1, int(ids[i])};
    }
    within_ = 0;
    at() = {pos0 + T, int(ids[T - 1])};
    pick();
  }
  void prefill(const uint32_t* ids, int P) { forward(ids, P, 0, false); }
  const float* logits() const { return logits_.data(); }

  void copy_kv(int, int) {}
  void snap_save(int k, bool = false) { slots_[cur_].snaps[size_t(k)] = at(); }
  void snap_within(int row, int k) { within_ = row, within_k_ = k; }
  void snap_load(int src, int k, bool = false) {
    at() = slots_[size_t(src)].snaps[size_t(k)];
    pick();
  }

  // The server calls none of these without a drafter, the drive tier or the GPU's own greedy loop.
  struct Bytes {
    uint8_t* p;
    size_t n;
  };
  struct SpecSampling {
    float temperature = 1.f, top_p = 1.f, min_p = 0.f;
    int top_k = 20;
    std::mt19937_64* rng = nullptr;
  };
  void set_ane_room_mb(long) {}
  int ane_channels() const { return 0; }
  std::string ane_note() const { return ""; }
  bool has_draft() const { return false; }
  void spec_drop() {}
  void mem_log(const char*) const {}
  void draft_load(const std::string&) { none(); }
  int draft_block() const { return none(); }
  void sparse_head_load(const std::string&) { none(); }
  void greedy_begin(uint32_t, const std::vector<int>&, int) { none(); }
  void greedy_step(int) { none(); }
  void greedy_wait(int) { none(); }
  const uint32_t* greedy_out(int) const { return none(), nullptr; }
  int speculate(uint32_t, int, int, const std::vector<int>&, uint32_t*, const SpecSampling*, bool, const std::vector<uint32_t>*,
                RowMasks*) { return none(); }
  void spec_commit(int) { none(); }
  int spec_row(int) const { return none(); }
  static std::vector<uint32_t> lookup(const std::vector<uint32_t>&, uint32_t) { return {}; }
  std::vector<Bytes> kv_bytes(int, int, int) { return none(), std::vector<Bytes>{}; }
  size_t kv_row_bytes() const { return size_t(none()); }
  std::vector<Bytes> snap_state(int, int, bool) { return none(), std::vector<Bytes>{}; }
  size_t snap_state_bytes() const { return size_t(none()); }
  std::array<int32_t, 8> snap_scalars(int, int) const { return none(), std::array<int32_t, 8>{}; }
  void snap_set_scalars(int, int, const std::array<int32_t, 8>&) { none(); }

 private:
  static int none() { throw std::logic_error("not in the stand-in model"); }
  struct State {
    int tokens = 0, last = 0;  // how many tokens the state holds, and the last of them
  };
  struct Slot {
    State state;
    std::vector<State> snaps;
  };
  State& at() { return slots_[cur_].state; }
  void pick() {
    logits_.assign(size_t(kVocab), 0.f);
    logits_[size_t(at().last == 'O' ? 'K' : at().last == 'K' ? kEnd : 'O')] = 1.f;
  }
  std::vector<Slot> slots_;
  std::vector<float> logits_;
  size_t cur_ = 0;
  int nsnap_ = 0, within_ = 0, within_k_ = 0;
};

}  // namespace ragon::metal
