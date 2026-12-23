// Qwen3.8-Flash-Next's sparse attention on one of the advisor's Macs. Every four tokens share an index key; a token
// scores the whole groups up to its own with four small index queries and attends to the best 512 of them (2,048 tokens),
// to all while there are no more, and always to the tokens after the last whole group.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <string>

#include "backend/metal/flash_next.hpp"

namespace ragon::metal::flash_next {

struct SparseShape {
  uint32_t D = 0, H = 0, KV = 0, IH = 0;  // a row's width, query heads, key heads, index query heads
  uint32_t budget = 512;                  // groups a token may read
  static constexpr uint32_t kHead = 256, kIndex = 128, kGroup = 4, kPairs = 32;
};

// The rotation's cosines and sines [capacity][32] of the first 64 values of a head; one serves a stage.
struct Rotation {
  Rotation(Queue& q, uint32_t capacity);
  View cs, sn;
};

// One session's keys and values of one layer, for `capacity` tokens.
struct SparseState {
  uint32_t capacity = 0;
  View k, v;   // [capacity][KV][256]
  View index;  // [capacity / 4][128], a key for each whole group
  View tail;   // [4][128], the unfinished group's raw index keys
};

// The rows between the operators, for `rows` tokens a pass and `capacity` tokens a session; one serves every sparse
// layer of a stage. Scores and matches are for kStep tokens at a time: a match row is 197 KB.
struct SparseScratch {
  static constexpr uint32_t kStep = 64;
  SparseScratch(Queue& q, const SparseShape& s, uint32_t rows, uint32_t capacity);
  View rounded, q, index_q, score, chosen, match, y;
};

class SparseAttention {
 public:
  // `attn` is the tensors' prefix, "model.language_model.layers.3.self_attn.". Throws as DeltaNetBlock does.
  SparseAttention(Queue& q, const StageWeights& w, const MetalStageBuffers& buffers, const std::string& attn, uint32_t budget = 512);
  const SparseShape& shape() const { return shape_; }
  SparseState state(Queue& q, uint32_t capacity) const;
  // x [T][D] to out [T][D], for the tokens at pos .. pos + T - 1 of a session whose state holds the ones before. Throws
  // std::length_error, with nothing encoded, when a view, the scratch or the state's capacity is too small.
  void encode(Queue& q, View x, View out, const SparseState& state, const Rotation& turn, const SparseScratch& scratch, uint32_t pos, uint32_t T) const;
  // Throws std::length_error, as encode() does, for a state that is too small for these tokens.
  void check(const SparseState& state, uint32_t pos, uint32_t T) const;
  // The steps of encode(), on views the caller has sized: the norm and rotation of the queries, keys and index queries;
  // the index keys of the groups the pass completes; the groups each token reads, ascending; the attention itself.
  void encode_heads(Queue& q, View qg, View k, View index_q, const Rotation& turn, uint32_t pos, uint32_t T) const;
  void encode_groups(Queue& q, View index_q, const SparseState& state, const Rotation& turn, uint32_t pos, uint32_t T) const;
  void encode_choose(Queue& q, const SparseState& state, const SparseScratch& scratch, uint32_t pos, uint32_t T) const;
  void encode_attend(Queue& q, const SparseState& state, const SparseScratch& scratch, uint32_t pos, uint32_t T) const;

 private:
  SparseShape shape_;
  Matrix q_, k_, v_, o_, index_;
  View q_norm_, k_norm_, index_q_norm_, index_k_norm_;
};

}  // namespace ragon::metal::flash_next
