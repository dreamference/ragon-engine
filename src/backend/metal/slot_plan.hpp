// The bytes of one Metal session slot and of one of its snapshots, from the model's shape alone: Model::slots_init
// allocates exactly these, and ragon-serve plans its memory with them before it loads anything (serve/metal_serve.mm).
// Host-only arithmetic (no Metal), tested in tests/metal_plan_tests.cpp.
#pragma once

#include <cstddef>

namespace ragon::metal {

struct SlotShape {
  int full_layers = 0, linear_layers = 0;       // the target's attention and GDN layers
  int kv_heads = 0, head_dim = 0;               // full attention's K and V
  int conv_width = 0;                           // a GDN layer's conv channels (in_proj_qkv's outputs)
  int lin_v_heads = 0, lin_v_dim = 0, lin_k_dim = 0;
  int vocab = 0;
  bool kv8 = false;                             // RAGON_METAL_KV=int8: int8 K and V with an f32 scale a row and head
  int draft_layers = 0, draft_kv_heads = 0, draft_ring = 0;   // the drafter's K/V ring; 0 layers without a drafter
  bool operator==(const SlotShape&) const = default;
};

inline size_t pad64(int n) { return size_t((n + 63) / 64 * 64); }

// The position-free state: each GDN layer's last 3 conv rows and its recurrent state (f32), the drafter's ring
// (f32 K and V of 128 a head), and the sparse head's context mask (one byte a token of the vocabulary).
inline size_t snap_bytes(const SlotShape& s) {
  const size_t gdn = size_t(3) * s.conv_width * 4 + size_t(s.lin_v_heads) * s.lin_v_dim * s.lin_k_dim * 4;
  return s.linear_layers * gdn + size_t(s.draft_layers) * 2 * s.draft_ring * s.draft_kv_heads * 128 * 4 +
         size_t(s.vocab);
}

// A slot: the snapshot's state plus the attention K and V at max_context rows (rounded up to 64). Qwen3.8-27B with
// the drafter: 16.23 GiB at 262,144 tokens, of which 0.23 GiB is the state.
inline size_t slot_bytes(const SlotShape& s, int max_context) {
  const size_t rows = pad64(max_context), kvb = s.kv8 ? 1 : 2;
  const size_t kv = 2 * rows * s.kv_heads * s.head_dim * kvb + (s.kv8 ? 2 * rows * s.kv_heads * 4 : 0);
  return snap_bytes(s) + s.full_layers * kv;
}

// A snapshot as a slot keeps it: the position-free state plus the logits row of its position (Model::Snap::logits,
// f32 over the vocabulary: 0.95 MiB), which --reopen keeps so that a prompt sent again reads nothing.
inline size_t kept_snap_bytes(const SlotShape& s) { return snap_bytes(s) + size_t(s.vocab) * 4; }

// What one session holds at max_context: its slot and `snaps` kept snapshots. Qwen3.8-27B with the drafter at
// 262,144 tokens and 4 snapshots: 17.14 GiB.
inline size_t session_bytes(const SlotShape& s, int max_context, int snaps) {
  return slot_bytes(s, max_context) + size_t(snaps) * kept_snap_bytes(s);
}

}  // namespace ragon::metal
