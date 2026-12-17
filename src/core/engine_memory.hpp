// What the engine holds that may grow while serving (leak tracking, docs/memory-tracking.md), counted on the engine's
// thread between steps. Each is bounded by an option or by the slots; one that keeps growing from idle point to idle
// point after warm-up is a leak, and its name says where.
//
// Bytes and tokens are int64_t, never `long`: `long` is 32 bits on Windows, where 4.24 GB of store buffers read as
// -58851328 bytes (wrapped at 2^31) and the leak test flagged the wrap as growth.
#pragma once

#include <cstdint>
#include <vector>

namespace ragon {

struct EngineMemory {
  int sessions_owned = 0;
  int64_t history_tokens = 0;     // every slot's history (the tokens whose KV it holds)
  int checkpoints = 0;            // entries of the checkpoint store (at most --prefix-checkpoints)
  int64_t checkpoint_tokens = 0;  // the token prefixes those entries keep on the host
  int checkpoint_slots = 0;       // checkpoint state slots allocated so far (allocated on first use, kept)
  int store_buffers = 0;          // the store's state buffers allocated (kept for reuse once released)
  int store_spare = 0;            // of those, released and waiting for reuse
  int64_t store_buffer_bytes = 0;
  int prefix_kv_nodes = 0;        // the prefix KV store's live nodes (BACKLOG 35)
  int64_t prefix_kv_bytes = 0;
  int embed_entries = 0;          // the image embedding cache (VISION §20.4)
  int64_t embed_bytes = 0;
  int graphs = 0;                 // instantiated step graphs, every slot's
  int shadow_records = 0;         // the lookup's shadow records not yet scored
  int constraints = 0;            // slots holding a structured-output constraint
  int kv_pages_mapped = 0;        // KV pages the slots map (P4b; 0 with flat slots)
  struct Slot {
    bool owned = false;
    int history = 0, graphs = 0, shadow = 0, kv_pages = 0;
  };
  std::vector<Slot> slots;  // per slot, by index
};

}  // namespace ragon
