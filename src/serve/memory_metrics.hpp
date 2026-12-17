// The engine's counts (core/engine_memory.hpp) as /metrics text (leak tracking, docs/memory-tracking.md):
// ragon:engine_objects by kind and ragon:session_objects per slot. Every value is printed as an exact 64-bit integer
// (%lld), so 4.24 GB of store buffers reads 4236115968 on every platform, Windows included.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

#include "core/engine_memory.hpp"

namespace ragon::serve {

// `model` is the label set without its closing brace: {model_name="..."
inline void render_engine_memory(std::string& out, const std::string& model, const EngineMemory& mem) {
  char buf[32];
  auto value = [&](const char* name, const std::string& labels, int64_t v) {
    std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(v));
    out += std::string(name) + labels + " " + buf + "\n";
  };
  out += "# HELP ragon:engine_objects What the engine holds that may grow while serving, by kind (each bounded).\n"
         "# TYPE ragon:engine_objects gauge\n";
  const std::pair<const char*, int64_t> objects[] = {
      {"sessions_owned", mem.sessions_owned},     {"history_tokens", mem.history_tokens},
      {"checkpoints", mem.checkpoints},           {"checkpoint_tokens", mem.checkpoint_tokens},
      {"checkpoint_slots", mem.checkpoint_slots}, {"store_buffers", mem.store_buffers},
      {"store_spare", mem.store_spare},           {"store_buffer_bytes", mem.store_buffer_bytes},
      {"prefix_kv_nodes", mem.prefix_kv_nodes},   {"prefix_kv_bytes", mem.prefix_kv_bytes},
      {"embed_entries", mem.embed_entries},       {"embed_bytes", mem.embed_bytes},
      {"graphs", mem.graphs},                     {"shadow_records", mem.shadow_records},
      {"constraints", mem.constraints},           {"kv_pages_mapped", mem.kv_pages_mapped}};
  for (const auto& [kind, v] : objects) value("ragon:engine_objects", model + ",kind=\"" + kind + "\"}", v);
  out += "# HELP ragon:session_objects Per session slot: its history tokens, step graphs, shadow records and KV "
         "pages.\n"
         "# TYPE ragon:session_objects gauge\n";
  for (size_t i = 0; i < mem.slots.size(); ++i) {
    const EngineMemory::Slot& sl = mem.slots[i];
    const std::string slot = model + ",slot=\"" + std::to_string(i) + "\",kind=\"";
    value("ragon:session_objects", slot + "history_tokens\"}", sl.history);
    value("ragon:session_objects", slot + "graphs\"}", sl.graphs);
    value("ragon:session_objects", slot + "shadow_records\"}", sl.shadow);
    value("ragon:session_objects", slot + "kv_pages\"}", sl.kv_pages);
  }
}

}  // namespace ragon::serve
