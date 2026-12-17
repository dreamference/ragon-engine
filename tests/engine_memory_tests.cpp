// engine_memory_tests: the engine's byte and token counts (core/engine_memory.hpp) hold values past 2^31 and 2^32 and
// reach /metrics exactly (serve/memory_metrics.hpp), on Windows too, where `long` is 32 bits: there 4.24 GB of store
// buffers read -58851328 before the counts became int64_t. No GPU, no model.
#include "core/engine_memory.hpp"
#include "serve/memory_metrics.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}
bool has_line(const std::string& text, const std::string& line) { return text.find(line + "\n") != std::string::npos; }
}  // namespace

int main() {
  const int64_t two31 = int64_t{1} << 31, two32 = int64_t{1} << 32;
  ragon::EngineMemory m;
  m.store_buffer_bytes = 4236115968;  // a Windows HIP soak's store buffers (read -58851328 as a 32-bit long)
  m.prefix_kv_bytes = two32 + 5;
  m.embed_bytes = two31;
  m.history_tokens = two31 + 1;
  m.checkpoint_tokens = two32 * 3 + 7;
  check(m.store_buffer_bytes == 4236115968 && m.prefix_kv_bytes == two32 + 5 && m.embed_bytes == two31,
        "byte counts above 2^31 and 2^32 keep their value");
  check(m.history_tokens == two31 + 1 && m.checkpoint_tokens == two32 * 3 + 7,
        "token counts above 2^31 and 2^32 keep their value");
  m.sessions_owned = 2;
  m.kv_pages_mapped = 1479;
  m.slots.resize(2);
  m.slots[1].owned = true;
  m.slots[1].history = 94391;
  m.slots[1].kv_pages = 1479;

  std::string text;
  ragon::serve::render_engine_memory(text, "{model_name=\"m\"", m);
  const std::string obj = "ragon:engine_objects{model_name=\"m\",kind=\"";
  check(has_line(text, obj + "store_buffer_bytes\"} 4236115968"), "store_buffer_bytes 4.24e9 in the metrics text");
  check(has_line(text, obj + "prefix_kv_bytes\"} 4294967301"), "prefix_kv_bytes 2^32 + 5 in the metrics text");
  check(has_line(text, obj + "embed_bytes\"} 2147483648"), "embed_bytes 2^31 in the metrics text");
  check(has_line(text, obj + "history_tokens\"} 2147483649"), "history_tokens 2^31 + 1 in the metrics text");
  check(has_line(text, obj + "checkpoint_tokens\"} 12884901895"), "checkpoint_tokens 3 * 2^32 + 7 in the metrics text");
  check(text.find('-') == std::string::npos, "no negative value in the metrics text");
  check(has_line(text, obj + "kv_pages_mapped\"} 1479") && has_line(text, obj + "sessions_owned\"} 2"),
        "the int counts in the metrics text");
  check(has_line(text, "ragon:session_objects{model_name=\"m\",slot=\"1\",kind=\"history_tokens\"} 94391") &&
            has_line(text, "ragon:session_objects{model_name=\"m\",slot=\"0\",kind=\"kv_pages\"} 0"),
        "per-slot counts in the metrics text");

  // The text of values below 2^53 is what /metrics printed before (%.0f of a double), so a soak's earlier samples and
  // the Linux output compare unchanged.
  const ragon::EngineMemory small = [] {
    ragon::EngineMemory s;
    s.history_tokens = 82352;
    s.checkpoint_tokens = 74304;
    s.store_buffer_bytes = 1610612736;
    s.slots.resize(1);
    return s;
  }();
  std::string now, before;
  ragon::serve::render_engine_memory(now, "{model_name=\"m\"", small);
  char buf[64];
  const std::pair<const char*, double> was[] = {
      {"sessions_owned", 0},          {"history_tokens", 82352},          {"checkpoints", 0},
      {"checkpoint_tokens", 74304},   {"checkpoint_slots", 0},            {"store_buffers", 0},
      {"store_spare", 0},             {"store_buffer_bytes", 1610612736}, {"prefix_kv_nodes", 0},
      {"prefix_kv_bytes", 0},         {"embed_entries", 0},               {"embed_bytes", 0},
      {"graphs", 0},                  {"shadow_records", 0},              {"constraints", 0},
      {"kv_pages_mapped", 0}};
  before = "# HELP ragon:engine_objects What the engine holds that may grow while serving, by kind (each bounded).\n"
           "# TYPE ragon:engine_objects gauge\n";
  for (const auto& [kind, v] : was) {
    std::snprintf(buf, sizeof buf, "%.0f", v);
    before += obj + kind + "\"} " + buf + "\n";
  }
  before += "# HELP ragon:session_objects Per session slot: its history tokens, step graphs, shadow records and KV "
            "pages.\n# TYPE ragon:session_objects gauge\n";
  for (const char* kind : {"history_tokens", "graphs", "shadow_records", "kv_pages"})
    before += std::string("ragon:session_objects{model_name=\"m\",slot=\"0\",kind=\"") + kind + "\"} 0\n";
  check(now == before, "values below 2^53 print as before (%.0f of a double)");

  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "passed", failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
