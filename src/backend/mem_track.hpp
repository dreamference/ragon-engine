// The engine's live allocations by class (leak tracking): every device, pinned-host and stream-pool allocation made
// through the runtime funnels (backend/cuda/runtime.hpp, backend/hip/runtime.hpp) is counted under the class of the
// Scope it was made in, and uncounted when freed. A class whose bytes or objects grow from one idle point to the next
// is a leak with its class named (docs/memory-tracking.md). The rule: count at the funnel, never at the call site, so a
// new allocation is counted without anyone remembering to. Cost: one hash-map insert under a mutex per allocation;
// the engine allocates at load and on store or cache misses, not per token (a serving hour makes a few hundred).
// RAGON_MEM_BACKTRACE (CMake option, debug builds) also keeps each live allocation's call stack for live_json().
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef RAGON_MEM_BACKTRACE
#include <algorithm>
#include <cstdlib>
#include <map>
#include <vector>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <execinfo.h>
#endif
#endif

namespace ragon::mem {

// What an allocation is for. Classes that may grow while serving: store (the checkpoint and prefix KV store's state
// buffers, up to their budget), checkpoints (checkpoint slots, up to --prefix-checkpoints), embed (the image embedding
// cache's pool, up to --vision-cache-mb), image (decoded images, freed per request), lora (adapter slots). The rest
// is allocated at start and fixed.
enum class Class : uint8_t { weights, sessions, scratch, store, checkpoints, embed, image, lora, other };
inline constexpr int kClasses = 9;
// Where it lives: device memory (on unified-memory boxes, system memory the GPU maps), pinned host memory, or a
// stream-ordered pool's block.
enum class Kind : uint8_t { device, pinned, pool };
inline constexpr int kKinds = 3;

inline const char* class_name(Class c) {
  static constexpr const char* names[kClasses] = {"weights", "sessions", "scratch",  "store", "checkpoints",
                                                  "embed",   "image",    "lora",     "other"};
  return names[static_cast<int>(c)];
}
inline const char* kind_name(Kind k) {
  static constexpr const char* names[kKinds] = {"device", "pinned", "pool"};
  return names[static_cast<int>(k)];
}

// Runtime handles the engine creates and destroys: a count that grows across idle points is a handle leak.
enum class Handle : uint8_t { stream, event, graph_exec };
inline constexpr int kHandles = 3;
inline const char* handle_name(Handle h) {
  static constexpr const char* names[kHandles] = {"stream", "event", "graph_exec"};
  return names[static_cast<int>(h)];
}

// Live bytes and objects per kind and class.
struct Totals {
  std::array<std::array<int64_t, kClasses>, kKinds> bytes{}, objects{};
  int64_t untracked_frees = 0;  // frees of a pointer the registry never saw (made before it, or outside the funnels)
};

namespace detail {
inline constexpr int kFrames = 16;
struct Entry {
  size_t bytes;
  Kind kind;
  Class cls;
#ifdef RAGON_MEM_BACKTRACE
  std::array<void*, kFrames> frames;
  int nframes;
#endif
};
struct Registry {
  std::mutex mu;
  std::unordered_map<const void*, Entry> live;
  Totals totals;
};
// Never destroyed: a free during static destruction (an engine torn down at exit) still finds it.
inline Registry& registry() {
  static Registry* r = new Registry();
  return *r;
}
inline thread_local Class t_class = Class::other;
inline std::atomic<int64_t> g_handles[kHandles] = {};
}  // namespace detail

inline void on_handle(Handle h, int delta) { detail::g_handles[static_cast<int>(h)].fetch_add(delta, std::memory_order_relaxed); }
inline int64_t handles(Handle h) { return detail::g_handles[static_cast<int>(h)].load(std::memory_order_relaxed); }

// The class of the allocations this thread makes while the scope lives; scopes nest.
class Scope {
 public:
  explicit Scope(Class c) : prev_(detail::t_class) { detail::t_class = c; }
  ~Scope() { detail::t_class = prev_; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  Class prev_;
};

inline void on_alloc(const void* p, size_t bytes, Kind kind) {
  if (!p) return;
  detail::Entry e{bytes, kind, detail::t_class};
#ifdef RAGON_MEM_BACKTRACE
#if defined(_WIN32)
  e.nframes = CaptureStackBackTrace(1, detail::kFrames, e.frames.data(), nullptr);
#else
  e.nframes = backtrace(e.frames.data(), detail::kFrames);
#endif
#endif
  detail::Registry& r = detail::registry();
  std::lock_guard<std::mutex> l(r.mu);
  auto [it, fresh] = r.live.try_emplace(p, e);
  if (!fresh) {  // the runtime reused an address whose free bypassed the funnel: replace the stale entry
    r.totals.bytes[int(it->second.kind)][int(it->second.cls)] -= int64_t(it->second.bytes);
    r.totals.objects[int(it->second.kind)][int(it->second.cls)] -= 1;
    it->second = e;
  }
  r.totals.bytes[int(kind)][int(e.cls)] += int64_t(bytes);
  r.totals.objects[int(kind)][int(e.cls)] += 1;
}

inline void on_free(const void* p) {
  if (!p) return;
  detail::Registry& r = detail::registry();
  std::lock_guard<std::mutex> l(r.mu);
  auto it = r.live.find(p);
  if (it == r.live.end()) {
    ++r.totals.untracked_frees;
    return;
  }
  r.totals.bytes[int(it->second.kind)][int(it->second.cls)] -= int64_t(it->second.bytes);
  r.totals.objects[int(it->second.kind)][int(it->second.cls)] -= 1;
  r.live.erase(it);
}

inline Totals totals() {
  detail::Registry& r = detail::registry();
  std::lock_guard<std::mutex> l(r.mu);
  return r.totals;
}

#ifdef RAGON_MEM_BACKTRACE
// The live allocations grouped by call stack, largest first, as JSON: [{"kind","class","bytes","objects","frames":[..]}].
// Two snapshots taken at idle points and compared name the stack that keeps allocating.
inline std::string live_json() {
  struct Group {
    Kind kind;
    Class cls;
    int64_t bytes = 0, objects = 0;
    std::vector<void*> frames;
  };
  std::map<std::vector<void*>, Group> groups;
  {
    detail::Registry& r = detail::registry();
    std::lock_guard<std::mutex> l(r.mu);
    for (const auto& [p, e] : r.live) {
      std::vector<void*> key(e.frames.begin(), e.frames.begin() + e.nframes);
      key.push_back(reinterpret_cast<void*>(uintptr_t(e.kind) << 8 | uintptr_t(e.cls)));
      Group& g = groups[key];
      g.kind = e.kind;
      g.cls = e.cls;
      g.bytes += int64_t(e.bytes);
      g.objects += 1;
      if (g.frames.empty()) g.frames.assign(e.frames.begin(), e.frames.begin() + e.nframes);
    }
  }
  std::vector<const Group*> order;
  for (const auto& [k, g] : groups) order.push_back(&g);
  std::sort(order.begin(), order.end(), [](const Group* a, const Group* b) { return a->bytes > b->bytes; });
  std::string out = "[";
  char buf[64];
  for (const Group* g : order) {
    if (out.size() > 1) out += ",";
    out += std::string("{\"kind\":\"") + kind_name(g->kind) + "\",\"class\":\"" + class_name(g->cls) + "\",";
    std::snprintf(buf, sizeof buf, "\"bytes\":%lld,\"objects\":%lld,", static_cast<long long>(g->bytes),
                  static_cast<long long>(g->objects));
    out += buf;
    out += "\"frames\":[";
#if defined(_WIN32)
    for (size_t i = 0; i < g->frames.size(); ++i) {
      std::snprintf(buf, sizeof buf, "%s\"%p\"", i ? "," : "", g->frames[i]);
      out += buf;
    }
#else
    char** names = backtrace_symbols(g->frames.data(), static_cast<int>(g->frames.size()));
    for (size_t i = 0; i < g->frames.size(); ++i) {
      std::string f = names ? names[i] : "?";
      std::string esc;
      for (char ch : f) {
        if (ch == '"' || ch == '\\') esc += '\\';
        if (static_cast<unsigned char>(ch) >= 0x20) esc += ch;
      }
      out += (i ? ",\"" : "\"") + esc + "\"";
    }
    std::free(names);
#endif
    out += "]}";
  }
  return out + "]";
}
#endif

}  // namespace ragon::mem
