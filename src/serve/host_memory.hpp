// Host memory as both servers read it (admission control, serve/admission.hpp; the Metal server, serve/metal_serve.mm):
// what the kernel can hand out without compressing or swapping, and the refusal a request gets below the reserve.
// Host-only, no GPU headers, so the CUDA and the Metal builds share one rule.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace ragon::serve {

// MemAvailable in MB from a /proc/meminfo-shaped file; -1 when it cannot be read.
inline long mem_available_mb(const std::string& path) {
  std::ifstream f(path);
  std::string key;
  long kb = 0;
  std::string unit;
  while (f >> key >> kb) {
    std::getline(f, unit);
    if (key == "MemAvailable:") return kb / 1024;
  }
  return -1;
}

// macOS has no MemAvailable. Available there is free pages (the kernel's free count less its speculative pages, which
// it also counts as file-backed) + file-backed pages + purgeable pages: wired, compressed and anonymous memory are
// not available. bench/gate/hostmem.py reads the same counts from vm_stat; an idle 128 GB M2 Ultra has 119,164 MB.
inline long pages_available_mb(uint64_t free_pages, uint64_t speculative, uint64_t file_backed, uint64_t purgeable,
                               uint64_t page_size) {
  const uint64_t f = free_pages > speculative ? free_pages - speculative : 0;
  return long((f + file_backed + purgeable) * page_size >> 20);
}

// This host's available memory in MB; -1 when it cannot be read.
inline long mem_available_mb() {
#ifdef __APPLE__
  static const mach_port_t host = mach_host_self();
  vm_statistics64_data_t v{};
  mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
  if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&v), &n) != KERN_SUCCESS) return -1;
  return pages_available_mb(v.free_count, v.speculative_count, v.external_page_count, v.purgeable_count,
                            uint64_t(vm_kernel_page_size));
#else
  return mem_available_mb("/proc/meminfo");
#endif
}

inline std::string gb(size_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f GB", bytes / 1e9);
  return b;
}

// What a server start plans to hold: its weights, its sessions and the rest it allocates (scratch); the CUDA plan
// (admission.hpp) adds the KV page pool and the prefix KV store.
struct MemoryPlan {
  size_t weights = 0, per_session = 0, sessions = 0, scratch = 0;
  int session_count = 0;
  // P4b: the KV page pool (its pages and the reserved page 0), and the pages it hands out; 0 without --kv-pages.
  size_t kv_pool = 0;
  long kv_pool_pages = 0;
  // P4f: the prefix KV store's arena with the page pool (allocated before the pool, from the same budget); 0 flat.
  size_t store = 0;
  size_t total() const { return weights + sessions + scratch + kv_pool + store; }
};

// The bytes of the *.safetensors files in a checkpoint directory (what the engine uploads, within a few percent).
inline size_t checkpoint_bytes(const std::string& dir) {
  size_t n = 0;
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return 0;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec))
    if (e.path().extension() == ".safetensors") n += std::filesystem::file_size(e.path(), ec);
  return n;
}

// Why the plan cannot start on a host with `avail_mb` available and `reserve_mb` to keep; empty when it can.
inline std::string refuse_start(const MemoryPlan& p, long avail_mb, long reserve_mb) {
  if (avail_mb < 0) return "";  // no /proc/meminfo: nothing to judge by
  const long need_mb = static_cast<long>(p.total() >> 20);
  if (need_mb + reserve_mb <= avail_mb) return "";
  std::ostringstream o;
  o << "ragon-serve would need " << gb(p.total()) << " (weights " << gb(p.weights) << ", " << p.session_count
    << " sessions x " << gb(p.per_session) << ", scratch " << gb(p.scratch);
  if (p.kv_pool) o << ", KV page pool " << gb(p.kv_pool);
  if (p.store) o << ", prefix KV store " << gb(p.store);
  o << ") and keep " << reserve_mb
    << " MB free, but only " << avail_mb << " MB of host memory is available: short by "
    << (need_mb + reserve_mb - avail_mb) << " MB. Use fewer --sessions, a smaller --max-context, or stop what else "
    << "holds the memory (another model server?).";
  return o.str();
}

// The 503 a generation request gets while the host is below the admission reserve; empty when it may run.
inline std::string refuse_request(long avail_mb, long reserve_mb) {
  if (avail_mb < 0 || avail_mb >= reserve_mb) return "";
  std::ostringstream o;
  o << "host memory low: " << avail_mb << " MB available, below the " << reserve_mb
    << " MB this server keeps free; the request was not started (retry later)";
  return o.str();
}

}  // namespace ragon::serve
