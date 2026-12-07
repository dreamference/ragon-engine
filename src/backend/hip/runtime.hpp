// The HIP backend's runtime calls (BACKEND §5.2, §7): the same ragon::gpu names as backend/cuda/runtime.hpp, each the
// HIP call of the same meaning (TheRock 10.0.0's hip_runtime_api.h has every one). Green contexts have no HIP twin
// and stay out of this layer: the engine keeps one context and priority streams on HIP (§4, kGreenContexts false).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdlib>

#include "backend/hip/types.hpp"
#include "backend/mem_track.hpp"

namespace ragon::gpu {

using Error = hipError_t;
using Event = hipEvent_t;
using Graph = hipGraph_t;
using GraphExec = hipGraphExec_t;
using MemPool = hipMemPool_t;
using MemPoolProps = hipMemPoolProps;
using CopyKind = hipMemcpyKind;
using CaptureStatus = hipStreamCaptureStatus;
using CaptureMode = hipStreamCaptureMode;
using PoolAttr = hipMemPoolAttr;

inline constexpr Error kSuccess = hipSuccess;
inline constexpr Error kNotReady = hipErrorNotReady;  // an event query on work not yet done
inline constexpr CopyKind kH2D = hipMemcpyHostToDevice;
inline constexpr CopyKind kD2H = hipMemcpyDeviceToHost;
inline constexpr CopyKind kD2D = hipMemcpyDeviceToDevice;
inline constexpr unsigned kEventDisableTiming = hipEventDisableTiming;
inline constexpr unsigned kStreamNonBlocking = hipStreamNonBlocking;
inline constexpr unsigned kHostAllocDefault = hipHostMallocDefault;
inline constexpr CaptureMode kCaptureThreadLocal = hipStreamCaptureModeThreadLocal;
inline constexpr CaptureStatus kCaptureNone = hipStreamCaptureStatusNone;
// No node priorities on HIP (AMD inventory row 71): the step graphs instantiate without them; the fork stream keeps
// its stream priority.
inline constexpr unsigned long long kGraphNodePriority = 0;
inline constexpr PoolAttr kPoolReleaseThreshold = hipMemPoolAttrReleaseThreshold;
inline constexpr hipMemAllocationType kAllocPinned = hipMemAllocationTypePinned;
inline constexpr hipMemLocationType kLocationDevice = hipMemLocationTypeDevice;

// Errors
inline Error last_error() { return hipGetLastError(); }
inline const char* error_string(Error e) { return hipGetErrorString(e); }

// Device and memory
inline Error device_sync() { return hipDeviceSynchronize(); }
inline Error get_device(int* d) { return hipGetDevice(d); }
#ifdef _WIN32
// The device's free and total memory from the DXGI budget (AMD §1.1, :400): hipMemGetInfo over-reports under WDDM.
// free = the adapter's local budget less its current usage, total = the budget (backend/hip/mem_info.cpp).
Error mem_info(size_t* free_b, size_t* total_b);
// The device's own memory, which is not the host's: on an integrated GPU with a carve-out its dedicated segment, which
// the device's allocations take first (total = DXGI's dedicated video memory, free = total less what every process
// holds there, 65,360 MB on a 64 GiB carve-out); total 0 when it cannot be read. hipMemGetInfo and the budget above
// count shared memory too and are per process, so neither is it.
Error own_memory(size_t* free_b, size_t* total_b);
#else
inline Error mem_info(size_t* free_b, size_t* total_b) { return hipMemGetInfo(free_b, total_b); }
// The device's own memory: the amdgpu driver's VRAM of the device's PCI function, on an integrated GPU the carve-out
// the firmware reserves (64 GiB on a 128 GB Strix Halo, which MemTotal leaves out), total less what every process
// holds there (backend/hip/mem_info.cpp); total 0 when it cannot be read.
Error own_memory(size_t* free_b, size_t* total_b);
#endif
template <typename T>
inline Error device_alloc(T** p, size_t bytes) {  // counted (backend/mem_track.hpp), as every funnel below
  const Error e = hipMalloc(reinterpret_cast<void**>(p), bytes);
  if (e == hipSuccess) mem::on_alloc(*p, bytes, mem::Kind::device);
  return e;
}
inline Error device_free(void* p) {
  mem::on_free(p);
  return hipFree(p);
}
inline Error host_alloc(void** p, size_t bytes, unsigned flags) {
  const Error e = hipHostMalloc(p, bytes, flags);
  if (e == hipSuccess) mem::on_alloc(*p, bytes, mem::Kind::pinned);
  return e;
}
inline Error host_free(void* p) {
  mem::on_free(p);
  return hipHostFree(p);
}
inline Error free_async(void* p, Stream s) {
  mem::on_free(p);
  return hipFreeAsync(p, s);
}
inline Error pool_create(MemPool* pool, const MemPoolProps* props) { return hipMemPoolCreate(pool, props); }
inline Error pool_set_attribute(MemPool pool, PoolAttr a, void* v) { return hipMemPoolSetAttribute(pool, a, v); }
inline Error pool_destroy(MemPool pool) { return hipMemPoolDestroy(pool); }
inline Error pool_alloc_async(void** p, size_t bytes, MemPool pool, Stream s) {
  const Error e = hipMallocFromPoolAsync(p, bytes, pool, s);
  if (e == hipSuccess) mem::on_alloc(*p, bytes, mem::Kind::pool);
  return e;
}

// Copies and fills. The fills are a kernel (backend/hip/fill.cu), not hipMemset: on gfx1151 under Windows hipMemset
// fills at about 0.4 GB/s. Same ordering as hipMemset(Async): queued on the stream (memset_sync on the null stream).
Error fill_bytes(void* p, int v, size_t bytes, Stream s);
inline Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind k) { return hipMemcpy(dst, src, bytes, k); }
inline Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind k, Stream s) {
  return hipMemcpyAsync(dst, src, bytes, k, s);
}
inline Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                              CopyKind k, Stream s) {
  return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, k, s);
}
// A fill done when it returns, by the fill kernel (fill_bytes). An unsynchronised fill orders only the null stream,
// which the engine's non-blocking streams do not wait for: the 4.3 GB KV pool's start-up fill on Windows was still
// running when the first prefill wrote its KV, and zeroed part of it (tests/memset_order_tests.cu).
inline Error memset_sync(void* p, int v, size_t bytes) {
  const Error e = fill_bytes(p, v, bytes, nullptr);
  return e != hipSuccess ? e : hipStreamSynchronize(nullptr);
}
inline Error memset_async(void* p, int v, size_t bytes, Stream s) { return fill_bytes(p, v, bytes, s); }
inline Error copy_d2d_async(void* dst, const void* src, size_t bytes, Stream s) {
  return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, s);
}

// Streams
inline Error stream_create(Stream* s, unsigned flags) {
  const Error e = hipStreamCreateWithFlags(s, flags);
  if (e == hipSuccess) mem::on_handle(mem::Handle::stream, 1);
  return e;
}
inline Error stream_create_priority(Stream* s, unsigned flags, int priority) {
  const Error e = hipStreamCreateWithPriority(s, flags, priority);
  if (e == hipSuccess) mem::on_handle(mem::Handle::stream, 1);
  return e;
}
inline Error stream_priority_range(int* least, int* greatest) {
  return hipDeviceGetStreamPriorityRange(least, greatest);
}
inline Error stream_destroy(Stream s) {
  mem::on_handle(mem::Handle::stream, -1);
  return hipStreamDestroy(s);
}
// The decode step's waits after a graph (w5, TheRock #8786 on gfx1151/Windows): hipStreamSynchronize returns ~0.7 ms
// after a large graph has finished, and the graph's last batch reaches the GPU only at a sync or a query.
// RAGON_HIP_GRAPH_KICK: graph_launch queries the stream once right after hipGraphLaunch (the batch goes out at once).
// RAGON_HIP_SYNC_SPIN: the first stream_sync of a stream after a graph launch on it waits by querying the stream in a
// loop instead (one host core busy for the wait). Every other sync (prefill, copies) blocks as before. The macros
// are the defaults; the environment variables of the same names (0 or 1) override them at start, for an A/B in one build.
#ifndef RAGON_HIP_GRAPH_KICK
#define RAGON_HIP_GRAPH_KICK 0
#endif
#ifndef RAGON_HIP_SYNC_SPIN
#define RAGON_HIP_SYNC_SPIN 0
#endif
inline bool hip_switch(const char* name, bool def) {
  const char* e = std::getenv(name);
  return e && *e ? std::atoi(e) != 0 : def;
}
inline bool graph_kick() {
  static const bool on = hip_switch("RAGON_HIP_GRAPH_KICK", RAGON_HIP_GRAPH_KICK != 0);
  return on;
}
inline bool sync_spin() {
  static const bool on = hip_switch("RAGON_HIP_SYNC_SPIN", RAGON_HIP_SYNC_SPIN != 0);
  return on;
}
inline thread_local hipStream_t after_graph = nullptr;  // the stream a graph was last launched on (while armed)
inline thread_local bool after_graph_armed = false;      // a graph launch on after_graph not yet synced
inline Error stream_sync(Stream s) {
  if (after_graph_armed && s == after_graph) {
    after_graph_armed = false;
    if (sync_spin()) {
      Error e;
      while ((e = hipStreamQuery(s)) == hipErrorNotReady) {
      }
      return e;
    }
  }
  return hipStreamSynchronize(s);
}
inline Error stream_wait_event(Stream s, Event e, unsigned flags) { return hipStreamWaitEvent(s, e, flags); }

// Events
inline Error event_create(Event* ev) {
  const Error e = hipEventCreate(ev);
  if (e == hipSuccess) mem::on_handle(mem::Handle::event, 1);
  return e;
}
inline Error event_create_flags(Event* ev, unsigned flags) {
  const Error e = hipEventCreateWithFlags(ev, flags);
  if (e == hipSuccess) mem::on_handle(mem::Handle::event, 1);
  return e;
}
inline Error event_destroy(Event ev) {
  mem::on_handle(mem::Handle::event, -1);
  return hipEventDestroy(ev);
}
inline Error event_record(Event e, Stream s) { return hipEventRecord(e, s); }
inline Error event_sync(Event e) { return hipEventSynchronize(e); }
inline Error event_query(Event e) { return hipEventQuery(e); }
inline Error event_elapsed(float* ms, Event start, Event end) { return hipEventElapsedTime(ms, start, end); }

// Graphs (stream capture)
inline Error capture_begin(Stream s, CaptureMode mode) { return hipStreamBeginCapture(s, mode); }
inline Error capture_end(Stream s, Graph* g) { return hipStreamEndCapture(s, g); }
inline Error is_capturing(Stream s, CaptureStatus* status) { return hipStreamIsCapturing(s, status); }
inline Error graph_instantiate(GraphExec* exec, Graph g, unsigned long long flags) {
  const Error e = hipGraphInstantiateWithFlags(exec, g, flags);
  if (e == hipSuccess) mem::on_handle(mem::Handle::graph_exec, 1);
  return e;
}
inline Error graph_launch(GraphExec exec, Stream s) {
  const Error e = hipGraphLaunch(exec, s);
  if (e != hipSuccess) return e;
  after_graph = s, after_graph_armed = true;
  if (graph_kick()) (void)hipStreamQuery(s);  // NotReady is the expected answer
  return e;
}
inline Error graph_destroy(Graph g) { return hipGraphDestroy(g); }
inline Error graph_exec_destroy(GraphExec exec) {
  mem::on_handle(mem::Handle::graph_exec, -1);
  return hipGraphExecDestroy(exec);
}

}  // namespace ragon::gpu
