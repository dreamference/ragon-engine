// The Metal device layer (BACKEND §8): one MTLDevice, one command queue, pipelines compiled at open from the
// embedded MSL (kernels.metal), and an encoder that collects every dispatch of a step into one command buffer.
// Objective-C++ only: include it from .mm files.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "backend/metal/device_messages.hpp"
#include "backend/metal/types.hpp"

namespace ragon::metal {

// A device buffer and a byte offset into it (a tensor inside a mapped checkpoint shard, or a whole allocation).
struct View {
  id<MTLBuffer> buf = nil;
  size_t off = 0;
  bool empty() const { return buf == nil; }
  View at(size_t bytes) const { return {buf, off + bytes}; }
  template <class T>
  T* host() const {  // unified memory: the CPU reads and writes shared buffers directly
    return reinterpret_cast<T*>(static_cast<char*>([buf contents]) + off);
  }
};

// Bits of Queue::pipe's `variant`. kPackedWeights: the weights sit at a 4-byte boundary, not a 16-byte one.
constexpr uint32_t kFoldNormIn = 1, kFoldNormOut = 2, kPackedWeights = 4;

// The buffers it names stay locked in memory until it goes, whatever else still holds them. An owner's first member, so that
// one half made gives back what it had locked.
class Lease {
 public:
  Lease() = default;
  Lease(Lease&& o) noexcept : buffers_(std::exchange(o.buffers_, {})) {}
  Lease& operator=(Lease&& o) noexcept {
    std::swap(buffers_, o.buffers_);
    return *this;
  }
  ~Lease();
  // Locks n bytes at p, `b`'s own, for as long as this lives; false when the system refuses. Throws with nothing locked.
  bool lock(id<MTLBuffer> b, const void* p, size_t n, const DeviceMessages& messages);

 private:
  std::vector<id<MTLBuffer>> buffers_;
};

struct Queue {
  Queue() = default;
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;
  ~Queue();
  DeviceMessages messages;
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  std::vector<id<MTLCommandBuffer>> flushed;
  std::map<std::string, id<MTLComputePipelineState>> pipes;
  // concurrent: encoders opened from now on run their dispatches concurrently, with a buffer barrier before each
  // dispatch (pre()) unless overlap() marked it independent of the dispatches since the last barrier.
  bool concurrent = false;
  bool conc_enc_ = false, first_ = true, overlap_ = false;  // conc_enc_: the open encoder is concurrent

  // Opens the default device and compiles the kernels with safe math (no fast-math: correctness first): kernels.metal, or
  // `source` for a queue of its own kernels (the vision tower's, which a server without pictures never compiles).
  void open(const char* source = nullptr);
  // The pipeline of a kernel; GEMV kernels are specialized by the function constant kRows.
  id<MTLComputePipelineState> pipe(const char* name, uint32_t rows = 0, uint32_t variant = 0);
  // The threadgroup size a fixed-size dispatch of kernel name gets: want when the pipeline allows it; else, when
  // shrink, the pipeline's limit rounded down to whole simdgroups (the kernel must read threads_per_threadgroup);
  // else the engine stops: a dispatch above maxTotalThreadsPerThreadgroup is invalid and computes garbage
  // (the M2 Ultra caps topk16_rows at 832 threads where the M5 allows 1024).
  uint32_t threads(const char* name, uint32_t want, bool shrink = false);
  View alloc(size_t bytes);  // shared storage, zeroed and locked (wire)
  // What alloc may still take, in whole 16 KiB pages; a buffer over it throws std::length_error and is not made. A Mac
  // stage of the advisor chain sets it to the memory it was admitted with; by default there is no limit.
  size_t room = SIZE_MAX;
  // Who unlocks the buffers alloc makes; by default nobody does, and they stay locked while the process lives.
  Lease* lease = nullptr;
  // Locks [p, p+n) in memory (mlock): every buffer and every in-place weight page. Unlocked, macOS hands the pages a
  // slot has not touched yet to other processes and a GPU pass takes them back at once (on the M2 Ultra under a
  // ballast: ~13 GB in one pass, while the ballast had pushed available memory to 12 GB), so the start's plan would
  // not be held; locked, the 4 x 262,144 server holds its ~95 GB from the start at the same speed.
  static bool wire(const void* p, size_t n, const DeviceMessages& messages = {});  // false: the system refused
  // Unlocks a buffer the model drops while loading (Model::to_q4: the FP8 source of a Q4 projection, wrapped in place,
  // whose file pages would otherwise stay locked beside the Q4 copy: about half the projections' bytes again).
  static void unwire(const View& v);
  static size_t wired_bytes, wire_refused_bytes;
  id<MTLComputeCommandEncoder> encoder();
  id<MTLComputeCommandEncoder> pre(id<MTLComputeCommandEncoder> e) {
    if (conc_enc_ && !first_ && !overlap_) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    first_ = overlap_ = false;
    return e;
  }
  void overlap() { overlap_ = !strict; }  // the next dispatch needs no barrier (concurrent encoders only)
  void overlap_now() { overlap_ = true; }  // the same in strict mode
  // strict: overlap() is ignored, so a concurrent encoder keeps a barrier before every dispatch but overlap_now()'s
  bool strict = false;
  // Ends the encoder and commits without waiting, so the GPU starts while the caller encodes the rest.
  void flush();
  // Waits for the flushed buffer b and retires it with every buffer committed before it (one queue: they complete
  // in commit order); dies on a buffer error.
  void wait_for(id<MTLCommandBuffer> b);
  // Ends the encoder, commits and waits; returns the GPU time of the buffer in seconds (with flushed buffers before
  // it: from the first one's start to the last one's end).
  double sync();
  // After an exception: drops what is encoded and what Metal did not take, and waits for what it took, whatever its
  // end, so that its buffers can be used again or go; a wait that raises is not passed on. For an owner that lives on
  // (the vision tower); no other queue calls it.
  void abandon();
  // Encodes a GPU copy of bytes from src to dst into the current command buffer (a blit pass between the compute
  // encoders, ordered with them; multiples of 4 bytes). Nothing runs before the next flush() or sync().
  void copy(View src, View dst, size_t bytes);

 private:
  void end_encoding();
};

// While it lives, `lease` owns what the queue's alloc locks.
class Leased {
 public:
  Leased(Queue& q, Lease& lease) : q_(q), before_(std::exchange(q.lease, &lease)) {}
  ~Leased() { q_.lease = before_; }
  Leased(const Leased&) = delete;
  Leased& operator=(const Leased&) = delete;

 private:
  Queue& q_;
  Lease* before_;
};

// Measures on this GPU the per-thread element layouts kernels.metal hard-codes (kernel layout_probe): returns the
// attn_flash2 variant whose layout matches (0: the M5 layout, 1: the pair layout of M2 and M4, -1: neither) and sets
// *g8 to whether the simdgroup 8x8 thread_elements map is the one gemv8 assumes. Layouts are implementation-defined
// and differ between GPU generations, so the engine checks them instead of trusting the chip name.
int probe_layouts(Queue& q, bool* g8);
// attn_flash2w's 64x128 QK^T element map holds on this GPU (layout_probe_w)
bool probe_w128(Queue& q);
// This GPU's Apple family (8: M2, 9: M3 and M4, 10: M5), 0 when it reports none.
int gpu_family(Queue& q);

// Sets buffers 0..n-1 from views and the trailing argument struct (if any) with setBytes.
inline void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<View> vs) {
  NSUInteger i = 0;
  for (const View& v : vs) [e setBuffer:v.buf offset:v.off atIndex:i++];
}
template <class A>
inline void bind_args(id<MTLComputeCommandEncoder> e, NSUInteger index, const A& a) {
  [e setBytes:&a length:sizeof(A) atIndex:index];
}

}  // namespace ragon::metal
