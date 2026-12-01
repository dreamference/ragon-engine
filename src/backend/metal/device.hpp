// The Metal device layer (BACKEND §8): one MTLDevice, one command queue, pipelines compiled at open from the
// embedded MSL (kernels.metal), and an encoder that collects every dispatch of a step into one command buffer.
// Objective-C++ only: include it from .mm files.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <string>
#include <vector>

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

struct Queue {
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
  // RAGON_METAL_PROF=7 (measurement only): while set, every commit appends its buffer and the host time of the commit
  // (steady clock, the base of GPUStartTime); adds no wait, one pointer test a commit when unset.
  std::vector<std::pair<id<MTLCommandBuffer>, double>>* trace = nullptr;
  // Residency: every buffer the engine makes or wraps (weights, KV, states, scratch) is listed weakly in made; the
  // residency set attached to the queue holds the live ones, so the OS keeps them wired between requests instead
  // of paging the mappings back in on the first steps after an idle or a long prefill.
  id<MTLResidencySet> rset = nil;
  std::vector<__weak id<MTLBuffer>> made;
  size_t made_in_set = 0;  // made.size() when the set was last built
  double kept_at = 0;      // host time of the last residency request

  // Opens the default device and compiles the kernels with safe math (no fast-math: correctness first).
  void open();
  // The pipeline of a kernel; GEMV kernels are specialized by the function constant kRows.
  id<MTLComputePipelineState> pipe(const char* name, uint32_t rows = 0, uint32_t fold = 0);  // fold bit 1: kFoldIn, bit 2: kFoldOut
  // The threadgroup size a fixed-size dispatch of kernel name gets: want when the pipeline allows it; else, when
  // shrink, the pipeline's limit rounded down to whole simdgroups (the kernel must read threads_per_threadgroup);
  // else the engine stops: a dispatch above maxTotalThreadsPerThreadgroup is invalid and computes garbage
  // (the M2 Ultra caps topk16_rows at 832 threads where the M5 allows 1024).
  uint32_t threads(const char* name, uint32_t want, bool shrink = false);
  View alloc(size_t bytes);  // shared storage, zeroed
  void track(id<MTLBuffer> b) { if (rset) made.push_back(b); }  // a buffer made outside alloc (a wrapped checkpoint shard)
  // Rebuilds the residency set from the live buffers when any were made since the last build (a replaced buffer
  // drops out: the list is weak), then asks for residency; at most once in 5 ms (the OS may let a resident set's
  // pages go cold while no request names it). Called at each commit: the first commit of a request after an idle
  // asks again.
  void keep_resident();
  id<MTLComputeCommandEncoder> encoder();
  id<MTLComputeCommandEncoder> pre(id<MTLComputeCommandEncoder> e) {
    if (conc_enc_ && !first_ && !overlap_) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    first_ = overlap_ = false;
    return e;
  }
  void overlap() { overlap_ = true; }  // the next dispatch needs no barrier (concurrent encoders only)
  // Ends the encoder and commits without waiting, so the GPU starts while the caller encodes the rest.
  void flush();
  // Waits for the flushed buffer b and retires it with every buffer committed before it (one queue: they complete
  // in commit order); dies on a buffer error.
  void wait_for(id<MTLCommandBuffer> b);
  // Ends the encoder, commits and waits; returns the GPU time of the buffer in seconds (with flushed buffers before
  // it: from the first one's start to the last one's end).
  double sync();
  // Encodes a GPU copy of bytes from src to dst into the current command buffer (a blit pass between the compute
  // encoders, ordered with them; multiples of 4 bytes). Nothing runs before the next flush() or sync().
  void copy(View src, View dst, size_t bytes);
};

// Measures on this GPU the per-thread element layouts kernels.metal hard-codes (kernel layout_probe): returns the
// attn_flash2 variant whose layout matches (0: the Apple 9/10 layout, 1: the M2 pair layout, -1: neither) and sets
// *g8 to whether the simdgroup 8x8 thread_elements map is the one gemv8 assumes. Layouts are implementation-defined
// and differ between GPU generations, so the engine checks them instead of trusting the chip name.
int probe_layouts(Queue& q, bool* g8);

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
