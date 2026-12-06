// Stage timers (RAGON_METAL_TIMERS=FILE): where each request's time goes, per stage, on the GPU and on the host,
// one JSON line per request appended to FILE (the line: stage_dump.hpp). Unset: Queue::tm is null and every hook
// below is one test of that pointer, so the engine issues exactly the Metal calls of an untimed build.
//
// GPU: every compute and blit encoder carries a counter-sample attachment (its start and end timestamps; Apple
// GPUs sample at encoder boundaries only, not per dispatch), and Queue::encoder() opens a new encoder whenever the
// wanted stage (phase, op, layer, request) differs from the open one's, so each encoder's time is one stage's. No
// sync is added and concurrent encoders keep their overlaps; an extra encoder costs about 4 us of GPU time on an
// M5 Pro. The samples are read when Queue retires the command buffer (wait_for, sync), with its GPU start and end
// (busy time, and the idle time since the buffer retired before it).
// Host: spans on the steady clock, also os_signpost intervals (subsystem ai.dreamference.ragon, category stages)
// for Instruments.
// Objective-C++ only: include it from .mm files.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <os/signpost.h>

#include <chrono>
#include <cstdio>
#include <deque>
#include <map>
#include <vector>

#include "backend/metal/stage_dump.hpp"

namespace ragon::metal {

class Timers {
 public:
  // nullptr when RAGON_METAL_TIMERS is unset; dies when FILE cannot be opened for appending.
  static Timers* open(id<MTLDevice> dev);

  StageKey want;  // where the next encoders' time goes
  bool stale() const { return want != open_; }
  id<MTLComputeCommandEncoder> compute(id<MTLCommandBuffer> cb, MTLDispatchType type);
  id<MTLBlitCommandEncoder> blit(id<MTLCommandBuffer> cb);
  void committed(id<MTLCommandBuffer> cb);  // the encoders since the last commit are cb's
  void retired(id<MTLCommandBuffer> cb);    // cb completed: its samples into its requests' records

  // The request whose turn it is: later encoders and host spans are its.
  void use(long req) {
    want.req = req;
    StageAcc& a = acc_[req];
    if (a.t0 == 0) a.t0 = host_s();
  }
  void host(Span s, double sec) { acc_[want.req].host(s, sec); }
  void ane(double ms) {
    StageAcc& a = acc_[want.req];
    ++a.ane_layers;
    a.ane_s += ms * 1e-3;
  }
  // Now on the clock of the command buffers' GPUStartTime and GPUEndTime (mach_absolute_time in seconds).
  static double host_s() {
    static const double k = [] {
      mach_timebase_info_data_t tb;
      mach_timebase_info(&tb);
      return double(tb.numer) / double(tb.denom) * 1e-9;
    }();
    return double(mach_absolute_time()) * k;
  }
  // Writes r's line and forgets it; every command buffer that holds r's work must have retired.
  void finish(StageRequest r);

  os_log_t log = nullptr;

 private:
  Timers() = default;
  struct Rec {
    int sb;
    uint32_t idx;
    StageKey key;
  };
  struct Cb {
    id<MTLCommandBuffer> cb;
    std::vector<Rec> recs;
  };
  struct Sb {
    id<MTLCounterSampleBuffer> b;
    int live = 0;  // records not yet read
  };
  std::pair<int, uint32_t> sample_pair();
  void read(Cb& c);
  void calibrate();

  id<MTLDevice> dev_ = nil;
  id<MTLCounterSet> set_ = nil;
  FILE* f_ = nullptr;
  StageKey open_{Phase::kCount};  // the open encoder's (kCount: none)
  std::vector<Sb> sbs_;
  std::vector<int> free_;
  int cur_ = -1;
  uint32_t next_ = 0;
  std::vector<Rec> pending_;
  std::deque<Cb> inflight_;
  double prev_end_ = 0;
  std::map<long, StageAcc> acc_;
  MTLTimestamp c0_ = 0, g0_ = 0;
  uint64_t u0_ = 0;
  double tick_ns_ = 1.0;  // GPU timestamp ticks to nanoseconds (1 on the M5: the host clock's nanoseconds)
};

// The stage of a scope: sets the wanted phase, op and/or layer and restores the previous ones at the end (the
// request stays the turn holder's). Nothing when t is null. An encoder held in a local variable across a scope
// that changes the stage is ended under it: fetch Queue::encoder() again after such a scope.
// The LM head and the drafter's context (head, draft_kv) keep their op through the matmuls, norms and copies
// they run; inside any other op a scope's op replaces it.
class Stage {
 public:
  Stage(Timers* t, Op op) : t_(t) {
    if (t_) prev_ = t_->want, t_->want.op = prev_.op == Op::head || prev_.op == Op::draft_kv ? prev_.op : op;
  }
  Stage(Timers* t, Op op, int layer) : t_(t) {
    if (t_) prev_ = t_->want, t_->want.op = op, t_->want.layer = int16_t(layer);
  }
  Stage(Timers* t, Phase p) : t_(t) {
    if (t_) prev_ = t_->want, t_->want.phase = p, t_->want.op = Op::other;
  }
  ~Stage() {
    if (t_) {
      const long req = t_->want.req;
      t_->want = prev_;
      t_->want.req = req;
    }
  }
  Stage(const Stage&) = delete;
  Stage& operator=(const Stage&) = delete;

 private:
  Timers* t_;
  StageKey prev_;
};

// A host span of the scope (steady clock, and an os_signpost interval). Nothing when t is null.
class HostSpan {
 public:
  HostSpan(Timers* t, Span s);
  ~HostSpan();
  HostSpan(const HostSpan&) = delete;
  HostSpan& operator=(const HostSpan&) = delete;

 private:
  Timers* t_;
  Span s_;
  std::chrono::steady_clock::time_point t0_;
  os_signpost_id_t id_ = OS_SIGNPOST_ID_NULL;
};

}  // namespace ragon::metal
