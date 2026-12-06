#include "backend/metal/timers.hpp"

#include <time.h>

#include <algorithm>
#include <cstdlib>

namespace ragon::metal {

namespace {

// A counter sample buffer holds at most 4096 timestamps (32 KiB) on an M5 Pro: 2048 encoders a buffer.
constexpr uint32_t kSamples = 4096;

[[noreturn]] void die(const char* what) {
  std::fprintf(stderr, "metal timers: %s\n", what);
  std::exit(2);
}

}  // namespace

Timers* Timers::open(id<MTLDevice> dev) {
  const char* path = std::getenv("RAGON_METAL_TIMERS");
  if (!path || !*path) return nullptr;
  if (std::getenv("RAGON_METAL_PROF")) die("RAGON_METAL_TIMERS and RAGON_METAL_PROF exclude each other");
  if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
    die("this GPU has no counter sampling at encoder boundaries");
  Timers* t = new Timers();  // lives as long as the process (the Queue that holds it does)
  for (id<MTLCounterSet> s in [dev counterSets])
    if ([[s name] isEqualToString:MTLCommonCounterSetTimestamp]) t->set_ = s;
  if (!t->set_) die("this GPU has no timestamp counter set");
  t->f_ = std::fopen(path, "a");
  if (!t->f_) die("cannot open the RAGON_METAL_TIMERS file for appending");
  t->dev_ = dev;
  t->log = os_log_create("ai.dreamference.ragon", "stages");
  [dev sampleTimestamps:&t->c0_ gpuTimestamp:&t->g0_];
  t->u0_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  std::fprintf(stderr, "metal timers: on, one line a request into %s\n", path);
  return t;
}

std::pair<int, uint32_t> Timers::sample_pair() {
  if (cur_ < 0 || next_ + 2 > kSamples) {
    if (cur_ >= 0 && sbs_[size_t(cur_)].live == 0) free_.push_back(cur_);
    if (!free_.empty()) {
      cur_ = free_.back();
      free_.pop_back();
    } else {
      MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
      d.counterSet = set_;
      d.storageMode = MTLStorageModeShared;
      d.sampleCount = kSamples;
      NSError* err = nil;
      id<MTLCounterSampleBuffer> b = [dev_ newCounterSampleBufferWithDescriptor:d error:&err];
      if (!b) die(err ? [[err localizedDescription] UTF8String] : "counter sample buffer");
      sbs_.push_back({b, 0});
      cur_ = int(sbs_.size()) - 1;
    }
    next_ = 0;
  }
  const uint32_t i = next_;
  next_ += 2;
  ++sbs_[size_t(cur_)].live;
  return {cur_, i};
}

id<MTLComputeCommandEncoder> Timers::compute(id<MTLCommandBuffer> cb, MTLDispatchType type) {
  const auto [s, i] = sample_pair();
  MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
  d.dispatchType = type;
  d.sampleBufferAttachments[0].sampleBuffer = sbs_[size_t(s)].b;
  d.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
  d.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
  pending_.push_back({s, i, want});
  open_ = want;
  return [cb computeCommandEncoderWithDescriptor:d];
}

id<MTLBlitCommandEncoder> Timers::blit(id<MTLCommandBuffer> cb) {
  const auto [s, i] = sample_pair();
  MTLBlitPassDescriptor* d = [MTLBlitPassDescriptor blitPassDescriptor];
  d.sampleBufferAttachments[0].sampleBuffer = sbs_[size_t(s)].b;
  d.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
  d.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
  StageKey k = want;
  k.op = Op::copy;
  pending_.push_back({s, i, k});
  open_ = StageKey{Phase::kCount};
  return [cb blitCommandEncoderWithDescriptor:d];
}

void Timers::committed(id<MTLCommandBuffer> cb) {
  inflight_.push_back({cb, std::move(pending_)});
  pending_.clear();
  open_ = StageKey{Phase::kCount};
}

void Timers::retired(id<MTLCommandBuffer> cb) {
  // one queue: the buffers complete in commit order, so every buffer committed before cb has completed too
  const auto it = std::find_if(inflight_.begin(), inflight_.end(), [&](const Cb& c) { return c.cb == cb; });
  if (it == inflight_.end()) return;
  const size_t n = size_t(it - inflight_.begin()) + 1;
  for (size_t k = 0; k < n; ++k) {
    read(inflight_.front());
    inflight_.pop_front();
  }
}

void Timers::read(Cb& c) {
  const double st = [c.cb GPUStartTime], en = [c.cb GPUEndTime];
  const long req = c.recs.empty() ? want.req : c.recs.front().key.req;
  acc_[req].buffer(st, en, prev_end_);
  prev_end_ = std::max(prev_end_, en);
  for (size_t a = 0; a < c.recs.size();) {
    // a run of records in one sample buffer, read with one resolve
    size_t b = a + 1;
    while (b < c.recs.size() && c.recs[b].sb == c.recs[a].sb && c.recs[b].idx > c.recs[b - 1].idx) ++b;
    const uint32_t lo = c.recs[a].idx, hi = c.recs[b - 1].idx + 2;
    Sb& sb = sbs_[size_t(c.recs[a].sb)];
    NSData* data = [sb.b resolveCounterRange:NSMakeRange(lo, hi - lo)];
    const auto* v = data && [data length] >= (hi - lo) * sizeof(MTLCounterResultTimestamp)
                        ? static_cast<const MTLCounterResultTimestamp*>([data bytes])
                        : nullptr;
    for (size_t r = a; r < b; ++r) {
      const Rec& rec = c.recs[r];
      StageAcc& acc = acc_[rec.key.req];
      const uint64_t t0 = v ? v[rec.idx - lo].timestamp : 0, t1 = v ? v[rec.idx - lo + 1].timestamp : 0;
      if (!v || t0 == 0 || t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 < t0) ++acc.unsampled;
      else acc.stage(rec.key.phase, rec.key.op, rec.key.layer, double(t1 - t0) * tick_ns_ * 1e-9);
      if (--sb.live == 0 && rec.sb != cur_) free_.push_back(rec.sb);
    }
    a = b;
  }
}

void Timers::calibrate() {
  MTLTimestamp c1 = 0, g1 = 0;
  [dev_ sampleTimestamps:&c1 gpuTimestamp:&g1];
  const uint64_t u1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  // over at least a second the ratio is good to better than 1e-6
  if (g1 > g0_ && u1 - u0_ >= 1000000000ull) tick_ns_ = double(u1 - u0_) / double(g1 - g0_);
}

void Timers::finish(StageRequest r) {
  calibrate();
  r.tick_ns = tick_ns_;
  const std::string line = stage_line(r, acc_[r.req]);
  std::fprintf(f_, "%s\n", line.c_str());
  std::fflush(f_);
  acc_.erase(r.req);
  if (want.req == r.req) want.req = 0;
}

HostSpan::HostSpan(Timers* t, Span s) : t_(t), s_(s) {
  if (!t_) return;
  t0_ = std::chrono::steady_clock::now();
  id_ = os_signpost_id_generate(t_->log);
  switch (s_) {  // os_signpost names must be string literals
#define RAGON_SPAN(N) \
  case Span::N:       \
    os_signpost_interval_begin(t_->log, id_, #N); \
    break;
    RAGON_SPAN(start) RAGON_SPAN(turn_wait) RAGON_SPAN(sample) RAGON_SPAN(emit) RAGON_SPAN(gpu_wait)
    RAGON_SPAN(ane_wait) RAGON_SPAN(spec_draft) RAGON_SPAN(spec_verify) RAGON_SPAN(spec_accept)
#undef RAGON_SPAN
    default:
      break;
  }
}

HostSpan::~HostSpan() {
  if (!t_) return;
  switch (s_) {
#define RAGON_SPAN(N) \
  case Span::N:       \
    os_signpost_interval_end(t_->log, id_, #N); \
    break;
    RAGON_SPAN(start) RAGON_SPAN(turn_wait) RAGON_SPAN(sample) RAGON_SPAN(emit) RAGON_SPAN(gpu_wait)
    RAGON_SPAN(ane_wait) RAGON_SPAN(spec_draft) RAGON_SPAN(spec_verify) RAGON_SPAN(spec_accept)
#undef RAGON_SPAN
    default:
      break;
  }
  t_->host(s_, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());
}

}  // namespace ragon::metal
