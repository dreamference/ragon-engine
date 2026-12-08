// Adapted from Splash (github.com/incoai/splash) at 63603d4, Apache-2.0 (third_party/splash/LICENSE); changed: the
// shared-event request, completion handler and method signature check of runtime/ane/Program.mm (enqueue,
// kSignatures) and the retire rule of runtime/ane/Handoff.mm (bound, reached, expired, reported) rewritten for our
// _ANEInMemoryModel programs, one per layer, with objc_msgSend casts instead of declared protocols.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "backend/metal/ane_ffn.hpp"
#include "backend/metal/ane_plan.hpp"

namespace ragon::metal::ane {
namespace {
// A job that has not reported 2 s after the GPU raised its start value has failed: one evaluation takes 6-17 ms.
constexpr int64_t kBoundNs = 2'000'000'000;
constexpr unsigned kQos = 21;  // QOS_CLASS_DEFAULT (0x15), as the slices ran before the hand-off

// Each method this client sends, with the type encoding its cast below implies on arm64 (frame offsets removed). A
// method whose encoding differs takes or returns other types than cast, which a message would get wrong.
struct Signature {
  const char* owner;
  char kind;
  const char* selector;
  const char* types;
};
constexpr Signature kSignatures[] = {
    {"_ANEInMemoryModelDescriptor", '+', "modelWithMILText:weights:optionsPlist:", "@@:@@@"},
    {"_ANEInMemoryModel", '+', "inMemoryModelWithDescriptor:", "@@:@"},
    {"_ANEInMemoryModel", '-', "compileWithQoS:options:error:", "B@:I@^@"},
    {"_ANEInMemoryModel", '-', "loadWithQoS:options:error:", "B@:I@^@"},
    {"_ANEInMemoryModel", '-', "unloadWithQoS:error:", "B@:I^@"},
    {"_ANEInMemoryModel", '-', "evaluateWithQoS:options:request:error:", "B@:I@@^@"},
    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
    {"_ANERequest", '+',
     "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"
     "transactionHandle:",
     "@@:@@@@@@@@@"},
    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
    {"_ANEDeviceInfo", '+', "hasANE", "B@:"},
};

std::string strip_offsets(const char* t) {
  std::string s;
  for (; *t; ++t)
    if (*t < '0' || *t > '9') s += *t;
  return s;
}

// The first method of kSignatures this process lacks or declares otherwise, empty when all match.
std::string signature_mismatch() {
  for (const Signature& s : kSignatures) {
    Class c = NSClassFromString(@(s.owner));
    const std::string name = std::string(1, s.kind) + "[" + s.owner + " " + s.selector + "]";
    if (!c) return "the class " + std::string(s.owner) + " is missing";
    Method m = s.kind == '+' ? class_getClassMethod(c, sel_registerName(s.selector))
                             : class_getInstanceMethod(c, sel_registerName(s.selector));
    if (!m) return name + " is missing";
    if (strip_offsets(method_getTypeEncoding(m)) != s.types) return name + " has another type encoding";
  }
  return {};
}

id msg_desc(Class c, NSData* mil, NSDictionary* w) {
  return ((id(*)(id, SEL, id, id, id))objc_msgSend)(c, sel_registerName("modelWithMILText:weights:optionsPlist:"), mil, w, nil);
}
id msg_model(Class c, id d) { return ((id(*)(id, SEL, id))objc_msgSend)(c, sel_registerName("inMemoryModelWithDescriptor:"), d); }
BOOL msg_qos(id o, const char* s, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(o, sel_registerName(s), kQos, @{}, e);
}
BOOL msg_eval(id o, id req, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, id, id, NSError**))objc_msgSend)(o, sel_registerName("evaluateWithQoS:options:request:error:"), kQos, @{}, req, e);
}
BOOL msg_unload(id o, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, NSError**))objc_msgSend)(o, sel_registerName("unloadWithQoS:error:"), kQos, e);
}
IOSurfaceRef surface(size_t b) {
  return IOSurfaceCreate((__bridge CFDictionaryRef) @{
    (id)kIOSurfaceWidth : @(b), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
    (id)kIOSurfaceBytesPerRow : @(b), (id)kIOSurfaceAllocSize : @(b), (id)kIOSurfacePixelFormat : @0});
}
enum class Phase { Queued, Started, Done, Failed };
}  // namespace

struct Ffn::Impl {
  int hidden = 0, rows = 0;
  bool force_fail = false;
  Class desc_c = nil, model_c = nil, req_c = nil, obj_c = nil, sig_c = nil, wait_c = nil, events_c = nil;
  IOSurfaceRef in_s = nullptr, out_s = nullptr;
  id in_obj = nil, out_obj = nil;
  std::vector<id> models;  // per layer, nil when the layer has no slice
  id<MTLSharedEvent> event = nil;
  MTLSharedEventListener* listener = nil;
  // The hand-off's state, shared with the service's and the event's callbacks.
  std::mutex mu;
  std::condition_variable changed;
  uint64_t value = 0;  // the highest event value handed out
  std::map<uint64_t, Phase> jobs;  // by start value, until reported
  std::map<uint64_t, std::chrono::steady_clock::time_point> started;
  double last_ms = 0;
  // measurement (stats()): jobs reported, and their summed wait from queueing to the event and run from it to the report
  std::map<uint64_t, std::chrono::steady_clock::time_point> queued;
  long n_done = 0;
  double sum_wait_ms = 0, sum_run_ms = 0, max_run_ms = 0;
  bool retired = false;
  std::string why;

  void retire(const std::string& reason) {  // under mu
    if (!retired) {
      retired = true;
      why = reason;
      if (reason != "closed") std::fprintf(stderr, "metal model: the Neural Engine split stops: %s\n", reason.c_str());
    }
    event.signaledValue = value;  // every GPU wait passes; a later lower signal is ignored
    changed.notify_all();
  }
  static void reached(const std::shared_ptr<Impl>& p, uint64_t v) {
    {
      std::lock_guard<std::mutex> lk(p->mu);
      auto j = p->jobs.find(v);
      if (j == p->jobs.end() || j->second != Phase::Queued) return;
      j->second = Phase::Started;
      const auto now = std::chrono::steady_clock::now();
      p->started[v] = now;
      auto qd = p->queued.find(v);
      if (qd != p->queued.end()) {
        p->sum_wait_ms += std::chrono::duration<double, std::milli>(now - qd->second).count();
        p->queued.erase(qd);
      }
    }
    std::weak_ptr<Impl> w = p;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, kBoundNs), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      if (auto q = w.lock()) {
        std::lock_guard<std::mutex> lk(q->mu);
        auto j = q->jobs.find(v);
        if (j != q->jobs.end() && j->second == Phase::Started) {
          j->second = Phase::Failed;
          q->retire("an evaluation did not complete within 2 s");
        }
      }
    });
  }
  static void reported(const std::shared_ptr<Impl>& p, uint64_t v, bool ok, NSError* e) {
    std::lock_guard<std::mutex> lk(p->mu);
    auto j = p->jobs.find(v);
    if (j == p->jobs.end()) return;
    auto s = p->started.find(v);
    if (s != p->started.end()) {
      p->last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s->second).count();
      p->started.erase(s);
      ++p->n_done;
      p->sum_run_ms += p->last_ms;
      p->max_run_ms = std::max(p->max_run_ms, p->last_ms);
    }
    if (!ok && j->second != Phase::Failed)
      p->retire(std::string("an evaluation failed") + (e ? std::string(": ") + e.localizedDescription.UTF8String : ""));
    p->jobs.erase(j);
    p->changed.notify_all();
  }
};

Ffn::Ffn() : p_(std::make_shared<Impl>()) {}

Ffn::~Ffn() {
  if (!p_) return;
  {
    std::unique_lock<std::mutex> lk(p_->mu);
    p_->retire("closed");
    p_->changed.wait_for(lk, std::chrono::nanoseconds(kBoundNs), [&] { return p_->jobs.empty(); });
  }
  @autoreleasepool {
    for (id m : p_->models)
      if (m) {
        NSError* e = nil;
        msg_unload(m, &e);
      }
    p_->models.clear();
  }
  if (p_->in_s) CFRelease(p_->in_s);
  if (p_->out_s) CFRelease(p_->out_s);
}

std::unique_ptr<Ffn> Ffn::open(void* device, int hidden, int rows, bool force_fail, std::string* why) {
  std::unique_ptr<Ffn> f(new Ffn);
  Impl& p = *f->p_;
  p.hidden = hidden;
  p.rows = rows;
  p.force_fail = force_fail;
  @autoreleasepool {
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
      if (why) *why = "the ANE client library does not load";
      return nullptr;
    }
    const std::string bad = signature_mismatch();
    if (!bad.empty()) {
      if (why) *why = "the ANE client does not match: " + bad;
      return nullptr;
    }
    p.desc_c = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    p.model_c = NSClassFromString(@"_ANEInMemoryModel");
    p.req_c = NSClassFromString(@"_ANERequest");
    p.obj_c = NSClassFromString(@"_ANEIOSurfaceObject");
    p.sig_c = NSClassFromString(@"_ANESharedSignalEvent");
    p.wait_c = NSClassFromString(@"_ANESharedWaitEvent");
    p.events_c = NSClassFromString(@"_ANESharedEvents");
    if (!((BOOL(*)(id, SEL))objc_msgSend)(NSClassFromString(@"_ANEDeviceInfo"), sel_registerName("hasANE"))) {
      if (why) *why = "this machine has no Neural Engine";
      return nullptr;
    }
    p.event = [(__bridge id<MTLDevice>)device newSharedEvent];
    // The service shares the event by its Mach port, which an event the Metal validation layer wraps lacks.
    if (!p.event || ![(id)p.event respondsToSelector:NSSelectorFromString(@"eventPort")]) {
      if (why) *why = "the Neural Engine cannot share this Metal event (the validation layer wraps it)";
      return nullptr;
    }
    p.listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ragon.ane", DISPATCH_QUEUE_SERIAL)];
    const size_t bytes = size_t(hidden) * rows * 2;
    p.in_s = surface(bytes);
    p.out_s = surface(bytes);
    if (!p.in_s || !p.out_s) {
      if (why) *why = "IOSurface allocation failed";
      return nullptr;
    }
    p.in_obj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(p.obj_c, sel_registerName("objectWithIOSurface:"), p.in_s);
    p.out_obj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(p.obj_c, sel_registerName("objectWithIOSurface:"), p.out_s);
    if (!p.in_obj || !p.out_obj) {
      if (why) *why = "the ANE surface objects were not created";
      return nullptr;
    }
  }
  return f;
}

bool Ffn::add_layer(int layer, int ne, const uint16_t* gate, const uint16_t* up, const uint16_t* down, float gs, float us,
                    float ds, std::string* why) {
  Impl& p = *p_;
  if (p.force_fail) {
    if (why) *why = "compile forced to fail";
    return false;
  }
  const int H = p.hidden;
  std::vector<int8_t> qg(size_t(ne) * H), qu(size_t(ne) * H), qd(size_t(H) * ne);
  std::vector<uint16_t> sg(ne), su(ne), sd(H);
  // rows in 16 bands over the cores
  auto quant = [](const uint16_t* w, int rows, int cols, int8_t* q, uint16_t* s) {
    const int bands = 16, per = (rows + bands - 1) / bands;
    dispatch_apply(bands, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
      const int r0 = int(b) * per, r1 = std::min(rows, r0 + per);
      if (r0 < r1) quantize_rows(w + size_t(r0) * cols, r1 - r0, cols, q + size_t(r0) * cols, s + r0);
    });
  };
  quant(gate, ne, H, qg.data(), sg.data());
  quant(up, ne, H, qu.data(), su.data());
  quant(down, H, ne, qd.data(), sd.data());
  scale_rows(sg.data(), ne, gs);
  scale_rows(su.data(), ne, us);
  scale_rows(sd.data(), H, ds);
  const Blob blob = build_blob(H, ne, qg.data(), sg.data(), qu.data(), su.data(), qd.data(), sd.data());
  const std::string mil = fused_mil(H, ne, p.rows, blob);
  @autoreleasepool {
    NSData* milData = [NSData dataWithBytes:mil.data() length:mil.size()];
    NSData* wData = [NSData dataWithBytes:blob.bytes.data() length:blob.bytes.size()];
    id desc = msg_desc(p.desc_c, milData, @{@"@model_path/weights/w.bin" : @{@"offset" : @0, @"data" : wData}});
    id mdl = desc ? msg_model(p.model_c, desc) : nil;
    if (!mdl) {
      if (why) *why = "the ANE model object was not created";
      return false;
    }
    // The helper verifies model.mil and the weight file by hash in the model directory; the framework stages other
    // names, so we write the two files ourselves before the compile (without them: "verifyBundleAtPath: invalid model").
    NSString* dir = [mdl valueForKey:@"localModelPath"];
    NSFileManager* fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:[dir stringByAppendingString:@"/weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    if (![milData writeToFile:[dir stringByAppendingString:@"/model.mil"] atomically:NO] ||
        ![wData writeToFile:[dir stringByAppendingString:@"/weights/w.bin"] atomically:NO]) {
      if (why) *why = "cannot stage the model directory";
      return false;
    }
    NSError* err = nil;
    if (!msg_qos(mdl, "compileWithQoS:options:error:", &err) || !msg_qos(mdl, "loadWithQoS:options:error:", &err)) {
      if (why) *why = std::string("ANE compile or load: ") + (err ? err.localizedDescription.UTF8String : "failed");
      return false;
    }
    if (size_t(layer) >= p.models.size()) p.models.resize(layer + 1, nil);
    p.models[layer] = mdl;
  }
  return true;
}

void Ffn::drop_layer(int layer) {
  if (!has_layer(layer)) return;
  @autoreleasepool {
    NSError* e = nil;
    msg_unload(p_->models[layer], &e);
  }
  p_->models[layer] = nil;
}

bool Ffn::has_layer(int layer) const { return size_t(layer) < p_->models.size() && p_->models[layer] != nil; }
int Ffn::rows() const { return p_->rows; }
uint16_t* Ffn::in() { return static_cast<uint16_t*>(IOSurfaceGetBaseAddress(p_->in_s)); }
const uint16_t* Ffn::out() const { return static_cast<const uint16_t*>(IOSurfaceGetBaseAddress(p_->out_s)); }
void* Ffn::event() const { return (__bridge void*)p_->event; }

std::string Ffn::stats() {
  std::lock_guard<std::mutex> lk(p_->mu);
  char b[160];
  const double n = double(std::max(1L, p_->n_done));
  std::snprintf(b, sizeof b, "%ld jobs, queued to started %.2f ms, started to reported %.2f ms (max %.2f)", p_->n_done,
                p_->sum_wait_ms / n, p_->sum_run_ms / n, p_->max_run_ms);
  p_->n_done = 0;
  p_->sum_wait_ms = p_->sum_run_ms = p_->max_run_ms = 0;
  return b;
}

std::string Ffn::reason() const {
  std::lock_guard<std::mutex> lk(p_->mu);
  return p_->why;
}

uint64_t Ffn::enqueue(int layer) {
  const std::shared_ptr<Impl> p = p_;
  uint64_t v = 0;
  {
    std::lock_guard<std::mutex> lk(p->mu);
    v = p->value + 1;
    p->value += 2;
    if (p->retired || !has_layer(layer)) {
      p->retire(p->retired ? p->why : "a layer without a slice was queued");
      return v;
    }
    p->jobs[v] = Phase::Queued;
    p->queued[v] = std::chrono::steady_clock::now();
  }
  std::string failure;
  @autoreleasepool {
    @try {
      id sig = ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(
          p->sig_c, sel_registerName("signalEventWithValue:symbolIndex:eventType:sharedEvent:"), v + 1, 0, 0, p->event);
      id wt = ((id(*)(id, SEL, uint64_t, id, uint64_t))objc_msgSend)(
          p->wait_c, sel_registerName("waitEventWithValue:sharedEvent:eventType:"), v, p->event, 0);
      id evs = sig && wt ? ((id(*)(id, SEL, id, id))objc_msgSend)(p->events_c, sel_registerName("sharedEventsWithSignalEvents:waitEvents:"),
                                                                    @[ sig ], @[ wt ])
                         : nil;
      id req = evs ? ((id(*)(id, SEL, id, id, id, id, id, id, id, id, id))objc_msgSend)(
                         p->req_c,
                         sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:"
                                          "procedureIndex:sharedEvents:transactionHandle:"),
                         @[ p->in_obj ], @[ @0 ], @[ p->out_obj ], @[ @0 ], nil, nil, @0, evs, nil)
                   : nil;
      if (!req) {
        failure = "the ANE request with shared events was not created";
      } else {
        // An evaluation with shared events runs asynchronously and reports through its completion handler.
        std::weak_ptr<Impl> w = p;
        void (^done)(BOOL, NSError*) = ^(BOOL ok, NSError* e) {
          if (auto q = w.lock()) Impl::reported(q, v, ok, e);
        };
        ((void (*)(id, SEL, id))objc_msgSend)(req, sel_registerName("setCompletionHandler:"), done);
        NSError* err = nil;
        if (!msg_eval(p->models[size_t(layer)], req, &err)) {
          failure = std::string("the ANE evaluation was not queued") + (err ? std::string(": ") + err.localizedDescription.UTF8String : "");
        } else {
          [p->event notifyListener:p->listener
                           atValue:v
                             block:^(id<MTLSharedEvent>, uint64_t) {
                               if (auto q = w.lock()) Impl::reached(q, v);
                             }];
        }
      }
    } @catch (NSException* x) {
      failure = std::string("the ANE client raised ") + x.name.UTF8String + ": " + (x.reason ? x.reason.UTF8String : "");
    }
  }
  if (!failure.empty()) {
    std::lock_guard<std::mutex> lk(p->mu);
    p->jobs.erase(v);
    p->queued.erase(v);
    p->retire(failure);
  }
  return v;
}

double Ffn::run(int layer) {
  const uint64_t v = enqueue(layer);
  const auto t0 = std::chrono::steady_clock::now();
  p_->event.signaledValue = v;
  const bool reached = [p_->event waitUntilSignaledValue:v + 1 timeoutMS:uint64_t(kBoundNs / 1'000'000) + 500];
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return reached && ok(true) ? ms : -1.0;
}

bool Ffn::ok(bool wait) {
  std::unique_lock<std::mutex> lk(p_->mu);
  if (wait && !p_->changed.wait_for(lk, std::chrono::nanoseconds(kBoundNs), [&] { return p_->retired || p_->jobs.empty(); }))
    p_->retire("an evaluation did not report within 2 s of its command");
  return !p_->retired;
}

}  // namespace ragon::metal::ane
