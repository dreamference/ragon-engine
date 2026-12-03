#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <objc/message.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "backend/metal/ane_ffn.hpp"
#include "backend/metal/ane_plan.hpp"

namespace ragon::metal::ane {
namespace {
// Object messages go through per-signature casts: a variadic cast of objc_msgSend corrupts arm64 arguments.
id msg_desc(Class c, NSData* mil, NSDictionary* w) {
  return ((id(*)(id, SEL, id, id, id))objc_msgSend)(c, sel_registerName("modelWithMILText:weights:optionsPlist:"), mil, w, nil);
}
id msg_model(Class c, id d) { return ((id(*)(id, SEL, id))objc_msgSend)(c, sel_registerName("inMemoryModelWithDescriptor:"), d); }
BOOL msg_qos(id o, const char* s, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, id, NSError**))objc_msgSend)(o, sel_registerName(s), 21, @{}, e);
}
BOOL msg_eval(id o, id req, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, id, id, NSError**))objc_msgSend)(o, sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, e);
}
BOOL msg_unload(id o, NSError** e) {
  return ((BOOL(*)(id, SEL, unsigned, NSError**))objc_msgSend)(o, sel_registerName("unloadWithQoS:error:"), 21, e);
}
IOSurfaceRef surface(size_t b) {
  return IOSurfaceCreate((__bridge CFDictionaryRef) @{
    (id)kIOSurfaceWidth : @(b), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
    (id)kIOSurfaceBytesPerRow : @(b), (id)kIOSurfaceAllocSize : @(b), (id)kIOSurfacePixelFormat : @0});
}
}  // namespace

struct Ffn::Impl {
  int hidden = 0, rows = 0;
  bool force_fail = false;
  Class desc_c = nil, model_c = nil, req_c = nil, obj_c = nil;
  IOSurfaceRef in_s = nullptr, out_s = nullptr;
  std::vector<id> models, requests;  // per layer, nil when the layer has no slice
  // worker
  std::thread th;
  std::mutex mu;
  std::condition_variable cv;
  int job = -1;  // layer to run, -1 none
  bool done = true, ok = true, quit = false;
  double ms = 0;

  void work() {
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      cv.wait(lk, [&] { return job >= 0 || quit; });
      if (quit) return;
      const int l = job;
      lk.unlock();
      @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        const bool r = msg_eval(models[l], requests[l], &err);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        lk.lock();
        ok = r;
      }
      job = -1;
      done = true;
      cv.notify_all();
    }
  }
};

Ffn::Ffn() : p_(new Impl) {}

Ffn::~Ffn() {
  if (!p_) return;
  {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->quit = true;
  }
  p_->cv.notify_all();
  if (p_->th.joinable()) p_->th.join();
  @autoreleasepool {
    for (id m : p_->models)
      if (m) {
        NSError* e = nil;
        msg_unload(m, &e);
      }
    p_->models.clear();
    p_->requests.clear();
  }
  if (p_->in_s) CFRelease(p_->in_s);
  if (p_->out_s) CFRelease(p_->out_s);
}

std::unique_ptr<Ffn> Ffn::open(int hidden, int rows, bool force_fail, std::string* why) {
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
    p.desc_c = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    p.model_c = NSClassFromString(@"_ANEInMemoryModel");
    p.req_c = NSClassFromString(@"_ANERequest");
    p.obj_c = NSClassFromString(@"_ANEIOSurfaceObject");
    Class info = NSClassFromString(@"_ANEDeviceInfo");
    if (!p.desc_c || !p.model_c || !p.req_c || !p.obj_c || !info) {
      if (why) *why = "the ANE client classes are missing";
      return nullptr;
    }
    if (!((BOOL(*)(id, SEL))objc_msgSend)(info, sel_registerName("hasANE"))) {
      if (why) *why = "this machine has no Neural Engine";
      return nullptr;
    }
    const size_t bytes = size_t(hidden) * rows * 2;
    p.in_s = surface(bytes);
    p.out_s = surface(bytes);
    if (!p.in_s || !p.out_s) {
      if (why) *why = "IOSurface allocation failed";
      return nullptr;
    }
  }
  p.th = std::thread([&p] { p.work(); });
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
    id in = ((id(*)(id, SEL, id))objc_msgSend)(p.obj_c, sel_registerName("objectWithIOSurface:"), (__bridge id)p.in_s);
    id out = ((id(*)(id, SEL, id))objc_msgSend)(p.obj_c, sel_registerName("objectWithIOSurface:"), (__bridge id)p.out_s);
    id req = ((id(*)(id, SEL, id, id, id, id, id))objc_msgSend)(
        p.req_c, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:"), @[ in ], @[ @0 ],
        @[ out ], @[ @0 ], @0);
    if (!req) {
      if (why) *why = "the ANE request was not created";
      return false;
    }
    if (size_t(layer) >= p.models.size()) {
      p.models.resize(layer + 1, nil);
      p.requests.resize(layer + 1, nil);
    }
    p.models[layer] = mdl;
    p.requests[layer] = req;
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
  p_->requests[layer] = nil;
}

bool Ffn::has_layer(int layer) const { return size_t(layer) < p_->models.size() && p_->models[layer] != nil; }
uint16_t* Ffn::in() {
  return static_cast<uint16_t*>(IOSurfaceGetBaseAddress(p_->in_s));
}
const uint16_t* Ffn::out() const { return static_cast<const uint16_t*>(IOSurfaceGetBaseAddress(p_->out_s)); }
double Ffn::last_ms() const { return p_->ms; }

void Ffn::start(int layer) {
  {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->done = false;
    p_->job = layer;
  }
  p_->cv.notify_all();
}

bool Ffn::wait() {
  std::unique_lock<std::mutex> lk(p_->mu);
  p_->cv.wait(lk, [&] { return p_->done; });
  return p_->ok;
}

}  // namespace ragon::metal::ane
