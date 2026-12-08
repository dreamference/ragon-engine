// Adapted from Splash (github.com/incoai/splash) at 63603d4, Apache-2.0 (third_party/splash/LICENSE); changed: the
// shared-event hand-off of runtime/ane/Program.hpp and runtime/ane/Handoff.hpp folded into this one class over our
// per-layer programs with constant weights, no weight surfaces, no cache directory.
//
// The Neural Engine feed-forward slice at run time (Apple's private ANE client, loaded with dlopen; every failure
// leaves the caller on the GPU alone). C++ interface; the Objective-C is in ane_ffn.mm.
//
// Rule: the GPU and the ANE meet on one shared event, never on the CPU. A job is queued while the GPU's command is
// encoded; it starts once the GPU raises the event to the job's value (its input written) and raises it by one when
// done, which the GPU waits for before it reads the output. Any failure (a refused evaluation, one that could not be
// queued, one that runs past the 2 s bound) retires the split for the life of the process: the event goes at once to
// the highest value handed out, so every GPU wait passes, and ok() turns false; the caller then discards what the
// command computed and runs it again on the GPU alone.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ragon::metal::ane {

class Ffn {
 public:
  // nullptr when the client library or an ANE is missing (why says which). device: the id<MTLDevice> whose shared
  // event the GPU waits on. force_fail makes every compile fail (the test of the fall-back).
  static std::unique_ptr<Ffn> open(void* device, int hidden, int rows, bool force_fail, std::string* why);
  ~Ffn();
  // One layer's slice: gate and up [ne][hidden], down [hidden][ne], all half, row-major. False when the program does
  // not compile or load (why says the error); the layer then has no slice.
  // gs, us, ds: the matmuls' global scales (the half weights are the dequantized values without them).
  bool add_layer(int layer, int ne, const uint16_t* gate, const uint16_t* up, const uint16_t* down, float gs, float us,
                 float ds, std::string* why);
  bool has_layer(int layer) const;
  void drop_layer(int layer);  // unload a program (the calibration's trial slices)
  int rows() const;
  // fp16 [hidden][rows], channel-major: the GPU writes the input there and reads the output here.
  uint16_t* in();
  const uint16_t* out() const;
  // The id<MTLSharedEvent> the GPU signals and waits on.
  void* event() const;
  // Queues layer's evaluation: it starts once the event reaches the returned value v and raises it to v + 1. The GPU
  // signals v after writing in() and waits for v + 1 before reading out(). Never throws; a job that cannot be queued
  // retires the split (the event passes v + 1 at once).
  uint64_t enqueue(int layer);
  // One evaluation driven from the CPU (calibration): its milliseconds, or a negative number when it failed.
  double run(int layer);
  // False once the split retired: a job failed, could not be queued or ran past the bound. wait: first wait at most
  // the bound for every job queued so far to report (after the GPU command that waited on the last one completed).
  bool ok(bool wait = false);
  std::string reason() const;  // why it retired
  // Measurement: the jobs reported since the last call, their mean wait for the event and run (CPU clock); resets.
  std::string stats();

 private:
  struct Impl;
  std::shared_ptr<Impl> p_;
  Ffn();
};

}  // namespace ragon::metal::ane
