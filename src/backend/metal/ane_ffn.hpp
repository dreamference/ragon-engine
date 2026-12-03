// The Neural Engine feed-forward slice at run time (Apple's private ANE client, loaded with dlopen; every failure
// leaves the caller on the GPU alone). C++ interface; the Objective-C is in ane_ffn.mm.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ragon::metal::ane {

class Ffn {
 public:
  // nullptr when the client library or an ANE is missing (why says which). force_fail makes every compile fail
  // (the test of the fall-back).
  static std::unique_ptr<Ffn> open(int hidden, int rows, bool force_fail, std::string* why);
  ~Ffn();
  // One layer's slice: gate and up [ne][hidden], down [hidden][ne], all half, row-major. False when the program does
  // not compile or load (why says the error); the layer then has no slice.
  // gs, us, ds: the matmuls' global scales (the half weights are the dequantized values without them).
  bool add_layer(int layer, int ne, const uint16_t* gate, const uint16_t* up, const uint16_t* down, float gs, float us,
                 float ds, std::string* why);
  bool has_layer(int layer) const;
  void drop_layer(int layer);  // unload a program (the calibration's trial slices)
  // fp16 [hidden][rows], channel-major: the caller writes the input here, reads the output there after wait().
  uint16_t* in();
  const uint16_t* out() const;
  // Starts the evaluation on a worker thread; wait() blocks until it is done and returns false when it failed.
  void start(int layer);
  bool wait();
  // Milliseconds of the last evaluation (for calibration).
  double last_ms() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
  Ffn();
};

}  // namespace ragon::metal::ane
