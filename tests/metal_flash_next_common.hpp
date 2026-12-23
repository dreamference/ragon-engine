// What the Metal tests of Qwen3.8-Flash-Next's layers share: the checks, host rows in device buffers and back, and a
// stage's weights as the kernels' matrices. Objective-C++ only.
#pragma once

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend/metal/flash_next.hpp"
#include "flash_next_ref.hpp"

namespace ref = flash_next;
namespace fn = ragon::metal::flash_next;
using namespace ragon::metal;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;

inline int fails = 0;
inline void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++fails;
}
inline std::string sci(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2e", v);
  return b;
}
// `error` within the bound, and the error against a reference with a fault outside it.
inline void judge(const std::string& what, double bound, double error, const char* fault, double faulty) {
  check(error <= bound, what + ": " + sci(error) + ", bound " + sci(bound));
  check(faulty > bound, what + ", caught: " + fault + " (" + sci(faulty) + ")");
}

template <class E, class F>
bool refused(const std::string& what, const F& call) {
  bool right = false;
  try {
    call();
  } catch (const E&) {
    right = true;
  }
  check(right, "refused: " + what);
  return right;
}

inline Doubles up(const Floats& v) { return {v.begin(), v.end()}; }
inline Floats down(const Doubles& v) { return {v.begin(), v.end()}; }
inline View put(Queue& q, const Floats& v) {
  const View b = q.alloc(v.size() * 4);
  std::memcpy(b.host<float>(), v.data(), v.size() * 4);
  return b;
}
inline Floats get(View v, size_t n) { return {v.host<float>(), v.host<float>() + n}; }

// `call` throws `E` before it encodes or writes anything: `views` keep their bytes. The test ends if it does not throw:
// its work would run past the end of a buffer.
template <class E, class F>
void refused_untouched(Queue& q, const std::string& what, const std::vector<View>& views, const F& call) {
  const auto bytes = [&] {
    std::vector<uint8_t> all;
    for (const View& v : views) all.insert(all.end(), v.host<uint8_t>(), v.host<uint8_t>() + ([v.buf length] - v.off));
    return all;
  };
  const auto before = bytes();
  if (!refused<E>(what, call)) std::exit(1);
  check(!q.enc && !q.cb, "refused: " + what + ": nothing encoded");
  check(bytes() == before, "refused: " + what + ": the buffers keep their bytes");
}

// The tensors under a prefix, or those a function takes, where their files put them. Checked as the loader does it, before
// there is a buffer; `preflight` false is for what a later check refuses.
struct Stage {
  std::unique_ptr<StageWeights> weights;
  const MetalStageBuffers* buffers = nullptr;
  Stage(Queue& q, const ref::Tensors& t, const std::string& dir, const std::string& prefix, bool preflight = true)
      : Stage(q, t, dir, [&](const std::string& name) { return name.starts_with(prefix); }, preflight) {}
  Stage(Queue& q, const ref::Tensors& t, const std::string& dir, const std::function<bool(const std::string&)>& takes, bool preflight = true) {
    std::vector<StageTensor> tensors;
    for (const auto& [name, i] : t.all())
      if (takes(name)) tensors.push_back({name, i.file.substr(dir.size() + 1), i.dtype, i.shape, i.offset, i.bytes});
    if (preflight) check_scale_shapes(tensors);
    auto own = std::make_unique<MetalStageBuffers>(q);
    buffers = own.get();
    weights = std::make_unique<StageWeights>(dir, plan_stage(tensors, uint64_t(::getpagesize()), [q.dev maxBufferLength]), std::move(own));
  }
  fn::Matrix matrix(const std::string& name) const {
    const auto& p = weights->at(name);
    const bool mx = p.tensor.dtype == "F8_E4M3";
    return {buffers->view(p), mx ? buffers->view(weights->at(name + "_scale")) : View{}, uint32_t(p.tensor.shape[0]), uint32_t(p.tensor.shape[1]), name};
  }
};
