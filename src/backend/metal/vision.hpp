// The checkpoint's vision tower on a Mac (specs/DREAMFERENCE_RAGON_ENGINE_VISION.md §20.1, §20.9): patches of one picture
// in, in BF16. Every operation accumulates in FP32 and rounds to BF16 where the CUDA tower does (core/vision.cu).
//
// The kernels (vision.metal) are compiled when a tower is made, on a command queue of its own: a server without
// pictures compiles none of them. Only tests make a tower yet: ragon-serve on a Mac has no option that turns pictures on.
// Objective-C++ only: include it from .mm files.
#pragma once

#include <functional>
#include <map>
#include <string>

#include "backend/metal/device.hpp"
#include "core/safetensors.hpp"
#include "core/vision_config.hpp"

namespace ragon::metal {

namespace vision_kernels {
struct Linear {
  View w, b;        // BF16, [N][K] and [N]
  uint32_t N = 0, K = 0;
};
void open(Queue& q);  // the device, a command queue and these kernels
// What follows a linear layer's BF16 output v: GELU by tanh (the MLP) or by erf (the merger), rounded to BF16; then
// `residual` adds it to what `out` holds.
enum class Act : uint32_t { none, gelu_tanh, gelu_erf };
// out[m] = bf16(x[m] . W^T + b), [M][N], and then the above. `x` and `out` hold whole tiles of 64 rows; the rows of the last
// one past M become 0.
void linear(Queue& q, View x, uint32_t M, const Linear& l, View out, Act act = Act::none, bool residual = false);
// LayerNorm with epsilon 1e-6 over each of `rows` rows of `cols`, scaled by w and moved by b.
void norm(Queue& q, View x, View w, View b, View out, uint32_t rows, uint32_t cols);
// x[p] = bf16(x[p] + bf16(sum_i bf16(table[idx[i][p]] * wt[i][p]))), the interpolated position embedding.
void add_pos(Queue& q, View x, View table, View idx, View wt, uint32_t n, uint32_t hidden);
// q and k of qkv [n][3][heads][72] turned in place: dimensions d and d + 36 by the turn of the patch's row (d < 18) or column
// at frequency d mod 18. `at` [n][row, col]; `turns` [position][18][cos, sin] (core/vision_positions.hpp).
void rotary(Queue& q, View qkv, View at, View turns, uint32_t n, uint32_t heads);
// out [n][heads * 72] = softmax(q k^T / sqrt(72)) v over all n patches, in tiles of 64 queries and 64 keys. Both buffers hold
// whole tiles of 64 rows, and the last one of qkv is 0 past n; so is `out` then. Commits what it encodes in parts of about a
// tenth of a second, so that the GPU also serves others during a large picture.
void attention(Queue& q, View qkv, View out, uint32_t n, uint32_t heads);
}  // namespace vision_kernels

// Makes a buffer over whole pages that someone else owns; nil when Metal refuses.
using WrapPages = id<MTLBuffer> (*)(id<MTLDevice>, void*, size_t);
id<MTLBuffer> wrap_pages(id<MTLDevice> dev, void* pages, size_t bytes);

class VisionTower {
 public:
  struct Options {
    int max_patches = 65536;       // the largest picture's (the processor's maximum)
    size_t workspace = SIZE_MAX;   // what the plan charges for the tower's buffers; one that needs more throws
    // Told how many bytes of weights cannot be read in place, before they are copied: known only once Metal was asked. It
    // throws when the plan with that number does not fit, which refuses the start.
    std::function<void(size_t)> copies = [](size_t) {};
    WrapPages wrap = wrap_pages;   // a test's refuses
    VisionConfig config;           // the published tower, or a test's small one
  };
  // What goes wrong here or in a stage below, a failure of the GPU included, is a std::exception, as a request's other errors
  // are. Nothing the stage submitted runs any more when it arrives, and the tower takes the next picture.
  VisionTower(const std::string& dir, Options o);

  // One picture: `patches` are [gh * gw][1536] BF16 values in merge-window order (the processor's), gh and gw even. `out`
  // receives [gh * gw / 4][out] BF16 and holds whole tiles of 64 rows. Complete on return.
  void forward(const uint16_t* patches, int gh, int gw, View out);

  // Its stages, each complete on return, over the residual stream [gh * gw][hidden] that embed() and block() return: the patch
  // and position embeddings, block i, and the merger of four consecutive patches into one row.
  View embed(const uint16_t* patches, int gh, int gw);

  View block(int i);
  void merge(View out);
  View attend(int i);  // the first part of block(i): its attention before the projection

  size_t workspace_bytes() const { return workspace_; }
  size_t wrapped_bytes() const { return wrapped_; }  // of the weights, in pages
  size_t copied_bytes() const { return copied_; }

 private:
  template <class F>
  auto stage(const F& f);  // f(), with the above
  void load(const Options& o);
  vision_kernels::Linear linear(const std::string& layer, int N, int K) const;
  void norm(const std::string& layer);  // of the residual stream, into xn_
  // xn_ as `rows` rows of `in`, through `layer`1, `act` and `layer`2, into or onto `out`.
  void mlp(const std::string& layer, uint32_t rows, int in, int inter, int width, vision_kernels::Act act, View out, bool residual);

  VisionConfig c_;
  uint32_t max_patches_;
  ragon::Checkpoint ck_;    // the shards' mapping, which the wrapped weights lie in
  Lease lease_;      // unlocks what this holds, before the mapping goes
  Queue q_;
  std::map<std::string, View> t_;  // by the name after model.visual.
  size_t wrapped_ = 0, copied_ = 0, workspace_ = 0;
  uint32_t n_ = 0;  // the present picture's patches
  View x_;          // the residual stream
  View xn_;         // a norm's output
  View qkv_;        // the patches, then each block's q, k and v
  View act_;        // an MLP's or the merger's activations, at most kChunk rows
  View attn_, pos_idx_, pos_wt_, rot_pos_, turns_;
};

}  // namespace ragon::metal
