#include "backend/metal/vision_weights.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

#include "core/safetensors.hpp"
#include "core/vision_config.hpp"

namespace ragon::metal {
namespace {

using Shape = std::vector<int64_t>;
const std::string kTower = "model.visual.";

// A linear layer or a norm: its weight, and a bias as long as the weight's first dimension.
void add(std::map<std::string, Shape>& t, const std::string& layer, Shape weight) {
  t[kTower + layer + ".bias"] = {weight[0]};
  t[kTower + layer + ".weight"] = std::move(weight);
}

std::map<std::string, Shape> tower(const VisionConfig& c) {
  std::map<std::string, Shape> t;
  add(t, "patch_embed.proj", {c.hidden, c.channels, c.temporal, c.patch, c.patch});
  t[kTower + "pos_embed.weight"] = {c.pos_side * c.pos_side, c.hidden};
  for (int i = 0; i < c.depth; ++i) {
    const std::string b = "blocks." + std::to_string(i) + ".";
    add(t, b + "norm1", {c.hidden});
    add(t, b + "norm2", {c.hidden});
    add(t, b + "attn.qkv", {3 * c.hidden, c.hidden});
    add(t, b + "attn.proj", {c.hidden, c.hidden});
    add(t, b + "mlp.linear_fc1", {c.inter, c.hidden});
    add(t, b + "mlp.linear_fc2", {c.hidden, c.inter});
  }
  add(t, "merger.norm", {c.hidden});
  add(t, "merger.linear_fc1", {c.merged(), c.merged()});
  add(t, "merger.linear_fc2", {c.out, c.merged()});
  return t;
}

std::string text(const Shape& shape) {
  std::string s = "[";
  for (int64_t d : shape) s += (s.size() > 1 ? "," : "") + std::to_string(d);
  return s + "]";
}

}  // namespace

VisionWeights check_vision_weights(const std::string& dir) {
  const Checkpoint ck(dir);
  const std::map<std::string, Shape> want = tower(VisionConfig{});
  VisionWeights w;
  for (const auto& [name, shape] : want) {
    if (!ck.has(name)) throw std::runtime_error("vision: the checkpoint has no " + name);
    const TensorView& t = ck.get(name);
    if (t.dtype != "BF16") throw std::runtime_error("vision: " + name + " is " + t.dtype + ", expected BF16");
    if (t.shape != shape) throw std::runtime_error("vision: " + name + " is " + text(t.shape) + ", expected " + text(shape));
    if (t.bytes != size_t(t.numel()) * 2)
      throw std::runtime_error("vision: " + name + " has " + std::to_string(t.bytes) + " bytes for " + text(shape));
    ++w.tensors;
    w.bytes += t.bytes;
    if (t.offset % 16) w.copied_bytes += t.bytes;  // as the Metal loader decides (model.mm, Checkpoint::get)
  }
  for (const auto& [name, t] : ck.tensors())
    if (name.starts_with(kTower) && !want.count(name))
      throw std::runtime_error("vision: " + name + " is no part of the tower this build reads");
  return w;
}

}  // namespace ragon::metal
