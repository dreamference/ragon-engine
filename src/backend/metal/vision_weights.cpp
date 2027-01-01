#include "backend/metal/vision_weights.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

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

// Parses the JSON of `file`, whose tensors are the members of its object `in`, or of the whole when that is empty. A name of
// the tower twice among them is refused: a parser keeps one of the two, and the loader's need not keep the same one.
nlohmann::json parse(const std::string& json, const std::string& file, const std::string& in) {
  std::set<std::string> seen;
  std::string member;  // the member of the whole that is being read
  return nlohmann::json::parse(json, [&](int depth, nlohmann::json::parse_event_t event, nlohmann::json& key) {
    if (event != nlohmann::json::parse_event_t::key) return true;
    const std::string& name = key.get_ref<const std::string&>();
    if (depth == 1) member = name;
    if ((in.empty() ? depth == 1 : depth == 2 && member == in) && name.starts_with(kTower) && !seen.insert(name).second)
      throw std::runtime_error("vision: " + name + " is listed twice in " + file);
    return true;
  });
}

// The header of a shard that Checkpoint has opened, so its length is right: 8 bytes of it, low byte first, then the JSON.
std::string header(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  std::string json(f ? n : 0, '\0');
  f.read(json.data(), std::streamsize(json.size()));
  if (!f) throw std::runtime_error("vision: cannot read the header of " + path);
  return json;
}

// The tower's tensors, each from the shard the index names for it, as the loader looks for them (model.mm,
// Checkpoint::open): a tensor in any other shard is one the loader would not find, or a second one of its name.
std::map<std::string, TensorView> find_tower(const std::string& dir) {
  const std::string index = "model.safetensors.index.json";
  std::map<std::string, std::string> listed;
  std::set<std::string> files;
  std::ifstream f(dir + "/" + index);
  const bool indexed = bool(f);
  if (indexed) {
    const nlohmann::json names = parse(std::string(std::istreambuf_iterator<char>(f), {}), index, "weight_map");
    for (const auto& [name, file] : names.at("weight_map").items()) {
      files.insert(file.get<std::string>());
      if (name.starts_with(kTower)) listed[name] = file.get<std::string>();
    }
  } else {
    files.insert("model.safetensors");
  }
  std::map<std::string, TensorView> found;
  for (const std::string& file : files) {
    const Checkpoint ck(dir, file);
    parse(header(dir + "/" + file), file, "");
    for (const auto& [name, t] : ck.tensors()) {
      if (!name.starts_with(kTower)) continue;
      const auto at = listed.find(name);
      if (indexed && (at == listed.end() || at->second != file))
        throw std::runtime_error("vision: " + name + " is in " + file + ", where the index does not list it");
      found[name] = t;  // its data is gone with `ck`; only its header is read below
    }
  }
  for (const auto& [name, file] : listed)
    if (!found.count(name)) throw std::runtime_error("vision: the checkpoint has no " + name);
  return found;
}

}  // namespace

VisionWeights check_vision_weights(const std::string& dir) {
  const std::map<std::string, TensorView> found = find_tower(dir);
  const std::map<std::string, Shape> want = tower(VisionConfig{});
  VisionWeights w;
  for (const auto& [name, shape] : want) {
    const auto at = found.find(name);
    if (at == found.end()) throw std::runtime_error("vision: the checkpoint has no " + name);
    const TensorView& t = at->second;
    if (t.dtype != "BF16") throw std::runtime_error("vision: " + name + " is " + t.dtype + ", expected BF16");
    if (t.shape != shape) throw std::runtime_error("vision: " + name + " is " + text(t.shape) + ", expected " + text(shape));
    if (t.bytes != size_t(t.numel()) * 2)
      throw std::runtime_error("vision: " + name + " has " + std::to_string(t.bytes) + " bytes for " + text(shape));
    ++w.tensors;
    w.bytes += t.bytes;
    if (t.offset % 16) w.copied_bytes += t.bytes;  // the loader never wraps these (model.mm, Checkpoint::get)
  }
  for (const auto& [name, t] : found)
    if (!want.count(name))
      throw std::runtime_error("vision: " + name + " is no part of the tower this build reads");
  return w;
}

}  // namespace ragon::metal
