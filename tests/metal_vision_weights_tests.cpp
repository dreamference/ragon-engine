// The check of the vision tower's weights before a Mac would load them (backend/metal/vision_weights.hpp), on
// checkpoints of a header and a hole where the weights would be; host only, no Metal device.
//
//     ragon-metal-vision-weights-tests [CHECKPOINT_DIR]     also checks a real checkpoint and prints what it holds
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/metal/vision_weights.hpp"
#include "temp_dir.hpp"

namespace {

using ragon::metal::check_vision_weights;

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL: %s\n", what.c_str());
}

struct Entry {
  std::string dtype;
  std::vector<int64_t> shape;
};
using Entries = std::map<std::string, Entry>;

// The published tower, written out here on its own: the code under test makes its list another way.
Entries tower() {
  Entries e;
  const auto add = [&](const std::string& name, std::vector<int64_t> shape) {
    e["model.visual." + name] = {"BF16", shape};
  };
  add("patch_embed.proj.weight", {1152, 3, 2, 16, 16});
  add("patch_embed.proj.bias", {1152});
  add("pos_embed.weight", {2304, 1152});
  for (int i = 0; i < 27; ++i) {
    const std::string b = "blocks." + std::to_string(i) + ".";
    for (const char* norm : {"norm1", "norm2"}) add(b + norm + ".weight", {1152}), add(b + norm + ".bias", {1152});
    add(b + "attn.qkv.weight", {3456, 1152}), add(b + "attn.qkv.bias", {3456});
    add(b + "attn.proj.weight", {1152, 1152}), add(b + "attn.proj.bias", {1152});
    add(b + "mlp.linear_fc1.weight", {4304, 1152}), add(b + "mlp.linear_fc1.bias", {4304});
    add(b + "mlp.linear_fc2.weight", {1152, 4304}), add(b + "mlp.linear_fc2.bias", {1152});
  }
  add("merger.norm.weight", {1152}), add("merger.norm.bias", {1152});
  add("merger.linear_fc1.weight", {4608, 4608}), add("merger.linear_fc1.bias", {4608});
  add("merger.linear_fc2.weight", {5120, 4608}), add("merger.linear_fc2.bias", {5120});
  return e;
}

// Writes model.safetensors: the header, then a hole of the tensors' size. The data starts `shift` bytes past a multiple of 16.
void write(const std::string& dir, const Entries& entries, size_t shift = 0) {
  nlohmann::json header;
  size_t at = 0;
  for (const auto& [name, t] : entries) {
    size_t n = 2;
    for (int64_t d : t.shape) n *= size_t(d);
    header[name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {at, at + n}}};
    at += n;
  }
  std::string text = header.dump();
  while ((8 + text.size()) % 16 != shift) text += ' ';
  const std::string path = dir + "/model.safetensors";
  const uint64_t n = text.size();
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << text;
  f.close();
  expect(f && ::truncate(path.c_str(), off_t(8 + n + at)) == 0, "write " + path);
}

std::string refusal(const std::string& dir) {
  try {
    check_vision_weights(dir);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = make_temp_dir("metal-vision-weights");
  const Entries whole = tower();
  expect(whole.size() == 333, "the published tower has 333 tensors");

  write(dir, whole);
  auto w = check_vision_weights(dir);
  expect(w.tensors == 333 && w.bytes == 921460192, "333 tensors, 921,460,192 bytes: " + std::to_string(w.bytes));
  expect(w.copied_bytes == 0, "a file whose tensors start on 16 bytes: none is copied");
  write(dir, whole, 2);  // 2 past a multiple of 16; every tensor's size is a multiple of 16
  w = check_vision_weights(dir);
  expect(w.copied_bytes == w.bytes, "a file whose tensors do not: all are copied");

  struct Case {
    const char* what;
    std::function<void(Entries&)> change;
    std::string error;
  };
  const std::string v = "model.visual.";
  for (const Case& c : std::vector<Case>{
           {"a missing bias", [&](Entries& e) { e.erase(v + "blocks.26.mlp.linear_fc2.bias"); },
            "vision: the checkpoint has no model.visual.blocks.26.mlp.linear_fc2.bias"},
           {"another shape of equal area", [&](Entries& e) { e[v + "blocks.3.mlp.linear_fc1.weight"].shape = {1152, 4304}; },
            "vision: model.visual.blocks.3.mlp.linear_fc1.weight is [1152,4304], expected [4304,1152]"},
           {"a flat patch filter", [&](Entries& e) { e[v + "patch_embed.proj.weight"].shape = {1152, 1536}; },
            "vision: model.visual.patch_embed.proj.weight is [1152,1536], expected [1152,3,2,16,16]"},
           {"another 16-bit type", [&](Entries& e) { e[v + "merger.norm.weight"].dtype = "F16"; },
            "vision: model.visual.merger.norm.weight is F16, expected BF16"},
           {"a block too many", [&](Entries& e) { e[v + "blocks.27.norm1.bias"] = {"BF16", {1152}}; },
            "vision: model.visual.blocks.27.norm1.bias is no part of the tower this build reads"},
           {"no tower", [&](Entries& e) { e = {{"model.language_model.norm.weight", {"BF16", {5120}}}}; },
            "vision: the checkpoint has no model.visual.blocks.0.attn.proj.bias"}}) {
    Entries e = whole;
    c.change(e);
    write(dir, e);
    const std::string got = refusal(dir);
    expect(got == c.error, std::string(c.what) + ": " + got);
  }
  Entries text = whole;
  text["model.language_model.norm.weight"] = {"F32", {7}};
  write(dir, text);
  expect(refusal(dir).empty(), "the language model's tensors are not the tower's");
  ::unlink((dir + "/model.safetensors").c_str());
  ::rmdir(dir.c_str());

  if (argc > 1) {
    const auto real = check_vision_weights(argv[1]);
    std::printf("%d vision tensors, %zu bytes, %zu of them copied\n", real.tensors, real.bytes, real.copied_bytes);
  }
  std::printf(failures ? "METAL VISION WEIGHTS TESTS FAILED (%d)\n" : "metal vision weights tests: all passed\n", failures);
  return failures ? 1 : 0;
}
