#include "advisor/packed_half.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

#include "advisor/pair_run.hpp"
#include "packed_schema.hpp"

namespace ragon::advisor {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr char format[] = "ragon-advisor-nvfp4-i8-v2";
constexpr char row_scale[] = ".ragon_row_scale";
constexpr std::array projections{"gate_proj", "up_proj", "down_proj"};

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error("packed advisor: " + message);
}
size_t add(size_t a, size_t b) {
  require(a <= SIZE_MAX - b, "size overflow");
  return a + b;
}
size_t multiply(size_t a, size_t b) {
  require(b && a <= SIZE_MAX / b, "invalid dimension");
  return a * b;
}
size_t number(const Json& value) {
  require(value.is_number_unsigned(), "expected unsigned size");
  return value.get<size_t>();
}
size_t slice(size_t& held, size_t bytes) {
  const size_t start = held;
  held = add(held, add(bytes, 4095) & ~size_t(4095));
  return start;
}
Json document(const fs::path& path) {
  require(fs::file_size(path) <= packed_window, "oversize " + path.filename().string());
  std::ifstream f(path, std::ios::binary);
  return Json::parse(f);
}
void read(std::istream& f, void* dest, size_t n) {
  if (!f.read(static_cast<char*>(dest), static_cast<std::streamsize>(n))) throw std::runtime_error("short packed read");
}
size_t width(const std::string& type) {
  if (type == "F32") return 4;
  if (type == "BF16") return 2;
  require(type == "I8" || type == "U8" || type == "F8_E4M3", "unsupported dtype " + type);
  return 1;
}
void shard(PackedHalf& out, const fs::path& path, const Json& index) {
  std::ifstream f(path, std::ios::binary);
  uint64_t header_size;
  read(f, &header_size, 8);
  const auto file_size = fs::file_size(path);
  require(header_size <= packed_window && header_size <= file_size - 8, "invalid shard header length");
  std::string header(header_size, '\0');
  read(f, header.data(), header.size());
  const auto entries = Json::parse(header);
  require(entries.at("__metadata__").at("format") == format, "wrong shard format");
  std::vector<std::pair<size_t, size_t>> intervals;
  for (const auto& [name, e] : entries.items()) {
    if (name == "__metadata__") continue;
    const auto& declared = index.at(name);
    require(declared.at("file") == path.filename().string() && declared.at("dtype") == e.at("dtype") &&
                declared.at("shape") == e.at("shape"),
            "index disagrees with " + name);
    auto& t = out.tensors.at(name);
    require(t.shard.empty(), "duplicate " + name);
    t.shard = path;
    const auto& offsets = e.at("data_offsets");
    require(offsets.is_array() && offsets.size() == 2, "invalid offsets");
    const size_t begin = number(offsets[0]), end = number(offsets[1]);
    require(end <= file_size - 8 - header_size && end == add(begin, t.bytes), "bad extent for " + name);
    intervals.emplace_back(begin, end);
    t.file_offset = 8 + header_size + begin;
  }
  std::sort(intervals.begin(), intervals.end());
  size_t cursor = 0;
  for (auto [begin, end] : intervals) {
    require(begin == cursor, "overlap or hole in shard");
    cursor = end;
  }
  require(cursor == file_size - 8 - header_size, "trailing shard data");
}

int decimal(const std::string& s) {
  require(!s.empty() && s.size() <= 3 && s.find_first_not_of("0123456789") == s.npos, "invalid layer or expert");
  int i = std::stoi(s);
  require(std::to_string(i) == s, "noncanonical layer or expert");
  return i;
}

void layout(PackedHalf& p, const Json& index) {
  std::map<int, std::map<int, std::string>> experts;
  std::set<std::string> scales, grouped;
  for (auto& [name, t] : p.tensors) {
    constexpr std::string_view layers = "model.language_model.layers.";
    const bool layer = name.starts_with(layers);
    int l = -1;
    std::string tail;
    if (layer) {
      auto dot = name.find('.', layers.size());
      require(dot != name.npos, "missing layer suffix");
      l = decimal(name.substr(layers.size(), dot - layers.size()));
      require(l < 45 && int(l >= 24) == p.stage, "tensor on wrong stage: " + name);
      tail = name.substr(dot + 1);
    } else {
      auto root = name.substr(0, name.find(row_scale));
      require(p.stage == 0 ? root == "model.language_model.embed_tokens.weight"
                           : root == "lm_head.weight" || root == "model.language_model.norm.weight",
              "wrong endpoint " + name);
    }
    if (t.type != "U8" && t.type != "I8") continue;
    require(t.shape.size() == 2, "matrix rank: " + name);
    const bool expert =
        tail.starts_with("mlp.") && !tail.starts_with("mlp.shared_experts.") && !tail.starts_with("mlp.gate.");
    const bool four =
        name.ends_with(".weight") && (tail.starts_with("self_attn.") || tail.starts_with("mlp.shared_experts."));
    require((t.type == "U8") == (four || expert), "matrix encoding: " + name);
    std::vector<std::string> needed;
    auto scale = [&](const std::string& n, const std::string& type, std::vector<size_t> shape) {
      const auto& s = p.tensors.at(n);
      require(s.type == type && s.shape == shape && scales.insert(n).second, "scale mismatch: " + n);
      needed.push_back(n);
    };
    if (t.type == "I8") {
      scale(name + row_scale, "F32", {t.shape[0]});
    } else {
      require(t.shape[1] % 8 == 0, "partial NVFP4 block");
      scale(name + "_scale", "F8_E4M3", {t.shape[0], t.shape[1] / 8});
      scale(name + "_scale_2", "F32", {});
      if (expert) {
        const auto proj = name.rfind('.', name.size() - 8);
        const auto prefix = name.substr(0, proj + 1);
        require(
            std::any_of(projections.begin(), projections.end(), [&](auto k) { return name == prefix + k + ".weight"; }),
            "unexpected expert projection");
        int e = 0;
        if (l >= 3) {
          require(tail.starts_with("mlp.experts."), "invalid expert group");
          e = decimal(tail.substr(12, tail.find('.', 12) - 12));
          require(e < 288, "invalid expert id");
        } else
          require(tail == "mlp." + name.substr(proj + 1), "invalid dense projection");
        scale(name.substr(0, name.size() - 6) + "input_scale", "F32", {});
        experts[l][e] = prefix;
        grouped.insert(name);
        grouped.insert(needed.begin(), needed.end());
      }
    }
    require(index.at(name).at("scales") == needed, "wrong scale list: " + name);
  }
  for (auto& [name, t] : p.tensors) {
    if (t.type == "F8_E4M3" || name.ends_with(row_scale) || name.ends_with("weight_scale") ||
        name.ends_with("weight_scale_2") || name.ends_with("input_scale"))
      require(scales.contains(name), "orphan scale " + name);
    if (!grouped.contains(name)) t.offset = slice(p.weights, t.bytes);
  }
  for (auto& [layer, entries] : experts) {
    ExpertGroup group;
    for (auto& [id, prefix] : entries) {
      require(size_t(id) == group.prefixes.size(), "missing expert");
      group.prefixes.push_back(prefix);
      size_t bytes = 0;
      for (auto proj : projections) {
        auto& v = p.tensors.at(prefix + proj + ".weight");
        auto& s = p.tensors.at(prefix + proj + ".weight_scale");
        v.offset = s.offset = add(p.weights, bytes);
        s.block_scale = true;
        bytes = add(bytes, add(v.bytes, s.bytes));
      }
      slice(p.weights, bytes);
    }
    group.pointers = slice(p.weights, entries.size() * 8);
    group.scales = slice(p.weights, entries.size() * 12);
    for (size_t i = 0; i < group.prefixes.size(); ++i)
      for (size_t j = 0; j < projections.size(); ++j)
        p.tensors.at(group.prefixes[i] + projections[j] + ".weight_scale_2").offset = group.scales + 4 * (3 * i + j);
    p.groups.push_back(std::move(group));
  }
}
}  // namespace

void PackedHalf::verify_inventory() const {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) == 1, "cannot hash inventory");
  for (const auto& [name, t] : tensors) {
    std::string line = name + " " + t.type;
    for (auto dim : t.shape) line += " " + std::to_string(dim);
    line += "\n";
    require(EVP_DigestUpdate(hash.get(), line.data(), line.size()) == 1, "cannot hash inventory");
  }
  std::array<unsigned char, 32> bytes{};
  unsigned len;
  require(EVP_DigestFinal_ex(hash.get(), bytes.data(), &len) == 1 && len == bytes.size(), "invalid inventory hash");
  constexpr char hex[] = "0123456789abcdef";
  std::string key;
  for (auto b : bytes) {
    key += hex[b >> 4];
    key += hex[b & 15];
  }
  require(key == packed_schema[stage], "incomplete or wrong model inventory");
  require(weights == (stage ? 88188108800ULL : 88671735808ULL), "packed slices disagree with the stage plan");
}

size_t PackedHalf::peak() const { return add(weights, runtime() + 6 * packed_window); }

PackedHalf PackedHalf::plan(const Json& index, int stage) {
  require(index.at("format") == format && index.at("stage") == stage, "wrong stage index");
  const auto& declared = index.at("tensors");
  require(declared.is_object() && !declared.empty(), "invalid stage tensor list");
  PackedHalf out{stage, {}, {}};
  for (const auto& [name, e] : declared.items()) {
    PackedTensor t{{}, e.at("dtype").get<std::string>(), {}};
    t.bytes = width(t.type);
    require(e.at("shape").is_array(), "invalid shape");
    for (const auto& dim : e.at("shape")) {
      t.shape.push_back(number(dim));
      t.bytes = multiply(t.bytes, t.shape.back());
    }
    out.tensors.emplace(name, std::move(t));
  }
  layout(out, declared);
  return out;
}

PackedHalf PackedHalf::open(const fs::path& dir, int stage, const std::string& digest) {
  require(stage == 0 || stage == 1, "invalid stage");
  require(file_sha256(dir / "manifest.json") == digest, "manifest identity mismatch");
  const auto manifest = document(dir / "manifest.json");
  require(manifest.at("format") == format && manifest.at("cuts") == Json::array({24}), "wrong pack or cut");
  const std::string index_name = "stage-" + std::to_string(stage) + ".index.json";
  bool indexed = false, configured = false;
  for (const auto& entry : manifest.at("files")) {
    if (entry.at("name") == index_name && entry.at("half") == stage) indexed = true;
    if (entry.at("name") == "config.json" && entry.at("half").is_null()) configured = true;
  }
  require(indexed && configured, "unsigned stage metadata");
  const auto checkpoint = stage_checkpoint(dir.string(), stage, dir / "manifest.json");
  const auto index = document(dir / index_name);
  PackedHalf out = plan(index, stage);
  for (auto& name : checkpoint.shards) shard(out, dir / name, index.at("tensors"));
  for (const auto& [name, t] : out.tensors) require(!t.shard.empty(), "missing indexed tensor " + name);
  return out;
}

namespace {
class TensorReader {
 public:
  explicit TensorReader(const PackedTensor& t) : file_(t.shard, std::ios::binary) {
    if (!file_.seekg(t.file_offset)) throw std::runtime_error("cannot seek to packed tensor");
  }
  void next(void* buf, size_t n) { read(file_, buf, n); }

 private:
  std::ifstream file_;
};

void validate(const std::string& name, const PackedTensor& t, const uint8_t* src, size_t n) {
  if (t.type == "F8_E4M3") {
    if (std::any_of(src, src + n, [](uint8_t v) { return !v || v >= 127; }))
      throw std::runtime_error("invalid block scale");
  } else if (t.type == "F32" &&
             (name.ends_with(row_scale) || name.ends_with("scale_2") || name.ends_with("input_scale"))) {
    for (size_t i = 0; i < n; i += 4) {
      float v;
      std::memcpy(&v, src + i, 4);
      if (!(v > 0 && std::isfinite(v))) throw std::runtime_error("invalid matrix scale");
    }
  }
}
}  // namespace

void upload_half(PackedHalf& p, PackedDestination& dst, size_t window, const std::function<void()>& guard) {
  require(window >= 8 && window <= packed_window && window % 8 == 0, "invalid upload window");
  std::set<std::string> handled;
  size_t lane = 0;
  for (auto& group : p.groups) {
    auto& common = group.input;
    for (size_t i = 0; i < group.prefixes.size(); ++i) {
      const auto& prefix = group.prefixes[i];
      for (size_t j = 0; j < projections.size(); ++j) {
        const auto n = prefix + projections[j] + ".weight";
        const auto& v = p.tensors.at(n);
        const auto& s = p.tensors.at(n + "_scale");
        const auto input_name = prefix + projections[j] + ".input_scale";
        float input;
        TensorReader(p.tensors.at(input_name)).next(&input, 4);
        require(input > 0 && std::isfinite(input), "invalid expert input scale");
        auto& expected = common[j == 2];
        if (expected == 0) expected = input;
        require(expected == input, "expert input scales differ");
        handled.insert({n, n + "_scale", input_name});
        if (!j) {
          const uint64_t address = dst.address(v.offset);
          dst.copy(group.pointers + i * 8, &address, 8);
        }
        TensorReader values(v), scales(s);
        for (size_t b = 0; b < s.bytes;) {
          guard();
          const auto count = std::min(window / 8, s.bytes - b);
          auto* a = dst.host(lane++ % packed_lanes);
          auto* z = dst.host(lane++ % packed_lanes);
          values.next(a, count * 8);
          scales.next(z, count);
          validate(n + "_scale", s, z, count);
          dst.tiles(v.offset + b * 9, a, z, count);
          b += count;
        }
      }
    }
  }
  for (const auto& [name, t] : p.tensors) {
    if (handled.contains(name)) continue;
    TensorReader input(t);
    for (size_t pos = 0; pos < t.bytes;) {
      guard();
      const auto n = std::min(window, t.bytes - pos);
      auto* buf = dst.host(lane++ % packed_lanes);
      input.next(buf, n);
      validate(name, t, buf, n);
      dst.copy(t.offset + pos, buf, n);
      pos += n;
    }
  }
  guard();
}
}  // namespace ragon::advisor
