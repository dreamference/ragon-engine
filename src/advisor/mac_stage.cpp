#include "advisor/mac_stage.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "serve/host_memory.hpp"

namespace ragon::advisor::mac {
namespace {

using nlohmann::json;

constexpr const char* kLayerPrefix = "model.language_model.layers.";
// The format's own bound on a header; the 48-layer checkpoint's longest is 9.4 MB.
constexpr uint64_t kMaxHeader = 100'000'000;

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

// The layer number of a target layer's tensor, -1 for any other name.
int layer_of(const std::string& name) {
  if (!starts_with(name, kLayerPrefix)) return -1;
  const size_t from = std::char_traits<char>::length(kLayerPrefix), dot = name.find('.', from);
  if (dot == std::string::npos || dot == from || dot - from > 2) return -1;
  int n = 0;
  for (size_t i = from; i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
    n = 10 * n + (name[i] - '0');
  }
  return n;
}

bool in_table(const std::string& name) {
  if (name.find("ngram_embedding") == std::string::npos) return false;
  // Only these tensors of the pinned 128-shard table are read through windows.
  static const auto keys = [] {
    const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    std::set<std::string> names{prefix + "weight_scale_2"};
    for (int i = 0; i < 128; ++i) {
      const auto shard = prefix + "shard_" + std::to_string(i);
      names.insert(shard + ".weight");
      names.insert(shard + ".weight_scale");
    }
    return names;
  }();
  if (!keys.contains(name)) fail("unexpected n-gram table tensor " + name);
  return true;
}

uint64_t dtype_bytes(const std::string& dtype) {
  if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" || dtype == "F8_E4M3") return 1;
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32" || dtype == "I32") return 4;
  if (dtype == "F64" || dtype == "I64") return 8;
  fail("unknown dtype " + dtype);
}

json parse_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path.filename().string());
  return json::parse(f);
}

// A shard's header; in `data_at` where its data starts, in `data_bytes` the bytes the file holds from there.
json read_header(const std::filesystem::path& path, uint64_t& data_at, uint64_t& data_bytes) {
  const std::string file = path.filename().string();
  std::ifstream f(path, std::ios::binary);
  std::error_code ec;
  const uint64_t size = std::filesystem::file_size(path, ec);
  if (!f || ec) fail("cannot open " + file);
  unsigned char len[8];
  if (!f.read(reinterpret_cast<char*>(len), 8)) fail("truncated shard " + file);
  uint64_t n = 0;
  for (int i = 0; i < 8; ++i) n |= uint64_t(len[i]) << (8 * i);
  if (n > kMaxHeader || n > size - 8) fail("bad header length in " + file);
  std::string text(size_t(n), '\0');
  if (!f.read(text.data(), std::streamsize(n))) fail("truncated shard " + file);
  data_at = 8 + n, data_bytes = size - data_at;
  return json::parse(text);
}

uint64_t tensor_bytes(const std::string& name, const json& info, uint64_t data_bytes) {
  const auto range = info.at("data_offsets").get<std::vector<uint64_t>>();
  if (range.size() != 2 || range[1] < range[0] || range[1] > data_bytes) fail("bad byte range for " + name);
  const uint64_t bytes = range[1] - range[0];
  uint64_t want = dtype_bytes(info.at("dtype").get<std::string>());
  for (const uint64_t d : info.at("shape").get<std::vector<uint64_t>>()) {
    if (d && want > data_bytes / d) fail("the shape of " + name + " is larger than its shard");
    want *= d;
  }
  if (bytes != want) fail("the byte range of " + name + " does not match its shape");
  return bytes;
}

std::string gib(uint64_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f GiB", double(bytes) / double(kGiB));
  return b;
}

// Whether the stage and its session are within what one Mac of the chain runs.
std::string refuse_limits(const StageLoad& l) {
  const auto over = [](const char* what, int asked, int most) {
    return "a Mac advisor stage runs 1 to " + std::to_string(most) + " " + what + ", not " + std::to_string(asked);
  };
  if (l.stage < 0 || l.stage >= kStages)
    return "the Mac advisor chain has stages 0 to " + std::to_string(kStages - 1) + ", not " + std::to_string(l.stage);
  if (l.sessions < 1 || l.sessions > kMaxStageSessions) return over("session(s)", l.sessions, kMaxStageSessions);
  if (l.context < 1 || l.context > kMaxStageContext) return over("tokens of context", l.context, kMaxStageContext);
  if (l.chunk < 1 || l.chunk > kMaxStageChunk) return over("rows a chunk", l.chunk, kMaxStageChunk);
  if (l.draft) return "a Mac advisor stage runs the target model only, without a draft model";
  return "";
}

}  // namespace

int tensor_stage(const std::string& name) {
  const int layer = layer_of(name);
  if (layer >= 0 && layer < kLayers) return layer / kLayersPerStage;
  if (name == "model.language_model.embed_tokens.weight") return 0;
  if (name == "lm_head.weight" || starts_with(name, "model.language_model.hyper_connection_mixer.")) return kStages - 1;
  if (starts_with(name, "model.visual.") || starts_with(name, "mtp.")) return kNotLoaded;
  fail("tensor " + name + " belongs to no stage of the " + std::to_string(kLayers) + "-layer advisor");
}

StageFiles read_stage_files(const std::filesystem::path& dir, int stage) {
  if (stage < 0 || stage >= kStages) fail("no stage " + std::to_string(stage));
  const json index = parse_file(dir / "model.safetensors.index.json");
  std::map<std::string, std::set<std::string>> shards;  // the stage's tensors by the shard that holds them
  std::set<int> layers;
  bool ends[3] = {};  // embeddings, final mixer, head
  bool table = false;
  for (const auto& [name, shard] : index.at("weight_map").items()) {
    const bool table_key = in_table(name);
    if (tensor_stage(name) != stage) continue;
    shards[shard.get<std::string>()].insert(name);
    if (const int layer = layer_of(name); layer >= 0) layers.insert(layer);
    else ends[name == "lm_head.weight" ? 2 : name.find("mixer") != std::string::npos ? 1 : 0] = true;
    table |= table_key && name.ends_with(".weight");
  }
  if (layers.size() != size_t(kLayersPerStage))
    fail("the index has " + std::to_string(layers.size()) + " of the " + std::to_string(kLayersPerStage) +
         " layers of stage " + std::to_string(stage));
  if (stage == 0 && !(ends[0] && table)) fail("the index lacks the embeddings or the n-gram table");
  if (stage == kStages - 1 && !(ends[1] && ends[2])) fail("the index lacks the final mixer or the output head");

  StageFiles out;
  for (const auto& [shard, names] : shards) {
    if (std::filesystem::path(shard).filename() != shard) fail("the index names a shard outside the checkpoint");
    uint64_t data_at = 0, data_bytes = 0;
    const json header = read_header(dir / shard, data_at, data_bytes);
    size_t found = 0;
    for (const auto& [name, info] : header.items()) {
      if (name == "__metadata__" || tensor_stage(name) != stage) continue;
      if (!names.count(name)) fail(shard + " holds " + name + ", which the index does not place there");
      ++found;
      const uint64_t bytes = tensor_bytes(name, info, data_bytes);
      const uint64_t offset = data_at + info.at("data_offsets")[0].get<uint64_t>();
      (stage == 0 && in_table(name) ? out.table : out.tensors)
          .push_back({name, shard, info.at("dtype"), info.at("shape").get<std::vector<uint64_t>>(), offset, bytes});
    }
    if (found != names.size())
      fail(shard + " lacks " + std::to_string(names.size() - found) + " tensors the index places there");
  }
  return out;
}

uint32_t row_bytes(const StageFiles& files, int stage) {
  // Every layer has one, with a value for each of a row's: this is the stage's first.
  const std::string norm = kLayerPrefix + std::to_string(stage * kLayersPerStage) + ".mlp_hyper_connection.hc_norm.weight";
  for (const auto& t : files.tensors)
    if (t.name == norm && t.shape.size() == 1) return uint32_t(t.shape[0] * 2);
  fail("no layer names the width of a row");
}

StageWeights read_stage_weights(const std::filesystem::path& dir, int stage) {
  const StageFiles files = read_stage_files(dir, stage);
  StageWeights w;
  for (const auto& t : files.tensors) w.bytes += t.bytes;
  for (const auto& t : files.table) w.table += t.bytes;
  return w;
}

std::string refuse_stage(const StageLoad& l, uint64_t weights, const StageHost& host) {
  if (auto why = refuse_limits(l); !why.empty()) return why;
  const struct { const char* what; uint64_t bytes, cap; } parts[] = {
      {"weights", weights, kWeightCap},
      {"n-gram table windows", l.table_windows, l.stage == 0 ? kTableCap : 0},
      {"session state", l.state, kStateCap},
      {"scratch", l.scratch, kScratchCap},
  };
  const std::string who = "advisor stage " + std::to_string(l.stage);
  uint64_t peak = 0;
  for (const auto& p : parts) {
    if (p.bytes > p.cap) return who + " plans " + gib(p.bytes) + " of " + p.what + ", over its cap of " + gib(p.cap);
    if (!p.bytes && p.cap) return who + " plans no " + p.what + ": the plan is incomplete";
    peak += p.bytes;  // each part is within its cap: 39 GiB at most
  }
  if (!host.memsize || !host.working_set || host.avail_mb < 0)
    return "cannot read this Mac's physical memory, Metal working set or available memory; " + who +
           " does not load without them";
  const uint64_t ceiling = std::min(host.working_set, kWiredCeiling);
  if (peak > ceiling)
    return who + " needs " + gib(peak) + ", over the " + gib(ceiling) + " this Mac may hold for the GPU";
  // Whole MiB, a last partial one counted: available memory is read in MiB.
  const long need_mb = long((peak + (uint64_t{1} << 20) - 1) >> 20);
  const long reserve_mb = std::max(kStageReserveMb, serve::metal_admit_reserve_mb(host.memsize));
  if (host.avail_mb - need_mb < reserve_mb)
    return who + " needs " + std::to_string(need_mb) + " MiB and must leave " + std::to_string(reserve_mb) +
           " MiB available, but only " + std::to_string(host.avail_mb) + " MiB is available: short by " +
           std::to_string(need_mb + reserve_mb - host.avail_mb) + " MiB. Close applications and start again.";
  return "";
}

std::string refuse_stage(const StageLoad& l, const std::filesystem::path& dir, const StageHost& host) {
  if (auto why = refuse_limits(l); !why.empty()) return why;  // before the headers: the stage picks the shards
  try {
    return refuse_stage(l, read_stage_weights(dir, l.stage).bytes, host);
  } catch (const std::exception& e) {
    return "advisor stage " + std::to_string(l.stage) + " cannot size its weights: " + e.what();
  }
}

}  // namespace ragon::advisor::mac
