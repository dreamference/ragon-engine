#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace ragon::advisor {

constexpr size_t packed_window = 64ULL << 20;
constexpr size_t packed_lanes = 4;  // pinned windows of an upload
struct PackedTensor {
  std::filesystem::path shard;
  std::string type;
  std::vector<size_t> shape;
  size_t file_offset = 0, bytes = 0, offset = 0;
  bool block_scale = false;
};

struct ExpertGroup {
  std::vector<std::string> prefixes;
  size_t pointers = 0, scales = 0;
  float input[2]{};
};

struct PackedHalf {
  int stage;
  std::map<std::string, PackedTensor> tensors;
  std::vector<ExpertGroup> groups;
  size_t weights = 0;
  size_t cache() const { return stage == 0 ? 508638720 : 428354816; }
  size_t rows() const { return 512 * (4 * 4096 * 2 + 4) + (stage ? 154880 * 4 : 0); }
  size_t runtime() const { return cache() + rows() + 244320768; }
  void verify_inventory() const;
  size_t peak() const;
  static PackedHalf plan(const nlohmann::json& index, int stage);
  static PackedHalf open(const std::filesystem::path& dir, int stage, const std::string& manifest_hash);
};

// The destination owns one weight allocation. Expert tiles hold eight packed bytes and their scale.
struct PackedDestination {
  virtual ~PackedDestination() = default;
  virtual uint8_t* host(size_t lane) = 0;
  virtual uintptr_t address(size_t offset) const = 0;
  virtual void copy(size_t offset, const void* src, size_t bytes) = 0;
  virtual void tiles(size_t offset, const void* values, const void* scales, size_t blocks) = 0;
};

void upload_half(PackedHalf& half, PackedDestination& dst, size_t window, const std::function<void()>& check_memory);

}  // namespace ragon::advisor
