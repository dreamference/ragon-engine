#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#include "advisor/packed_half.hpp"
#include "advisor/packed_preflight.hpp"

using namespace ragon::advisor;
namespace {
constexpr size_t window = 32;
struct Destination final : PackedDestination {
  std::vector<uint8_t> block;
  // The largest ordinary fixture tensor is 96 bytes. An oversized read must reach the 32-byte copy assertion.
  std::array<std::array<uint8_t, 3 * window>, 4> staging{};
  size_t max_copy = 0;
  explicit Destination(size_t size) : block(size, 0) {}
  uint8_t* host(size_t lane) override { return staging.at(lane).data(); }
  uintptr_t address(size_t off) const override { return reinterpret_cast<uintptr_t>(block.data() + off); }
  void copy(size_t off, const void* src, size_t n) override {
    if (n > window || off + n > block.size()) throw std::runtime_error("upload exceeded bound");
    max_copy = std::max(max_copy, n);
    std::memcpy(&block.at(off), src, n);
  }
  void tiles(size_t off, const void* v, const void* s, size_t count) override {
    if (8 * count > window) throw std::runtime_error("retile exceeded bound");
    for (size_t i = 0; i < count; ++i) {
      copy(off + 9 * i, static_cast<const uint8_t*>(v) + 8 * i, 8);
      copy(off + 9 * i + 8, static_cast<const uint8_t*>(s) + i, 1);
    }
  }
};
}  // namespace
int main(int argc, char** argv) try {
  PackedPressure pressure;
  const auto planned = PackedHalf{0, {}, {}, 88671735808ULL}.peak();
  StageMemory memory{32768, 96 * 1024 - 269, 128 * 1024, true, 96 * 1024, 128 * 1024};
  pressure.admit(memory, planned, 0);
  auto refuses = [&](auto check) {
    try {
      check();
    } catch (const std::runtime_error&) {
      return;
    }
    throw std::runtime_error("memory limit failed open");
  };
  for (int stage : {0, 1}) {
    auto receipt = packed_receipt(stage, "pinned", memory, 0, 10000);
    verify_packed_peer(receipt, stage, "pinned", 13600);
    refuses([&] { verify_packed_peer(receipt, 1 - stage, "pinned", 10000); });
    refuses([&] { verify_packed_peer(receipt, stage, "other", 10000); });
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 9999); });
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 13601); });
    receipt["total_mb"] = 65536;
    refuses([&] { verify_packed_peer(receipt, stage, "pinned", 10000); });
  }
  --memory.dedicated_mb;
  refuses([&] { pressure.admit(memory, planned, 0); });
  refuses([&] { pressure.sample(memory, 1); });
  for (auto field : {&StageMemory::host_mb, &StageMemory::commit_mb, &StageMemory::process_commit_mb}) {
    auto low = memory;
    low.*field = 10239;
    refuses([&] { pressure.sample(low, 0); });
  }
  if (argc != 4) return 2;
  if (std::string(argv[1]) == "plan") {
    std::ifstream index(argv[3]);
    auto plan = PackedHalf::plan(nlohmann::json::parse(index), std::stoi(argv[2]));
    plan.verify_inventory();
    std::cout << plan.weights << " " << plan.peak() << "\n";
    return 0;
  }
  auto p = PackedHalf::open(argv[1], std::stoi(argv[2]), argv[3]);
  Destination dst(p.weights);
  upload_half(p, dst, window, [] {});
  // The caller supplies the expected tensor bytes and offsets independently of the loader.
  std::cout << p.weights << " " << p.peak() << " " << dst.max_copy << "\n";
  for (const auto& [name, t] : p.tensors) {
    if (name.ends_with("input_scale") || t.block_scale) continue;
    std::cout << name << " " << t.offset << " ";
    const bool tiles = p.tensors.contains(name + "_scale") && p.tensors.at(name + "_scale").block_scale;
    for (size_t i = 0; i < (tiles ? t.bytes + t.bytes / 8 : t.bytes); ++i) {
      constexpr char hex[] = "0123456789abcdef";
      auto v = dst.block.at(t.offset + i);
      std::cout << hex[v >> 4] << hex[v & 15];
    }
    std::cout << "\n";
  }
  for (const auto& g : p.groups)
    for (size_t i = 0; i < g.prefixes.size(); ++i) {
      uint64_t ptr;
      std::memcpy(&ptr, &dst.block.at(g.pointers + i * 8), 8);
      if (ptr != dst.address(p.tensors.at(g.prefixes[i] + "gate_proj.weight").offset)) return 3;
    }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
