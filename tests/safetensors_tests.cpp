// Checks of the safetensors loader and the weight upload (no GPU but for one, skipped without a device): a single
// model.safetensors, a sharded checkpoint with its index, a named adapter file, the refusals (no checkpoint, a
// truncated shard, a header longer than the file, offsets past the data), the positional reads the weight upload makes
// (TensorView::read, eight threads at once), the pages it drops from the file cache (Linux) and the sizes of the
// upload's device blocks (load_block_bytes, alloc_block); with a device, the uploader's slices from a block's front and end (alloc_back), no weights. The files
// are written to a fresh temporary directory, so the platform's mapping (mmap, or MapViewOfFile on Windows) is what is
// exercised.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/model.hpp"
#include "core/safetensors.hpp"
#include "file_cache.hpp"

namespace fs = std::filesystem;

static int failures = 0;
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                 \
    }                                                             \
  } while (0)

// A safetensors file: the little-endian header length, the JSON header, then `data`.
static void write_shard(const fs::path& path, const std::string& header, const std::vector<uint8_t>& data) {
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = header.size();
  uint8_t len[8];
  for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(n >> (8 * i));
  f.write(reinterpret_cast<const char*>(len), 8);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

static void write_text(const fs::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary) << text;
}

static std::vector<uint8_t> iota_bytes(size_t n, uint8_t first) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(first + i);
  return v;
}

static bool throws(const fs::path& dir) {
  try {
    ragon::Checkpoint ck(dir.string());
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

static void single_file(const fs::path& dir) {
  fs::create_directories(dir);
  const std::vector<uint8_t> data = iota_bytes(4 * 2 + 3, 10);  // a 2x2 BF16 tensor, then 3 U8
  write_shard(dir / "model.safetensors",
              R"({"__metadata__":{"format":"pt"},)"
              R"("w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},)"
              R"("b":{"dtype":"U8","shape":[3],"data_offsets":[8,11]}})",
              data);
  const ragon::Checkpoint ck(dir.string());
  EXPECT(ck.count() == 2);
  EXPECT(ck.has("w") && ck.has("b") && !ck.has("__metadata__"));
  const ragon::TensorView& w = ck.get("w");
  EXPECT(w.dtype == "BF16");
  EXPECT((w.shape == std::vector<int64_t>{2, 2}));
  EXPECT(w.numel() == 4);
  EXPECT(w.bytes == 8);
  EXPECT(std::memcmp(w.data, data.data(), 8) == 0);
  const ragon::TensorView& b = ck.get("b");
  EXPECT(b.dtype == "U8" && b.bytes == 3);
  EXPECT(b.data[0] == 18 && b.data[2] == 20);
  bool missing = false;
  try {
    (void)ck.get("absent");
  } catch (const std::exception&) {
    missing = true;
  }
  EXPECT(missing);
}

static void sharded(const fs::path& dir) {
  fs::create_directories(dir);
  const std::vector<uint8_t> a = iota_bytes(16, 0), b = iota_bytes(6, 100);
  write_shard(dir / "model-00001-of-00002.safetensors",
              R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", a);
  write_shard(dir / "model-00002-of-00002.safetensors",
              R"({"y":{"dtype":"F8_E4M3","shape":[2,3],"data_offsets":[0,6]},)"
              R"("z":{"dtype":"U8","shape":[0],"data_offsets":[6,6]}})",
              b);
  write_text(dir / "model.safetensors.index.json",
             R"({"metadata":{"total_size":22},"weight_map":{"x":"model-00001-of-00002.safetensors",)"
             R"("y":"model-00002-of-00002.safetensors","z":"model-00002-of-00002.safetensors"}})");
  // A stray model.safetensors beside an index is ignored: the index names the shards.
  write_shard(dir / "model.safetensors", R"({"stray":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", {1});
  const ragon::Checkpoint ck(dir.string());
  EXPECT(ck.count() == 3);
  EXPECT(!ck.has("stray"));
  EXPECT(ck.get("x").dtype == "F32" && ck.get("x").bytes == 16);
  EXPECT(std::memcmp(ck.get("x").data, a.data(), 16) == 0);
  EXPECT((ck.get("y").shape == std::vector<int64_t>{2, 3}));
  EXPECT(std::memcmp(ck.get("y").data, b.data(), 6) == 0);
  EXPECT(ck.get("z").bytes == 0 && ck.get("z").numel() == 0);
  // The tensors come back in name order, whatever shard holds them.
  std::string order;
  for (const auto& [name, t] : ck.tensors()) order += name;
  EXPECT(order == "xyz");
}

static void named_file(const fs::path& dir) {
  fs::create_directories(dir);
  write_shard(dir / "adapter_model.safetensors",
              R"({"lora_A":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}})", iota_bytes(4, 7));
  const ragon::Checkpoint ck(dir.string(), "adapter_model.safetensors");
  EXPECT(ck.count() == 1);
  EXPECT(ck.get("lora_A").data[3] == 10);
  EXPECT(throws(dir));  // without an index or a model.safetensors the directory is no checkpoint
}

static void refusals(const fs::path& dir) {
  fs::create_directories(dir / "none");
  EXPECT(throws(dir / "none"));
  EXPECT(throws(dir / "absent"));

  fs::create_directories(dir / "truncated");
  write_text(dir / "truncated" / "model.safetensors", "abc");
  EXPECT(throws(dir / "truncated"));

  fs::create_directories(dir / "empty");
  write_text(dir / "empty" / "model.safetensors", "");
  EXPECT(throws(dir / "empty"));

  fs::create_directories(dir / "long_header");
  {
    std::ofstream f(dir / "long_header" / "model.safetensors", std::ios::binary);
    const uint8_t len[8] = {0xff, 0xff, 0, 0, 0, 0, 0, 0};
    f.write(reinterpret_cast<const char*>(len), 8);
    f << "{}";
  }
  EXPECT(throws(dir / "long_header"));

  fs::create_directories(dir / "bad_offsets");
  write_shard(dir / "bad_offsets" / "model.safetensors",
              R"({"w":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})", iota_bytes(4, 0));
  EXPECT(throws(dir / "bad_offsets"));

  fs::create_directories(dir / "reversed");
  write_shard(dir / "reversed" / "model.safetensors",
              R"({"w":{"dtype":"U8","shape":[2],"data_offsets":[3,1]}})", iota_bytes(4, 0));
  EXPECT(throws(dir / "reversed"));

  fs::create_directories(dir / "missing_shard");
  write_text(dir / "missing_shard" / "model.safetensors.index.json",
             R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})");
  EXPECT(throws(dir / "missing_shard"));
}

// TensorView::read gives the view's bytes from its file: any [from, from + n), from eight threads (one per lane) at
// once, a 3 MiB tensor that starts at an odd offset after another one; a view of host memory reads from data; reads
// past the tensor or with a lane outside 0-7 are refused.
static void file_reads(const fs::path& dir) {
  fs::create_directories(dir);
  std::vector<uint8_t> data(7 + (size_t(3) << 20));
  std::mt19937 rng(11);
  for (uint8_t& b : data) b = static_cast<uint8_t>(rng());
  write_shard(dir / "model.safetensors",
              R"({"a":{"dtype":"U8","shape":[7],"data_offsets":[0,7]},)"
              R"("big":{"dtype":"U8","shape":[3145728],"data_offsets":[7,3145735]}})",
              data);
  const ragon::Checkpoint ck(dir.string());
  const ragon::TensorView& big = ck.get("big");
  EXPECT(big.file != nullptr && big.bytes == (size_t(3) << 20));
  EXPECT(std::memcmp(big.data, data.data() + 7, big.bytes) == 0);
  std::vector<uint8_t> whole(big.bytes);
  big.read(0, big.bytes, whole.data());
  EXPECT(std::memcmp(whole.data(), data.data() + 7, big.bytes) == 0);
  std::vector<std::vector<uint8_t>> part(8);
  std::vector<std::thread> ts;
  const size_t step = big.bytes / 8 + 5;
  for (int k = 0; k < 8; ++k)
    ts.emplace_back([&, k] {
      const size_t a = std::min(big.bytes, step * k), b = std::min(big.bytes, step * (k + 1));
      part[k].resize(b - a);
      for (int rep = 0; rep < 4; ++rep) big.read(a, b - a, part[k].data(), k);
    });
  for (std::thread& t : ts) t.join();
  for (int k = 0; k < 8; ++k) {
    const size_t a = std::min(big.bytes, step * k);
    EXPECT(std::memcmp(part[k].data(), data.data() + 7 + a, part[k].size()) == 0);
  }
  uint8_t three[3] = {};
  ck.get("a").read(4, 3, three);
  EXPECT(three[0] == data[4] && three[2] == data[6]);

  ragon::TensorView host;
  host.data = data.data();
  host.bytes = 5;
  host.read(1, 3, three);
  EXPECT(three[0] == data[1] && three[2] == data[3]);

  auto refused = [](auto f) {
    try {
      f();
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  EXPECT(refused([&] { big.read(big.bytes - 2, 3, whole.data()); }));
  EXPECT(refused([&] { host.read(6, 0, three); }));
  EXPECT(refused([&] { big.read(0, 1, three, 8); }));
  EXPECT(refused([&] { big.read(0, 1, three, -1); }));
}

// The upload's blocks: sized by the bytes still to come, at most the cap, never under the slice; a block the device
// cannot give in one piece is halved down to the slice, and only a slice that does not fit at all is refused.
static void load_blocks() {
  constexpr size_t MiB = size_t(1) << 20, GiB = size_t(1) << 30;
  // The 27B text model (20.151 GB) with 8 GiB blocks: 8, 8, then the 2.77 GiB left in one block.
  size_t left = 20151000000 / 4096 * 4096, held = 0;
  std::vector<size_t> blocks;
  while (left) {
    const size_t b = ragon::load_block_bytes(4096, left, 8 * GiB);
    blocks.push_back(b), held += b, left -= std::min(left, b);
  }
  EXPECT(blocks.size() == 3);
  EXPECT(blocks[0] == 8 * GiB && blocks[1] == 8 * GiB);
  EXPECT(held == 20151000000 / 4096 * 4096);  // the last block ends where the weights end
  EXPECT(ragon::load_block_bytes(3 * GiB, GiB, 8 * GiB) == 3 * GiB);  // a slice larger than what was expected
  EXPECT(ragon::load_block_bytes(4096, 0, 8 * GiB) == 64 * MiB);      // nothing expected: 64 MiB
  EXPECT(ragon::load_block_bytes(4096, 0, 16 * MiB) == 16 * MiB);
  EXPECT(ragon::load_block_bytes(5000, 20 * GiB, 0) == 5000);         // cap 0: a block per tensor
  // No cap by default: amd-box's 32768-context load (weights, drafter and a 11776-page pool, 71.08 GB) in one block.
  if (!std::getenv("RAGON_LOAD_BLOCK_MB")) {
    const size_t load = 71081200000 / 4096 * 4096;
    EXPECT(ragon::load_block_bytes(4096, load, ragon::load_block_cap()) == load);
  }
  // A device that gives at most 3 MiB in one piece.
  int calls = 0;
  auto at_most_3 = [&](void** p, size_t b) {
    ++calls;
    static uint8_t dummy;
    if (b > 3 * MiB) return false;
    *p = &dummy;
    return true;
  };
  size_t bytes = 16 * MiB;
  EXPECT(ragon::alloc_block(bytes, MiB, at_most_3) != nullptr);
  EXPECT(bytes == 2 * MiB && calls == 4);  // 16, 8, 4, 2 MiB
  bytes = 5 * MiB;
  bool refused = false;
  try {
    ragon::alloc_block(bytes, 5 * MiB, at_most_3);
  } catch (const std::bad_alloc&) {
    refused = true;
  }
  EXPECT(refused);
  bytes = 3 * MiB + 4096;  // halving stops at the slice (3 MiB), not below it
  calls = 0;
  EXPECT(ragon::alloc_block(bytes, 3 * MiB, at_most_3) != nullptr);
  EXPECT(bytes == 3 * MiB && calls == 2);
}

// The uploader's slices on a device, no weights: one block holds the front slices and the tail slice taken first,
// in that order, without overlap and 4 KiB aligned, and nothing is left; past the expected bytes a block of its own.
static void uploader_slices() {
  std::vector<void*> owned;
  try {
    ragon::Uploader up(owned);
    using U = ragon::Uploader;
    const size_t a = 5000, b = size_t(3) << 20, tail = size_t(1) << 20;
    up.expect(U::slice(a) + U::slice(b) + U::slice(tail));
    auto* t = static_cast<uint8_t*>(up.alloc_back(tail));
    auto* x = static_cast<uint8_t*>(up.alloc(a));
    auto* y = static_cast<uint8_t*>(up.alloc(b));
    EXPECT(owned.size() == 1 && x == owned[0]);
    EXPECT(y == x + U::slice(a) && t == y + U::slice(b));
    EXPECT(reinterpret_cast<uintptr_t>(y) % 4096 == 0 && reinterpret_cast<uintptr_t>(t) % 4096 == 0);
    EXPECT(up.room() == 0);
    up.alloc(100);
    EXPECT(owned.size() == 2);
  } catch (const std::exception& e) {
    std::printf("uploader slices: no device (%s), skipped\n", e.what());
  }
  for (void* p : owned) (void)ragon::gpu::device_free(p);
}

#ifdef __linux__
// A checkpoint's pages leave the file cache when asked, except the few around its mapped header. The file is in the
// working directory: a file in a memory file system has no other copy and stays.
static void releases_cache() {
  const fs::path dir = fs::current_path() / ("safetensors-cache-" + std::to_string(std::random_device{}()));
  fs::create_directories(dir);
  const size_t n = size_t(64) << 20;
  const std::vector<uint8_t> data = iota_bytes(n, 1);
  write_shard(dir / "model.safetensors",
              R"({"w":{"dtype":"U8","shape":[67108864],"data_offsets":[0,67108864]}})", data);
  const std::string file = (dir / "model.safetensors").string();
  {
    const ragon::Checkpoint ck(dir.string());
    std::vector<uint8_t> got(n);
    const ragon::TensorView& w = ck.get("w");
    w.file->read(w.offset, n, got.data(), 0);
    EXPECT(ragon::test::cached_bytes(file) >= n);
    ck.release_cache();
    EXPECT(ragon::test::cached_bytes(file) <= n / 8);
    w.file->read(w.offset, n, got.data(), 0);
    EXPECT(got == data);
  }
  fs::remove_all(dir);
}
#endif

int main() {
  const fs::path root =
      fs::temp_directory_path() / ("ragon-safetensors-tests-" + std::to_string(std::random_device{}()));
  try {
    fs::remove_all(root);
    single_file(root / "single");
    sharded(root / "sharded");
    named_file(root / "adapter");
    refusals(root / "refusals");
    file_reads(root / "reads");
#ifdef __linux__
    releases_cache();
#endif
    load_blocks();
    uploader_slices();
  } catch (const std::exception& e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    ++failures;
  }
  std::error_code ec;
  fs::remove_all(root, ec);
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("safetensors tests passed\n");
  return 0;
}
