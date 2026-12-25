// The loader of a Mac advisor stage (src/backend/metal/stage_ranges.hpp, src/advisor/mac_stage_load.hpp) on small
// files, with the Metal device replaced by one that counts, and can refuse: the page runs and the buffer limit, a
// copy charged once, the scales, the n-gram table's windows, and that a refused stage maps nothing. Host only.
// `ragon-mac-stage-load-tests DIR STAGE` plans and maps a stage of the real checkpoint and reads its scales instead.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "advisor/mac_stage_load.hpp"
#include "mac_stage_fixture.hpp"

namespace fs = std::filesystem;
using namespace ragon::metal;
using namespace ragon::advisor;
using mac::MacStage;
using mac::StageRefused;
using namespace mac_stage_fixture;

namespace {

int failures = 0;
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                 \
    }                                                             \
  } while (0)

std::string error(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

// A device of host memory. `refuse` is the number of the wrap it turns down (-1: none).
struct FakeBuffers : StageBuffers {
  int wraps = 0, refuse = -1;
  bool full = false;  // no memory for a buffer of its own
  uint64_t wrapped = 0, added = 0;
  std::vector<std::vector<uint8_t>> own;
  bool wrap(const void*, size_t bytes) override {
    if (wraps++ == refuse) return false;
    wrapped += bytes;
    return true;
  }
  void* add(size_t bytes) override {
    if (full) return nullptr;
    added += bytes;
    own.emplace_back(bytes, uint8_t(0xEE));
    return own.back().data();
  }
};

StageTensor at(const std::string& name, uint64_t offset, uint64_t bytes, const std::string& shard = "a") {
  return {name, shard, "BF16", {bytes / 2}, offset, bytes};
}

void plan_groups_pages() {
  // 100-byte pages: neighbours share a run, a gap of a whole page does not, nor does another shard.
  const auto p = plan_stage({at("c", 460, 40), at("a", 108, 60), at("b", 168, 40), at("d", 8, 40, "b")}, 100, 1000);
  EXPECT(p.buffers.size() == 3 && p.copied == 0 && p.mapped == 200 + 100 + 100 && p.resident() == 400);
  EXPECT(p.buffers[0].offset == 100 && p.buffers[0].length == 200 && p.buffers[1].offset == 400);
  EXPECT(p.tensors.at("a").buffer == 0 && p.tensors.at("a").offset == 8);
  EXPECT(p.tensors.at("b").buffer == 0 && p.tensors.at("b").offset == 68);
  EXPECT(p.tensors.at("c").buffer == 1 && p.tensors.at("c").offset == 60);
  EXPECT(p.buffers[2].shard == "b" && p.tensors.at("d").offset == 8);
}

void plan_caps_buffers() {
  std::vector<StageTensor> row;
  for (int i = 0; i < 10; ++i) row.push_back(at("t" + std::to_string(i), uint64_t(i) * 200, 200));
  EXPECT(plan_stage(row, 100, 2000).buffers.size() == 1);
  for (const uint64_t cap : {1999u, 600u, 200u}) {
    const auto p = plan_stage(row, 100, cap);
    EXPECT(p.buffers.size() == (cap == 1999 ? 2u : cap == 600 ? 4u : 10u));
    for (const auto& b : p.buffers) EXPECT(b.length <= cap);
    EXPECT(p.mapped == 2000);
    for (const auto& [name, t] : p.tensors) {
      const auto& b = p.buffers[t.buffer];
      EXPECT(b.offset + t.offset == t.tensor.offset && t.offset + t.tensor.bytes <= b.length);
    }
  }
  EXPECT(has(error([&] { plan_stage(row, 100, 199); }), "larger than a Metal buffer"));
  EXPECT(has(error([&] { plan_stage({at("x", 0, 4), at("x", 4, 4)}, 100, 200); }), "there twice"));
}

void plan_charges_a_copy_once() {
  // b sits at 2 mod 4: it is copied, and no page run is made for it. The two others stay in place.
  const auto p = plan_stage({at("a", 100, 40), at("b", 502, 20), at("c", 902, 20), at("d", 1000, 8)}, 100, 1000);
  EXPECT(p.buffers.size() == 3 && p.mapped == 200 && p.copied == 64);
  EXPECT(p.buffers[2].shard.empty() && p.buffers[2].length == 64);
  EXPECT(p.tensors.at("b").buffer == 2 && p.tensors.at("c").buffer == 2 && p.tensors.at("c").offset == 32);
  EXPECT(plan_stage({at("b", 502, 20), at("c", 902, 20)}, 100, 100).copied == 64);  // two may share one buffer
  EXPECT(plan_stage({at("b", 502, 60), at("c", 902, 60)}, 100, 100).buffers.size() == 2);
  EXPECT(has(error([&] { plan_stage({at("b", 502, 200)}, 100, 100); }), "larger than a Metal buffer"));
}

const uint64_t kPage = uint64_t(::sysconf(_SC_PAGESIZE));
mac::StageDevice mini() { return {64 * mac::kGiB, 51 * mac::kGiB, 38 * mac::kGiB, kPage}; }
StageMemoryPolicy on(long avail_mb = 64000) { return darwin_stage_memory("1", [=] { return avail_mb; }); }

struct Loaded {
  FakeBuffers* fake = nullptr;
  int opened = 0;
  std::unique_ptr<MacStage> stage;
  Loaded(const fs::path& dir, int stage_no, const StageMemoryPolicy& memory = on(), int refuse = -1,
         mac::StageDevice device = mini()) {
    stage = std::make_unique<MacStage>(dir, stage_no, memory, device, [&] {
      auto b = std::make_unique<FakeBuffers>();
      b->refuse = refuse, fake = b.get(), ++opened;
      return b;
    });
  }
};

// Every tensor of the stage reads as it was written, wherever the plan put it.
void expect_bytes(StageWeights& w, const std::vector<T>& tensors, int stage) {
  size_t n = 0;
  for (const T& t : tensors) {
    if (mac::tensor_stage(t.name) != stage || has(t.name, "ngram_embedding")) continue;
    ++n;
    const auto& p = w.at(t.name);
    EXPECT(p.tensor.bytes == t.data.size() && std::memcmp(w.host(p), t.data.data(), t.data.size()) == 0);
  }
  EXPECT(n == w.plan().tensors.size());
}

void load_reads_back() {
  const auto tensors = model();
  for (const size_t mod : {8u, 0u, 4u, 2u, 1u}) {
    Dir d;
    write(d.path, tensors, mod);
    for (int s = 0; s < mac::kStages; ++s) {
      Loaded l(d.path, s);
      auto& w = l.stage->weights();
      expect_bytes(w, tensors, s);
      EXPECT(l.fake->wrapped == w.plan().mapped && l.fake->added == w.plan().copied);
      EXPECT(mod % 4 ? w.plan().copied > 0 : w.plan().copied == 0);
      EXPECT((l.stage->table() != nullptr) == (s == 0));
    }
    // A refused wrap becomes a copy of the same range, charged once.
    Loaded kept(d.path, 0), copied(d.path, 0, on(), 0);
    expect_bytes(copied.stage->weights(), tensors, 0);
    const auto &a = kept.stage->weights().plan(), &b = copied.stage->weights().plan();
    EXPECT(a.resident() == b.resident() && (b.copied > a.copied) == (a.mapped > 0));
    EXPECT(copied.fake->wrapped == b.mapped && copied.fake->added == b.copied);
  }
}

// A buffer of its own that finds no memory is std::bad_alloc, with the size asked for, at a copied tensor and at a
// refused wrap alike.
void no_memory_is_bad_alloc() {
  for (const size_t mod : {2u, 8u}) {
    Dir d;
    write(d.path, model(), mod);
    std::string what;
    try {
      MacStage s(d.path, 0, on(), mini(), [] {
        auto b = std::make_unique<FakeBuffers>();
        b->full = true, b->refuse = 0;
        return b;
      });
    } catch (const std::bad_alloc& e) {
      what = e.what();
    } catch (const std::exception& e) {
      what = std::string("not std::bad_alloc: ") + e.what();
    }
    EXPECT(what.starts_with("no memory for a buffer of ") && has(what, " bytes of the stage's weights"));
  }
}

void refusal_maps_nothing() {
  Dir d;
  write(d.path, model());
  const auto refused = [&](int stage, const StageMemoryPolicy& memory, mac::StageDevice device = mini()) {
    int opened = 0;
    std::string why;
    try {
      MacStage s(d.path, stage, memory, device, [&] {
        ++opened;
        return std::make_unique<FakeBuffers>();
      });
    } catch (const StageRefused& e) {
      why = e.what();
    }
    EXPECT(opened == 0 && !why.empty());
    return why;
  };
  // The switch: off in every spelling but 1, and then the Mac's memory is not even read.
  int reads = 0;
  for (const char* v : {static_cast<const char*>(nullptr), "0", "true"})
    EXPECT(has(refused(0, darwin_stage_memory(v, [&] { return ++reads, 64000L; })), "switched off"));
  EXPECT(reads == 0);
  EXPECT(Loaded(d.path, 0).opened == 1);
  // The plan's own peak: a page or two of weights, 1 GiB of windows and a chunk's rows, 4 GiB of state, 3 of scratch.
  uint64_t peak = Loaded(d.path, 0).stage->weights().plan().resident() + (8 * mac::kGiB) + 512 * 16 * 90;
  const long need = long((peak + (1 << 20) - 1) >> 20) + 16384;
  EXPECT(Loaded(d.path, 0, on(need)).opened == 1);
  EXPECT(has(refused(0, on(need - 1)), "short by 1 MiB"));
  EXPECT(has(refused(0, on(-1)), "cannot read this Mac"));
  auto small = mini();
  small.working_set = peak;
  EXPECT(Loaded(d.path, 0, on(), -1, small).opened == 1);
  small.working_set = peak - 1;
  EXPECT(has(refused(0, on(), small), "may hold for the GPU"));
  EXPECT(!error([&] { Loaded(d.path, 3); }).empty());
}

// `edit` spoils the model; the loader must say why. Header faults must be found before any buffer is made.
std::string spoiled(const std::function<void(std::vector<T>&)>& edit, bool before_buffers = true) {
  auto tensors = model();
  edit(tensors);
  Dir d;
  write(d.path, tensors);
  int opened = 0;
  const auto why = error([&] {
    MacStage(d.path, 0, on(), mini(), [&] {
      ++opened;
      return std::make_unique<FakeBuffers>();
    });
  });
  EXPECT(opened == (before_buffers ? 0 : 1));
  return why;
}
T& named(std::vector<T>& v, const std::string& name) {
  for (auto& t : v)
    if (t.name == name) return t;
  throw std::runtime_error("no " + name);
}
void drop(std::vector<T>& v, const std::string& name) {
  std::erase_if(v, [&](const T& t) { return t.name == name; });
}

void scales() {
  const auto gone = [](const std::string& n) { return [n](auto& v) { drop(v, n); }; };
  EXPECT(has(spoiled(gone(kExpert + ".weight_scale")), "has no weight_scale"));
  EXPECT(has(spoiled(gone(kExpert + ".weight_scale_2")), "has no weight_scale_2"));
  EXPECT(has(spoiled(gone(kFp8 + ".weight_scale")), "has no weight_scale"));
  EXPECT(has(spoiled(gone(kExpert + ".weight")), "scales a matrix the stage does not hold"));
  EXPECT(has(spoiled([](auto& v) { named(v, kExpert + ".weight_scale").shape = {4, 1}; }), "does not fit its matrix"));
  EXPECT(has(spoiled([](auto& v) { named(v, kExpert + ".weight_scale").dtype = "U8"; }), "does not fit its matrix"));
  EXPECT(has(spoiled([](auto& v) { named(v, kFp8 + ".weight_scale").dtype = "F8_E4M3"; }), "does not fit its matrix"));
  EXPECT(has(spoiled([](auto& v) {
           auto& t = named(v, kExpert + ".input_scale");
           t.dtype = "BF16", t.shape = {2};
         }), "is not one F32 value"));
  // Calibrated on all of the 4-bit matrices, or on none.
  const auto second = [](bool calibrated) {
    return [=](std::vector<T>& v) {
      for (const char* s : {".weight", ".weight_scale", ".weight_scale_2", ".input_scale"}) {
        T t = named(v, kExpert + s);
        t.name = kLm + "layers.0.mlp.experts.1.gate_proj" + s;
        if (calibrated || std::string(s) != ".input_scale") v.push_back(t);
      }
    };
  };
  {
    auto v = model();
    second(true)(v);
    Dir d;
    write(d.path, v);
    EXPECT(Loaded(d.path, 0).opened == 1);
    v = model(), drop(v, kExpert + ".input_scale");
    write(d.path, v);
    EXPECT(Loaded(d.path, 0).opened == 1);
  }
  EXPECT(has(spoiled(second(false)), "experts.1.gate_proj.weight has no input_scale"));
  // Values: seen once the pages are there.
  for (const char* s : {".weight_scale_2", ".input_scale"})
    for (const float f : {0.0f, -1.0f, INFINITY, NAN})
      EXPECT(has(spoiled([&](auto& v) { named(v, kExpert + s).data = f32(f); }, false), "is not a positive number"));
  // The kernels' range, 2^-40 to 2^10: both ends are taken, and the next float past either is refused by name and value.
  for (const char* s : {".weight_scale_2", ".input_scale"}) {
    const auto with = [&](float f) { return spoiled([&](auto& v) { named(v, kExpert + s).data = f32(f); }, false); };
    EXPECT(with(0x1p-40f).empty() && with(0x1p10f).empty());
    EXPECT(has(with(std::nextafter(0x1p-40f, 0.0f)), (kExpert + s + " holds the scale 9.0949").c_str()));
    EXPECT(has(with(std::nextafter(0x1p10f, INFINITY)), (kExpert + s + " holds the scale 1024.0001").c_str()));
  }
  for (const char c : {'\x7F', '\x80', '\xDB'})
    EXPECT(has(spoiled([&](auto& v) { named(v, kExpert + ".weight_scale").data[3] = c; }, false), "negative or not a number"));
  EXPECT(has(spoiled([](auto& v) { named(v, kFp8 + ".weight_scale").data[1] = '\xFF'; }, false), "not a number"));
  // MXFP8 rows of 8192 values are taken, longer ones are not.
  const auto wide = [](uint64_t width) {
    return [=](std::vector<T>& v) {
      auto &w = named(v, kFp8 + ".weight"), &s = named(v, kFp8 + ".weight_scale");
      w.shape = {1, width}, w.data = std::string(size_t(width), 'w');
      s.shape = {1, width / 32}, s.data = std::string(size_t(width / 32), '\x70');
    };
  };
  EXPECT(spoiled(wide(8192), false).empty());
  EXPECT(has(spoiled(wide(8224)), "in_proj_a.weight has rows of 8224 values"));
  // MXFP8 scale bytes outside 47 to 167 (the fixture has both ends), in either block, by name and value.
  for (const int byte : {0, 1, 46, 168, 254})
    for (const size_t at : {0u, 1u}) {
      const auto why = spoiled([&](auto& v) { named(v, kFp8 + ".weight_scale").data[at] = char(byte); }, false);
      EXPECT(has(why, (kFp8 + ".weight_scale holds the scale byte " + std::to_string(byte) + ";").c_str()));
    }
}

void table() {
  Dir d;
  write(d.path, model());
  Loaded l(d.path, 0);
  auto& t = *l.stage->table();
  EXPECT(t.rows() == 128 * kRows && t.row_weights() == 80 && t.row_scales() == 10 && t.scale() == 0.25f);
  const std::vector<uint64_t> ids{0, 128 * kRows - 1, 5 * kRows + 3, 5 * kRows + 3, 5 * kRows - 1};
  std::vector<uint8_t> w(ids.size() * 80), s(ids.size() * 10);
  t.gather(ids, w, s);
  for (size_t i = 0; i < ids.size(); ++i) {
    const int shard = int(ids[i] / kRows);
    bool same = true;
    for (size_t k = 0; k < 80; ++k) same &= w[i * 80 + k] == table_byte(shard, ids[i] % kRows, k, false);
    for (size_t k = 0; k < 10; ++k) same &= s[i * 10 + k] == table_byte(shard, ids[i] % kRows, k, true);
    EXPECT(same);
  }
  // A row past the end copies nothing, not even the good row before it.
  std::vector<uint8_t> clean(160, 0xAA), clean_s(20, 0xAA);
  const uint64_t bad[] = {0, t.rows()};
  EXPECT(has(error([&] { t.gather(bad, clean, clean_s); }), "past the table"));
  EXPECT(clean == std::vector<uint8_t>(160, 0xAA) && clean_s == std::vector<uint8_t>(20, 0xAA));

  // Nor does a destination that is too small, for weights or for scales, whatever row size its caller expected.
  const uint64_t two[] = {0, 1};
  const std::span<uint8_t> room(clean), room_s(clean_s);
  EXPECT(has(error([&] { t.gather(two, room.first(159), room_s); }), "do not fit their destination"));
  EXPECT(has(error([&] { t.gather(two, room, room_s.first(19)); }), "do not fit their destination"));
  EXPECT(clean == std::vector<uint8_t>(160, 0xAA) && clean_s == std::vector<uint8_t>(20, 0xAA));

  const std::string s77 = kTable + "shard_77.weight";
  EXPECT(has(spoiled([&](auto& v) { drop(v, s77); }), "shard 77 of the n-gram table is missing"));
  EXPECT(has(spoiled([&](auto& v) { drop(v, s77 + "_scale"); }), "shard 77 of the n-gram table is missing"));
  EXPECT(has(spoiled([&](auto& v) { named(v, s77).shape = {80, kRows}; }), "shard 77"));
  EXPECT(has(spoiled([&](auto& v) { drop(v, kTable + "weight_scale_2"); }), "no global scale"));
  EXPECT(has(spoiled([&](auto& v) { named(v, kTable + "weight_scale_2").data = f32(0); }), "is not a positive number"));
  // The table's global scale: 2^-100 to 2^100, both ends taken; 2^-127 is no normal float.
  const auto global = [](float f) { return [f](auto& v) { named(v, kTable + "weight_scale_2").data = f32(f); }; };
  for (const float f : {0x1p-100f, 0x1p100f}) {
    auto v = model();
    global(f)(v);
    Dir d2;
    write(d2.path, v);
    EXPECT(error([&] { EXPECT(Loaded(d2.path, 0).stage->table()->scale() == f); }).empty());
  }
  const std::string named_value = kTable + "weight_scale_2 holds the scale ";
  EXPECT(has(spoiled(global(0x1p-127f)), (named_value + "5.87747175e-39;").c_str()));
  EXPECT(has(spoiled(global(std::nextafter(0x1p-100f, 0.0f))), (named_value + "7.8886").c_str()));
  EXPECT(has(spoiled(global(std::nextafter(0x1p100f, INFINITY))), (named_value + "1.2676").c_str()));
}

// A scale no quantizer writes refuses the lookup that asks for its row, before anything is copied, and no other.
void table_scales() {
  const std::string s5 = kTable + "shard_5.weight_scale";
  for (const char c : {'\x7F', '\x80', '\xFF'})
    for (const size_t i : {0u, 9u}) {
      auto v = model();
      named(v, s5).data[3 * 10 + i] = c;
      Dir d;
      write(d.path, v);
      Loaded l(d.path, 0);
      auto& t = *l.stage->table();
      std::vector<uint8_t> w(160, 0xAA), s(20, 0xAA);
      const uint64_t bad[] = {0, 5 * kRows + 3}, good[] = {5 * kRows + 2, 5 * kRows + 4};
      EXPECT(has(error([&] { t.gather(bad, w, s); }), "row 48 holds a scale that is negative or not a number"));
      EXPECT(w == std::vector<uint8_t>(160, 0xAA) && s == std::vector<uint8_t>(20, 0xAA));
      EXPECT(error([&] { t.gather(good, w, s); }).empty() && s[0] == table_byte(5, 2, 0, true));
    }
}

// The dimensions come from the checkpoint: a matrix the kernel cannot read is refused, and so are an x or a y smaller
// than the matrix needs, before anything is written.
void matrix_dimensions() {
  Dir d;
  const auto matrix = [&](uint64_t out, uint64_t bytes, uint64_t rows, uint64_t x, uint64_t y) {
    auto v = model();
    named(v, kExpert + ".weight").shape = {out, bytes}, named(v, kExpert + ".weight").data = std::string(out * bytes, 'w');
    named(v, kExpert + ".weight_scale").shape = {out, bytes / 8};
    named(v, kExpert + ".weight_scale").data = std::string(out * bytes / 8, '\x40');
    write(d.path, v);
    Loaded l(d.path, 0);
    return error([&] {
      const auto m = nvfp4_matrix(l.stage->weights(), kExpert);
      EXPECT(m.out == out && m.in == 2 * bytes && m.scale == 6.6e-5f);
      check_room(m, rows, x, y);
    });
  };
  EXPECT(matrix(2, 16, 1, 128, 8).empty() && matrix(24, 48, 3, 3 * 384, 3 * 96).empty());
  EXPECT(has(matrix(24, 48, 1, 128, 8), "24 x 96 projection of 1 rows does not fit an input of 128 bytes"));
  EXPECT(has(matrix(24, 48, 1, 383, 96), "an input"));
  EXPECT(has(matrix(24, 48, 1, 384, 95), "an output"));
  EXPECT(has(matrix(24, 48, 3, 3 * 384, 2 * 96), "an output"));
  EXPECT(has(matrix(24, 48, 0, 384, 96), "0 rows"));
  EXPECT(has(matrix(2, 24, 1, 4096, 4096), "whole 32-value steps"));
  Loaded l(d.path, 0);
  EXPECT(has(error([&] { nvfp4_matrix(l.stage->weights(), kFp8); }), "is not an NVFP4 matrix"));
}

// Rows of 80 bytes over a 1 MiB window's edge, and more windows wanted than allowed.
void window_bounds() {
  Dir d;
  constexpr uint64_t rows = 40000;  // 3.05 MiB of weights a shard, two shards' bytes standing in for 128
  std::mt19937 rng(7);
  std::string blob(rows * 90 * 2, '\0');
  for (auto& c : blob) c = char(rng() % 127);
  std::ofstream(d.path / "t", std::ios::binary) << f32(0.5f) << blob;
  std::vector<StageTensor> v{{kTable + "weight_scale_2", "t", "F32", {1}, 0, 4}};
  for (int s = 0; s < TableWindows::kShards; ++s) {
    const uint64_t at = 4 + uint64_t(s % 2) * rows * 90;
    const std::string n = kTable + "shard_" + std::to_string(s);
    v.push_back({n + ".weight", "t", "U8", {rows, 80}, at, rows * 80});
    v.push_back({n + ".weight_scale", "t", "F8_E4M3", {rows, 10}, at + rows * 80, rows * 10});
  }
  std::vector<uint64_t> ids;
  for (int i = 0; i < 4000; ++i) ids.push_back(rng() % (2 * rows));
  for (uint64_t r = 13100; r < 13115; ++r) ids.push_back(r);  // the first window ends in row 13,107
  for (const size_t windows : {1u, 2u, 64u}) {
    TableWindows t(d.path.string(), v, windows);
    std::vector<uint8_t> w(ids.size() * 80), s(ids.size() * 10);
    t.gather(ids, w, s);
    bool same = true;
    for (size_t i = 0; i < ids.size(); ++i) {
      const size_t at = size_t(ids[i] / rows * rows * 90), row = size_t(ids[i] % rows);
      same &= std::memcmp(&w[i * 80], &blob[at + row * 80], 80) == 0;
      same &= std::memcmp(&s[i * 10], &blob[at + rows * 80 + row * 10], 10) == 0;
    }
    EXPECT(same);
    EXPECT(t.peak() <= windows * TableWindows::kWindow && t.mapped() <= t.peak());
    EXPECT(windows > 2 || t.peak() == windows * TableWindows::kWindow);
    EXPECT(windows < 64 || t.peak() > 6 * TableWindows::kWindow);
  }
}

// A row whose scales lie across two windows is judged on both sides of the edge.
void split_scales() {
  Dir d;
  constexpr uint64_t rows = 12000, scales_at = 4 + rows * 80, edge = TableWindows::kWindow;
  constexpr uint64_t split[] = {(edge - scales_at) / 10};
  static_assert(scales_at < edge && split[0] < rows && (edge - scales_at) % 10 != 0);
  std::vector<StageTensor> v{{kTable + "weight_scale_2", "t", "F32", {1}, 0, 4}};
  for (int s = 0; s < TableWindows::kShards; ++s) {
    const std::string n = kTable + "shard_" + std::to_string(s);
    v.push_back({n + ".weight", "t", "U8", {rows, 80}, 4, rows * 80});
    v.push_back({n + ".weight_scale", "t", "F8_E4M3", {rows, 10}, scales_at, rows * 10});
  }
  for (const uint64_t at : {uint64_t{0}, edge - 1, edge}) {
    std::string file = f32(0.5f) + std::string(rows * 90, '\x11');
    if (at) file[size_t(at)] = '\x7F';
    std::ofstream(d.path / "t", std::ios::binary) << file;
    TableWindows t(d.path.string(), v, 1);
    std::vector<uint8_t> w(80), s(10);
    EXPECT(has(error([&] { t.gather(split, w, s); }), "not a number") == (at != 0));
    EXPECT(s[0] == (at ? 0 : 0x11) && s[9] == s[0]);
  }
}

int real(const char* dir, int stage) {
  Loaded l(dir, stage, on(), -1, {64 * mac::kGiB, 55662788608, 41747087360, 16384});
  const auto& p = l.stage->weights().plan();
  uint64_t bytes = 0, longest = 0;
  for (const auto& [name, t] : p.tensors) bytes += t.tensor.bytes;
  for (const auto& b : p.buffers) longest = std::max(longest, b.length);
  std::printf("stage %d: %zu tensors, %llu bytes, in %zu buffers (longest %.2f GiB): %.3f GiB mapped, %.3f GiB copied; "
              "every scale read\n", stage, p.tensors.size(), static_cast<unsigned long long>(bytes), p.buffers.size(),
              double(longest) / double(mac::kGiB), double(p.mapped) / double(mac::kGiB), double(p.copied) / double(mac::kGiB));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3) return real(argv[1], std::atoi(argv[2]));
  plan_groups_pages();
  plan_caps_buffers();
  plan_charges_a_copy_once();
  load_reads_back();
  no_memory_is_bad_alloc();
  refusal_maps_nothing();
  scales();
  table();
  table_scales();
  matrix_dimensions();
  window_bounds();
  split_scales();
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
