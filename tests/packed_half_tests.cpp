// packed_half_tests PACK STAGE PIN REFERENCE DIGEST CHUNK [WORK | --fault=NAME]
//
// Runs the product's half check on a small pack. WORK also exercises the work record and the refusals before a load.
// --fault breaks one step on purpose; the check must then fail (tests/tools/packed_half.py knows how).
#include <array>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

#include "advisor/packed_probe.hpp"
#ifdef PACKED_GPU
#include "advisor/packed_device.cuh"
#endif

namespace {
using namespace ragon::advisor;
using namespace packed;
#ifdef PACKED_GPU
using TestLaunch = DeviceLaunch;
#else
struct CpuLaunch {
  template <class Op>
  void operator()(int count, Op op) const {
    for (int i = 0; i < count; ++i) op(i);
  }
};
struct CpuDestination : PackedDestination {
  std::vector<uint8_t> weights;
  std::array<std::vector<uint8_t>, 4> windows;
  CpuDestination(size_t bytes, size_t window) : weights(bytes) { windows.fill(std::vector<uint8_t>(window)); }
  uint8_t* host(size_t lane) override { return windows.at(lane).data(); }
  uintptr_t address(size_t off) const override { return reinterpret_cast<uintptr_t>(weights.data() + off); }
  void copy(size_t off, const void* src, size_t n) override { std::memcpy(&weights.at(off), src, n); }
  void tiles(size_t off, const void* v, const void* s, size_t count) override {
    for (size_t i = 0; i < count; ++i) {
      copy(off + 9 * i, static_cast<const uint8_t*>(v) + 8 * i, 8);
      copy(off + 9 * i + 8, static_cast<const uint8_t*>(s) + i, 1);
    }
  }
};
struct Fault {
  std::string name;
  int single = 0, made = 0;
};
// Each run of a layer replays kReplay single tokens, the forced run first. A decode fault touches only the first free run.
struct TestLaunch {
  Fault* fault = nullptr;
  template <class Op>
  void operator()(int count, Op op) const {
    if constexpr (std::is_same_v<Op, Route>) before(count, op);
    CpuLaunch{}(count, op);
    if constexpr (std::is_same_v<Op, Route>)
      if (named("expert") && count == 1 && free_replay()) other_expert(op);
    if constexpr (std::is_same_v<Op, SelectTokens>)
      if (named("group") && count == 1 && free_replay()) other_group(op);
  }

 private:
  bool named(const char* name) const { return fault && fault->name == name; }
  bool free_replay() const { return ++fault->single > kReplay && fault->single <= 2 * kReplay; }
  static std::vector<int> best(const Route& op, int m) {
    std::vector<int> picks(op.chosen);
    std::vector<float> weights(op.chosen);
    Route{op.logits + size_t(m) * op.experts, op.bias, op.experts, op.chosen, picks.data(), weights.data()}(0);
    return picks;
  }
  // "score": one logit of one token is 1 % off. "swap": 1 % off where that changes the chosen experts.
  void before(int count, const Route& op) const {
    if (!(named("score") || named("swap")) || fault->made) return;
    for (int m = 0; m < count; ++m)
      for (int e = 0; e < op.experts; ++e)
        for (float by : {1.01f, .99f}) {
          float& logit = const_cast<float&>(op.logits[size_t(m) * op.experts + e]);
          const float own = logit;
          const auto picks = best(op, m);
          logit = own * by;
          if (named("score") ? own != 0 : best(op, m) != picks) {
            ++fault->made;
            return;
          }
          logit = own;
        }
  }
  void other_expert(const Route& op) const {
    int e = 0;
    while (std::find(op.picks, op.picks + op.chosen, e) != op.picks + op.chosen) ++e;
    op.picks[0] = e;
    std::sort(op.picks, op.picks + op.chosen);
    ++fault->made;
  }
  void other_group(const SelectTokens& op) const {
    int* const end = op.tokens + op.budget * kPool;
    int g = 0;
    while (std::find(op.tokens, end, g * kPool) != end) ++g;
    for (int s = 0; s < kPool; ++s) op.tokens[s] = g * kPool + s;
    std::sort(op.tokens, end);
    ++fault->made;
  }
};
#endif

// What a refusal says, or nothing when there was none.
template <class F>
std::string refusal(F f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}
void refuses(const std::string& reason, const std::string& got) {
  check(got.find(reason) != got.npos, "expected the refusal \"" + reason + "\", got \"" + got + "\"");
}
void write_text(const fs::path& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; }
std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

// Two of four experts are chosen. Experts 1 and 2 stand at the cutoff, and `apart` is what separates their scores.
void router_check(const fs::path& file) {
  const int8_t gate[] = {100, 0, 10, 0, 10, 1, -50, 0};
  const float scale[] = {1 / 128.f, 1 / 128.f, 1 / 128.f, 1 / 128.f}, bias[4]{};
  std::ofstream out(file, std::ios::binary);
  out.write(reinterpret_cast<const char*>(gate), sizeof gate);
  out.write(reinterpret_cast<const char*>(scale), sizeof scale);
  out.write(reinterpret_cast<const char*>(bias), sizeof bias);
  out.close();
  PackedHalf half{};
  half.tensors["gate.weight"] = {file, "I8", {4, 2}, 0, sizeof gate};
  half.tensors["gate.weight.ragon_row_scale"] = {file, "F32", {4}, sizeof gate, sizeof scale};
  half.tensors["gate.e_score_correction_bias"] = {file, "F32", {4}, sizeof gate + sizeof scale, sizeof bias};
  // The scores of experts 1 and 2 differ by about apart / 512. Their two bounds add up to about 1.4e-6.
  auto counts = [&](float apart, std::array<int, 2> picks, float logit_off) {
    RouterCheck router(half, "", 2);
    const Bf row[] = {bf(1), bf(apart)};
    float logits[4];
    for (int e = 0; e < 4; ++e) logits[e] = (gate[2 * e] + gate[2 * e + 1] * apart) / 128 * (e ? 1 : logit_off);
    router.token(row, logits, picks.data());
    return std::array{router.wrong_scores, router.wrong_picks, router.tied};
  };
  using Counts = std::array<int, 3>;
  constexpr float tie = 0x1p-20, clear = 0x1p-6;
  check(counts(clear, {0, 2}, 1) == Counts{0, 0, 0}, "the right experts are refused");
  check(counts(clear, {0, 1}, 1) == Counts{0, 1, 0}, "a clear wrong expert is excused");
  check(counts(tie, {0, 1}, 1) == Counts{0, 0, 1}, "a tie at the cutoff is not excused");
  check(counts(tie, {0, 3}, 1) == Counts{0, 1, 0}, "an expert outside the tie is excused");
  check(counts(tie, {0, 0}, 1) == Counts{0, 1, 0}, "an expert chosen twice is excused");
  check(counts(clear, {0, 2}, 1 + 0x1p-20) == Counts{1, 0, 0}, "a score 16 roundings off passes");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 7 && argc != 8) return 2;
  auto half = PackedHalf::open(argv[1], std::stoi(argv[2]), argv[3]);
  HalfRequest request{.pack = argv[1],
                      .reference = argv[4],
                      .pin = argv[3],
                      .digest = argv[5],
                      .build = "test",
                      .work = {},
                      .chunk = std::stoi(argv[6]),
                      .scope = Scope::fixture};
  const std::string extra = argc == 8 ? argv[7] : "";
  int loads = 0;
#ifdef PACKED_GPU
  const DeviceLaunch launch;
#else
  Fault fault;
  if (extra.starts_with("--fault=")) fault.name = extra.substr(8);
  const TestLaunch launch{&fault};
#endif
  // The check as the product runs it, with `stop` as its time limit and `memory` as its memory verdict.
  auto half_check = [&](const HalfRequest& r, auto stop, auto memory) {
    auto run = [&](const HalfPlan& plan, const Reference& reference, Journal& journal) {
      ++loads;
      const size_t workspace = half.runtime();  // the budget and the context of a real half
      // A small window cuts every tensor of a small pack.
      const size_t window = half.weights >> 30 ? packed_window : 256;
#ifdef PACKED_GPU
      PackedDevice dst(half.weights, window, [] {}, [] {});
      PackedBuffer buf;
      buf.allocate(workspace);
      Workspace mem{buf.data, workspace};
      auto read = [](void* to, const void* from, size_t n) {
        packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kD2H));
      };
      auto write = [](void* to, const void* from, size_t n) {
        packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kH2D));
      };
      auto clear = packed_zero;
#else
      CpuDestination dst(half.weights, window);
      const auto buf = std::make_unique_for_overwrite<uint8_t[]>(workspace);
      Workspace mem{buf.get(), workspace};
      auto read = [](void* to, const void* from, size_t n) { std::memcpy(to, from, n); };
      auto write = read;
      auto clear = [](void* to, size_t n) { std::memset(to, 0, n); };
#endif
      upload_half(half, dst, window, [] {});
      if (!journal.started()) projection_check(half, dst, mem, launch, read, write);
      HalfProbe probe(half, dst, plan, mem, Device{launch, read, write, clear}, reference);
      return check_half(probe, journal, stop);
    };
    return prepared_half(half, r, [](size_t) {}, run, memory);
  };
  auto never = [] { return false; };
  auto fits = [] {};

  if (extra.empty()) return half_check(request, never, fits);
#ifndef PACKED_GPU
  if (!fault.name.empty()) {
    const int result = half_check(request, never, fits);
    check(fault.name == "none" || fault.made, "the fault was not made");
    return result;
  }
#endif

  // With a work directory every block ends after one layer, and a new record continues it.
  const fs::path root = extra;
  fs::create_directory(root);
  router_check(root / "gate");
  const Reference reference(request.reference, request.digest, request.pin);
  const auto layers = HalfShape(half).layers;
  request.work = root / "work";
  auto one_layer = [&](const HalfRequest& r, auto memory) {
    return half_check(r, [started = false]() mutable { return std::exchange(started, true); }, memory);
  };
  int result, blocks = 0;
  do {
    result = one_layer(request, fits);
    ++blocks;
  } while (result == 75);
  check(blocks == int(layers.size()) + half.stage, "the blocks do not match the layers");

  // The record belongs to one build, pack, reference and stage.
  auto again = [&](const HalfRequest& r) { return refusal([&] { half_check(r, never, fits); }); };
  const std::string another = "another build, pack, reference or stage";
  auto other = request;
  other.build = "another";
  refuses(another, again(other));
  const auto rows = request.work / ("rows-" + std::to_string(layers.back()) + ".bf16");
  check(again(request).empty(), "a finished record does not reopen");
  std::fstream(rows, std::ios::in | std::ios::out | std::ios::binary).put('\x55').put('\x55');
  refuses("damaged work rows", again(request));
  refuses("this check failed", again(request));

  // Files the check did not write are refused and stay.
  other = request;
  other.work = root / "foreign";
  fs::create_directory(other.work);
  const auto sentinel = other.work / "rows--1.bf16";
  write_text(sentinel, "sentinel");
  refuses("did not write", again(other));
  other.work = root / "mixed";
  check(one_layer(other, fits) == 75, "the first block did not stop");
  const auto stray = other.work / ("rows-" + std::to_string(layers.back()) + ".bf16");
  write_text(stray, "sentinel");
  refuses("not a file of this check", again(other));
  check(read_text(sentinel) == "sentinel" && read_text(stray) == "sentinel", "a foreign file was changed");
  {
    const std::string owner = "a later collision";
    Journal journal(root / "later", owner);
    const auto late = root / "later" / "rows-0.bf16";
    write_text(late, "sentinel");
    refuses("not a file of this check", refusal([&] { journal.finish(0, true, {1, 2}); }));
    check(read_text(late) == "sentinel", "a foreign file was overwritten");
  }

  // A block whose memory check fails leaves no passed layer, and the record stays failed.
  other.work = root / "memory";
  check(one_layer(other, fits) == 75, "the first block did not stop");
  refuses("over the plan", refusal([&] { one_layer(other, [] { throw std::runtime_error("over the plan"); }); }));
  refuses("this check failed", again(other));

  // A killed block's layers do not count, those of the block before it do.
  {
    const std::string owner = "killed";
    const std::vector<Bf> kept{1, 2}, lost{3, 4};
    { Journal(root / "killed", owner).finish(0, true, lost); }
    Journal first(root / "killed", owner);
    check(first.last() == -1 && !first.started() && !fs::exists(root / "killed/rows-0.bf16"), "a killed layer counts");
    first.finish(0, false, kept);
    first.close(true);
    { Journal(root / "killed", owner).finish(1, true, lost); }
    const Journal second(root / "killed", owner);
    check(second.last() == 0 && !second.ok() && second.started() && second.rows(2) == kept,
          "a killed block changed the one before it");
  }

  // Everything is refused before a load, and so before any allocation.
  const auto config = Json::parse(read_text(request.pack / "config.json"));
  other = request;
  other.work.clear();
  const int before = loads;
  auto settings = [&](const char* key, int value) {
    auto changed = config;
    changed["text_config"][key] = value;
    other.pack = root / (std::string(key) + std::to_string(value));
    fs::create_directory(other.pack);
    write_text(other.pack / "config.json", changed.dump());
    return again(other);
  };
  const bool routed = half.tensors.contains(layer_prefix(layers.back()) + "mlp.gate.weight");
  if (routed) {
    refuses("chooses more experts", settings("num_experts_per_tok", 7));
    refuses("geometry does not fit", settings("num_attention_heads", 3));
    refuses("exceeds its workspace", settings("index_topk", 1 << 26));
  }
  other.pack = request.pack;
  other.context = reference.tokens.size() - 1;
  refuses("invalid chunk or context", again(other));
  other.context = request.context;
  other.scope = Scope::box;
  // The short prompts never leave a group out. The long one does, but in a small pack.
  refuses(reference.tokens.size() < 2060 ? "tokens; a box check needs" : "config.json is not the model's", again(other));
  other.scope = Scope::fixture;
  other.reference = root / "reference";
  fs::copy(request.reference, other.reference);
  fs::resize_file(other.reference / ("layer_" + std::to_string(layers.back()) + ".bf16"), 2);
  refuses("incorrect reference bytes", again(other));
  check(loads == before, "a refused check was loaded");

  // The head is judged on the free run's own rows, whatever excused the boundary before it.
  if (half.stage) {
    other = request;
    other.work = root / "head";
    auto wrong = reference.array<Bf>("layer_" + std::to_string(layers.back()) + ".bf16",
                                     reference.tokens.size() * 4 * HalfShape(half).width);
    for (auto& v : wrong) v ^= 0x8000;
    Journal journal(other.work, "stage=1 pack=" + request.pin + " reference=" + request.digest + " build=test");
    journal.finish(layers.back(), true, wrong);
    journal.close(true);
    check(half_check(other, never, fits) == 1, "a wrong head after the free run passed");
  }
  return result;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
