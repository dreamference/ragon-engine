// packed_half_tests PACK STAGE PIN REFERENCE DIGEST CHUNK [WORK | --fault=NAME]
//
// Runs the product's half check on a small pack. WORK also exercises the router check, the work record and the refusals
// before a load.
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
  std::vector<uint8_t> gate;
  std::vector<float> values;
  const Bf* latent = nullptr;  // the sparse mixer's cache of 26 tokens, known once it was read
  int width = 0;
};
// Each run of a layer replays kReplay single tokens, the forced run first. A decode fault touches only the first free run.
struct TestLaunch {
  Fault* fault = nullptr;
  template <class Op>
  void operator()(int count, Op op) const {
    if constexpr (std::is_same_v<Op, Route>) before(count, op);
    if constexpr (std::is_same_v<Op, Linear>) gate(op);
    if constexpr (std::is_same_v<Op, Route>)
      if (named("sigmoid")) return exchanged(count, op);
    if (skipped(count, op)) return void(++fault->made);
    CpuLaunch{}(count, op);
    if constexpr (std::is_same_v<Op, Linear>)
      if (named("pick") && op.floats && !op.rows_per_input) other_pick(op.floats, count);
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
    std::vector<float> weights(op.chosen), scores(op.experts);
    Route{op.logits + size_t(m) * op.experts, op.bias, op.experts, op.chosen, picks.data(), weights.data(),
          scores.data()}(0);
    return picks;
  }
  // "sigmoid": the last chosen expert and the best one left out read each other's logit. The logits stay as they were.
  void exchanged(int count, Route op) const {
    fault->values.assign(op.logits, op.logits + size_t(count) * op.experts);
    for (int m = 0; m < count; ++m) {
      const float* logits = op.logits + size_t(m) * op.experts;
      auto picks = best(op, m);
      std::vector<int> rest;
      for (int e = 0; e < op.experts; ++e)
        if (std::find(picks.begin(), picks.end(), e) == picks.end()) rest.push_back(e);
      const auto sum = [&](int e) { return sigmoid(logits[e]) + op.bias[e]; };
      const auto lower = [&](int a, int b) { return sum(a) < sum(b); };
      const int in = *std::min_element(picks.begin(), picks.end(), lower);
      const int out = *std::max_element(rest.begin(), rest.end(), lower);
      std::swap(fault->values[size_t(m) * op.experts + in], fault->values[size_t(m) * op.experts + out]);
    }
    op.logits = fault->values.data();
    ++fault->made;
    return CpuLaunch{}(count, op);
  }
  // "pick": the head exchanges its two best logits.
  void other_pick(float* logits, int count) const {
    const auto top = std::max_element(logits, logits + count);
    const float high = *top;
    *top = -INFINITY;
    const auto second = std::max_element(logits, logits + count);
    *top = std::exchange(*second, high);
    ++fault->made;
  }
  // "rows": the router reads two of its experts' weights exchanged. "scale": the last bit of one expert's scale is wrong.
  void gate(Linear& op) const {
    constexpr int experts = 6;  // of the small packs; no other matrix has as many rows
    if (!(named("rows") || named("scale")) || op.rows_per_input != experts) return;
    const size_t width = op.w.columns;
    fault->gate.assign(op.w.values, op.w.values + experts * width);
    fault->values.assign(op.w.scale, op.w.scale + experts);
    if (named("rows")) {
      std::swap_ranges(fault->gate.begin(), fault->gate.begin() + width, fault->gate.begin() + width);
      std::swap(fault->values[0], fault->values[1]);
    } else {
      fault->values[0] = std::nextafter(fault->values[0], INFINITY);
    }
    op.w.values = fault->gate.data(), op.w.scale = fault->values.data();
    ++fault->made;
  }
  bool cached(const Bf* row) const {
    return named("latent") && fault->latent && row > fault->latent && row < fault->latent + 26 * fault->width;
  }
  // "group key" and "latent": a decode step does not write what it appends to the cache.
  template <class Op>
  bool skipped(int count, const Op& op) const {
    if (!fault) return false;
    if constexpr (std::is_same_v<Op, AttendScore>) fault->latent = op.latent, fault->width = op.width;
    if constexpr (std::is_same_v<Op, PoolKeys>) return named("group key") && op.start && count == op.width;
    // The projection writes the latent row and the norm rewrites it in place.
    if constexpr (std::is_same_v<Op, Linear>) return count == fault->width && cached(op.y);
    if constexpr (std::is_same_v<Op, Norm>) return count == 1 && cached(op.out);
    return false;
  }
  // "score": one logit of one token is 1 % off. "swap": 1 % off where that changes the chosen experts. "bias": the
  // router leaves its correction bias out.
  void before(int count, Route& op) const {
    if (named("bias")) {
      fault->values.assign(op.experts, 0);
      op.bias = fault->values.data();
      ++fault->made;
    }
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

// The router's own kernels on one token, and the check of what they gave. `broken` changes what the kernels read; the
// check reads the unbroken file.
struct Router {
  std::vector<int8_t> gate;
  std::vector<float> scale, bias;
  int chosen;
};
template <class Break, class Change>
std::array<int, 2> judged(const fs::path& file, const Router& router, const std::vector<Bf>& row, Break broken,
                          Change change) {
  const int experts = int(router.scale.size()), width = int(row.size());
  PackedHalf half{};
  std::ofstream out(file, std::ios::binary);
  size_t offset = 0;
  auto add = [&](const std::string& name, const char* type, std::vector<size_t> shape, const auto& values) {
    const size_t bytes = values.size() * sizeof values[0];
    half.tensors[name] = {file, type, std::move(shape), offset, bytes};
    out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(bytes));
    offset += bytes;
  };
  add("gate.weight", "I8", {size_t(experts), size_t(width)}, router.gate);
  add("gate.weight.ragon_row_scale", "F32", {size_t(experts)}, router.scale);
  add("gate.e_score_correction_bias", "F32", {size_t(experts)}, router.bias);
  out.close();
  RouterCheck judge(half, "", router.chosen);
  Router used = router;
  broken(used);
  std::vector<float> logits(experts), scores(experts), weights(router.chosen);
  std::vector<int> picks(router.chosen);
  const Matrix gate{reinterpret_cast<const uint8_t*>(used.gate.data()), nullptr, used.scale.data(), width, false};
  for (int e = 0; e < experts; ++e) Linear{gate, row.data(), nullptr, logits.data(), experts}(e);
  Route{logits.data(), used.bias.data(), experts, router.chosen, picks.data(), weights.data(), scores.data()}(0);
  change(logits, scores, picks);
  judge.token(row.data(), logits.data(), scores.data(), picks.data());
  return {judge.wrong_scores, judge.wrong_picks};
}
void router_check(const fs::path& file) {
  using Counts = std::array<int, 2>;
  using Floats = std::vector<float>;
  constexpr Counts right{}, score{1, 0}, pick{0, 1}, both{1, 1};
  auto as_is = [](Router&) {};
  auto kept = [](Floats&, Floats&, std::vector<int>&) {};

  // Two of four experts are chosen. Experts 1 and 2 stand at the cutoff, `apart` / 128 between their logits.
  const Router small{{100, 0, 10, 0, 10, 1, -50, 0}, Floats(4, 1 / 128.f), Floats(4), 2};
  auto picked = [&](float apart, std::vector<int> picks) {
    return judged(file, small, {bf(1), bf(apart)}, as_is, [&](Floats&, Floats&, auto& own) { own = picks; });
  };
  check(picked(0x1p-6, {0, 2}) == right, "the right experts are refused");
  check(picked(0x1p-6, {0, 1}) == pick, "a wrong expert is excused");
  check(picked(0, {0, 1}) == right, "a tie does not go to the lower expert");
  check(picked(0, {0, 2}) == pick, "a tie goes to the higher expert");
  check(picked(0x1p-6, {0, 0}) == pick, "an expert chosen twice is excused");
  auto moved = [&](int logit, int by) {
    return judged(file, small, {bf(1), bf(1)}, as_is, [&](Floats& logits, Floats& scores, auto&) {
      float& v = logit ? logits[3] : scores[3];
      for (int i = 0; i < by; ++i) v = std::nextafter(v, INFINITY);
    });
  };
  check(moved(1, 1) == score, "a logit one rounding off passes");
  check(moved(0, 1) == score, "a score one rounding off passes");

  // The model's sizes. Eight of 288 experts are chosen, and experts 7 and 8 differ in one weight or by their bias.
  constexpr int width = 4096, experts = 288;
  Router wide{std::vector<int8_t>(size_t(width) * experts, -1), Floats(experts, 1.f / width), Floats(experts), 8};
  for (int e = 0; e < 9; ++e) std::fill_n(&wide.gate[size_t(e) * width], width, e < 7 ? 2 : 1);
  wide.gate[size_t(9) * width - 1] = 2;
  std::vector<Bf> row(width, bf(1));
  row.back() = bf(.25f);
  check(judged(file, wide, row, as_is, kept) == right, "a right wide router is refused");
  check(judged(file, wide, row, [](Router& r) {
          std::swap_ranges(&r.gate[7 * width], &r.gate[7 * width] + width, &r.gate[8 * width]);
        }, kept) == both, "two exchanged gate rows pass");
  check(judged(file, wide, row, [](Router& r) { r.scale[7] = std::nextafter(r.scale[7], 1.f); }, kept) == score,
        "a wrong scale bit passes");
  // Now the bias alone decides, by eight roundings of the score.
  wide.gate[size_t(9) * width - 1] = 1;
  wide.bias[8] = 0x1p-21f;
  std::fill(row.begin(), row.end(), Bf{0});
  check(judged(file, wide, row, as_is, kept) == right, "a right bias is refused");
  check(judged(file, wide, row, [](Router& r) { r.bias[8] = 0; }, kept) == pick, "a missing bias passes");

  // Experts 7 and 8 stand at the cutoff, and the device exchanged their scores: four roundings apart, and at the end of
  // the exponential's range. A score of the wrong expert is wrong however close it is.
  auto cutoff = [&](float seventh, float eighth, auto change) {
    Router r{std::vector<int8_t>(size_t(width) * experts), Floats(experts, 1), Floats(experts, -2), 8};
    std::fill_n(r.bias.begin(), 7, 2.f);
    r.bias[7] = r.bias[8] = 0;
    r.gate[7 * width] = r.gate[8 * width] = -1;
    r.scale[7] = seventh, r.scale[8] = eighth;
    return judged(file, r, std::vector<Bf>(width, bf(1)), as_is, change);
  };
  auto exchange = [](Floats&, Floats& scores, std::vector<int>& picks) {
    std::swap(scores[7], scores[8]);
    picks.back() = 7;
  };
  check(cutoff(0.2509765625f, 0.2509761453f, kept) == right, "a right close cutoff is refused");
  check(cutoff(0.2509765625f, 0.2509761453f, exchange) == both, "two exchanged close scores pass");
  check(cutoff(1024, 0, kept) == right, "a right far logit is refused");
  check(cutoff(1024, 0, [](Floats&, Floats& scores, std::vector<int>& picks) { scores[7] = 1, picks.back() = 7; }) == both,
        "a score of 1 passes for a logit of -1,024");
  check(cutoff(0, -1024, kept) == right, "a right far logit on the other side is refused");
  check(cutoff(INFINITY, 0, kept) != right, "a logit that is not finite passes");
  // Half of the smallest F32 rounds to zero, and the smallest F32 stays.
  for (float scale : {0x1p-49f, 0x1p-50f})
    check(judged(file, {{1}, {scale}, {0}, 1}, {bf(0x1p-100f)}, as_is, kept) == right, "an underflow is refused");
}
// A group may take another's place only where the reference scored the two alike, and a pick only at a near tie.
void choice_check() {
  const float scores[]{1, .5f, .50001f, .2f};
  auto clear = [&](std::vector<int> own) {
    Choices c;
    c.add(own, {0, 2}, 17, scores);
    check(c.differ == int(own != std::vector<int>{0, 1, 2, 3, 8, 9, 10, 11, 16}), "a difference is not counted");
    return c.clear;
  };
  check(!clear({0, 1, 2, 3, 8, 9, 10, 11, 16}), "the reference's groups are refused");
  check(!clear({0, 1, 2, 3, 4, 5, 6, 7, 16}), "a group within the tie is refused");
  check(clear({0, 1, 2, 3, 12, 13, 14, 15, 16}), "a group far below the cutoff passes at a near tie");
  check(clear({4, 5, 6, 7, 8, 9, 10, 11, 16}), "the best group may be left out at a near tie");
  check(clear({0, 1, 2, 3, 4, 5, 6, 16}), "a short group passes");
  check(clear({0, 1, 2, 3, 0, 1, 2, 3, 16}), "a group chosen twice passes");
  check(clear({0, 1, 2, 3, 16, 17, 18, 19, 16}), "an unfinished group passes as a chosen one");

  std::vector<float> logits(100000, 1);
  logits[0] = 1.02f, logits[1] = .995f, logits[2] = .985f;
  check(near_tie(logits.data(), logits.size(), 1) && !near_tie(logits.data(), logits.size(), 2),
        "the near tie of two logits is not twice their allowed error");
}

const std::vector<uint64_t> kPins{2, 3, 4, 5};
Json reading(uint64_t before, const std::vector<uint64_t>& after = kPins) {
  return {{"shared_bytes_before_pin", before}, {"shared_bytes_after_pin", after}};
}

// A check of three blocks is killed after every line of its record, and between that line and the file that follows it.
// Whatever then lies under a name the record knows, the next run keeps it, and either refuses or ends with right rows.
void journal_deaths(const fs::path& root) {
  auto rows = [](int l) { return std::vector<Bf>{Bf(l + 1), Bf(l + 2)}; };
  auto finish = [&](const fs::path& dir) {
    for (;;) {
      Journal journal(dir, "deaths");
      if (journal.last() == 2) {
        check(journal.ok() && journal.rows(2) == rows(2), "a repeated check ends with other rows");
        return;
      }
      const int l = journal.last() + 1;
      if (l) check(journal.rows(2) == rows(l - 1), "a repeated check starts from other rows");
      journal.note("layer=", l);
      journal.finish(l, true, rows(l));
      journal.measured(reading(l));
      journal.close(true);
    }
  };
  const auto bytes = [&](int l) {
    const auto v = rows(l);
    return std::string(reinterpret_cast<const char*>(v.data()), 4);
  };
  fs::create_directory(root);
  finish(root / "whole");
  const std::string record = read_text(root / "whole/progress.txt");
  int runs = 0, refusals = 0;
  for (size_t end = record.find('\n') + 1; end; end = record.find('\n', end) + 1) {
    const std::string part = record.substr(0, end);
    int begun = 0, closed = 0;
    for (size_t at = 0; (at = part.find("\nbegin ", at)) != part.npos; ++at) ++begun;
    for (size_t at = 0; (at = part.find("\nclosed ", at)) != part.npos; ++at) ++closed;
    // The newest file is absent, foreign, foreign with our first bytes, foreign with our bytes, or our own.
    for (const std::string state : {"absent", "other", "start", "same"}) {
      const auto dir = root / std::to_string(runs++);
      fs::create_directory(dir);
      write_text(dir / "progress.txt", part);
      std::map<fs::path, std::string> found;
      for (int l = 0; l < begun; ++l) {
        const bool newest = l == begun - 1;
        if (newest && state == "absent") continue;
        found[dir / ("rows-" + std::to_string(l) + ".bf16")] =
            !newest || state == "same" ? bytes(l) : state == "other" ? "sentinel" : bytes(l).substr(0, 1);
      }
      for (const auto& [path, text] : found) write_text(path, text);
      const auto why = refusal([&] { finish(dir); });
      // Only the rows of the last closed block are needed, and only with their own bytes.
      // A file whose creation is not recorded may be anybody's.
      const bool unsure = part.ends_with("\nbegin " + std::to_string(begun - 1) + "\n") && state != "absent";
      const bool damaged = unsure || (closed && closed == begun && state != "same");
      check(why.empty() != damaged,
            "killed after \"" + part.substr(part.rfind('\n', end - 2) + 1) + state + "\": " + why);
      refusals += damaged;
      for (const auto& [path, text] : found) check(read_text(path) == text, "a file of a killed run was changed");
    }
  }
  // The process may also die inside a line, or before the first one. No layer is taken from such a record.
  for (const auto& torn : {std::string(), record.substr(0, 3), record.substr(0, record.find("\nlayer ") + 5)}) {
    const auto dir = root / std::to_string(runs++);
    fs::create_directory(dir);
    write_text(dir / "progress.txt", torn);
    write_text(dir / "rows-0.bf16", bytes(0));
    refuses("damaged work record", refusal([&] { finish(dir); }));
    check(read_text(dir / "progress.txt") == torn && read_text(dir / "rows-0.bf16") == bytes(0),
          "a file of a killed run was changed");
  }
  // Three states each of the last closed rows after eight lines, and of a file not known to be ours after three.
  check(refusals == 33, "damaged or doubtful rows were not all refused");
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
      if (!journal.started()) projection_check(half, dst, mem, launch, read, write, journal);
      HalfProbe probe(half, dst, plan, mem, Device{launch, read, write, clear}, reference, journal);
      return check_half(probe, journal, stop);
    };
    return prepared_half(half, r, [](size_t) {}, run, memory);
  };
  auto never = [] { return false; };
  uint64_t measured = 100;  // so that every block reads another value
  auto fits = [&](Journal& journal) { journal.measured(reading(++measured)); };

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
  choice_check();
  journal_deaths(root / "deaths");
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
  // Its last run prints every layer's results again, and a record that lost a line of them is refused.
  {
    std::ostringstream printed;
    auto* const screen = std::cout.rdbuf(printed.rdbuf());
    const auto why = again(request);
    std::cout.rdbuf(screen);
    check(why.empty(), "a finished record does not reopen: " + why);
    for (int l : layers)
      for (const std::string pass : {" forced router_scores", " free router_scores"})
        check(printed.str().find("layer=" + std::to_string(l) + pass) != std::string::npos, "a layer's results are lost");
    check(printed.str().find("projection pass") != std::string::npos, "the projection's result is lost");
    for (int n = 1; n <= blocks; ++n)
      check(printed.str().find(reading(100 + n).dump()) != std::string::npos, "a block's pin readings are lost");
    const auto record = request.work / "progress.txt";
    const auto whole = read_text(record);
    const auto at = whole.find("note layer=");
    write_text(record, whole.substr(0, at) + whole.substr(whole.find('\n', at) + 1));
    refuses("lost evidence", again(request));
    auto unread = whole;
    unread.replace(unread.find("[2,3,4,5]"), 9, "[2,3,4]");
    write_text(record, unread);
    refuses("lost evidence", again(request));
    write_text(record, whole);
  }
  // Damaged rows are found before a load.
  const int finished = loads;
  std::fstream(rows, std::ios::in | std::ios::out | std::ios::binary).put('\x55').put('\x55');
  refuses("damaged work rows", again(request));
  fs::remove(rows);
  refuses("damaged work rows", again(request));
  check(loads == finished, "a check with damaged rows was loaded");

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

  // A block whose memory check fails leaves no passed layer, and the record stays failed. So does one without a reading.
  for (const bool read : {true, false}) {
    other.work = root / ("memory" + std::to_string(read));
    check(one_layer(other, fits) == 75, "the first block did not stop");
    const std::string why = read ? "over the plan" : "no memory reading";
    refuses(why, refusal([&] {
              one_layer(other, [&](Journal&) { check(!read, why); });
            }));
    refuses("this check failed", again(other));
  }
  {
    Journal journal(root / "pins", "pins");
    refuses("lacks a pinned window", refusal([&] { journal.measured(reading(1, {2, 3, 4})); }));
    refuses("no memory reading", refusal([&] { journal.close(true); }));
  }

  // A killed block's layers do not count, those of the block before it do. What the killed block showed stays true.
  {
    const std::string owner = "killed";
    const std::vector<Bf> first{1, 2}, second{3, 4};
    { Journal(root / "killed", owner).finish(0, true, first); }
    {
      Journal journal(root / "killed", owner);
      check(journal.last() == -1 && !journal.started(), "a killed layer counts");
      refuses("a repeated layer gives other rows", refusal([&] { journal.finish(0, true, second); }));
    }
    {
      Journal journal(root / "killed", owner);
      journal.finish(0, true, first);
      journal.measured(reading(1));
      journal.close(true);
      check(journal.ok(), "a right block is a miss");
    }
    {
      Journal journal(root / "killed", owner);
      check(journal.ok() && journal.last() == 0 && journal.rows(2) == first, "a closed block is lost");
      journal.note("a miss FAIL");
    }
    check(!Journal(root / "killed", owner).ok(), "a killed block's miss is forgotten");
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
    refuses("describes another model", settings("index_topk", 17));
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
    journal.measured(reading(1));
    journal.close(true);
    check(half_check(other, never, fits) == 1, "a wrong head after the free run passed");
  }
  return result;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
