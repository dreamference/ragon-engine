// ragon-metal-stage-tests: a stage's weights through Metal (src/backend/metal/stage_buffers.mm). Without arguments, on
// a small file: an NVFP4 matrix at every 4-byte position modulo 16, wrapped in place, gives the bits its aligned copy
// gives through the node's kernel, and the values of a CPU reference; the same when the wrap is refused.
// Then the command `ragon-mac-stage` through Metal, with its switch on and off, and a projection that does not fit its
// destination. Then a stage's 16 layers as a session (MacStageModel), on a small checkpoint that runs: the bits of the
// layers called directly, the CPU reference's rows, and every byte it locked given back, also by a stage or a session
// that was only half made. A Metal device, no model.
//   ragon-metal-stage-tests tests/flash_next
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "advisor/mac_stage_run.hpp"
#include "advisor/mac_stage_model.hpp"
#include "backend/metal/args.hpp"
#include "backend/metal/flash_next_stage.hpp"
#include "backend/metal/stage_buffers.hpp"
#include "mac_stage_fixture.hpp"
#include "mac_stage_tiny.hpp"

using namespace ragon::metal;
using namespace ragon::advisor;
namespace fixture = mac_stage_fixture;
namespace tiny = mac_stage_tiny;
namespace fn = ragon::metal::flash_next;
namespace fs = std::filesystem;

// Out of memory on demand: on this thread, the allocation of `g_fail_bytes` bytes behind `g_fail_after` others of that size.
thread_local size_t g_fail_bytes = 0;
thread_local int g_fail_after = 0;
void* operator new(size_t n) {
  if (g_fail_bytes && n == g_fail_bytes && g_fail_after-- == 0) {
    g_fail_bytes = 0;
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

struct RefusingBuffers : MetalStageBuffers {
  using MetalStageBuffers::MetalStageBuffers;
  bool wrap(const void*, size_t) override { return false; }
};

void projection_in_place(Queue& q) {
  constexpr uint32_t N = 40, K = 256;
  std::mt19937 rng(11);
  std::vector<uint8_t> w(N * K / 2), s(N * K / 16);
  for (auto& b : w) b = uint8_t(rng());
  for (auto& b : s) b = uint8_t(90 + rng() % 36);
  const float global = 6.6e-5f;
  const fs::path dir = fs::temp_directory_path() / ("ragon-metal-stage-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  for (const uint32_t rows : {1u, 11u}) {
    View x = q.alloc(rows * K * 4), want = q.alloc(rows * N * 4), aw = q.alloc(w.size()), as = q.alloc(s.size());
    std::normal_distribution<float> nd;
    for (uint32_t i = 0; i < rows * K; ++i) x.host<float>()[i] = nd(rng);
    std::memcpy(aw.host<uint8_t>(), w.data(), w.size());
    std::memcpy(as.host<uint8_t>(), s.data(), s.size());
    // The node's kernel on a 16-byte-aligned copy.
    const GemvArgs a{N, K, K, N, rows, global, 0, 0, 0};
    id<MTLComputeCommandEncoder> e = q.encoder();
    [e setComputePipelineState:q.pipe("gemv_nvfp4", rows == 1 ? 1 : 8)];
    bind(e, {x, aw, as, want});
    bind_args(e, 4, a);
    [q.pre(e) dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (rows + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q.sync();
    double worst = 0;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        double size = 0;
        const double y = fixture::nvfp4_row(w.data(), s.data(), global, K, n, x.host<float>() + r * K, &size);
        worst = std::max(worst, std::fabs(want.host<float>()[r * N + n] - y) / size);
      }
    check(worst < 1e-6, std::to_string(rows) + " rows: the aligned copy agrees with the CPU (worst " + std::to_string(worst) + ")");
    for (const size_t mod : {0u, 4u, 8u, 12u}) {
      const size_t page = size_t(::getpagesize()), at = 3 * page - 64 + mod;  // the matrix crosses pages
      std::string file(at, '\0');
      file.append(reinterpret_cast<const char*>(w.data()), w.size()).append(reinterpret_cast<const char*>(s.data()), s.size());
      file.append(reinterpret_cast<const char*>(&global), 4);
      std::ofstream(dir / "t", std::ios::binary) << file;
      const std::vector<StageTensor> tensors{{"m.weight", "t", "U8", {N, K / 2}, at, w.size()},
                                             {"m.weight_scale", "t", "F8_E4M3", {N, K / 16}, at + w.size(), s.size()},
                                             {"m.weight_scale_2", "t", "F32", {}, at + w.size() + s.size(), 4}};
      for (const bool refuse : {false, true}) {
        std::unique_ptr<MetalStageBuffers> own;
        if (refuse) own = std::make_unique<RefusingBuffers>(q);
        else own = std::make_unique<MetalStageBuffers>(q);
        const MetalStageBuffers& b = *own;
        const StageWeights sw(dir.string(), plan_stage(tensors, page, [q.dev maxBufferLength]), std::move(own));
        View y = q.alloc(rows * N * 4);
        encode_projection(q, sw, b, "m", x, y, rows);
        q.sync();
        const bool in_place = sw.plan().copied == 0;
        check(in_place != refuse && b.view(sw.at("m.weight")).off % 16 == mod &&
                  std::memcmp(y.host<float>(), want.host<float>(), rows * N * 4) == 0,
              std::to_string(rows) + " rows, weights at " + std::to_string(mod) + " mod 16, " +
                  (in_place ? "in place" : "copied") + ": the aligned copy's bits");
      }
    }
  }
  fs::remove_all(dir);
}

// x or y shorter than the matrix needs: refused before the GPU writes.
void projection_room(Queue& q) {
  const fixture::Dir d;
  fixture::write(d.path, fixture::model());
  auto own = std::make_unique<MetalStageBuffers>(q);
  const MetalStageBuffers& b = *own;
  const auto files = mac::read_stage_files(d.path, 0);
  const StageWeights w(d.path.string(), plan_stage(files.tensors, uint64_t(::getpagesize()), [q.dev maxBufferLength]), std::move(own));
  const View x = q.alloc(32 * 4), y = q.alloc(3 * 4);
  std::fill_n(y.host<uint8_t>(), 12, uint8_t(0xAA));
  for (const auto& [in, out] : {std::pair{x, y.at(8)}, std::pair{x.at(4), y}, std::pair{x, y.at(64)}}) {
    bool refused = false;
    try {
      encode_projection(q, w, b, fixture::kExpert, in, out, 1);
    } catch (const std::length_error&) {
      refused = true;
    }
    q.sync();
    check(refused && std::all_of(y.host<uint8_t>(), y.host<uint8_t>() + 12, [](uint8_t v) { return v == 0xAA; }),
          "a projection that does not fit is refused, and nothing is written");
  }
}

// Use the device's real failure paths before any weight has been locked.
void device_messages(Queue& q) {
  std::string warning;
  q.messages.sink = [&](const std::string& line) { warning = line; };
  const size_t refused = Queue::wire_refused_bytes;
  // A range that wraps the address space is invalid; on Darwin mlock(nullptr, 1) can succeed.
  check(!Queue::wire(MAP_FAILED, size_t(::getpagesize()), q.messages) && warning.find("metal: memory not locked") == 0,
        "an un-lockable page is reported through the queue's diagnostics");
  id<MTLCommandBuffer> unfinished = nil;
  try {
    Queue stage;
    stage.messages = q.messages;
    stage.q = q.q;
    stage.lib = q.lib;
    stage.encoder();
    unfinished = stage.cb;
    stage.pipe("missing_stage_kernel");
    check(false, "unknown kernel must fail");
  } catch (const DeviceFailure& failure) {
    check(failure.code == 2 && std::string(failure.what()).find("metal: missing_stage_kernel:") == 0,
          "failed pipeline returns its message and exit code to the stage");
  }
  check(unfinished && [unfinished status] == MTLCommandBufferStatusNotEnqueued, "failed work was never committed");
  id<MTLBlitCommandEncoder> next = [unfinished blitCommandEncoder];
  check(next != nil, "unwinding ended the failed compute encoder");
  [next endEncoding];
  Queue::wire_refused_bytes = refused;
  q.messages = {};
}

// `ragon-mac-stage` with its Metal half, on a small checkpoint and a fixed memory reading: every stage with the switch
// on, none with it off. The built program and the real checkpoint: ragon-mac-stage-command-tests.
void command() {
  const fixture::Dir d;
  fixture::write(d.path, fixture::model());
  for (const char* chain : {"1", "0"})
    for (int stage = 0; stage < mac::kStages; ++stage) {
      std::ostringstream out, err;
      const int code = mac::stage_command({"--ckpt", d.path.string(), "--stage", std::to_string(stage)},
                                          darwin_stage_memory(chain, [] { return 64000L; }), mac::metal_runner, out, err);
      if (*chain == '0') {
        check(code == kLowMemoryExit && out.str().empty(), "switch off: stage " + std::to_string(stage) + " is refused");
        continue;
      }
      double worst = code ? 1 : 0;
      if (!code) {
        const auto y = nlohmann::json::parse(out.str()).at("projection").at("y").get<std::vector<double>>();
        const std::string w = "0123456789abcdef0123456789ABCDEF", s = "\x5B\x7E\x01\x60";
        const auto x = mac::probe_input(32);
        for (uint32_t n = 0; n < 2; ++n) {
          double size = 0;
          const double want = fixture::nvfp4_row(reinterpret_cast<const uint8_t*>(w.data()), reinterpret_cast<const uint8_t*>(s.data()),
                                                 6.6e-5f, 32, n, x.data(), &size);
          worst = std::max(worst, y.size() == 2 ? std::fabs(y[n] - want) / size : 1);
        }
      }
      check(code == 0 && worst < 1e-6, "switch on: stage " + std::to_string(stage) + "'s first projection " + err.str());
    }
}

// The memory a stage was admitted with is a limit for its buffers, not a number beside them.
void admitted_room(Queue& q) {
  const auto refused = [&](size_t bytes) {
    try {
      q.alloc(bytes);
    } catch (const std::length_error&) {
      return true;
    }
    return false;
  };
  q.room = 3 * 16384;
  const bool whole = refused(3 * 16384 + 1), first = refused(16385), rest = refused(16384), none = refused(1);
  check(whole && !first && !rest && none && q.room == 0, "buffers are made up to what was admitted, in whole pages, and not past it");
  q.room = SIZE_MAX;
}

struct Loaded {
  std::unique_ptr<mac::StageRunner> runner = mac::metal_runner();
  mac::MacStage stage;
  Loaded(const fs::path& dir, int s)
      : stage(dir, s, darwin_stage_memory("1", [] { return 64000L; }), runner->device(), [&] { return runner->buffers(); }) {}
};
struct MetalStage : Loaded {
  mac::MacStageModel model;
  MetalStage(const fs::path& dir, int s) : Loaded(dir, s), model(stage, runner->layers(stage, mac::read_model_config(dir)), mac::read_model_config(dir)) {}
};
std::vector<uint8_t> rows_of(mac::MacStageModel& m, uint32_t n) {
  std::vector<uint8_t> b(size_t(n) * m.row_bytes());
  m.read_rows(b.data());
  return b;
}
std::vector<float> floats(const std::vector<uint8_t>& rows) {
  std::vector<float> f(rows.size() / 2);
  for (size_t i = 0; i < f.size(); ++i) {
    uint16_t v;
    std::memcpy(&v, &rows[2 * i], 2);
    f[i] = std::bit_cast<float>(uint32_t(v) << 16);
  }
  return f;
}
// The middle token's largest difference over the rms of what it should be: single tokens part where a rounding or a
// choice of experts falls the other way, and those behind them in their conversation with them. So `want` holds several
// conversations.
double middle(const std::vector<float>& got, const std::vector<float>& want, size_t width) {
  std::vector<double> each;
  for (size_t at = 0; at < want.size(); at += width) {
    double worst = 0, sum = 0;
    for (size_t i = at; i < at + width; ++i) worst = std::max(worst, double(std::fabs(got[i] - want[i]))), sum += double(want[i]) * want[i];
    each.push_back(worst / std::sqrt(sum / double(width)));
  }
  std::nth_element(each.begin(), each.begin() + long(each.size() / 2), each.end());
  return each[each.size() / 2];
}

// Buffers of which only the first `left` are made.
struct FailingBuffers : MetalStageBuffers {
  int left;
  FailingBuffers(Queue& q, int n) : MetalStageBuffers(q), left(n) {}
  bool wrap(const void* pages, size_t bytes) override { return left > 0 && (--left, MetalStageBuffers::wrap(pages, bytes)); }
  void* add(size_t bytes) override { return left > 0 ? (--left, MetalStageBuffers::add(bytes)) : nullptr; }
};

// What is locked in memory comes back to the byte: after a stage and its session, and after either stopped at any of its
// buffers, because the memory it was admitted with ends there.
void locked_bytes_come_back(Queue& q, const std::string& fixtures) {
  const fixture::Dir d;
  tiny::write(d.path, fixtures);
  constexpr int kSteps = 48;
  for (int s = 0; s < mac::kStages; ++s) {
    const std::string stage = "stage " + std::to_string(s);
    const size_t before = Queue::wired_bytes;
    size_t weights = 0, scratch = 0, open = 0;
    int bad = 0, made = 0, refused = 0;
    // `make` with a limit rising from nothing to `all` and 2 MiB, for alloc counts whole pages: it throws at one buffer
    // after the other, then not at all.
    const auto sweep = [&](size_t all, size_t base, const std::function<void(size_t)>& make) {
      bad = made = refused = 0;
      for (int i = 0; i <= kSteps; ++i) {
        @autoreleasepool {
          try {
            make((all + (2 << 20)) * size_t(i) / kSteps);
            ++made;
          } catch (const std::length_error&) {
            ++refused;
          }
        }
        bad += Queue::wired_bytes != base;
      }
    };
    const auto say = [&](const std::string& what) {
      check(!bad && made && refused > 1, stage + ": " + what + " stopped at " + std::to_string(refused) + " limits and made at " + std::to_string(made) + ", locked bytes left behind at " + std::to_string(bad));
    };
    {
      Loaded l(d.path, s);
      weights = Queue::wired_bytes;
      const auto config = mac::read_model_config(d.path);
      {
        mac::MacStageModel m(l.stage, l.runner->layers(l.stage, config), config);
        scratch = Queue::wired_bytes - weights;
        m.open(1);
        open = Queue::wired_bytes - weights - scratch;
        m.close(1);
        check(Queue::wired_bytes == weights + scratch && open && scratch > 1 << 20, stage + ": closed, the session's " + std::to_string(open) + " bytes are not locked");
      }
      check(Queue::wired_bytes == weights && weights > before, stage + ": without its layers, their " + std::to_string(scratch) + " bytes are not locked");
      auto& load = const_cast<mac::StageLoad&>(l.stage.load());
      const auto whole = load;
      sweep(scratch, weights, [&](size_t room) {
        load.scratch = room;
        l.runner->layers(l.stage, config);
      });
      say("its layers");
      load = whole;
      sweep(open, weights, [&](size_t room) {
        load.state = room;
        mac::MacStageModel m(l.stage, l.runner->layers(l.stage, config), config);
        m.open(1);
      });
      say("its session");
      load = whole;
    }
    check(Queue::wired_bytes == before, stage + ": gone, nothing of it is locked");
    const auto files = mac::read_stage_files(d.path, s);
    const auto plan = plan_stage(files.tensors, uint64_t(::getpagesize()), [q.dev maxBufferLength]);
    int wrong = 0;
    for (size_t n = 0; n < plan.buffers.size(); ++n) {
      bool threw = false;
      try {
        const StageWeights w(d.path.string(), plan, std::make_unique<FailingBuffers>(q, int(n)));
      } catch (const std::exception&) {
        threw = true;
      }
      wrong += !threw || Queue::wired_bytes != before;
    }
    check(!wrong && !plan.buffers.empty(), stage + ": weights stopped at each of " + std::to_string(plan.buffers.size()) + " buffers, " + std::to_string(wrong) + " wrong");
  }
}

// Out of memory while a buffer joins the list of what is locked: nothing of it may stay locked.
void out_of_memory(Queue& q) {
  constexpr size_t kFull = 64, kNext = 2 * kFull * sizeof(id<MTLBuffer>);  // a vector of so many grows to twice as many
  const size_t before = Queue::wired_bytes, page = size_t(::getpagesize());
  const auto fails_at = [&](const std::string& what, int after, const std::function<void()>& make) {
    const size_t held = Queue::wired_bytes;
    bool threw = false;
    g_fail_after = after, g_fail_bytes = kNext;
    try {
      make();
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_fail_bytes = 0;
    check(threw && Queue::wired_bytes == held, what + ": out of memory" + (threw ? "" : " never came") + ", " + std::to_string(Queue::wired_bytes - held) + " bytes more are locked");
  };
  {
    Lease lease;
    const Leased held(q, lease);
    for (size_t i = 0; i < kFull; ++i) q.alloc(page);
    check(Queue::wired_bytes == before + kFull * page, "64 buffers of a page are locked");
    fails_at("a queue's buffer", 0, [&] { q.alloc(page); });
    q.alloc(page);
    check(Queue::wired_bytes == before + (kFull + 1) * page, "the next one is locked");
  }
  check(Queue::wired_bytes == before, "their owner gone, nothing is locked");
  for (const int after : {0, 1}) {
    {
      MetalStageBuffers b(q);
      for (size_t i = 0; i < kFull; ++i) b.add(page);
      fails_at("a stage's weights, list " + std::to_string(after + 1) + " of 2", after, [&] { b.add(page); });
    }
    check(Queue::wired_bytes == before, "the weights gone, nothing is locked");
  }
}

void one_session(Queue& q, const std::string& fixtures) {
  const fixture::Dir d, bare;
  tiny::write(d.path, fixtures), tiny::write(bare.path, fixtures);
  constexpr size_t kTexts = 5;
  std::vector<std::vector<uint32_t>> texts;
  for (size_t i = 0; i < kTexts; ++i) texts.push_back(tiny::text(45, i)), tiny::write_rows(d.path, texts.back());  // `bare` keeps a table of zeros
  const std::vector<uint32_t> chunks{17, 9, 14, 1, 1, 1, 1, 1};
  const size_t W = tiny::kS * tiny::kD;

  // Each stage on the reference's input. 5 % is far over the difference of the two and far under that of a lost table.
  std::vector<std::vector<std::vector<uint8_t>>> inputs(kTexts);
  for (int s = 0; s < mac::kStages; ++s) {
    MetalStage gpu(d.path, s);
    tiny::CpuStage cpu(d.path, s), other(bare.path, s);
    std::vector<float> got, want, without;
    const std::vector<std::vector<uint8_t>> in = inputs[0];
    bool picks = true;
    for (size_t i = 0; i < kTexts; ++i) {
      std::vector<std::vector<uint8_t>> out;
      gpu.model.open(1), cpu.model.open(1), other.model.open(1);
      size_t at = 0;
      for (size_t c = 0; c < chunks.size(); at += chunks[c++])
        for (auto [m, to] : {std::pair{&gpu.model, &got}, std::pair{&cpu.model, &want}, std::pair{&other.model, &without}}) {
          if (s == 0) m->run_tokens(1, &texts[i][at], chunks[c]);
          else m->run_rows(1, inputs[i][c].data(), chunks[c]);
          const auto rows = rows_of(*m, chunks[c]);
          const auto f = floats(rows);
          to->insert(to->end(), f.begin(), f.end());
          if (m == &cpu.model) out.push_back(rows);
          if (s == 2 && m == &gpu.model) picks = picks && m->pick().token < tiny::kVocabulary;
        }
      gpu.model.close(1), cpu.model.close(1), other.model.close(1);
      inputs[i] = std::move(out);
    }
    const double off = middle(got, want, W), lost = middle(without, want, W);
    check(off < 0.05 && picks, "stage " + std::to_string(s) + " gives the reference's rows, the middle token within " + std::to_string(off));
    if (s == 0) check(lost > 0.2, "which a table of zeros does not: " + std::to_string(lost));
    if (s == 2) {
      // The pick is the last token's: the same after 17 tokens at once as after 16 and one.
      const size_t row = gpu.model.row_bytes();
      gpu.model.open(2);
      gpu.model.run_rows(2, in[0].data(), 17);
      const uint32_t at_once = gpu.model.pick().token;
      gpu.model.close(2), gpu.model.open(3);
      gpu.model.run_rows(3, in[0].data(), 16), gpu.model.run_rows(3, &in[0][16 * row], 1);
      check(gpu.model.pick().token == at_once, "the pick after 17 tokens, and after 16 and one: " + std::to_string(at_once));
    }
  }

  // Stage 1 called directly, on the same rows: the session adds no arithmetic of its own.
  {
    MetalStage gpu(d.path, 1);
    mac::MacStage direct(d.path, 1, darwin_stage_memory("1", [] { return 64000L; }), gpu.runner->device(), [&] { return std::make_unique<MetalStageBuffers>(q); });
    const fn::LayerRange range(q, direct.weights(), static_cast<MetalStageBuffers&>(direct.weights().buffers()), fixture::kLm, 16, 32, 512, 65536, 8);
    auto state = range.state(q);
    check(!q.lease, "a session made, the queue's next buffers are not its own");
    const View h = q.alloc(512 * W * 4);
    const auto& in = inputs[0];
    bool same = true;
    gpu.model.open(1);
    for (size_t c = 0; c < chunks.size(); ++c) {
      const auto f = floats(in[c]);
      std::copy(f.begin(), f.end(), h.host<float>());
      range.encode(q, h, {}, state, chunks[c]);
      q.sync();
      gpu.model.run_rows(1, in[c].data(), chunks[c]);
      const auto got = floats(rows_of(gpu.model, chunks[c]));
      for (size_t i = 0; i < got.size(); ++i) {
        const uint32_t u = std::bit_cast<uint32_t>(h.host<float>()[i]);
        same = same && std::bit_cast<uint32_t>(got[i]) == ((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000);
      }
    }
    check(same, "stage 1's session gives the bits of its layers called directly");
  }

  // The command: two sessions with one digest, whose state is locked while they are open and given back after, and the
  // record's locked bytes are the weights alone.
  for (const char* chain : {"1", "0"})
    for (int s = 0; s < mac::kStages; ++s) {
      std::ostringstream out, err;
      const size_t before = Queue::wired_bytes;  // this test's own buffers
      const int code = mac::stage_command({"--ckpt", d.path.string(), "--stage", std::to_string(s), "--run", "600"},
                                          darwin_stage_memory(chain, [] { return 64000L; }), mac::metal_runner, out, err);
      if (*chain == '0') {
        check(code == kLowMemoryExit && out.str().empty(), "switch off: no session of stage " + std::to_string(s));
        continue;
      }
      bool good = code == 0;
      if (good) {
        const auto record = nlohmann::json::parse(out.str());
        const auto& two = record.at("sessions");
        const auto n = [&](int i, const char* key) { return two[size_t(i)].at(key).get<uint64_t>(); };
        good = n(0, "digest") == n(1, "digest") && n(0, "locked_open") > n(0, "locked_closed") && n(0, "locked_open") == n(1, "locked_open") &&
               n(0, "locked_closed") == n(1, "locked_closed");
        const auto bytes = [&](const char* key) { return record.at(key).get<uint64_t>(); };
        const uint64_t locked = bytes("locked_bytes") - before, weights = bytes("mapped_bytes") + bytes("copied_bytes");
        check(locked == weights, "stage " + std::to_string(s) + "'s record: " + std::to_string(locked) + " bytes locked, its weights " + std::to_string(weights));
      }
      check(good, "switch on: stage " + std::to_string(s) + " runs 600 positions twice, and its state's memory comes back " + err.str());
    }
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    Queue q;
    q.open();
    try {
      device_messages(q);
      projection_in_place(q);
      projection_room(q);
      command();
      admitted_room(q);
      if (argc != 2) throw std::runtime_error("usage: ragon-metal-stage-tests tests/flash_next");
      one_session(q, argv[1]);
      out_of_memory(q);
      locked_bytes_come_back(q, argv[1]);  // last: the command's records judge this process's peak
    } catch (const std::exception& e) {
      check(false, e.what());
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "all ok");
  return fails ? 1 : 0;
}
