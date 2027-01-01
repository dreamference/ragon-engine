// The two packed halves as a chain, on small packs (tests/tools/packed_chain.py makes them).
//
//   packed_chain_tests rows   PACK STAGE PIN REFERENCE DIGEST    one half against the independent reference
//   packed_chain_tests single PACK0 PIN0 PACK1 PIN1              both halves in this process, jobs on stdin
//   packed_chain_tests drive  PACK0 PIN0 HOST:PORT KEY PEERS     stage 0, jobs on stdin
//   packed_chain_tests serve  PACK1 PIN1 HOST:PORT KEY PEERS [N] stage 1; the process ends inside its Nth run
#include <cstdlib>
#include <memory>

#include "advisor/packed_chain.hpp"
#include "advisor/packed_probe.hpp"
#include "advisor/packed_stage.hpp"
#ifdef PACKED_GPU
#include "advisor/packed_device.cuh"
#else
#include "packed_cpu.hpp"
#endif

namespace {
using namespace ragon::advisor;
using namespace packed;
constexpr size_t kContext = 64;
constexpr int kChunk = 5;  // never lines up with the indexer's groups of four

#ifdef PACKED_GPU
void read(void* to, const void* from, size_t n) {
  packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kD2H));
}
void write(void* to, const void* from, size_t n) {
  packed_check(ragon::gpu::memcpy_sync(to, from, n, ragon::gpu::kH2D));
}
const Device kDevice{DeviceLaunch{}, read, write, packed_zero};
#else
void copy(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
void clear(void* to, size_t n) { std::memset(to, 0, n); }
const Device kDevice{CpuLaunch{}, copy, copy, clear};
#endif
using Stage = PackedStage<std::remove_const_t<decltype(kDevice)>>;

// A small pack's half with its weights loaded, in the runtime memory of a real one.
struct Loaded {
  static constexpr size_t kWindow = 256;
  PackedHalf half;
#ifdef PACKED_GPU
  PackedDevice weights;
  PackedBuffer memory;
  uint8_t* data() { return memory.data; }
#else
  CpuDestination weights;
  std::unique_ptr<uint8_t[]> memory;
  uint8_t* data() { return memory.get(); }
#endif
  std::unique_ptr<Stage> stage;
  Loaded(const fs::path& pack, int which, const std::string& pin)
      : half(PackedHalf::open(pack, which, pin)),
#ifdef PACKED_GPU
        weights(half.weights, kWindow, [] {}, [] {}) {
    memory.allocate(half.runtime());
#else
        weights(half.weights, kWindow), memory(std::make_unique_for_overwrite<uint8_t[]>(half.runtime())) {
#endif
    std::ifstream config(pack / "config.json");
    const StagePlan plan(half, Json::parse(config), kContext, kChunk);
    upload_half(half, weights, kWindow, [] {});
    stage = std::make_unique<Stage>(half, weights, plan, Workspace{data(), half.runtime()}, kDevice);
  }
};

// Deliver the first job, then the remaining input (including EOF) during exactly one model run.
class StepInput final : public std::streambuf {
 public:
  explicit StepInput(std::istream& source) {
    std::getline(source, first_);
    first_ += '\n';
    rest_.assign(std::istreambuf_iterator<char>(source), {});
    setg(first_.data(), first_.data(), first_.data() + first_.size());
  }

  void inside_step() {
    std::unique_lock lock(mu_);
    started_ = true;
    changed_.notify_one();
    check(changed_.wait_for(lock, std::chrono::seconds(3), [&] { return drained_; }),
          "the job reader did not consume input during the step");
  }

 private:
  int_type underflow() override {
    std::unique_lock lock(mu_);
    check(changed_.wait_for(lock, std::chrono::seconds(3), [&] { return started_; }), "the step did not start");
    if (!rest_.empty() && !delivered_) {
      delivered_ = true;
      setg(rest_.data(), rest_.data(), rest_.data() + rest_.size());
      return traits_type::to_int_type(*gptr());
    }
    drained_ = true;
    changed_.notify_one();
    return traits_type::eof();
  }

  std::string first_, rest_;
  std::mutex mu_;
  std::condition_variable changed_;
  bool started_ = false, delivered_ = false, drained_ = false;
};

// Both halves behind one interface: the run without a link that the chain must equal.
struct Whole final : StageModel {
  StageModel &front, &back;
  Whole(StageModel& f, StageModel& b) : front(f), back(b) {}
  uint32_t row_bytes() const override { return front.row_bytes(); }
  uint32_t max_rows() const override { return front.max_rows(); }
  bool has_embed() const override { return true; }
  bool has_head() const override { return true; }
  uint64_t max_context() const override { return front.max_context(); }
  uint32_t vocab() const override { return front.vocab(); }
  void open(uint32_t s) override { front.open(s), back.open(s); }
  const char* close(uint32_t s) override {
    const char *a = front.close(s), *b = back.close(s);
    return a ? a : b;
  }
  bool knows(uint32_t s) const override { return front.knows(s) && back.knows(s); }
  uint64_t position(uint32_t s) const override { return back.position(s); }
  void run_tokens(uint32_t s, const uint32_t* tokens, uint32_t n) override {
    front.run_tokens(s, tokens, n);
    std::vector<uint8_t> rows(size_t(n) * row_bytes());
    front.read_rows(rows.data());
    back.run_rows(s, rows.data(), n);
  }
  void run_rows(uint32_t, const uint8_t*, uint32_t) override { throw std::logic_error("the first stage"); }
  void read_rows(uint8_t* rows) override { back.read_rows(rows); }
  std::vector<Pick> picks(uint32_t n) override { return back.picks(n); }
  void rewind(uint32_t s, uint64_t p) override { back.rewind(s, p); }
  void draft(uint32_t, uint32_t, const uint32_t*, uint32_t, uint32_t*) override { throw std::logic_error("no drafts"); }
};

// Hold the front inside one model step, or end the back inside a row run to simulate a lost peer.
struct Observed final : StageModel {
  StageModel& stage;
  int left;
  StepInput* input = nullptr;
  size_t step = 0, sessions = 0, first_runs = 0;
  Observed(StageModel& s, int n = 0) : stage(s), left(n) {}
  uint32_t row_bytes() const override { return stage.row_bytes(); }
  uint32_t max_rows() const override { return stage.max_rows(); }
  bool has_embed() const override { return stage.has_embed(); }
  bool has_head() const override { return stage.has_head(); }
  uint64_t max_context() const override { return stage.max_context(); }
  uint32_t vocab() const override { return stage.vocab(); }
  void open(uint32_t s) override {
    ++sessions;
    stage.open(s);
  }
  const char* close(uint32_t s) override { return stage.close(s); }
  bool knows(uint32_t s) const override { return stage.knows(s); }
  uint64_t position(uint32_t s) const override { return stage.position(s); }
  void run_tokens(uint32_t s, const uint32_t* t, uint32_t n) override {
    if (sessions == 1 && ++first_runs == step && input) input->inside_step();
    stage.run_tokens(s, t, n);
  }
  void run_rows(uint32_t s, const uint8_t* rows, uint32_t n) override {
    if (left && --left == 0) std::_Exit(9);
    stage.run_rows(s, rows, n);
  }
  void read_rows(uint8_t* rows) override { stage.read_rows(rows); }
  std::vector<Pick> picks(uint32_t n) override { return stage.picks(n); }
  void rewind(uint32_t s, uint64_t p) override { stage.rewind(s, p); }
  void draft(uint32_t s, uint32_t r, const uint32_t* n, uint32_t k, uint32_t* o) override { stage.draft(s, r, n, k, o); }
};

template <class Error = std::exception, class Call>
void refused(const char* what, Call call) {
  try {
    call();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error(std::string("not refused: ") + what);
}

// The interface's rules, and nothing of a refused or an earlier conversation may reach the next one's rows.
void rules(Stage& s, const std::vector<uint8_t>& input, const std::vector<uint32_t>& tokens) {
  auto run = [&](uint32_t session, uint32_t at, uint32_t n) {
    if (s.has_embed())
      s.run_tokens(session, tokens.data() + at, n);
    else
      s.run_rows(session, input.data() + size_t(at) * s.row_bytes(), n);
  };
  auto first = [&](uint32_t session) {
    s.open(session);
    run(session, 0, kChunk);
    std::vector<uint8_t> rows(size_t(kChunk) * s.row_bytes());
    s.read_rows(rows.data());
    return rows;
  };
  const auto want = first(1);
  refused("a second conversation", [&] { s.open(2); });
  refused("an unknown conversation", [&] { run(2, 0, 1); });
  refused("no rows", [&] { run(1, 0, 0); });
  refused("a run past the chunk", [&] { run(1, 0, kChunk + 1); });
  refused<std::logic_error>("a rewind", [&] { s.rewind(1, 1); });
  if (s.has_embed()) {
    const uint32_t outside = s.vocab();
    refused("a token outside the vocabulary", [&] { s.run_tokens(1, &outside, 1); });
    refused("a pick without the head", [&] { s.picks(1); });
  } else {
    refused("more picks than rows", [&] { s.picks(kChunk + 1); });
  }
  check(s.position(1) == kChunk, "a refused run moved the conversation");
  while (s.position(1) + kChunk <= kContext) run(1, 0, kChunk);
  refused<std::length_error>("a run past the context", [&] { run(1, 0, kChunk); });
  s.close(2);
  check(s.knows(1), "closing another conversation closed this one");
  s.close(1);
  check(!s.knows(1) && first(3) == want, "a conversation left something behind");
  s.close(3);
}

void against_reference(Stage& s, const PackedHalf& half, const Reference& ref) {
  const size_t count = ref.tokens.size(), values = s.row_bytes() / sizeof(Bf);
  const std::vector<uint32_t> tokens(ref.tokens.begin(), ref.tokens.end());
  std::vector<uint8_t> input;
  if (s.has_head()) {
    const auto rows = ref.array<Bf>("input.bf16", count * values);
    input.assign(reinterpret_cast<const uint8_t*>(rows.data()), reinterpret_cast<const uint8_t*>(rows.data() + rows.size()));
  }
  rules(s, input, tokens);
  // Prompt chunks for most of it, single tokens for the last eight.
  s.open(4);
  std::vector<Bf> got(count * values);
  std::vector<uint32_t> picks;
  for (size_t at = 0; at < count;) {
    const size_t whole = count - kReplay;
    const auto n = uint32_t(at < whole ? std::min<size_t>(kChunk, whole - at) : 1);
    if (s.has_embed())
      s.run_tokens(4, tokens.data() + at, n);
    else
      s.run_rows(4, input.data() + at * s.row_bytes(), n);
    s.read_rows(reinterpret_cast<uint8_t*>(got.data() + at * values));
    if (s.has_head() && at >= whole) picks.push_back(s.pick().token);
    at += n;
  }
  const auto last = std::to_string(HalfShape(half).layers.back());
  const auto want = ref.array<Bf>("layer_" + last + ".bf16", got.size());
  const auto moved = ref.placebo("placebo.f32");
  for (size_t t = 0; t < count; ++t) {
    const auto row = parity(got.data() + t * values, want.data() + t * values, values);
    check(row.passes() || row.relative <= 2. * moved[t], "row " + std::to_string(t) + " is not the reference's");
  }
  if (!s.has_head()) return;
  const auto logits = ref.array<float>("logits.f32", size_t(kReplay) * s.vocab());
  auto wanted = [&](size_t i) { return pick_of(logits.data() + i * s.vocab(), s.vocab()).token; };
  for (int i = 0; i < kReplay; ++i) check(picks[i] == wanted(i), "a pick is not the reference's");
  // The picks of a chunk are its last rows', in order. The prompt's last chunk is whole here.
  s.close(4);
  s.open(5);
  for (size_t at = 0; at < count;) {
    const auto n = uint32_t(at ? kChunk : count % kChunk);
    s.run_rows(5, input.data() + at * s.row_bytes(), n);
    at += n;
  }
  const auto four = s.picks(4);
  for (int i = 0; i < 4; ++i) check(four[i].token == wanted(kReplay - 4 + i), "a chunk's pick is not the reference's");
  check(s.pick().token == wanted(kReplay - 1), "a chunk's last pick is not the reference's");
}

ragon::link::LinkConfig linked(const StageModel& stage, char** a) {
  ragon::link::LinkConfig c;
  const std::string at = a[0];
  const auto colon = at.rfind(':');
  c.host = at.substr(0, colon);
  c.port = uint16_t(std::stoi(at.substr(colon + 1)));
  c.key = ragon::link::load_own_key(a[1]);
  c.pinned = ragon::link::load_pinned_keys(a[2]);
  c.me = chain_identity(stage, "test", "fixture");
  return c;
}

// One token a message, its length; and an answer's text is its number of tokens.
const ChatText kChat{[](const nlohmann::ordered_json& messages) {
                       std::vector<int> tokens;
                       for (const auto& m : messages) tokens.push_back(int(m.at("content").get<std::string>().size()));
                       return tokens;
                     },
                     [](const std::vector<int>& answer) { return std::to_string(answer.size()) + " tokens"; }};

void drive(StageModel& stage, ragon::link::Link* link, const ChatText* text, ChainLines& lines, const char* at) {
  const ragon::link::Ms wait(30000);
  if (!at) return answer_jobs(stage, link, {}, text, std::cin, lines, wait);
  StepInput buffer(std::cin);
  std::istream input(&buffer);
  Observed front(stage);
  front.input = &buffer;
  front.step = std::stoul(at);
  answer_jobs(front, link, {}, text, input, lines, wait);
  std::cerr << "sessions=" << front.sessions << " first_runs=" << front.first_runs << "\n";
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string mode = argc > 1 ? argv[1] : "";
  ChainLines lines(std::cout);
  if (mode == "rows" && argc == 7) {
    Loaded half(argv[2], std::stoi(argv[3]), argv[4]);
    against_reference(*half.stage, half.half, Reference(argv[5], argv[6], argv[4]));
    std::cout << "rows pass\n";
  } else if (mode == "single" && (argc == 6 || argc == 7)) {
    Loaded front(argv[2], 0, argv[3]), back(argv[4], 1, argv[5]);
    Whole whole(*front.stage, *back.stage);
    drive(whole, nullptr, &kChat, lines, argc == 7 ? argv[6] : nullptr);
  } else if (mode == "drive" && (argc == 7 || argc == 8)) {
    Loaded front(argv[2], 0, argv[3]);
    ragon::link::Link link(linked(*front.stage, argv + 4));
    const LinkWatch watch(link, lines);
    drive(*front.stage, &link, nullptr, lines, argc == 8 ? argv[7] : nullptr);
  } else if (mode == "serve" && (argc == 7 || argc == 8)) {
    Loaded back(argv[2], 1, argv[3]);
    Observed dying(*back.stage, argc == 8 ? std::stoi(argv[7]) : 0);
    auto config = linked(dying, argv + 4);
    config.listen = true;
    ragon::link::Link link(config);
    lines.say({{"state", "listening"}, {"port", link.port()}});
    const LinkWatch watch(link, lines);
    serve_until_closed(dying, link, std::cin);
  } else {
    throw std::invalid_argument("usage: see the first lines of tests/packed_chain_tests.cpp");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
