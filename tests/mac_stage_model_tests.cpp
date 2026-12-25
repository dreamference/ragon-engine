// The session of a Mac stage (src/advisor/mac_stage_model.hpp) on a runnable 48-layer checkpoint, its layers on the CPU:
// three stages give the picks of the 48 layers run in one piece, state is kept from run to run and dropped at the end,
// and what a stage refuses changes nothing. Host only. `ragon-mac-stage-model-tests tests/flash_next`.
#include <cmath>
#include <cstdio>
#include <functional>
#include <sstream>

#include "advisor/mac_stage_run.hpp"
#include "mac_stage_tiny.hpp"

using namespace mac_stage_tiny;
using namespace ragon::advisor;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}
template <class E>
bool refused(const std::function<void()>& f, const char* part) {
  try {
    f();
  } catch (const E& e) {
    if (std::string(e.what()).find(part) != std::string::npos) return true;
    std::printf("     said: %s\n", e.what());
  } catch (const std::exception& e) {
    std::printf("     another type, said: %s\n", e.what());
  }
  return false;
}
using Bytes = std::vector<uint8_t>;
Bytes rows_of(mac::MacStageModel& m, uint32_t n) {
  Bytes b(size_t(n) * m.row_bytes());
  m.read_rows(b.data());
  return b;
}

// BF16 by its definition: of the two neighbours the nearer one, at a tie the one with an even code.
float nearest_bf16(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f) & 0xFFFF0000;
  const float lo = std::bit_cast<float>(u), hi = std::bit_cast<float>(u + 0x10000);
  const double a = std::fabs(double(f) - lo), b = std::fabs(double(hi) - f);
  return a < b || (a == b && !(u >> 16 & 1)) ? lo : hi;
}

// The 48 layers in one piece, without a stage: embeddings, table rows from table_byte, the streams rounded where a chain
// hands them on, and the head on each chunk's last token. In float64 within a stage and float32 at its end, as CpuLayers.
std::vector<Pick> whole(const std::filesystem::path& dir, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& chunks) {
  const flash_next::Tensors t(dir / "model.safetensors");
  std::vector<flash_next::Layer> layers;
  std::vector<flash_next::Layer::State<double>> state;
  for (int l = 0; l < 48; ++l) {
    layers.emplace_back(t, fixture::kLm + "layers." + std::to_string(l) + ".", 32);
    state.push_back(layers.back().state<double>());
  }
  const auto embedding = t.floats(fixture::kLm + "embed_tokens.weight");
  const flash_next::Residual mixer(t, fixture::kLm + "hyper_connection_mixer.", false);
  const auto head = flash_next::matrix(t, "lm_head.weight");
  const std::vector<int64_t> ids(tokens.begin(), tokens.end());
  std::vector<uint64_t> looked(ids.size() * 16);
  NgramRows(kMultipliers, kEos).next(ids.data(), ids.size(), looked.data());
  std::vector<Pick> out;
  size_t at = 0;
  for (const uint32_t n : chunks) {
    std::vector<double> h, rows;
    for (size_t i = at; i < at + n; ++i) {
      for (size_t k = 0; k < kS * kD; ++k) h.push_back(embedding[tokens[i] * kD + k % kD]);
      for (size_t r = i * 16; r < (i + 1) * 16; ++r)
        for (size_t k = 0; k < kRowValues; ++k) {
          const uint8_t b = table_byte(looked[r], k / 2, false);
          rows.push_back(float(fixture::e2m1(k % 2 ? b >> 4 : b & 15) * fixture::e4m3(table_byte(looked[r], k / 16, true)) * kTableScale));
        }
    }
    for (size_t l = 0; l < 48; ++l) {
      if (l == 16 || l == 32)
        for (double& v : h) v = nearest_bf16(float(v));
      layers[l](h, rows, state[l]);
    }
    const auto logits = flash_next::product(head, mixer.mixed(std::vector<float>(h.end() - kS * kD, h.end())));
    out.push_back(pick_of(logits.data(), logits.size()));
    at += n;
  }
  return out;
}

struct Stages {
  CpuStage a, b, c;
  explicit Stages(const std::filesystem::path& d) : a(d, 0), b(d, 1), c(d, 2) {}
  std::vector<Pick> run(uint32_t id, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& chunks) {
    std::vector<Pick> out;
    const uint32_t* at = tokens.data();
    for (const uint32_t n : chunks) {
      a.model.run_tokens(id, at, n);
      b.model.run_rows(id, rows_of(a.model, n).data(), n);
      c.model.run_rows(id, rows_of(b.model, n).data(), n);
      out.push_back(c.model.pick()), at += n;
    }
    return out;
  }
  void open(uint32_t id) { a.model.open(id), b.model.open(id), c.model.open(id); }
  void close(uint32_t id) { a.model.close(id), b.model.close(id), c.model.close(id); }
};
bool same(const std::vector<Pick>& a, const std::vector<Pick>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                    [](const Pick& x, const Pick& y) { return x.token == y.token && x.gap == y.gap && x.digest == y.digest; });
}

void chain(const std::filesystem::path& dir) {
  const auto tokens = text();
  const std::vector<uint32_t> chunks{17, 9, 14, 1, 1, 1, 1, 1};
  const auto want = whole(dir, tokens, chunks);
  Stages s(dir);
  check(s.a.model.row_bytes() == kS * kD * 2 && s.a.model.has_embed() && !s.a.model.has_head() && !s.b.model.has_embed() &&
            !s.b.model.has_head() && s.c.model.has_head() && s.a.model.max_rows() == 512 && s.a.model.max_context() == 65536,
        "what each stage says it is");
  check(s.a.model.vocab() == kVocabulary && s.b.model.vocab() == kVocabulary && s.c.model.vocab() == kVocabulary,
        "every stage knows the model's vocabulary, the middle one too");
  s.open(7);
  check(same(s.run(7, tokens, chunks), want), "three stages give the picks and logits of the 48 layers in one piece");
  check(s.a.model.position(7) == 45 && s.c.model.position(7) == 45, "the position after 45 tokens");
  s.close(7);
  check(!s.a.model.knows(7) && s.a.counts.starts == 1 && s.a.counts.drops == 1, "a closed session's state is dropped");
  s.open(8);
  check(same(s.run(8, tokens, chunks), want), "the next session starts from nothing: the same picks");
  s.close(8);
  // Each row of one run has its pick, in order.
  s.open(11);
  s.run(11, tokens, {17, 9});
  const auto rows = s.c.model.picks(9);
  s.close(11), s.open(12);
  const auto single = s.run(12, tokens, {17, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  s.close(12);
  bool each = rows.size() == 9;
  for (size_t i = 0; each && i < 9; ++i) each = rows[i].token == single[i + 1].token;
  check(each && rows[0].digest != rows[8].digest && rows[8].digest == want[1].digest, "nine rows of one run have the picks of nine runs of one");
  // What the state and the last two tokens are worth: without them the later chunks differ.
  s.open(9);
  s.run(9, tokens, {17});
  s.close(9), s.open(10);
  auto rest = s.run(10, {tokens.begin() + 17, tokens.end()}, {9});
  check(rest[0].digest != want[1].digest, "a chunk without the session before it gives other logits");
}

void refusals(const std::filesystem::path& dir) {
  Stages s(dir);
  auto& m = s.a.model;
  const auto tokens = text();
  const std::vector<uint32_t> many(513, 1);
  check(refused<std::runtime_error>([&] { m.run_tokens(1, tokens.data(), 1); }, "session 1 is not open"), "a run before open");
  m.open(1);
  check(refused<std::logic_error>([&] { rows_of(m, 1); }, "no run"), "rows before a run");
  m.run_tokens(1, tokens.data(), 5);
  const auto five = rows_of(m, 5);
  const int runs = s.a.counts.runs;
  check(refused<std::length_error>([&] { m.run_tokens(1, many.data(), 513); }, "1 to 512 positions, not 513"), "a request of 513 positions");
  check(refused<std::length_error>([&] { m.run_tokens(1, many.data(), 0); }, "not 0"), "an empty request");
  const std::vector<uint32_t> past{3, kVocabulary};
  check(refused<std::out_of_range>([&] { m.run_tokens(1, past.data(), 2); }, "token 96 is past"), "a token past the vocabulary");
  check(refused<std::logic_error>([&] { m.run_rows(1, five.data(), 1); }, "takes tokens"), "rows at stage 0");
  check(refused<std::logic_error>([&] { m.pick(); }, "the head"), "a pick without the head");
  check(refused<std::runtime_error>([&] { m.open(2); }, "session 1 is open"), "a second session");
  uint32_t drafted = 0;
  check(m.max_draft() == 0 && s.b.model.max_draft() == 0 && s.c.model.max_draft() == 0, "no stage drafts");
  check(refused<std::logic_error>([&] { m.rewind(1, 3); }, "verifies no drafts"), "a step back");
  check(refused<std::logic_error>([&] { s.c.model.draft(1, 1, tokens.data(), 1, &drafted); }, "no draft model"), "a draft");
  m.close(2);
  check(m.knows(1) && m.position(1) == 5 && s.a.counts.runs == runs && s.a.counts.starts == 1 && rows_of(m, 5) == five,
        "and none of them moved the session or ran a layer");
  m.run_tokens(1, tokens.data() + 5, 4);
  const auto after = rows_of(m, 4);
  m.close(1), m.open(3);
  m.run_tokens(3, tokens.data(), 5), m.run_tokens(3, tokens.data() + 5, 4);
  check(rows_of(m, 4) == after, "the run after the refusals is that of a session without them");
  auto& last = s.c.model;
  last.open(1), last.run_rows(1, five.data(), 5);
  check(refused<std::logic_error>([&] { last.picks(6); }, "the last run left 5") && refused<std::logic_error>([&] { last.picks(0); }, "picks of 0"),
        "picks of more rows than ran, and of none");
  check(refused<std::logic_error>([&] { s.b.model.run_tokens(1, tokens.data(), 1); }, "only stage 0"), "tokens at stage 1");

  // A run that breaks off leaves half of the layers behind: the session only closes, and the next one is whole.
  s.a.counts.fail_in = 1;
  check(refused<std::runtime_error>([&] { m.run_tokens(3, tokens.data() + 9, 1); }, "the GPU stopped"), "a run that fails says why");
  check(refused<std::runtime_error>([&] { m.run_tokens(3, tokens.data() + 9, 1); }, "can only be closed"), "no run follows it");
  check(refused<std::logic_error>([&] { rows_of(m, 1); }, "no run") && m.position(3) == 9, "nor are its rows given out");
  m.close(3), m.open(4);
  m.run_tokens(4, tokens.data(), 5), m.run_tokens(4, tokens.data() + 5, 4);
  check(rows_of(m, 4) == after, "a session after it starts from nothing");
}

// Layers that only pass their input on: the session's limits, and the rounding between stages.
struct Passing : mac::StageLayers {
  std::vector<float> h = std::vector<float>(512 * 4);
  int runs = 0;
  uint32_t row_values() const override { return 4; }
  uint32_t vocabulary() const override { return 0; }
  void start() override {}
  void drop() override {}
  std::span<float> streams() override { return h; }
  std::span<uint8_t> table_weights() override { return {}; }
  std::span<uint8_t> table_scales() override { return {}; }
  void embed(std::span<const uint32_t>) override {}
  void run(uint32_t) override { ++runs; }
  std::span<const float> logits(uint32_t) override { return {}; }
};
void limits(const std::filesystem::path& dir) {
  CpuStage s(dir, 1);
  auto own = std::make_unique<Passing>();
  Passing& p = *own;
  mac::MacStageModel m(s.stage, std::move(own), mac::read_model_config(dir));
  Bytes rows(512 * 8);
  m.open(1);
  for (int i = 0; i < 127; ++i) m.run_rows(1, rows.data(), 512);
  m.run_rows(1, rows.data(), 511);
  check(refused<std::length_error>([&] { m.run_rows(1, rows.data(), 2); }, "2 more at 65535 are too many"), "a request past the context");
  m.run_rows(1, rows.data(), 1);
  check(m.position(1) == 65536 && p.runs == 129, "the context's last position is used");
  check(refused<std::length_error>([&] { m.run_rows(1, rows.data(), 1); }, "1 more at 65536"), "and there is no other");

  m.close(1), m.open(2), m.run_rows(2, rows.data(), 512);
  std::mt19937 rng(5);
  for (float& f : p.h) {
    do f = std::bit_cast<float>(uint32_t(rng()));
    while (!std::isfinite(f) || std::fabs(f) > 3e38f);
  }
  const uint32_t ties[] = {0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x3F808001, 0x3F807FFF, 0, 0x80000000, 1};
  for (size_t i = 0; i < std::size(ties); ++i) p.h[i] = std::bit_cast<float>(ties[i]);
  const auto h = p.h;
  const auto sent = rows_of(m, 512);
  int wrong = 0;
  for (size_t i = 0; i < h.size(); ++i) {
    uint16_t v;
    std::memcpy(&v, &sent[2 * i], 2);
    wrong += uint32_t(v) << 16 != std::bit_cast<uint32_t>(nearest_bf16(h[i]));
  }
  check(wrong == 0, "rows go out as the nearest BF16 values, " + std::to_string(wrong) + " of 2048 are not");
  m.run_rows(2, sent.data(), 512);
  check(rows_of(m, 512) == sent, "and come in as they went out");
  for (const float bad : {INFINITY, -INFINITY, NAN, 3.4028235e38f}) {
    p.h[9] = bad;
    check(refused<std::domain_error>([&] { rows_of(m, 512); }, "BF16 does not hold"), "a stream of " + std::to_string(bad) + " is not sent");
  }
}

// The small checkpoint's config with one of its numbers replaced, or without it (null).
void write_config(const std::filesystem::path& dir, const std::string& key, const nlohmann::json& v) {
  auto j = config();
  if (v.is_null()) j["text_config"].erase(key);
  else j["text_config"][key] = v;
  std::ofstream(dir / "config.json") << j;
}

void configs(const std::filesystem::path& dir) {
  const auto c = mac::read_model_config(dir);
  check(c.eos == kEos && c.vocabulary == kVocabulary && c.indexer_groups == 8, "the config's end of text, vocabulary and groups");
  const fixture::Dir d;
  const auto with = [&](const char* key, const nlohmann::json& v) {
    write_config(d.path, key, v);
    return [&] { mac::read_model_config(d.path); };
  };
  check(refused<std::runtime_error>([&] { mac::read_model_config(d.path); }, "cannot open config.json"), "no config");
  check(refused<std::runtime_error>(with("num_experts_per_tok", 8), "8 experts a token"), "another number of experts");
  check(refused<std::runtime_error>(with("indexer_compress_ratio", 8), "groups of 8"), "another group size");
  check(refused<std::runtime_error>(with("indexer_budget", 30), "30 tokens"), "a budget that is no whole groups");
  check(refused<std::runtime_error>(with("eos_token_id", nullptr), "eos_token_id"), "no end of text");
  check(refused<std::runtime_error>(with("vocab_size", nullptr), "vocab_size"), "no vocabulary");
  check(refused<std::runtime_error>(with("vocab_size", 0), "a vocabulary of 0"), "an empty vocabulary");
  auto other = c;
  other.vocabulary = kVocabulary + 1;
  for (const int s : {0, 2}) {
    CpuStage stage(dir, s);
    check(refused<std::runtime_error>([&] { mac::MacStageModel(stage.stage, std::make_unique<CpuLayers>(dir, stage.stage, c), other); }, "has 96 rows"),
          "a vocabulary that is not that of stage " + std::to_string(s) + "'s matrix");
  }
}

// `ragon-mac-stage --run`: two sessions of a stage through its command, with the chain's switch on and off.
struct Runner : mac::StageRunner {
  const std::filesystem::path& dir;
  Counts& counts;
  Runner(const std::filesystem::path& d, Counts& c) : dir(d), counts(c) {}
  mac::StageDevice device() override { return mac_stage_tiny::device(); }
  std::unique_ptr<ragon::metal::StageBuffers> buffers() override { return std::make_unique<HostBuffers>(); }
  void project(ragon::metal::StageWeights&, const std::string&, std::span<const float>, std::span<float> y) override { std::fill(y.begin(), y.end(), 0.0f); }
  std::unique_ptr<mac::StageLayers> layers(mac::MacStage& stage, const mac::ModelConfig& c) override {
    return std::make_unique<CpuLayers>(dir, stage, c, &counts);
  }
  uint64_t peak_resident() override { return 0; }
};
// Keeps the state it was told to drop.
struct KeepingRunner : Runner {
  using Runner::Runner;
  struct Keeps : CpuLayers {
    using CpuLayers::CpuLayers;
    bool started = false;
    void start() override {
      if (!started) CpuLayers::start();
      started = true;
    }
    void drop() override {}
  };
  std::unique_ptr<mac::StageLayers> layers(mac::MacStage& stage, const mac::ModelConfig& c) override {
    return std::make_unique<Keeps>(dir, stage, c, &counts);
  }
};
void command(const std::filesystem::path& dir) {
  std::string out, err;
  Counts counts;
  int opened = 0;
  const auto run = [&]<class R>(const char* chain, int stage, const char* n, R*) {
    std::ostringstream o, e;
    const int code = mac::stage_command({"--ckpt", dir.string(), "--stage", std::to_string(stage), "--run", n}, darwin_stage_memory(chain, [] { return 64000L; }),
                                        [&] { return ++opened, std::make_unique<R>(dir, counts); }, o, e);
    out = o.str(), err = e.str();
    return code;
  };
  Runner* const cpu = nullptr;
  for (const char* off : {"0", static_cast<const char*>(nullptr)})
    check(run(off, 1, "20", cpu) == kLowMemoryExit && opened == 0 && counts.runs == 0 && out.empty() && err.find("switched off") != std::string::npos,
          "switch off: no stage, no layers, no session");
  for (int s = 0; s < mac::kStages; ++s) {
    const int runs = counts.runs;
    const bool ran = run("1", s, "513", cpu) == 0;
    const auto j = ran ? nlohmann::json::parse(out) : nlohmann::json();
    check(ran && counts.runs == runs + 4 && j.at("sessions").size() == 2 && j.at("sessions")[0].at("digest") == j.at("sessions")[1].at("digest") &&
              j.at("sessions")[0].contains("token") == (s == 2) && j.at("plan_bytes") == j.at("admitted_bytes"),
          "switch on: stage " + std::to_string(s) + " runs 513 positions in two chunks, twice, to one digest " + err);
  }
  // The middle stage has no matrix to compare the vocabulary with, so the reader itself must refuse.
  const int starts = counts.starts;
  const auto numbers = config().at("text_config");
  for (const auto& [key, number] : numbers.items()) {
    const auto n = number.get<int64_t>();
    for (const nlohmann::json& bad : {nlohmann::json(n + (int64_t{1} << 32)), nlohmann::json(double(n) + 0.5), nlohmann::json(-1),
                                      nlohmann::json(std::to_string(n)), nlohmann::json(true), nlohmann::json()}) {
      write_config(dir, key, bad);
      for (const int s : {1, 2}) {
        const int code = run("1", s, "20", cpu);
        check(code == 1 && counts.starts == starts && out.empty() && err.find("config.json: ") != std::string::npos && err.find(key) != std::string::npos,
              "stage " + std::to_string(s) + ", " + key + (bad.is_null() ? " missing" : " " + bad.dump()) + ": exit " + std::to_string(code) + ", " +
                  std::to_string(counts.starts - starts) + " sessions started " + err);
        counts.starts = starts;
      }
    }
  }
  write_config(dir, "vocab_size", kVocabulary - 1);
  check(run("1", 2, "20", cpu) == 1 && counts.starts == starts && err.find("has 96 rows") != std::string::npos, "a vocabulary of 95 for 96 rows: no session");
  write_config(dir, "vocab_size", kVocabulary);
  check(run("1", 2, "20", cpu) == 0 && counts.starts == starts + 2, "a vocabulary of 96: two sessions " + err);
  KeepingRunner* const keeping = nullptr;
  check(run("1", 1, "20", keeping) == 1 && err.find("state was left over") != std::string::npos, "a stage that keeps a closed session's state is found out");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: ragon-mac-stage-model-tests tests/flash_next");
    const fixture::Dir d;
    write(d.path, argv[1]);
    write_rows(d.path, text());
    chain(d.path);
    refusals(d.path);
    limits(d.path);
    configs(d.path);
    command(d.path);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  std::printf("%s\n", failures ? "FAIL" : "all ok");
  return failures ? 1 : 0;
}
