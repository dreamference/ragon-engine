#include "advisor/mac_stage_chain.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <sstream>
#include <stdexcept>

#include "advisor/pair.hpp"
#include "advisor/stage_output.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"

namespace ragon::advisor::mac {
namespace {

using Options = std::map<std::string, std::string>;

constexpr int kUsageExit = 64;
constexpr int kFailedExit = StageOutput::kLostExit;
constexpr int kOtherRunExit = 5;

// Every stage takes the options of its place in the chain and no other: one that is ignored would hide a wrong setup.
Options parse(const std::vector<std::string>& args) {
  Options o;
  for (size_t i = 0; i < args.size(); i += 2) {
    if (i + 1 == args.size()) throw Usage(args[i] + " needs a value");
    if (args[i + 1].empty()) throw Usage(args[i] + " is empty");
    if (!o.emplace(args[i], args[i + 1]).second) throw Usage(args[i] + " is there twice");
  }
  const std::string stage = o.count("--stage") ? o.at("--stage") : "";
  if (stage != "0" && stage != "1" && stage != "2") throw Usage("--stage is 0, 1 or 2");
  using Words = std::vector<std::string>;
  Words needs = {"--ckpt", "--stage", "--link-key", "--link-peers"}, takes = {"--layers", "--stage-cuts", "--up-wait"};
  const auto add = [](Words& to, const Words& more) { to.insert(to.end(), more.begin(), more.end()); };
  if (stage == "1") add(needs, {"--listen", "--peer", "--next-link-peers"});
  if (stage == "2") add(needs, {"--listen"});
  if (stage != "0") add(takes, {"--record"});
  if (stage == "0") {
    add(needs, {"--peer"}), add(takes, {"--out"});
    if (o.count("--prompts") && o.count("--tokens")) throw Usage("stage 0 of the chain takes no --tokens beside --prompts");
    if (o.count("--prompts")) add(needs, {"--tokenizer"}), add(takes, {"--prompts", "--efforts", "--max-new"});
    else if (o.count("--tokens")) add(needs, {"--tokens", "--max-new"});
    else throw Usage("stage 0 of the chain needs --tokens or --prompts");
  }
  for (const auto& n : needs)
    if (!o.count(n)) throw Usage("stage " + stage + " of the chain needs " + n);
  add(takes, needs);
  for (const auto& [flag, value] : o)
    if (std::find(takes.begin(), takes.end(), flag) == takes.end())
      throw Usage("stage " + stage + " of the chain takes no " + flag);
  return o;
}

// The split is fixed, and a setup that names another one would run other layers than it says.
void check_split(const Options& o, int stage) {
  const int first = stage * kLayersPerStage;
  const std::string layers = std::to_string(first) + "-" + std::to_string(first + kLayersPerStage - 1);
  std::string cuts;
  for (int s = 1; s < kStages; ++s) cuts += (s > 1 ? "," : "") + std::to_string(s * kLayersPerStage);
  if (o.count("--layers") && o.at("--layers") != layers)
    throw Usage("stage " + std::to_string(stage) + " of the chain holds layers " + layers + ", not --layers " + o.at("--layers"));
  if (o.count("--stage-cuts") && o.at("--stage-cuts") != cuts)
    throw Usage("the chain is cut at " + cuts + ", not --stage-cuts " + o.at("--stage-cuts"));
}

uint32_t whole(const Options& o, const std::string& flag, uint32_t otherwise) {
  if (!o.count(flag)) return otherwise;
  const std::string& s = o.at(flag);
  if (s.size() > 9 || s.find_first_not_of("0123456789") != std::string::npos || std::stoul(s) == 0)
    throw Usage(flag + " takes a whole number above 0, not " + s);
  return uint32_t(std::stoul(s));
}

void address(const Options& o, const std::string& flag, link::LinkConfig* c) {
  const std::string& s = o.at(flag);
  const std::string port = s.substr(s.rfind(':') + 1);  // the whole of it without a colon
  if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos || std::stoul(port) > 65535)
    throw Usage(flag + " takes an address with a port, not " + s);
  c->host = s.substr(0, s.size() - std::min(s.size(), port.size() + 1));
  c->port = uint16_t(std::stoul(port));
  if (flag == "--peer" && (c->host.empty() || c->port == 0)) throw Usage("--peer takes HOST:PORT, not " + s);
}

// The model all three hold, from the two files that are whole on every Mac: each stage's folder has its own shards only.
nlohmann::ordered_json model_identity(const std::string& dir) {
  return {{"config", file_sha256(std::filesystem::path(dir) / "config.json")},
          {"index", file_sha256(std::filesystem::path(dir) / "model.safetensors.index.json")}};
}

// What stage 0 is to answer and where the answers go.
struct Plan {
  std::vector<PairJob> jobs;
  nlohmann::ordered_json run;  // what decides the tokens: answers of another run are not continued
  ResumedAnswers kept;
};

Plan plan_for(const Options& o, const nlohmann::ordered_json& model_id, const std::string& build, std::vector<PairJob> jobs) {
  Plan p;
  p.jobs = std::move(jobs);
  check_renders(p.jobs);
  p.run = {{"build", build}, {"model", model_id}, {"stages", kStages}, {"chunk", kMaxStageChunk}, {"stop", stop_set(o.at("--ckpt"))}};
  if (o.count("--out")) p.kept = resume_answers(o.at("--out"), p.run, p.jobs);
  return p;
}

int run(const Options& o, const StageMemoryPolicy& memory, const OpenStageRunner& open,
        const OpenPrompts& prompts, StageOutput& output) {
  const int stage = o.at("--stage")[0] - '0';
  check_split(o, stage);
  const std::string dir = o.at("--ckpt");
  link::LinkConfig up, down;
  if (stage > 0) address(o, "--listen", &up);
  if (stage < kStages - 1) address(o, "--peer", &down);
  const link::Ms wait{uint64_t{whole(o, "--up-wait", 900)} * 1000};
  const uint32_t max_new = whole(o, "--max-new", 0);
  std::vector<PairJob> jobs;
  if (o.count("--tokens")) jobs = token_jobs(o.at("--tokens"), max_new);
  const std::string efforts = o.count("--efforts") ? o.at("--efforts") : "low,high";
  if (efforts != "low" && efforts != "high" && efforts != "low,high") throw Usage("--efforts takes low, high or low,high, not " + efforts);
  require_chain(memory);

  // The model's identity, the questions and the keys first: a wrong one costs no load.
  const auto model_id = model_identity(dir);
  const std::string build = file_sha256(image_path());
  if (o.count("--prompts")) {
    jobs = prompt_jobs(o.at("--prompts"), split(efforts, ','), {}, max_new, prompts(o.at("--tokenizer")));
    if (jobs.empty()) throw std::runtime_error("there is no prompt in " + o.at("--prompts"));
  }
  const Plan plan = stage == 0 ? plan_for(o, model_id, build, std::move(jobs)) : Plan{};
  up.listen = true;
  up.key = down.key = link::load_own_key(o.at("--link-key"));
  if (stage > 0) up.pinned = link::load_pinned_keys(o.at("--link-peers"));
  if (stage < kStages - 1) down.pinned = link::load_pinned_keys(o.at(stage == 0 ? "--link-peers" : "--next-link-peers"));

  // It listens before the load, so its neighbors can ask it meanwhile and a taken port costs no load. The previous stage
  // is let in only when this one and those after it can serve.
  std::atomic<bool> ready{false};
  std::unique_ptr<link::Link> previous;
  if (stage > 0) {
    up.me.stage = uint32_t(stage), up.me.stages = kStages;
    if (o.count("--record")) up.advisor_record = o.at("--record");
    up.advisor_ready = [&ready] { return ready.load(); };
    up.advisor_peers = down.pinned;
    previous = std::make_unique<link::Link>(up);
  }
  // Stage 1 dials the next one before its load too, which takes minutes: stage 2 ends when it never comes. Stage 0
  // dials after its load, because its connection ends an answer that another stage 0 waits for.
  down.me = {"ragon-mac-stage " + build.substr(0, 16),
             "mac chain " + model_id.dump() + " chunk " + std::to_string(kMaxStageChunk),
             row_bytes(read_stage_files(dir, stage), stage), uint32_t(stage), kStages};
  std::unique_ptr<link::Link> next;
  if (stage == 1) next = std::make_unique<link::Link>(down);
  const auto runner = open({[&output](const std::string& line) { output.note(line); }});
  const auto start = std::chrono::steady_clock::now();
  MacStage loaded(dir, stage, memory, runner->device(), [&] { return runner->buffers(); });
  const ModelConfig config = read_model_config(dir);
  MacStageModel model(loaded, runner->layers(loaded, config), config);
  const int first = stage * kLayersPerStage;
  std::ostringstream loading;
  loading << "stage " << stage << ": layers " << first << "-" << first + kLayersPerStage - 1 << " of " << kLayers
          << (model.has_embed() ? ", embedding and n-gram table" : "") << (model.has_head() ? ", head" : "") << " loaded in "
          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s, a row is "
          << model.row_bytes() << " bytes";
  output.note(loading.str());

  check_row_bytes(model.row_bytes(), down.me.row_bytes);
  if (previous) previous->identify(down.me);
  if (stage < kStages - 1) {
    if (!next) next = std::make_unique<link::Link>(down);
    if (!next->wait_up(wait)) {
      output.note("stage " + std::to_string(stage) + ": stage " + std::to_string(stage + 1) + " is not there: " +
                  next->stats().last_failure);
      return kFailedExit;
    }
  }
  const Say say = [&output](std::string_view line) { output.note(line); };
  if (stage > 0) {
    StageServer server(model, *previous, kMaxStageSessions, nullptr, next.get(), say);
    ready = true;
    output.note("stage " + std::to_string(stage) + " listening on port " + std::to_string(previous->port()));
    return server.run(stage > 1 ? std::optional<link::Ms>(wait) : std::nullopt) ? 0 : kFailedExit;
  }

  std::FILE* const file = plan.kept.file.get();
  Driver driver(model, next.get(), nullptr, say);
  GenerateConfig g;
  g.stop = plan.run.at("stop").get<std::vector<uint32_t>>();
  g.confirm_admission = true;
  const bool stream = StageOutput::ids_asked(file != nullptr);
  if (stream) g.on_token = [&](uint32_t id) { output.token(id); };
  bool failed = false;
  OutageWait outage(*next, wait);
  for (const PairJob& job : plan.jobs) {
    if (already_answered(plan.kept.done, job)) continue;
    if (outage.gave_up()) output.note("stage 0: stage 1 is still away: " + next->stats().last_failure);
    g.max_new = job.max_new;
    const Answer a = driver.generate(job.tokens, g);
    const bool bad = a.end == Answer::End::kFailed;
    const std::string line = answer_line(job, plan.run, a).dump();
    if (bad) {
      output.note(line);
    } else if (!file) {
      if (!output.answer(line)) break;
    } else if (std::fprintf(file, "%s\n", line.c_str()) < 0 || std::fflush(file) != 0) {
      throw std::runtime_error("cannot write to " + o.at("--out"));
    }
    failed |= bad;
    if (bad && stream) break;
  }
  return failed ? kFailedExit : 0;
}

int run_or_say(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
               const OpenStageRunner& open, const OpenPrompts& prompts, StageOutput& output) {
  const auto say = [&](const std::string& what, int code) { return output.note("ragon-mac-stage: " + what), code; };
  try {
    return run(parse(args), memory, open, prompts, output);
  } catch (const Usage& e) {
    return say(e.what(), kUsageExit);
  } catch (const RunMismatch& e) {
    return say(std::string("refused: ") + e.what(), kOtherRunExit);
  } catch (const metal::DeviceFailure& e) {
    output.note(e.line);
    return e.code;
  } catch (const StageRefused& e) {
    return say(std::string("refused: ") + e.what(), kLowMemoryExit);
  } catch (const std::exception& e) {
    return say(e.what(), 1);
  }
}

}  // namespace

bool joins_chain(const std::vector<std::string>& args) {
  return std::any_of(args.begin(), args.end(), [](const std::string& a) { return a == "--listen" || a == "--peer"; });
}

int chain_command(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
                  const OpenStageRunner& open, const OpenPrompts& prompts, std::ostream& out,
                  std::ostream& err) {
  StageOutput output("ragon-mac-stage", out, err);
  // By the time end() waits for a reader, the stage and its links are gone.
  return output.end(run_or_say(args, memory, open, prompts, output));
}

}  // namespace ragon::advisor::mac
