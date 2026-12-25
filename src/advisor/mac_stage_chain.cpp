#include "advisor/mac_stage_chain.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>

#include "advisor/pair.hpp"
#include "advisor/pair_run.hpp"
#include "link/link.hpp"
#include "link/secure.hpp"

namespace ragon::advisor::mac {
namespace {

using Options = std::map<std::string, std::string>;

constexpr int kUsageExit = 64;
constexpr int kFailedExit = 3;

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Every stage takes the options of its place in the chain and no other: one that is ignored would hide a wrong setup.
Options parse(const std::vector<std::string>& args) {
  Options o;
  for (size_t i = 0; i < args.size(); i += 2) {
    if (i + 1 == args.size()) throw Usage(args[i] + " needs a value");
    if (args[i + 1].empty()) throw Usage(args[i] + " is empty");
    if (!o.emplace(args[i], args[i + 1]).second) throw Usage(args[i] + " is there twice");
  }
  static const std::vector<std::string> kPlace[kStages] = {
      {"--peer", "--tokens", "--max-new"}, {"--listen", "--peer", "--next-link-peers"}, {"--listen"}};
  const std::string stage = o.count("--stage") ? o.at("--stage") : "";
  if (stage != "0" && stage != "1" && stage != "2") throw Usage("--stage is 0, 1 or 2");
  std::vector<std::string> needs = {"--ckpt", "--stage", "--link-key", "--link-peers"};
  const auto& place = kPlace[stage[0] - '0'];
  needs.insert(needs.end(), place.begin(), place.end());
  for (const auto& n : needs)
    if (!o.count(n)) throw Usage("stage " + stage + " of the chain needs " + n);
  for (const auto& [flag, value] : o)
    if (flag != "--up-wait" && std::find(needs.begin(), needs.end(), flag) == needs.end())
      throw Usage("stage " + stage + " of the chain takes no " + flag);
  return o;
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
  host_port(s, &c->host, &c->port);
  if (flag == "--peer" && (c->host.empty() || c->port == 0)) throw Usage("--peer takes HOST:PORT, not " + s);
}

// The model all three hold, from the two files that are whole on every Mac: each stage's folder has its own shards only.
nlohmann::ordered_json model_identity(const std::string& dir) {
  return {{"config", file_sha256(std::filesystem::path(dir) / "config.json")},
          {"index", file_sha256(std::filesystem::path(dir) / "model.safetensors.index.json")}};
}

int run(const Options& o, const StageMemoryPolicy& memory, const std::function<std::unique_ptr<StageRunner>()>& open,
        std::ostream& out, std::ostream& err) {
  const int stage = o.at("--stage")[0] - '0';
  const std::string dir = o.at("--ckpt");
  link::LinkConfig up, down;
  if (stage > 0) address(o, "--listen", &up);
  if (stage < kStages - 1) address(o, "--peer", &down);
  const link::Ms wait{uint64_t{whole(o, "--up-wait", 900)} * 1000};
  std::vector<PairJob> jobs;
  if (stage == 0) {
    if (o.at("--tokens").find_first_not_of("0123456789,;") != std::string::npos) throw Usage("--tokens takes IDS[;IDS...], the ids with commas between");
    jobs = token_jobs(o.at("--tokens"), whole(o, "--max-new", 0));
    if (jobs.empty()) throw Usage("--tokens names no prompt");
  }
  require_chain(memory);

  // The keys and the model's identity first: a wrong one costs no load.
  const auto model_id = model_identity(dir);
  const std::string build = file_sha256(image_path());
  up.listen = true;
  up.key = down.key = link::load_own_key(o.at("--link-key"));
  if (stage > 0) up.pinned = link::load_pinned_keys(o.at("--link-peers"));
  if (stage < kStages - 1) down.pinned = link::load_pinned_keys(o.at(stage == 0 ? "--link-peers" : "--next-link-peers"));

  const auto runner = open();
  const auto start = std::chrono::steady_clock::now();
  MacStage loaded(dir, stage, memory, runner->device(), [&] { return runner->buffers(); });
  const ModelConfig config = read_model_config(dir);
  MacStageModel model(loaded, runner->layers(loaded, config), config);
  const int first = stage * kLayersPerStage;
  err << "stage " << stage << ": layers " << first << "-" << first + kLayersPerStage - 1 << " of " << kLayers
      << (model.has_embed() ? ", embedding and n-gram table" : "") << (model.has_head() ? ", head" : "") << " loaded in "
      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s, a row is "
      << model.row_bytes() << " bytes" << std::endl;

  for (link::LinkConfig* c : {&up, &down}) {
    c->me.build = "ragon-mac-stage " + build.substr(0, 16);
    c->me.manifest = "mac chain " + model_id.dump() + " chunk " + std::to_string(model.max_rows());
    c->me.row_bytes = model.row_bytes();
    c->me.stage = uint32_t(stage), c->me.stages = kStages;
  }
  std::unique_ptr<link::Link> next;
  if (stage < kStages - 1) {
    next = std::make_unique<link::Link>(down);
    if (!next->wait_up(wait)) {
      err << "stage " << stage << ": stage " << stage + 1 << " is not there: " << next->stats().last_failure << std::endl;
      return kFailedExit;
    }
  }
  if (stage > 0) {
    link::Link previous(up);
    StageServer server(model, previous, kMaxStageSessions, nullptr, next.get());
    err << "stage " << stage << " listening on port " << previous.port() << std::endl;
    server.run();
    return 0;
  }

  const nlohmann::ordered_json identity{{"build", build}, {"model", model_id}, {"stages", kStages}, {"chunk", model.max_rows()}};
  Driver driver(model, next.get());
  GenerateConfig g;
  g.stop = stop_set(dir);
  g.confirm_admission = true;
  bool failed = false;
  for (const PairJob& job : jobs) {
    if (!next->wait_up(wait)) err << "stage 0: stage 1 is still away: " << next->stats().last_failure << std::endl;
    g.max_new = job.max_new;
    const Answer a = driver.generate(job.tokens, g);
    const bool bad = a.end == Answer::End::kFailed;
    (bad ? err : out) << answer_line(job, identity, a).dump() << std::endl;
    failed |= bad;
  }
  return failed ? kFailedExit : 0;
}

}  // namespace

bool joins_chain(const std::vector<std::string>& args) {
  return std::any_of(args.begin(), args.end(), [](const std::string& a) { return a == "--listen" || a == "--peer"; });
}

int chain_command(const std::vector<std::string>& args, const StageMemoryPolicy& memory,
                  const std::function<std::unique_ptr<StageRunner>()>& open, std::ostream& out, std::ostream& err) {
  try {
    return run(parse(args), memory, open, out, err);
  } catch (const Usage& e) {
    err << "ragon-mac-stage: " << e.what() << std::endl;
    return kUsageExit;
  } catch (const StageRefused& e) {
    err << "ragon-mac-stage: refused: " << e.what() << std::endl;
    return kLowMemoryExit;
  } catch (const std::exception& e) {
    err << "ragon-mac-stage: " << e.what() << std::endl;
    return 1;
  }
}

}  // namespace ragon::advisor::mac
