// The programs around tests/tools/mac_stage_chain_cli.py, which joins three stage processes (mac_stage_chain.hpp):
//   --make DIR FIXTURES IDS[;IDS...]     writes the small checkpoint with the rows these prompts look up
//   --in-turn DIR IDS[;IDS...] N         answers them with the three stages called in turn in this one process
//   --in-turn-metal DIR IDS[;IDS...] N   the same on a Mac's GPU
//   anything else                        is a stage of the chain, its layers on the CPU and its memory a constant
#include <cstdlib>
#include <iostream>

#include "advisor/mac_stage_chain.hpp"
#include "advisor/pair_run.hpp"
#include "load_gate.hpp"
#include "mac_stage_tiny.hpp"
#include "tokenizer/chat_prompt.hpp"

using namespace mac_stage_tiny;
using namespace ragon::advisor;

namespace {

StageMemoryPolicy memory(const char* chain) {
  return darwin_stage_memory(chain, [] { return 64000L; });
}

using Open = std::function<std::unique_ptr<mac::StageRunner>()>;

struct Whole {
  std::unique_ptr<mac::StageRunner> runner;
  mac::MacStage stage;
  mac::MacStageModel model;
  Whole(const std::string& dir, int s, const Open& open)
      : runner(open()), stage(dir, s, memory("1"), runner->device(), [&] { return runner->buffers(); }),
        model(stage, runner->layers(stage, mac::read_model_config(dir)), mac::read_model_config(dir)) {}
};

int answer(const std::string& dir, const std::string& prompts, uint32_t n, const Open& open) {
  Whole a(dir, 0, open), b(dir, 1, open), c(dir, 2, open);
  const auto stop = stop_set(dir);
  for (const PairJob& j : token_jobs(prompts, n)) {
    Answer r;
    r.picks = in_turn(a.model, b.model, c.model, j.tokens, n, stop.at(0));
    for (const Pick& p : r.picks) r.tokens.push_back(p.token);
    r.end = r.tokens.back() == stop.at(0) ? Answer::End::kStop : Answer::End::kMaxNew;
    std::cout << answer_line(j, {}, r).dump() << std::endl;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  const bool pause_load = !args.empty() && args.front() == "--pause-at-load";
  if (pause_load) args.erase(args.begin());
  const std::string what = args.empty() ? "" : args[0];
  Counts counts;
  try {
    if (what == "--make" && args.size() == 4) {
      write(args[1], args[2]);
      for (const PairJob& j : token_jobs(args[3], 1)) write_rows(args[1], j.tokens);
      return 0;
    }
    if (what == "--in-turn" && args.size() == 4) {
      const std::filesystem::path dir = args[1];
      return answer(args[1], args[2], uint32_t(std::stoul(args[3])), [&] { return std::make_unique<Runner>(dir, counts); });
    }
#ifdef __APPLE__
    if (what == "--in-turn-metal" && args.size() == 4) return answer(args[1], args[2], uint32_t(std::stoul(args[3])), [] { return mac::metal_runner(); });
#endif
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  std::filesystem::path dir;
  for (size_t i = 0; i + 1 < args.size(); ++i)
    if (args[i] == "--ckpt") dir = args[i + 1];
  return mac::chain_command(args, memory(std::getenv("RAGON_ADVISOR_MAC_CHAIN")),
                            [&](const auto& messages) {
                              load_gate();
                              if (pause_load) {
                                std::cerr << "fixture entered loader" << std::endl;
                                std::string release;
                                std::getline(std::cin, release);
                                throw std::runtime_error("fixture ended before opening weights");
                              }
                              if (const char* failure = std::getenv("FIXTURE_RUN_FAILURE")) {
                                counts.fail_in = 3;
                                if (std::string(failure) == "device") counts.device_failure = messages;
                              }
                              return std::make_unique<Runner>(dir, counts);
                            },
                            [](const std::string& f) { return ragon::chat_prompts(f, ragon::ChatFormat::ChatML); }, std::cout,
                            std::cerr);
}
