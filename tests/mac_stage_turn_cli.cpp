// ragon-mac-stage-turn DIR STAGE PROMPTS [ROWS_IN] [ROWS_OUT]: one stage of the checkpoint in DIR on this Mac's GPU, for the
// first token of every prompt, with the memory guard of ragon-mac-stage. PROMPTS: a file with a line `ID,ID,...` a prompt.
// Stages 0, 1 and 2 run one after the other on one Mac are the chain without its split over Macs and without its link:
// the last one prints {"n_prompt","id","gap","digest"} a prompt, which the chain's answers must equal digest for digest.
//   ragon-mac-stage-turn DIR 0 PROMPTS A   ragon-mac-stage-turn DIR 1 PROMPTS A B   ragon-mac-stage-turn DIR 2 PROMPTS B
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#include "mac_stage_tiny.hpp"

int main(int argc, char** argv) {
  using namespace mac_stage_tiny;
  try {
    const int s = argc > 2 ? std::stoi(argv[2]) : -1;
    if (s < 0 || s > 2 || argc != (s == 1 ? 6 : 5)) throw std::runtime_error("usage: ragon-mac-stage-turn DIR STAGE PROMPTS [ROWS_IN] [ROWS_OUT]");
    std::vector<std::vector<uint32_t>> prompts;
    std::ifstream lines(argv[3]);
    for (std::string line; std::getline(lines, line);) {
      std::stringstream ids(line);
      prompts.emplace_back();
      for (std::string id; std::getline(ids, id, ',');) prompts.back().push_back(uint32_t(std::stoul(id)));
    }
    if (prompts.empty()) throw std::runtime_error("no prompts");
    std::ifstream in;
    std::ofstream out;
    if (s > 0) in.open(argv[4], std::ios::binary);
    if (s < 2) out.open(argv[s + 4], std::ios::binary);
    if ((s > 0 && !in) || (s < 2 && !out)) throw std::runtime_error("cannot open the rows");
    const auto config = mac::read_model_config(argv[1]);
    const auto runner = mac::metal_runner();
    mac::MacStage stage(argv[1], s, ragon::advisor::stage_memory_policy(), runner->device(), [&] { return runner->buffers(); });
    mac::MacStageModel model(stage, runner->layers(stage, config), config);
    const auto picks = one_in_turn(model, prompts, s > 0 ? &in : nullptr, s < 2 ? &out : nullptr);
    for (size_t i = 0; i < picks.size(); ++i) {
      char digest[17];
      std::snprintf(digest, sizeof digest, "%016llx", static_cast<unsigned long long>(picks[i].digest));
      std::cout << nlohmann::ordered_json{{"n_prompt", prompts[i].size()}, {"id", picks[i].token}, {"gap", picks[i].gap}, {"digest", digest}}.dump() << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "ragon-mac-stage-turn: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
