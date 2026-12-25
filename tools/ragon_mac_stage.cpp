// ragon-mac-stage: one stage of the three-Mac advisor chain on this Mac. Alone it loads and runs its first projection
// (src/advisor/mac_stage_run.hpp has the arguments, the output and the exit codes); with --listen or --peer it is joined
// to its neighbors (mac_stage_chain.hpp), in a build that has the encrypted link. Off unless
// RAGON_ADVISOR_MAC_CHAIN=1: then nothing of the checkpoint or the GPU is opened, and it exits with 75.
#include <iostream>
#include <string>
#include <vector>

#include "advisor/mac_stage_run.hpp"
#ifdef RAGON_STAGE_LINK
#include "advisor/mac_stage_chain.hpp"
#include "tokenizer/chat_prompt.hpp"
#endif

int main(int argc, char** argv) {
  using namespace ragon::advisor;
  const std::vector<std::string> args(argv + 1, argv + argc);
#ifdef RAGON_STAGE_LINK
  // Qwen3.8-Flash-Next's chat template is Qwen3.8's ChatML.
  const auto prompts = [](const std::string& tokenizer) { return ragon::chat_prompts(tokenizer, ragon::ChatFormat::ChatML); };
  if (mac::joins_chain(args))
    return mac::chain_command(args, stage_memory_policy(), mac::metal_runner, prompts, std::cout, std::cerr);
#endif
  return mac::stage_command(args, stage_memory_policy(), mac::metal_runner, std::cout, std::cerr);
}
