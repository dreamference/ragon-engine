// ragon-mac-stage: loads one stage of the three-Mac advisor chain on this Mac and runs its first projection
// (src/advisor/mac_stage_run.hpp has the arguments, the output and the exit codes). Off unless
// RAGON_ADVISOR_MAC_CHAIN=1: then nothing of the checkpoint or the GPU is opened, and it exits with 75.
#include <iostream>
#include <string>
#include <vector>

#include "advisor/mac_stage_run.hpp"

int main(int argc, char** argv) {
  using namespace ragon::advisor;
  return mac::stage_command(std::vector<std::string>(argv + 1, argv + argc), stage_memory_policy(), mac::metal_runner,
                            std::cout, std::cerr);
}
