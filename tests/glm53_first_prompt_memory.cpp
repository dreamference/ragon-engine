// The stage preallocates its weights, scratch and sessions. Its first prompt may load kernels.
#include <unistd.h>

#include <array>
#include <cstdio>
#include <stdexcept>

#include "advisor/glm53_stage.hpp"

namespace {
int process_mib() {
  FILE* smi = popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits", "r");
  if (!smi) throw std::runtime_error("cannot start nvidia-smi");
  char line[256];
  int used = -1;
  while (fgets(line, sizeof(line), smi)) {
    int pid, mib;
    if (std::sscanf(line, "%d, %d", &pid, &mib) == 2 && pid == getpid()) used = mib;
  }
  if (pclose(smi) != 0 || used < 0) throw std::runtime_error("cannot read this stage's GPU memory");
  return used;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  constexpr int rows = 64;
  using Stage = ragon::advisor::Glm53StageModel;
  constexpr auto format = ragon::Glm53WeightFormat::kBf16;
  const size_t device = Stage::plan_bytes(argv[1], 0, 0, rows, rows, 1, format);
  const size_t planned_mib = (device + Stage::runtime_bytes(device)) >> 20;
  Stage stage(argv[1], 0, 0, rows, rows, format);
  stage.open(1);
  stage.settle();
  const int loaded = process_mib();
  std::array<uint32_t, rows> prompt{};
  stage.run_tokens(1, prompt.data(), rows);
  stage.picks(1);
  stage.settle();
  const int used = process_mib();
  // Of the 900 MiB increase allowed per stage, scratch uses 749 MiB.
  constexpr int max_extra_mib = 150;
  std::printf("first prompt: %d -> %d MiB, extra %d MiB, limit %d MiB\n", loaded, used, used - loaded, max_extra_mib);
  std::printf("stage after prompt: %d MiB, plan %zu MiB\n", used, planned_mib);
  return size_t(used) <= planned_mib + max_extra_mib && used - loaded <= max_extra_mib ? 0 : 1;
}
