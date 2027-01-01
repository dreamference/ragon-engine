// Run the head once to leave a known token's logits on the device. A refused launch leaves them untouched,
// while copying that valid allocation to the host still succeeds.
#include <cstdio>
#include <cstring>

#include "advisor/stage_model.hpp"
#include "backend/error.hpp"

namespace ragon::gpu {
using bf16 = uint16_t;
enum CopyKind { kD2H };

Error memcpy_sync(void* dst, const void* src, size_t n, CopyKind) {
  std::memcpy(dst, src, n);
  return kSuccess;
}
}  // namespace ragon::gpu

namespace ragon::advisor::fixture {
int picks_made = 0;
Pick pick_of(const float* logits, size_t count) {
  ++picks_made;
  return advisor::pick_of(logits, count);
}

struct Head {
  gpu::Error launch = gpu::kSuccess;
  void head(const gpu::bf16*, int, float* out, void*) {
    if (launch != gpu::kSuccess) {
      gpu::failed(launch);
      return;
    }
    out[0] = 0;
    out[1] = 4;
  }
};

struct Glm53StageModel {
  std::vector<Pick> picks(uint32_t n);
  bool head_ = true;
  int draft_ = 0, vocab_ = 2;
  uint32_t last_n_ = 1, row_bytes_ = 2;
  gpu::bf16 streams_[1]{};
  float logits_[2]{};
  std::vector<float> host_logits_ = {0, 0};
  Head model;
  Head* m_ = &model;
};

#include "glm53_picks.hpp"
}  // namespace ragon::advisor::fixture

int main(int argc, char** argv) {
  using namespace ragon;
  using namespace advisor::fixture;
  Glm53StageModel stage;
  const auto good = stage.picks(1);
  if (good.size() != 1 || good[0].token != 1 || picks_made != 1) {
    std::fputs("a successful head must return token 1\n", stderr);
    return 1;
  }
  if (argc != 2) return 2;
  if (std::string_view(argv[1]) == "clean") return 0;
  if (std::string_view(argv[1]) != "refused") return 2;

  stage.model.launch = gpu::kOutOfMemory;
  try {
    const auto picks = stage.picks(1);
    std::fprintf(stderr, "refused head returned %zu pick(s) instead of the device error", picks.size());
    if (!picks.empty()) std::fprintf(stderr, " (first token %u)", picks.front().token);
    std::fputc('\n', stderr);
  } catch (const gpu::MemoryError& e) {
    if (picks_made != 1) {
      std::fputs("a token was picked from stale logits before the device error\n", stderr);
      return 1;
    }
    if (std::string_view(e.what()).find("out of memory") != std::string_view::npos) return 0;
    std::fprintf(stderr, "missing device error in: %s\n", e.what());
  }
  return 1;
}
