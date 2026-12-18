// Which Metal kernels this GPU gets, from the register layouts measured at start (device.mm probe_layouts and
// probe_tc), never from the chip's name: Model::load asks gpu_plan once. Host-only, tested in tests/metal_plan_tests.cpp.
#pragma once

#include <string>

namespace ragon::metal {

struct GpuPlan {
  const char* refuse = nullptr;  // why the engine cannot run on this GPU; nullptr when it can
  int flash_lay = 0;             // the attn_flash2 variant: 0 the Apple 9/10 layout, 1 the M1/M2 pair layout
  // Verify rows and the drafter's sparse head on the matrix-unit GEMV (gemv_tc, 16 rows a pass): the fast path.
  // Without it both run on gemv8, the simdgroup 8x8 GEMV (8 rows a pass): the fallback.
  bool matrix_gemv = false;
};

// The path's name as the server reports it (/model_info "gpu_path", the ragon:gpu_fallback gauge), so a client labels
// a slower Mac from what runs, not from its chip name: the fallback writes 40 against 25 tok/s only without the tree.
inline const char* gpu_path_name(const GpuPlan& p) { return p.refuse ? "refused" : p.matrix_gemv ? "fast" : "fallback"; }

// lay: probe_layouts' attention layout (0, 1 or -1 for neither); g8: the simdgroup 8x8 map gemv8 assumes holds;
// tc: the matrix-input map gemv_tc assumes holds (probe_tc). gemv_tc takes both maps as given, and was proven only
// where both hold (M5 Max, M5 Pro); on the M2 Ultra's pair layout it is off by 145 on outputs of 86, so the pair
// layout always gets the fallback.
inline GpuPlan gpu_plan(int lay, bool g8, bool tc) {
  constexpr const char* kSupported =
      ": not supported by Ragon's Metal engine, which runs on Apple GPUs with the Apple 9/10 tile layout (fast path) "
      "or the M1/M2 pair layout (slower fallback)";
  GpuPlan p;
  if (lay < 0) {
    static const std::string why = std::string("this GPU's matrix tile layout is neither one the attention kernels are "
                                               "written for") + kSupported;
    p.refuse = why.c_str();
    return p;
  }
  if (!g8) {
    static const std::string why = std::string("this GPU's simdgroup 8x8 element layout is not the one gemv8 assumes") +
                                   kSupported;
    p.refuse = why.c_str();
    return p;
  }
  p.flash_lay = lay;
  p.matrix_gemv = lay == 0 && tc;
  return p;
}

}  // namespace ragon::metal
