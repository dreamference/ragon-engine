# Third-party notices

## Splash

- Project: Splash, github.com/incoai/splash
- Upstream commit: 63603d4664ba5d77f448324db714bd9642095a08 (release 1.7.4)
- Licence: Apache License 2.0, full text in `third_party/splash/LICENSE`. Splash ships no NOTICE file and its
  source files carry no per-file copyright line.
- What is adapted here, and where:
  - The 64-row plane-tile weight layout of Splash's projection tiles (`runtime/metal/abi/QuantFormat.h`):
    `src/backend/metal/kernels.metal`, section "Plane tiles" (`tp_fp4`, `tp_fp4_scale`, `tp_fp8`,
    `tp_pack_fp4`, `tp_pack_fp8`, the `P` parameter of `gemv_tc` and its `gemv_tpc_*` / `gemv_tpmc32_*`
    instances), packed and read by `Model::to_tp` and `Model::gemv` in `src/backend/metal/model.mm`. Changed: our
    own addressing for NVFP4 codes, their E4M3 scales and FP8 values; the kernels are ours. Each changed file says so at the adapted section.
- Only Splash's own Apache-2.0 files are used. The files Splash's THIRD_PARTY_NOTICES declares derived from
  ggml (`runtime/metal/abi/QuantTables.h`, `runtime/metal/kernels/common/quant_formats.h` and the GGUF kernels
  built on them) are not used.
