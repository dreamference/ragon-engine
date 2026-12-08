# Third-party notices

## Splash

- Project: Splash, github.com/incoai/splash
- Upstream commit: 63603d4664ba5d77f448324db714bd9642095a08 (release 1.7.4)
- Licence: Apache License 2.0, full text in `third_party/splash/LICENSE`. Splash ships no NOTICE file and its
  source files carry no per-file copyright line.
- What is adapted here, and where:
  - The Neural Engine hand-off on one shared event (`runtime/ane/Program.mm`: the request with shared signal and
    wait events, its completion handler and the method signature check; `runtime/ane/Handoff.mm`: the retire rule
    with its 2 s bound): `src/backend/metal/ane_ffn.hpp` and `src/backend/metal/ane_ffn.mm`, used by the
    layer-major prefill in `src/backend/metal/model.mm` (`ane_send`, `ane_recv`, `ane_join`). Changed: one class over
    our per-layer programs with constant int8 weights (no weight surfaces, no multi-function program, no cache
    directory), message casts instead of declared protocols; the overlap order (a job joined after the next part's mixer) is
    ours. Splash's `runtime/metal/kernels/prefill/ane_ffn.metal` is not used: the GPU kernels around the hand-off are ours.
  - The half-chunk split of Splash's prefill (a chunk's feed-forward on the Neural Engine in two halves, so one
    half's slice runs beside the GPU's work on the other): programs of half a chunk in `Model::ane_setup`, parts in
    `Model::ane_parts` (`src/backend/metal/model.mm`). Changed: our parts rule (a part takes the split from two thirds of
    a program's rows) and our calibrated share; the GPU's work beside a half is the next part's mixer.
- Only Splash's own Apache-2.0 files are used. The files Splash's THIRD_PARTY_NOTICES declares derived from
  ggml (`runtime/metal/abi/QuantTables.h`, `runtime/metal/kernels/common/quant_formats.h` and the GGUF kernels
  built on them) are not used.
