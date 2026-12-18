# GLM-5.3-Flash advisor engine, sequential two-box mode: design

Status: design for milestone 1 (correct text from two boxes; speed afterwards). Branch `eng/advisor-seq`.
Scope: the network pair kind with the 45 target layers split 24 / 21 over two 128 GB GB10 boxes, one box after
the other for every token (pipeline depth 1, no overlap). MTP drafting, the sparse top-k selector past 2,051
tokens, FP8 projections, TP and the Metal/HIP backends are later steps and are named below only where milestone 1
must leave room for them.

All shapes below are read from the checkpoint `nvidia/GLM-5.3-Flash-NVFP4` (config.json and the 33 shard
headers: 147,661 tensors, 204.42 GB) and the math from the public model code (`glm5_next` in transformers);
`tests/glm53/PROVENANCE.md` records the exact files and their hashes.

## 1. The model in one page

Residual: 4 hyper-connection streams, `[M, 4, 4096]` BF16 between layers (the embedding is copied into all four).
Every layer has two sub-blocks (mixer, then MLP); each sub-block is wrapped by one hyper-connection (mHC):

```
x: [4, D] streams            fn [24, 4D] BF16, base [24] F32, scale [3] F32
f   = rmsnorm_unweighted(flatten(x) in F32, eps 1e-5) @ fn^T          -> 24 values
pre = sigmoid(f[0:4]*s0 + b[0:4]) + 1e-6
post= 2*sigmoid(f[4:8]*s1 + b[4:8])
C   = softmax_row(f[8:24].view(4,4)*s2 + b[8:24]) + 1e-6
C   = C / colsum(C); 19 x { C = C / rowsum(C); C = C / colsum(C) }   (each sum + 1e-6)
h   = bf16(sum_n pre[n] * x[n])            -> RMSNorm(weight) -> block -> y [D] BF16
x'[n] = bf16(post[n]) * y + sum_m bf16(C[m][n]) * x[m]               (BF16 arithmetic)
```

After layer 44: mean of the 4 streams, RMSNorm (`norm`), `lm_head` (BF16 [154880, 4096], untied).
No layer uses rotary embeddings (`qk_rope_head_dim = 0`, the indexer has none either): position enters only
through the KDA recurrence and its causal convolution.

| Layer kind | Layers | Mixer | MLP |
|---|---|---|---|
| dense KDA | 0, 1, 2 | KDA | clamped SwiGLU, NVFP4, 12,288 |
| MoE KDA | 4-6, 8-10, ... (31 layers) | KDA | 288 routed (NVFP4) + 1 shared (BF16) |
| MoE DSA | 3, 7, 11, ..., 43 (11 layers) | NoPE MLA + indexer | same MoE |
| MTP | 45 (draft only) | NoPE MLA + indexer | 288 routed (BF16 in the checkpoint) + 1 shared |

### 1.1 KDA (Kimi delta attention), 34 layers
Per token `x` (the collapsed, normed `[4096]`): `q,k,v = x @ {q,k,v}_proj^T` (BF16 [8192, 4096] each);
depthwise causal conv, width 4, F32 weights (`{q,k,v}_conv1d [8192,1,4]`), then SiLU; split into 64 heads x 128;
`q, k` L2-normalised per head (`x / sqrt(sum x^2 + 1e-6)`), `q *= 128^-0.5`.
Forget gate per channel: `g = -5 * sigmoid(exp(A_log[h]) * (f_b(f_a(x)) + dt_bias))` (rank-128 bottleneck,
`gate_lower_bound = -5`), so every channel decays by `exp(g)` in `[e^-5, 1]`. Write strength per head:
`beta = sigmoid(b_proj x)`. State `S [64][128 k][128 v]` F32:

```
S = S * exp(g)[:, :, None]            (per k-channel decay; GDN has one scalar per head here)
u = (v - S^T k) * beta ;  S = S + k u^T ;  o = S^T q
```

Output: per-head gated RMSNorm (`o_norm [128]`, eps 1e-5, gate `sigmoid(g_b(g_a(x)))`, F32), `o_proj` [4096, 8192].
Prefill uses the chunked form (WY with per-channel cumulative decay); the recurrent form is the reference.

### 1.2 DSA (NoPE MLA + indexer), 11 target layers + layer 45
`q = q_b(rmsnorm(q_a x))` -> 64 heads x 256; latent `c = rmsnorm(kv_a x)` [512] (the only per-token KV);
`kv_b` [32768, 512] expands `c` into `k_nope [64][256] | v [64][256]` per head; scale `256^-0.5`; softmax F32
over the selected tokens; `o_proj` [4096, 16384].
Indexer (every DSA layer has its own, `indexer_types` all `full`): `qi = wq_b(rmsnorm(q_a x))` [32][128];
`ki = layernorm(wk x)` (weight + bias, eps 1e-6); gate `gi = compress_gate x` [128]. Each complete group of 4
tokens is pooled into one key: `softmax over the 4 positions of (gi + ape[pos])` per channel, weighted sum of the
`ki`. Score per group: `sum_h w_h * relu(qi_h . K_g / sqrt(128))`, `w = weights_proj(x) / sqrt(32)`. Top 512
groups (2,048 tokens) plus the unfinished tail group are attended.

**Consequence used by milestone 1:** with at most `512` complete groups visible, every causal token is selected:
for a context of at most 2,051 tokens DSA equals dense causal MLA over all tokens, bit for bit in what is
selected. Milestone 1 runs dense MLA, still writes the indexer cache (pooled keys + tail) so the selector can be
added without a cache format change, and refuses a context above 2,051 tokens with a clear error until the
selector lands (a limit, not a switch).

### 1.3 MoE, 42 target layers + layer 45
Router F32: `s = sigmoid(x_f32 @ gate_f32^T)` (gate BF16 [288, 4096]); choice by `s + e_score_correction_bias`,
top 8 (one group, so group masking is a no-op); weights are the chosen `s` (no bias), divided by their sum
(+1e-20), times 2.5. Each expert: `down(silu(min(gate x, 10)) * clamp(up x, -10, 10))`, NVFP4 [2048,4096] x2 and
[4096,2048]; the shared expert is the same function in BF16 and is added unweighted. The three dense layers use
the same clamped SwiGLU with intermediate 12,288 (NVFP4).

## 2. What the engine has and what is new

| Piece | Today (Qwen3.8, `src/core`) | GLM-5.3-Flash | Verdict |
|---|---|---|---|
| Safetensors reader | `Checkpoint`, `MappedFile`, `TensorView` | 33 shards, 147,661 tensors, F8_E4M3 scales, scalar F32 | **reused unchanged** |
| NVFP4 upload + retile | `upload_nvfp4`, `retile_nvfp4`, scale codes | same layout (U8 [N, K/2], E4M3 [N, K/16], F32 `weight_scale_2`, `input_scale`) | **reused unchanged** |
| NVFP4 decode GEMV / prefill GEMM | `stream_gemm.cu`, `prefill_gemm.cu` | dense layers and experts (K = 4096 or 2048) | reused; experts need a grouped launch (new) |
| BF16 GEMM | `gemm_bf16.cu` | all mixer projections, shared expert, router, `lm_head` (Map A) | **reused unchanged** |
| NVFP4 host quantizer | `quantize_nvfp4` | layer 45 experts (later, MTP step) | reused unchanged |
| Model config | `ModelConfig` (one Qwen shape) | `Glm53Config` with layer-kind lists | **new**, beside it; no Qwen field reused for a GLM meaning |
| Layer weights | `LayerWeights` (GDN / GQA / dense) | KDA, DSA, dense MLP, MoE, mHC per layer | **new** `Glm53LayerWeights` |
| Residual | single stream `[M, 5120]` | mHC 4 streams, Sinkhorn 4x4 | **new kernels** `mhc_pre` (norm + project + gates + Sinkhorn + collapse) and `mhc_post` |
| Linear attention | GDN: scalar decay per head, 16 K / 48 V heads | KDA: per-channel decay, 64 heads, L2 q/k, gated out-norm | conv kernels reused (`conv_prefill_kernel`, `conv_window_kernel`, F32 state); recurrence **new decode kernel**; chunked prefill **new** (decay mask per channel) |
| Full attention | GQA 24/4 x 256, M-RoPE, paged BF16 KV | NoPE MLA latent 512, 64 heads, indexer | **new**; the paged pool's page bookkeeping reused, page payload new (512 latent + indexer) |
| MoE | none | F32 sigmoid top-8 router, 288-expert store, grouped NVFP4 | **new** router kernel, expert store (one tiled blob per projection, 288 slices) and grouped GEMV/GEMM |
| Sampler | `sampling.cpp` greedy / top-p | vocab 154,880, 3 EOS ids | **reused unchanged** (vocab is a parameter) |
| Tokenizer | byte-level BPE, Split pattern from tokenizer.json, NFC | byte-level BPE, pattern with `\p{N}{1,3}`, **no normalizer**, 36 added tokens | reused; the NFC step follows the file's `normalizer` (null here) instead of always on |
| Chat template | Qwen ChatML | `[gMASK]<sop><|system|>...<|user|>...<|assistant|><think>` | **new** GLM template beside ChatML |
| Drafter / speculation | DFlash2, tree verify, KDA-style snapshot + replay | MTP layer 45 | later (after rung f); snapshot + replay reused then |
| Two-stage runtime | single process | stage 0 / stage 1 over TCP | **new** `src/core/stage.hpp` (host) + `src/serve/pair_link.cpp` |
| Vision | `vision.cu` | 24-layer ViT | not loaded (0 bytes) |

Layering (RULES 3): the stage split lives in the engine layer (requests, scheduling) and calls the model layer
through one function `Glm53Model::forward(layer_begin, layer_end, streams, cache)`; the transport is a
frontend/server concern that hands bytes to the engine. Kernels know nothing of stages.

## 3. Caches per layer kind

| Kind | Per session, fixed | Per token | Box 0 (layers 0-23) | Box 1 (24-44) |
|---|---|---|---|---|
| KDA | state 64x128x128 F32 = 4 MiB; conv 3 x 24,576 F32 = 288 KiB | 0 | 18 layers: 77 MiB | 16 layers: 69 MiB |
| DSA | indexer tail 4 x (128 + 128) BF16 | latent 512 BF16 = 1,024 B; pooled key 128 BF16 per 4 tokens = 64 B | 6 layers: 6.4 KB/token | 5 layers: 5.3 KB/token |

Milestone 1 keeps the latent in BF16 (the reference text path); the checkpoint declares an FP8 KV scheme, used
by the rented server and therefore a known divergence source to measure in rung (f), and the FP8 page is a
later memory step. At 32,768 tokens the DSA cache is 0.21 GB on box 0.

## 4. Stage split and what crosses the network

Box 0: `embed_tokens` + layers 0-23 (3 dense KDA, 15 MoE KDA, 6 MoE DSA). Box 1: layers 24-44 (16 MoE KDA,
5 MoE DSA), `norm`, `lm_head`, sampler. Layer 45 joins box 1 with the MTP step.

Per decode token (sequential, depth 1):
1. box 0 embeds token `t`, runs layers 0-23, sends `[1, 4, 4096]` BF16 = 32,768 B + 32 B header;
2. box 1 runs 24-44, head, greedy/top-p sample, replies 16 B (token id, flags, step);
3. box 0 starts the next token. One round trip per token, both boxes idle half the time (accepted for M1).

The cut tensor is the BF16 residual the reference itself holds between layers, so sending it in BF16 loses
nothing. Prefill: chunks of up to 1,024 tokens, `C x 32 KiB` (32 MiB per full chunk), one ack per chunk; the
last chunk's reply carries the first sampled token.

Measured cost on 1 GbE (spec 3.4): 0.3 ms RTT + 0.3 ms transfer per decode token, against an expected
~75-90 ms of compute per token on two GB10 boxes; the link is not the bottleneck for M1.

## 5. Wire protocol v1 (stage link)

TCP, `TCP_NODELAY`, one connection per pair, box 1 listens. Milestone 1 runs on the booked pair's private
network without TLS; mutual TLS 1.3 with pinned node keys (spec 3.5) is added before the link leaves the lab,
in the same transport class, with no plain-text mode kept afterwards.

Frame: `magic u32 'GLMS' | ver u16 | kind u16 | session u32 | epoch u32 | step u64 | rows u32 | bytes u32 | payload`.
Kinds: `HELLO` (build sha, wire version, manifest sha256, cut layer 24, hc_mult 4, dtype BF16) - a mismatch
closes the link with `pair_version_mismatch`; `RESET` (session); `ROWS` (prefill chunk or decode row, payload
`rows x 4 x 4096` BF16, positions implicit from the session's committed length); `TOKEN` (reply); `ACK` (chunk);
`BYE`. Deadlines: 5 s decode, 30 s prefill chunk; on expiry both sides drop the session state (KDA state and
DSA pages of that session) and box 0 returns `advisor_peer_lost`. Positions are not sent: both sides count
committed rows per session and the header's `step` must equal the receiver's count (a mismatch is a bug, the
link is closed).

## 6. Memory per box (Map A, milestone 1)

| Item | Box 0 | Box 1 |
|---|---|---|
| Weights from the checkpoint | 94.74 GB (embed 1.27 + 93.47) | 93.69 GB (layers 92.41 + lm_head 1.27 + norms) |
| KDA state, 1 session | 0.08 GB | 0.07 GB |
| DSA cache, 32K tokens, 1 session | 0.21 GB | 0.18 GB |
| Prefill scratch (1,024-token chunk: streams 32 MiB, MoE gather, MLA expanded K/V of one chunk) | <= 2.5 GB | <= 2.5 GB |
| Total | ~97.5 GB | ~96.4 GB |
| Safe limit (MemAvailable - 16 GiB, spec 6.4) | 113.4 GB on an idle box | 113.4 GB |

Layer 45 in its raw BF16 form (14.87 GB) does not fit box 1's margin; it waits for the MTP step and its
NVFP4 compile (4.45 GB). A `--plan-only` check refuses start (exit 3) when the sum exceeds the safe limit; both
boxes must be free of other model servers (each showed ~90 GB in use by other work at design time).

## 7. Correctness ladder (each rung has a test that can fail)

| Rung | Test | Needs weights | Pass rule |
|---|---|---|---|
| a. Loader + manifest | `tests/glm53/check_manifest.py <dir>` compares every tensor's name, dtype, shape and byte size against `tests/glm53/manifest.json` (pattern table + sha256 over the sorted full list); C++ `glm53_load_tests` loads one stage's tensors through `Checkpoint` and counts them | headers only for the Python test | all 147,661 present, digest equal; stage 0 / stage 1 tensor sets disjoint and their union = all non-vision tensors |
| b. Layer kinds | `tests/glm53/ref_layers.py` (numpy, reduced sizes, fixed seeds) writes fixtures; the CUDA tests `glm53_kernel_tests` run the same inputs | no | KDA recurrent vs chunked <= 1e-5 rel; each engine kernel vs fixture: cosine >= 0.99999, max rel err <= 2e-3 (BF16 I/O) |
| c. Single box, first K layers | teacher-forced hidden streams after layers 0..K-1 on 4 public prompts vs a CPU float reference computed from the real weights of those layers | yes (box 0 shard) | cosine >= 0.9999 per layer |
| d. Two stages, one process | stage 0 + stage 1 objects in one process, residual handed over in memory, vs one-stage forward of all 45 layers | yes | identical logits bit for bit |
| e. Two stages, two boxes | the same through the stage link | yes, both boxes | identical tokens and logits to rung d, 20 prompts |
| f. Text vs rented model | greedy, 20 fixed public prompts, 128 new tokens, chat template, thinking off | yes | report agreement per token position; first divergence explained (top-2 margin, FP8 KV, A4 activations), never waved through |

Rung c's CPU reference reuses the rung b numpy functions on real weights (dequantised NVFP4), one layer at a time.

## 8. Known divergence sources against the rented model (to measure, not assume)

1. **Activation quantisation.** The checkpoint is W4A4 (`input_activations: 4 bit, static global scale`); the
   rented NVFP4 servers quantise activations of every NVFP4 linear to FP4 with dynamic 16-blocks under
   `input_scale`. The fixed rule for M1: do the same (A4) in decode and prefill for NVFP4 layers; BF16
   activations are tried only if rung f shows A4 does not match better.
2. **FP8 KV latent** on the rented side (checkpoint `kv_cache_scheme: FP8`).
3. **MLA absorption** (`q . kv_b c` vs `(kv_b^T q) . c`) changes rounding only; the reference expands.
4. Near ties in greedy argmax: a divergence where the reference's top-2 margin is under 0.05 logits is
   reported as a tie with its margin.

## 9. Test plan summary and order of work

1. Rung a (Python, headers only) and rung b fixtures - this session.
2. `Glm53Config` + loader for one stage (rung a, C++), mHC kernels, KDA decode kernel, dense MLP, then the MoE
   router and grouped expert GEMV, then dense MLA + indexer cache: each lands with its rung b kernel test.
3. Single-box forward of layers 0..K-1 on box 0 (rung c), then box 1's layers + head.
4. Stage objects in one process (rung d), stage link (rung e), rented comparison (rung f).
5. Only after rung f: chunked KDA prefill speed, MTP, FP8 latent, selector beyond 2,051 tokens.

Host safety: builds on the build host only (never the coordinator host), under its memory scope; runs on the
two booked boxes under their GPU lane lock in blocks of at most 60 minutes.
