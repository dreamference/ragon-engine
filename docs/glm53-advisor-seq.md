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
| NVFP4 decode GEMV / prefill GEMM | `stream_gemm.cu`, `prefill_gemm.cu` | dense layers (K = 4096; down K = 12,288) and experts (K = 4096 or 2048) | reused; experts need a grouped launch (new) |
| BF16 GEMM | `gemm_bf16.cu` (large-M tiles, FP32 out); `bf16_rows` (decode, K a multiple of 1,024) | all mixer projections, shared expert, router, `lm_head` (Map A) | prefill reused (FP32 out, rounded to BF16 where the model rounds); **new** small-M BF16 GEMV for K = 128 (`f_b`, `g_b`), 512 (`kv_b`) and 1,536 (`q_b`, `wq_b`) |
| NVFP4 host quantizer | `quantize_nvfp4` | layer 45 experts (later, MTP step) | reused unchanged |
| Model config | `ModelConfig` (one Qwen shape) | `Glm53Config` with layer-kind lists | **new**, beside it; no Qwen field reused for a GLM meaning |
| Layer weights | `LayerWeights` (GDN / GQA / dense) | KDA, DSA, dense MLP, MoE, mHC per layer | **new** `Glm53LayerWeights` |
| Residual | single stream `[M, 5120]` | mHC 4 streams, Sinkhorn 4x4 | **new kernels** `mhc_pre` (norm + project + gates + Sinkhorn + collapse) and `mhc_post` |
| Linear attention | GDN: scalar decay per head, 16 K / 48 V heads | KDA: per-channel decay, 64 heads, L2 q/k, gated out-norm | conv kernels reused (`conv_prefill_kernel`, `conv_window_kernel`, F32 state); recurrence **new decode kernel**; chunked prefill **new** (decay mask per channel) |
| Full attention | GQA 24/4 x 256, M-RoPE, paged BF16 KV | NoPE MLA latent 512, 64 heads, indexer | **new**; the paged pool's page bookkeeping reused, page payload new (512 latent + indexer) |
| MoE | none | F32 sigmoid top-8 router, 288-expert store, grouped NVFP4 | **new** router kernel, expert store (one tiled blob per projection, 288 slices) and grouped GEMV/GEMM |
| Sampler | `sampling.cpp` greedy / top-p | vocab 154,880, 3 EOS ids | **reused unchanged** (vocab is a parameter) |
| Tokenizer | byte-level BPE, Split pattern from tokenizer.json, NFC | byte-level BPE, pattern with `\p{N}{1,3}`, **no normalizer**, 36 added tokens | reused with two changes: the NFC step follows the file's `normalizer` (null here) instead of always on, and added tokens are matched wherever they start (today only at `<`; `[gMASK]`, `[MASK]`, `[sMASK]` start with `[`) |
| Chat template | Qwen ChatML | `[gMASK]<sop><|system|>...<|user|>...<|assistant|><think>` | **new** GLM template beside ChatML |
| Drafter / speculation | DFlash2, tree verify, KDA-style snapshot + replay | MTP layer 45 | later (after rung f); snapshot + replay reused then |
| Two-stage runtime | single process | stage 0 / stage 1 over TCP | **new** `src/core/stage.hpp` (engine: `StageLink` interface + stage loop) + `src/serve/pair_link.cpp` (TCP implementation, injected) |
| Vision | `vision.cu` | 24-layer ViT | not loaded (0 bytes) |

Layering (RULES 3): the stage loop lives in the engine layer (requests, scheduling) and calls the model layer
through `Glm53Model::embed(tokens) -> streams` (stage 0), `forward(layer_begin, layer_end, streams, cache)` and
`head(streams) -> logits` (last stage: stream mean, norm, `lm_head`). The engine declares an abstract
`StageLink` (send rows, receive token / ack, deadlines) in `src/core/stage.hpp`; the TCP implementation in
`src/serve/pair_link.cpp` implements it and is injected by the server at start, so the engine never includes a
server file and the server never sees the cut tensor's meaning, only bytes. Kernels know nothing of stages.
Every new `src/core` file is registered in `tools/check_layers.py` (the config is in the model layer).

## 3. Caches per layer kind

| Kind | Per session, fixed | Per token | Box 0 (layers 0-23) | Box 1 (24-44) |
|---|---|---|---|---|
| KDA | state 64x128x128 F32 = 4 MiB; conv 3 x 24,576 F32 = 288 KiB | 0 | 18 layers: 77 MiB | 16 layers: 69 MiB |
| DSA | indexer tail 4 x (128 + 128) BF16 | latent 512 BF16 = 1,024 B; pooled key 128 BF16 per 4 tokens = 64 B | 6 layers: 6.53 KB/token | 5 layers: 5.44 KB/token |

Milestone 1 keeps the latent in BF16 (the reference text path); the checkpoint declares an FP8 KV scheme, used
by the rented server and therefore a known divergence source to measure in rung (f), and the FP8 page is a
later memory step. At 32,768 tokens the DSA cache is 0.21 GB on box 0.

## 4. Stage split and what crosses the network

Box 0: `embed_tokens` + layers 0-23 (3 dense KDA, 15 MoE KDA, 6 MoE DSA). Box 1: layers 24-44 (16 MoE KDA,
5 MoE DSA), `norm`, `lm_head`, sampler. Layer 45 joins box 1 with the MTP step.

Per decode token (sequential, depth 1):
1. box 0 embeds token `t`, runs layers 0-23, sends `[1, 4, 4096]` BF16 = 32,768 B + 40 B header;
2. box 1 runs 24-44, head, samples with the session's sampling state, replies one `TOKEN` frame (40 B header +
   16 B payload: token id, flags, step);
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

Frame header, 40 B, little-endian: `magic u32 'GLMS' | ver u16 | kind u16 | flags u32 | session u32 |
epoch u32 | step u64 | rows u32 | bytes u32 | reserved u32`, then `bytes` of payload.
Flags: `FINAL` on the last prefill chunk and on every decode row (box 1 runs the head and samples only then;
other chunks get an `ACK` and skip the head).
Kinds, box 0 -> box 1: `HELLO` (build sha, wire version, manifest sha256, cut layer 24, hc_mult 4, dtype BF16);
`OPEN` (session id and its sampling state: temperature, top-k, top-p, min-p, penalties, seed, stop ids, the
prompt's token ids for the penalties' history; JSON payload, sent once per request); `ROWS` (payload
`rows x 4 x 4096` BF16; positions implicit from the session's committed length); `CANCEL` (session);
`BYE`. Box 1 -> box 0: `HELLO_ACK` (its own identity tuple), `ACK` (chunk), `TOKEN` (token id, flags EOS /
stop, step), `ERROR` (session, code, text: e.g. `context_limit` above 2,051 tokens in M1, `oom`).
A grammar-constrained request needs the token mask on box 1; M1 refuses `response_format` and tools on the
pair (`ERROR unsupported`) until the grammar state is carried in `OPEN`.
`HELLO` / `HELLO_ACK` mismatch closes the link with `pair_version_mismatch`. Deadlines: 5 s decode, 30 s per
prefill chunk; a deadline or `ERROR` drops only that session's state on both sides (KDA state, DSA pages,
sampling state; `CANCEL` and `ERROR` are acknowledged by the next frame of that session never arriving) and box 0
returns `advisor_peer_lost` or the error to that request; the link stays up for other sessions. Positions are not
sent: both sides count committed rows per session and the header's `step` must equal the receiver's count; a
mismatch is a bug and closes the link.

## 6. Memory per box (Map A, milestone 1)

| Item | Box 0 | Box 1 |
|---|---|---|
| Weights from the checkpoint | 94.74 GB (embed 1.27 + 93.47) | 93.68 GB (layers 92.41 + lm_head 1.27 + norms) |
| KDA state, 1 session | 0.08 GB | 0.07 GB |
| DSA cache, 32K tokens, 1 session | 0.21 GB | 0.18 GB |
| Prefill scratch (1,024-token chunk: streams 32 MiB, MoE gather, MLA expanded K/V of one chunk) | <= 2.5 GB | <= 2.5 GB |
| Upload overheads (4 KiB slice padding of ~70,000 tensors) | ~0.3 GB | ~0.3 GB |
| Total, `--weights bf16` | ~97.8 GB | ~96.7 GB |
| Safe limit (MemAvailable - 16 GiB, spec 6.4) | 113.4 GB on an idle box | 113.4 GB |

### What a start needs

A stage of the pair loads only when `available - cold + parked - plan >= 10,240 MiB`; otherwise it exits with code 75 and says how
much is missing. While it loads and serves it exits with the same code once MemAvailable alone is below 8,192 MiB.

- `available` is MemAvailable.
- `cold` is what filling the file cache still takes off MemAvailable: the zones' low watermarks (3,515 MiB on a DGX Spark
  with `vm.min_free_kbytes` 1048576 and `vm.watermark_scale_factor` 200) less half of the file cache, at least 0. Both
  figures of `/proc/meminfo` come from one read; the watermarks are read before and after it, and the higher counts.
- `parked` is the free memory in the kernel's lists per CPU (every `count:` of `/proc/zoneinfo`), at most 2,048 MiB of it.
  Freed pages wait there for the next allocation on that CPU, and neither MemFree nor MemAvailable counts them. A box that
  has run for a while has 1,900 to 2,800 MiB in them, one whose lists were just emptied under 1,000. They fill and empty
  while a stage runs, and MemAvailable then falls or rises by as much with nothing taken or given back; the sum of the two
  stays. They are read with the watermarks, before and after, and the lower counts. A kernel that does not print them gives 0.
- The credit for `parked` is an estimate for the host as a whole, not memory that every request can have. A request cannot use
  pages in another CPU's list, in a zone or on a node it may not take from, or in smaller pieces than it asks for, unless the
  kernel first moves them back to the common free pages. The kernel does that in some cases only. A request that may not wait,
  that is tried once, or whose search for memory to reclaim finds none can fail with these pages still in the lists. The GPU
  driver makes requests of these kinds too.
- Programs that read MemAvailable alone do not see that memory. earlyoom is one, and stops other programs at 5 % (6,227 MiB
  on a DGX Spark), so the stage's own limit of 8,192 MiB stays on MemAvailable alone. That is why no more than 2,048 MiB
  (10,240 less 8,192) of the lists count at a start: it is the largest credit that keeps the projected MemAvailable at 8,192
  when the start fits exactly and the lists stay as they are. After such a start one more MiB in the lists can end the stage
  with code 75. With a smaller credit, or a plan that is not used in full, the lists can grow by that much more first.
- `plan` is the weights, the load's staging, the scratch, the conversations, the reuse store, 1,008 MiB on box 0 and
  1,214 MiB on box 1 for what the lists per CPU grow by while the stage loads and works (`lists_grow_mb`; Linux only)
  and the GPU runtime's own memory. The stage takes the memory of every conversation it plans for as it loads, and an
  `OPEN` takes none: 1.4 GB of openings on a full box made the kernel raise its low watermark by 3,324 and 4,526 MiB in
  two of nine starts, and `MemAvailable` leaves the raise out.
  Each side is counted in whole MiB, the plan and `cold` rounded up, `available` and `parked` down.

MiB available that the program asks for, at the cut 24, chunks of 2,048 and 65,536 tokens (`glm53_pair_starts` checks the
first column), less `parked`. "Full" is a file cache of at least twice the low watermarks, "empty" none.

| Weights | Box | Arm | Full | Empty |
|---|---|---|---|---|
| bf16 | 0 | no drafts | 104,782 | 108,297 |
| bf16 | 0 | 3 drafts | 105,016 | 108,531 |
| bf16 | 0 | 3 drafts, 1,040 MiB of store | 106,066 | 109,581 |
| bf16 | 1 | no drafts | 105,130 | 108,645 |
| bf16 | 1 | 3 drafts | 111,201 | 114,716 |
| bf16 | 1 | 3 drafts, 704 MiB of store | 110,949 | 114,464 |
| w8 | 0 | no drafts | 101,677 | 105,192 |
| w8 | 0 | 3 drafts | 101,910 | 105,425 |
| w8 | 0 | 3 drafts, 1,040 MiB of store | 102,960 | 106,475 |
| w8 | 1 | no drafts | 102,412 | 105,927 |
| w8 | 1 | 3 drafts | 108,337 | 111,852 |
| w8 | 1 | 3 drafts, 704 MiB of store | 108,085 | 111,600 |

With both options and several questions at once (`--conversations N`): box 0 takes 716 MiB more for each question past the
first, box 1, which holds two by itself, 477 MiB for each past the second, both before the runtime's part of about 1 %.

| Weights | Box | N = 1 | N = 2 | N = 4 |
|---|---|---|---|---|
| bf16 | 0 | 106,066 | 106,789 | 108,236 |
| bf16 | 1 | 110,949 | 110,949 | 111,912 |
| w8 | 0 | 102,960 | 103,684 | 105,130 |
| w8 | 1 | 108,085 | 108,085 | 109,048 |

**A raised low watermark.** When memory is fragmented the kernel adds a "boost" to a zone's low watermark (`boost` in
`/proc/zoneinfo`, in pages), up to 8,964 MiB on a DGX Spark, and takes it off MemAvailable like the rest of the watermark.
It counts in full: "Empty" rises by the boost, and "full" then means twice the raised watermark. The kernel takes the boost
back when it next reclaims memory. A box that does not run short of memory does not reclaim, and one kept 8,964 MiB for
over an hour while programs of 24 GiB came and went. Linux takes the watermark off twice, for the file cache and for
reclaimable kernel memory, so up to twice the boost comes back when it ends. A start that lacks no more than that (and 1 MiB
for rounding) says so and waits up to 30 s for the boost to fall; it loads only once a new reading fits in full, and one that
lacks more is refused at once. The refusal names the boost and the command that ends it: as root, `sysctl -w` writes
`vm.watermark_scale_factor` its own value again, and the kernel then sets its watermarks anew without a boost.

**How the BF16 matrices are held** (`--weights`, one setting for both stages; `docs/stage-link.md` section 7 refuses
a mixed pair). `bf16`, the default, stores the checkpoint's bytes. `w8`, chosen with `--weights w8` on both boxes,
stores every rank-2 BF16 tensor at 8 bits with one F32 scale a row (`src/core/glm53/w8.cuh`, the Windows pair's
packing): box 0's 8.87 GB of them take 4.44 GB. `w8` writes 13.6 tokens
a second against 9.5, and its plan is 2.6 to 3 GiB smaller a box. It reads a long prompt about as fast: 40,046 tokens in
83 s against 80 s.

**How fast a prompt is read** (two DGX Sparks over their network ports, cut 24, no drafts, one question at a time):
10,042 tokens at 450 tokens a second with `w8` and 465 with `bf16`, 40,046 tokens at 482 and 499. Three things set it:

- Projections take a launch of at most 16 MiB of inputs (`linear_blocked.hpp`). A larger one no longer fits the GPU's
  cache and takes up to 3.6 times as long.
- A piece is 2,048 tokens: the experts of four layers take 44 ms for 512 tokens then, 69 ms in pieces of 512. While another
  conversation is under way a piece is 512, because that one's next token waits for the pieces before it.
- The back box ends its last piece after the front box has nothing left to do. The front box alone reads the 10,042
  tokens in 18.5 s, the back box in 16.4 s, both together in 22.3 s: 18.5, 0.6 to send the last piece and 3 to work on
  it. A smaller last piece does not help: the back box is still busy with the one before. The cut 23 evens the two out
  and reads 3 % faster, but needs 4.4 GB more on box 1, which does not have them with drafts.

The loader refuses, naming the tensor: in both forms, before it takes device memory, a payload whose length is not its
shape times its element size, an expert's `.input_scale` or `.weight_scale_2` that is not one F32 value of shape `[]`
or `[1]`, and an `.input_scale` that differs from its set's; at 8 bits, a matrix with a NaN or an infinity, which has
no scale. `bf16` keeps such an element as the file holds it, and a logit row it reaches fails the answer.

Layer 45 in its raw BF16 form (14.87 GB) would leave box 1 with under 1 GB before the upload overheads, so it
waits for the MTP step and its NVFP4 compile (4.45 GB). M1 uploads NVFP4 weights without the 6-bit scale codes
(`allow_codes = false`): a coded blob keeps the raw E4M3 scales beside it for the prefill GEMM, and those are 1/8
of the values' bytes, about +9.5 GB on box 0 (21 MoE layers x 0.45 GB); codes come back only with a measured
decode gain and a plan that fits. The loader's plan prints the exact figure and rung a records it. A `--plan-only` check refuses start (exit 3) when the sum exceeds the safe limit; both
boxes must be free of other model servers (each showed ~90 GB in use by other work at design time).

## 7. Correctness ladder (each rung has a test that can fail)

| Rung | Test | Needs weights | Pass rule |
|---|---|---|---|
| a. Loader + manifest | `tests/glm53/check_manifest.py <dir>` compares every tensor's name, dtype, shape and byte size against `tests/glm53/manifest.json` (pattern table + sha256 over the sorted full list); C++ `glm53_load_tests` loads one stage's tensors through `Checkpoint` and counts them | headers only for the Python test | all 147,661 present, digest equal; stage 0 / stage 1 tensor sets disjoint and their union = all non-vision tensors |
| b. Layer kinds | `tests/glm53/ref_layers.py` (numpy, reduced sizes, fixed seeds) writes fixtures; the CUDA tests `glm53_kernel_tests` run the same inputs | no | KDA recurrent vs chunked <= 1e-5 rel; each engine kernel vs fixture: cosine >= 0.99999, max rel err <= 2e-3 (BF16 I/O) |
| c. Single box, first K layers | teacher-forced hidden streams after layers 0..K-1 on 4 public prompts vs a CPU float reference computed from the real weights of those layers | yes (box 0 shard) | the rung c rule below (fixed before any real-weight run) |
| d. Two stages, one process | stage 0 + stage 1 objects in one process, residual handed over in memory, vs one-stage forward of all 45 layers | yes | identical logits bit for bit |
| e. Two stages, two boxes | the same through the stage link | yes, both boxes | identical tokens and logits to rung d, 20 prompts |
| f. Text vs rented model | greedy on the 60 public prompts of `tests/glm53/ref/prompts.jsonl` at reasoning effort low and high (the rented providers refuse thinking off, so there is no reference without thinking), chat template, `tests/tools/glm53_ref/compare.py` | yes, both boxes | the same text as the rented reference within its measured noise floor (`tests/glm53/ref/NOISE.md`: the rented model does not repeat itself at temperature 0), judged by the statistical rule in section 7 (f1-f5: complete answers, a BUG rate and a first-divergence depth no worse than the rented model against itself); every first difference listed and explained (top-2 margin, FP8 KV, A4 activations), never waved through |

Rung c's CPU reference reuses the rung b numpy functions on real weights (dequantised NVFP4), one layer at a time
(`tests/glm53/ref_real.py`), and `ragon-glm53-stage-check CKPT REF FIRST LAST` compares one stage against it.

The references and the pass rule below are of the BF16 matrices, the checker's default. `ragon-glm53-stage-check ...
w8` holds the stage at 8 bits: the embedding must equal its own reference, `embed_w8.g53`, bit for bit, and the taps
computed from BF16 matrices are reported only (on the real embedding 14 % of the elements keep their BF16 bits).

**Rung c pass rule** (`ragon-glm53-stage-check`; written before any run on real weights, each change recorded here
with its reason before that run):
- Each layer runs teacher-forced (fed the reference's input streams). `attn_in` within 2 BF16 ulp, >= 95 % bit-exact.
- Each block on the reference's own input: the mixer on `attn_in`, the MLP or MoE on `mlp_in`: >= 99 % of elements
  within 1 ulp and relative L2 <= 5e-3; MoE layers the same expert set for >= 99 % of tokens; the head's argmax on
  every position and relative L2 <= 1e-2.
- The streams after each teacher-forced layer: cosine >= 0.9999.
- KDA and DSA mixers: every element beyond 1 ulp is traced with `tests/glm53/audit_kda.py` or
  `tests/glm53/audit_dsa.py` (each step recomputed in float64 from the kernel's own input to it); a deviation that a
  BF16 rounding seed does not explain FAILS. A DSA mixer is judged by this audit and the relative L2 bound instead
  of the 99 % clause (third change below). The checker lists the layers to audit and exits 3 (1 without
  `RAGON_GLM53_DUMP`); rung c passes only when each listed audit prints ok and exits 0. An element is explained when
  it is the BF16 rounding of the float64 value or lies within one BF16 step + 2^-20 * sum|terms| of it. Steps: KDA
  projections, conv + SiLU, recurrence (from the kernel's own BF16 q, k, v, which the checker dumps through the
  kernel's diagnosis-only trace pointer), gated norm; DSA q_resid and latents (the reference's rounded chain x . W,
  norm, weight, or within two steps of the float64 chain: three roundings), q from the kernel's own q_resid, q_abs,
  P (the kernel's rounded softmax weights, through the same trace pointer, against the float64 softmax of its own
  scores), o_lat from the kernel's own P (one step), core, attn; a normed value's allowance is its dot
  product's 2^-20 * sum|terms| times the norm factor, a p_j's is p_j (A_j + sum_k p_k A_k) with A_k the score's
  sum|terms| (sixth change below).
  Checked before the real run, on the synthetic checkpoint: the clean kernels print ok; one KDA output element moved
  by 12 ulp in the dump FAILS; a softmax scale off by 0.2 % in the DSA kernel FAILS the audit (32,022 unexplained
  o_lat elements; 434 unexplained P elements since the sixth change) while the checker's relative L2 (3.75e-3) and
  cosine pass it; a KDA q scale off by 0.2 % FAILS
  both the 99 % clause and the audit. The audit resolves about one BF16 step per element; a systematic error below
  that is bounded only by the relative L2 and the 99 % clause.
- Memory: weights, scratch and sessions against 128 GB (MemAvailable before and after the load).
- The free-running pass and the chained taps are reported, never judged.

Changes (1-4 before any real-weight run; 5 after it, to the reference only; 6 after it, to the audit only):
1. Blocks are judged on the reference's own input, not chained: a chained tap measures the model's conditioning as
   much as the kernels. On the synthetic checkpoint (`tests/glm53/synth_ckpt.py`) the reference itself moves its MLP
   output by 6e-2 relative L2 when ten of 26,624 input elements move by one ulp (the A4 quantiser re-picks block
   scales), while the same MLP on the reference's input is bit-exact.
2. MLA scores and softmax in F32 with P rounded to BF16 for the value sum (the serving kernels' form, ruling 6)
   instead of upstream eager torch's BF16 scores, whose one-ulp flips (0.125 at a score of 16) move a peaked softmax
   by percents.
3. The DSA attention, in the engine and in the reference, is the absorbed form (`ref_layers.mla_layer`: the query
   taken into the latent through kv_b's key rows, the result expanded through its value rows), the form the serving
   kernels run; expanding every cached token costs T x 64 x 512 x 512 multiply-adds per step. On the real-size
   synthetic checkpoint the kernel's DSA output is 97.9 % within 1 ulp of the reference (relative L2 1.0e-3), and
   `audit_dsa.py` explains all of it: 0.06 % of q's elements flip at BF16 midpoints (F32 against float64 sums) and the
   softmax spreads them; every later step recomputed from the kernel's own input is bit-exact or a seed flip. The
   99 % clause cannot separate that from a bug; the audit can.

4. Disclosed by review (12-18): the authors' own first draft of this rule (11:25Z, stricter than the pre-registered
   cosine-only rule) also had "attn: every element within 2 ulp". It was dropped at 12:05Z without a line here,
   after a synthetic KDA layer missed it by 48 ulp against the chained reference. Its replacement is the audit
   clause above (every element beyond 1 ulp traced step by step, else FAIL); until 13:50Z audit_kda.py had no exit
   status, so that clause could not fail for KDA.

5. After the first real-weight run (12-18, decided by the lane's coordinator before any reference was regenerated),
   a change to the REFERENCE, not to the rule: `ref_real.py`'s NVFP4 products take the serving kernels' epilogue form,
   BF16(F32(alpha) * F32(sum of code x block-scale products)), the form `fix_moe.py` already gives the kernel tests.
   Before, each weight was scaled by its global scale in F32 before the sum. Cause: on short-00, one layer-4 up_proj
   value lies 0.15 F32 ulp from a BF16 midpoint; the F32 accumulator lands on the midpoint and BF16 ties to even, the
   old reference rounded it the other way, and one E2M1 code of the down input flipped (1,255 elements of one token
   beyond 1 ulp; mlp 98.82 % within 1 ulp). The upstream serving kernels for the boxes' GPU class round the same way
   as the engine (CUTLASS block-scaled MoE GEMM: F32 accumulator, alpha once in an F32 epilogue, BF16 out; pinned in
   `tests/glm53/PROVENANCE.md`); no upstream path rounds the exact sum once. With the new form the same layer gives
   mlp 99.99 % within 1 ulp, max 4 ulp. No threshold changed; rung c stays judged as written above.

6. 2026-12-18, after the real-weight run, a change to the AUDIT decided by the coordinator (16:00Z): `audit_dsa.py`
   reads the kernel's own q_resid and P (dumped through the trace pointer) instead of recomputing them from the
   reference, judges q_resid and P as steps of their own, and gives the latent step the 2^-20 * sum|terms| allowance
   the other steps have. o_lat tightened from two steps to one (coordinator ruling). Cause: every unexplained DSA element of short-00 and short-03 was one
   q_a flip, one p_j flip or one latent under total cancellation, each within F32 rounding of a rounding boundary.
   Measured on box 1: short-00 and short-03, DSA layers 3 to 43, from 1 to 166 unexplained per failing layer to 0
   (every layer prints ok; the new dumps hold the old ones' bits); on the synthetic checkpoint the clean kernel prints
   ok, a softmax scale off by 0.2 % FAILS (434 P elements), a scale of 1/8 FAILS (5,737 P elements), kv_b's key and
   value rows swapped FAIL (425,193 q_abs, 212,592 core elements). Edited copies of the clean synthetic dump each
   FAIL at their step: one q_resid or one latent element moved 12 ulp, one P entry moved 3 ulp, one P entry written
   past its row, a dump without q_resid and P (refused by size).
   Disclosed: the first form of the new q_resid step (and the latent step with it) judged against the BF16 of the
   float64 chain or within two steps; it left 3 elements on the clean synthetic run and 1 to 11 per real layer, every
   one equal to the reference's own rounded chain (a value just under a power of two, where two steps of the lower
   binade are short of the triple rounding). The final form keeps the latent rule's old base: the reference's rounded
   chain, or within two steps of float64, plus the allowance. Resolution: q is now judged from the kernel's q_resid,
   so an error in q_a or its norm is caught at q_resid, within two steps, where the old q step judged it within one;
   the 0.2 % scale mutant leaves 434 unexplained elements instead of 32,022. o_lat is judged within one step: its
   second step covered P's rounding inside the kernel, and o_lat now starts from the dumped P. Every layer above prints
   ok at one step; one BF16 ulp added to every 5th o_lat element of a real dump (short-03 layer 15) leaves 81,541
   o_lat elements unexplained at one step, 456 at two. A NaN element is unexplained (it compared as explained before).

The synthetic checkpoint (random weights at the real sizes) misses the streams cosine at layers 0, 1 and 3
(0.99974, 0.99963, 0.99982) while every block on the reference's input passes: the random weights' conditioning
(uniform random FP4 codes are heavier-tailed than trained weights). The clause stays: if the real weights miss it,
rung c fails as written and the cause is reported before any rule changes.

**Rung e on the real weights** (written 2026-12-18 before any two-box run on real weights): rung d's one process
cannot hold all 45 layers on one box (each stage needs about 95 GB of 121 GB), so "identical to rung d" is proven
where both fit and the real weights are held to determinism:
- Synthetic checkpoint (random weights, 5 layers, cut at 3), over the wired link between the two boxes: the pair's
  greedy tokens and per-token logit digests bit-identical to the in-process two-stage check, 20 prompts x 9 tokens.
- Real weights over the same link: the first 20 prompts of `tests/glm53/ref/prompts.jsonl` at effort low, run twice
  (fresh answer files, servers stopped): every answer's tokens and digests identical across the two runs.
The real answers then count for rung f.

**Rung f pass rule** (written 2026-12-18 before any engine run on real weights, after review found that the rented
model fails compare.py's per-prompt rule against itself on 46 of 120 items with one Pareto capture held out, so "no
BUG" cannot be the bar):
- Items: the 60 prompts at effort low and high (120). The engine runs each once, greedy, at the captures' token
  budget. Captures: the 6 per item in `rented.jsonl.gz` (3 Pareto, 3 CoreWeave; identical answers count once each).
- f1. Complete: every engine answer is non-empty and ends with a stop id, or reaches the captures' budget. Anything
  else is TRUNCATED and rung f fails (compare.py's class; an empty answer is never a match).
- f2. Calibration, on the reference alone, written to NOISE.md and committed before the engine's first rung f run:
  each capture in turn plays the engine against the other 5 with compare.py's rule. F0 = the number of items whose
  held-out capture is BUG, averaged over the 6 roles; D0(item) = the median over the 6 roles of the held-out
  capture's agreement length (tokens of the capture it follows longest; the whole answer when it agrees to the end).
- f3. Fail rate: the engine against each 5-capture subset (one capture left out, 6 subsets, so it never sees more
  captures than a held-out capture does). Fe = BUG items averaged over the 6 subsets. Pass when
  Fe <= F0 + 2.33 * sqrt(F0 * (1 - F0 / 120)) (one-sided 99 % binomial margin; NOISE.md's f2 measured F0 = 32.17
  over the 6 roles, so Fe <= 43.47).
- f4. Depth: De(item) = the median over the 6 subsets of the engine's agreement length. Over the items where
  De != D0 (n of them), the count with De < D0 must be at most n / 2 + 1.163 * sqrt(n) (one-sided 99 % sign test):
  the engine must not leave the reference earlier than the rented model leaves itself.
- f5. Every engine BUG is listed with its first divergence, region, margin and a suspected cause (FP8 KV, A4
  activations, top-2 margin); none is waved through. Each is also run with the upstream-form reference (BF16 MLA
  scores, change 2 of rung c); if that form gives the captured token at more of them than the absorbed form, change 2
  is revisited before rung f is called passed.
- f5 counting rule (written 2026-12-19 after the first-look result (post-hoc); it takes the widest set, so it loosens
  nothing; `tests/tools/glm53_ref/f5_prep.py` and `f5_table.py` apply it): M = every item that is BUG in at least one
  of the six 5-capture subsets of the frozen `compare.py --leave-one-out --json` rows of the first look (65 items). An
  item's divergence is compare()'s against all 6 captures when it is BUG there, else against the first subset (capture
  order) where it is BUG; the prefix is that reference's best capture (longest byte agreement, ties to the pinned
  provider) up to the divergence's token p, p = 0 included (an empty prefix: the probe is one free step). A captured
  token is the token at p of any of that reference's captures whose ids equal the prefix. The probe
  (`ragon-glm53-pair --force`) feeds the prefix as decode steps in both forms; N (upstream form) and K (absorbed form)
  count the items whose pick at p is a captured token. N > K fails rung f; N = K does not. The same count over the
  items BUG against all 6 captures alone also fails it on N > K, so an added item can add a failure but never hide
  one. An item with no capture token at p counts in M and in neither; a missing probe line gives no count. Where the
  prefix is the engine's own ids, the absorbed probe must reproduce the rung f run's digests, else the count means
  nothing. Reported beside it and never offsetting N > K: where each form's pick leaves the forced tokens before p.
- Rung f passes on f1, f3, f4 and f5 on both boxes (the two-box engine of rung e): every first difference is a bug
  until shown to be the provider's, so a BUG without a stated cause, or one the upstream-form check turns into the
  captured token more often than the absorbed form, fails the rung. compare.py computes f2-f4
  (`--leave-one-out`), added with its TRUNCATED fix before the first run.

**Rung f pass rule, version 2** (owner ruling 12-19 22:11Z, written after the first look; frozen 2026-12-19 about
22:30Z before the confirmatory run; the text above is version 1, kept as it was). The rulings: (1) the noise floor is
judged across providers; the engine fails f5 only if it disagrees clearly more than the one-ulp placebo (one-sided
sign test, p < 0.01); the search for the fault continues beside it. (2) The confirmatory run is on 12-20.
- Disclosure: written AFTER the first look (12-19 00:49-01:20Z answers, f5 count 14:23Z, forms counts 18:35Z). On
  that data f5 v2 reads upstream 36 v PLACEBO 39 (b 6, c 9, p 0.85), on version 1's M (65 items); version 2's M will
  differ. f3 and f4 had not been computed under version 2 when it was written, and f3x/f4x/f5x are not computed on
  engine answers before the rule's text is frozen. The engine is deterministic: the confirmatory answers are expected
  to equal the first look's, so the f3x/f4x outcome is already fixed by data in hand, unknown only because it is not
  computed. Every part not named below is unchanged from version 1 (items, captures, budget, compare.py's per-item
  rule, near-tie bound, pinned provider, f1, the f5 listing duty).
- f2x (floor, on the reference alone, written to `tests/glm53/ref/NOISE-v2.md` before the engine's confirmatory run):
  each of the 6 captures in turn is held out and judged with compare.py's rule against ONLY the OTHER provider's 3
  captures (a Pareto capture against the 3 CoreWeave captures, and the reverse; the logprob window kept only if it
  came from one of those 3). F0x = BUG items averaged over the 6 roles; D0x(item) = the median over the 6 roles of
  the held-out capture's agreement length. NOISE-v2.md measured F0x = 66.83, so the f3x bound is 79.51.
- f3x: the engine is judged against each provider's 3 captures (2 references: Pareto-3, CoreWeave-3), so it sees
  exactly as many captures, all from one provider, as a held-out capture does. Fex = BUG items averaged over the 2
  references. Pass when Fex <= F0x + 2.33 * sqrt(F0x * (1 - F0x / 120)).
- f4x: De(item) = the mean of the engine's agreement lengths against the 2 references (= the median over 6 roles
  where each reference counts 3 times). Over the n items with De != D0x, the count with De < D0x must be at most
  n / 2 + 1.163 * sqrt(n).
- f5x: M = every item that is BUG against at least one of the 2 references of f3x on the confirmatory run.
  Divergence, prefix, p (p = 0 included) and "captured token" as in the f5 counting rule, with "the reference" = the
  provider reference where it is BUG (Pareto first when both). The probe (`ragon-glm53-pair --force`) runs each item
  in three forms: absorbed (K), upstream BF16 scores (N), and PLACEBO = the absorbed engine with one BF16 ulp added at
  one embedding column (the 12-19 placebo, binary pair-plc, kept). b = items where the upstream pick is a captured
  token and the placebo's is not; c = the reverse. f5x FAILS (change 2 is revisited before rung f is called passed)
  iff the one-sided p = P(Bin(b + c, 1/2) >= b) < 0.01. The same test over the items BUG against both references
  alone also fails it at p < 0.01. Reported beside and never offsetting: N, K, P, and the K v P count. Where the
  prefix is the engine's own ids, the absorbed probe must reproduce the run's digests, else the count means nothing
  (unchanged).
- Why f5x compares the UPSTREAM form (not the shipped absorbed engine) with the placebo: f5 exists to ask whether
  change 2 (absorbed MLA scores) costs the engine the providers' tokens; the upstream form is the alternative, the
  placebo is the same engine nudged by one ulp, so "upstream beats placebo at p < 0.01" means change 2 costs more
  than rounding chaos does. The literal engine-v-placebo count (K v P) cannot be the test: M is selected where the
  engine's own pick lost to a capture, so K is near 0 by construction (first look: K 9 v P 39, b 0, c 30), a fail for
  any engine; K v P is reported beside only.
- Pinned provider inside a one-provider reference: compare() runs with pinned = that reference's own provider (so
  MATCH v SEEN refers to it). A logprob window survives only if it came from one of the reference's 3 captures;
  without one the margin is unknown and a divergence is BUG, as in version 1 (fail closed, for the floor and the
  engine alike).
- Binaries: absorbed = eng/advisor-seq d5a6900 (first-look f5 binary pair-abs sha256 cdbd9304..., deleted; rebuilt
  from d5a6900), upstream = d5a6900 + the measurement-only patch a8372e3 (`-DRAGON_F5_BF16_SCORES=ON`; kept outside
  the repository as a patch file; first-look binary 7d9d3234...), placebo = the first look's pair-plc (kept).
  Rebuilt binaries need not be byte-identical; the digest gate below decides.
- Rung f passes on f1, f3x, f4x and f5x on the two-box engine (box 0 + box 1). Every engine BUG is still listed with
  first divergence, region, margin and suspected cause; none is waved through.
- Sanity gates (fail closed: no verdict, not a pass): the confirmatory answers' digests reproduce the first look's
  item by item (binary sha256 recorded), else the difference is reported as a finding before any count; compare.py's
  version 2 mode reproduces the frozen version 1 numbers (F0 32.17) when run in version 1 mode on the same data.
- Tools: `compare.py --cross-provider` (f2x without `--engine`; f1, f3x, f4x with it; `--json` rows carry each
  reference's status), `f5_prep.py --cross-provider` (M and the prefixes from those rows) and
  `f5_table.py --placebo` (K, N, P, the sign tests on M and on the both-BUG items, K v P beside).

## 8. Known divergence sources against the rented model (to measure, not assume)

1. **Activation quantisation.** The checkpoint is W4A4 (`input_activations: 4 bit, static global scale`); the
   rented NVFP4 servers quantise activations of every NVFP4 linear to FP4 with dynamic 16-blocks under
   `input_scale`. The fixed rule for M1: do the same (A4) in decode and prefill for NVFP4 layers; BF16
   activations are tried only if rung f shows A4 does not match better.
2. **FP8 KV latent** on the rented side (checkpoint `kv_cache_scheme: FP8`).
3. **MLA absorption** (`q . kv_b c` vs `(kv_b^T q) . c`) changes rounding only; the engine and the rung c
   reference absorb (the serving kernels' form); upstream's model code expands.
4. Near ties in greedy argmax: a first divergence inside the rented model's own measured noise (its repeats at
   temperature 0 part at logprob gaps up to about 4 nats, `tests/glm53/ref/NOISE.md`) is reported with its margin as
   noise, not as a match.
5. **MoE gate/up on the rented GPUs.** Their default NVFP4 MoE path (a fused GEMM on the SM100 class) never writes
   gate/up as BF16: SwiGLU and the FP4 quantisation of the down input run on the F32 accumulators in its epilogue.
   The engine, the rung c reference and the serving path for the boxes' own GPU class round gate/up to BF16 first.
6. **SwiGLU rounding.** The engine and the reference take the model code's form (silu(gate) rounded to BF16 before
   the product with up, the product rounded again); every serving path computes silu(gate) * up in F32 from the BF16
   inputs and rounds once.
7. **Expert combine.** The engine adds the weighted expert rows in BF16 in ascending expert order (the model code);
   serving paths accumulate the top-8 in F32 and round once, or add BF16 rows with atomics in no fixed order.
   Items 5-7 move single E2M1 codes of MoE inputs; a rung f BUG whose first divergence follows such a flip is listed
   with the item as its suspected cause (f5) and re-run with that form before any engine change.

## 9. Test plan summary and order of work

1. Rung a (Python, headers only) and rung b fixtures - this session.
2. `Glm53Config` + loader for one stage (rung a, C++), mHC kernels, KDA decode kernel, dense MLP, then the MoE
   router and grouped expert GEMV, then dense MLA + indexer cache: each lands with its rung b kernel test.
3. Single-box forward of layers 0..K-1 on box 0 (rung c), then box 1's layers + head.
4. Stage objects in one process (rung d), stage link (rung e), rented comparison (rung f).
5. Only after rung f: chunked KDA prefill speed, MTP, FP8 latent, selector beyond 2,051 tokens.

Host safety: builds on the build host only (never the coordinator host), under its memory scope; runs on the
two booked boxes under their GPU lane lock in blocks of at most 60 minutes.
