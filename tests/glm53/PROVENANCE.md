# Provenance of the GLM-5.3-Flash test references

| File | Derived from | Identity |
|---|---|---|
| `manifest.json` | the 33 safetensors shard headers of `nvidia/GLM-5.3-Flash-NVFP4` (read by HTTP range requests, no weights downloaded) and its `model.safetensors.index.json` | model repository revision `1d00738646cbb0c6d0a9eb403dac5f366f1473a7`; index sha256 `ec3c50055c6bdd8360f86745e7f203440419f824310ea3ced81609aac20e8313`; config.json sha256 `41db2811023b40ba4c8f8bbba88bce7dff377af51ecd18b32469a2a07064ebaf` |
| `config.json` | the checkpoint's config.json, copied unchanged | sha256 `41db2811023b40ba4c8f8bbba88bce7dff377af51ecd18b32469a2a07064ebaf` |
| `ref_layers.py`, `fixtures/*.npz` | a numpy port of the text-model functions of `transformers/models/glm5_next/modeling_glm5_next.py`: `Glm5NextTextHyperConnection`, `recurrent_kimi_delta_attention`, `chunk_kimi_delta_attention`, `Glm5NextTextForgetGate`, `Glm5NextTextRMSNormGated`, `Glm5NextTextLinearAttention.forward`, `Glm5NextTextIndexer`, `select_compression_indices`, `Glm5NextTextAttention.forward`, `Glm5NextTextTopkRouter`, `Glm5NextTextExperts`, `Glm5NextTextMLP`, `Glm5NextTextDecoderLayer.forward`; two deliberate departures, the serving kernels' form (ruling 6): MLA attention absorbed (q through kv_b's key rows into the latent, the result through its value rows) with scores and softmax in F32 and P rounded to BF16 (upstream expands every cached token and rounds the scores to BF16) | transformers commit `6829bfa6a398c5c0cfab26a4f652586c2a2641c2` (2026-12-17); file sha256 `7402e4992be6b4803007fb677218c458817d41c2bec7970f0d4cd10950442483` |
| `text/tokens.jsonl`, `text/chat.jsonl`, `text/decode.jsonl` | `text_refs.py`: token ids and detokenized text from the Hugging Face `tokenizers` library (0.23.3) on the checkpoint's `tokenizer.json`; chat renderings from its `chat_template.jinja` by jinja2 (3.1.6) in transformers' environment (trim_blocks, lstrip_blocks), with the engine's decisions named per case | `tokenizer.json` sha256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`; `chat_template.jinja` sha256 `34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891`; `generation_config.json` EOS ids 154820, 154827, 154829 |
| `ref_draft.py`, `fixtures/draft.npz` | the draft (next-token-prediction) layer as SGLang runs this checkpoint: `python/sglang/srt/models/deepseek_nextn.py` (`_project_with_target_hidden`: `eh_proj(cat(enorm(embed), hnorm(hidden)))`, the decoder layer with `is_nextn=True`, so always sparse, then `shared_head.norm` and the main LM head) and `glm5_next_nextn.py` (layer 45 mapped to the draft, BF16 because the quantisation config excludes it); the hidden is the one the LM head reads (`logits_processor.py` stores the post-norm hidden when no pre-norm hidden is passed, and `glm5_next.py` passes none). Attention, selector and MoE reuse `ref_layers.py`. Not covered: `index_share_for_mtp_iteration` (a second draft step reuses the first step's selection; identical to recomputing while the context is within top-k + tail, 2,051 tokens) | SGLang commit `99420f1ad6be9c46c4b953b60d09c37ba66c63a8`; checkpoint layer-45 tensor names from `manifest.json` (no `hc_` tensors: plain residuals) |
| `w8_pack.py`, `embed_w8.g53` of `ref_real.py` | the packing rule of the Windows pair's packer (peak / 127 and w / s in F64, F32 scale, round half to even, non-finite refused), written in numpy apart from `src/core/glm53/w8.cu` | the seeded matrix's digest is pinned in `w8_pack.py`; on the real embedding (revision above, prompt code-11-high's 51 tokens) the BF16 bits of `embed_w8.g53`'s streams, little-endian, have sha256 `711edd78d2f95b2b12c55fb4fcddc748b336d2c3ec79dce642b00a147280237d`; `embed.g53`'s have `40b9cc098d38fb64a728b3a48d4c30d8019b18acc3e1363662ca4b0958c86681` |
| `ref_real.py` NVFP4 product form (design note section 7, change 5; section 8, items 5-7) | read from the serving code, not run: vLLM `csrc/quantization/fp4/nvfp4_blockwise_moe_kernel.cu` (ElementAccumulator float, default LinearCombination epilogue, BF16 out, per-expert alpha), `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py` (backend order: TRT-LLM-gen first on the SM100 class; FlashInfer CUTLASS, then vLLM CUTLASS on the SM120 class), `experts/cutlass_moe.py` (SwiGLU in F32, one BF16 rounding, torch combine); FlashInfer cutlass fused MoE (`cutlass_fused_moe_kernels.cuh`: GEMM1 BF16 out, F32 SwiGLU, finalize forms) and `trtllm_fused_moe_runner.cu` (fused activation, E2M1 GEMM1 output) | vLLM `e35ab41175cb6e8d11b00fa041bc8e0118a00a04`; FlashInfer `a0c02d18e87c845150fd8ed321db1aa47a8bb43c` (vLLM pins flashinfer-python 0.7.7, the same lines); CUTLASS v4.8.1 |

Reproduce: `python3 tests/glm53/ref_layers.py --write` (numpy, seed 20261218, ~1 min on one CPU core);
`python3 tests/glm53/ref_layers.py` re-derives and compares bit for bit.
`python3 tests/glm53/text_refs.py <checkpoint files>` (tokenizers and jinja2) rewrites `text/`; `ragon-glm53-text-tests`
(ctest `glm53_chat_template`, `glm53_tokenizer`) compares the engine with it.

Cross-check against the upstream functions (2026-12-18, CPU torch, the modeling file above with the same sha256,
loaded into transformers 5.16.1; six imports the file needs and 5.16.1 lacks were stubbed, one of them,
`build_attention_mask_from_topk`, on the DSA path, where the dense case equals a causal mask). The fixtures' own
weights and inputs were fed to the upstream modules and the outputs compared:

- In F32 (the port's `bf16()` set to the identity) every layer agrees with upstream to about 1e-7 relative: mHC
  bit for bit, the KDA core (output 2.5e-7, state 2e-7), router weights 1.2e-7 with sums 2.5, MoE, MLA dense.
- In BF16 the fixtures differed from upstream at five places when this cross-check ran; each one, patched into the
  port, made that layer equal to upstream bit for bit. The port has since taken 1-4 (it rounds where upstream
  rounds), and 5 stays a tie order, the one upstream picks with `deterministic=True`. Since then its MLA attention
  is the absorbed form with F32 scores of the serving kernels (design note section 7, changes 2 and 3), so MLA
  layers no longer equal upstream's eager attention bit for bit; their norms (4) still round as upstream does:
  1. KDA: upstream rounds `sigmoid(b_proj(x))` (beta) to BF16; the port keeps it F32 (layer error 0.57 %).
  2. MoE: upstream rounds `silu(gate)` to BF16 before the product with `up`, in the routed and the shared expert.
  3. MoE: upstream rounds each expert's weighted output to BF16 and accumulates in BF16 in expert order
     (`index_add_`); the port accumulates in F32 (with 2 and 3: output error 0.81 %, 128 BF16 steps).
  4. MLA: `Glm5NextTextRMSNorm` computes `bf16(w * bf16(norm(x)))`, two roundings, for the q_a and kv_a norms;
     the port rounds once (dense error 0.69 %, the latent one BF16 step off).
  5. Indexer ties: at t=15 and t=20 three pooled groups score exactly 0 and `torch.topk` leaves their order
     undefined; upstream picked groups {0,2}, the port {0,1}. With `deterministic=True` upstream picks the port's
     lower-index-first order at all 23 positions.
- Not compared: the cached decode path (stepped output, recurrent and conv state).

`ref_draft.py` reuses `mla_layer` and `moe`: in `draft.npz` the MoE and the MLA norms round where upstream rounds
(differences 2-4 taken) and the MLA attention is the absorbed form above.
