# Provenance of the GLM-5.3-Flash test references

| File | Derived from | Identity |
|---|---|---|
| `manifest.json` | the 33 safetensors shard headers of `nvidia/GLM-5.3-Flash-NVFP4` (read by HTTP range requests, no weights downloaded) and its `model.safetensors.index.json` | model repository revision `1d00738646cbb0c6d0a9eb403dac5f366f1473a7`; index sha256 `ec3c50055c6bdd8360f86745e7f203440419f824310ea3ced81609aac20e8313`; config.json sha256 `41db2811023b40ba4c8f8bbba88bce7dff377af51ecd18b32469a2a07064ebaf` |
| `config.json` | the checkpoint's config.json, copied unchanged | sha256 `41db2811023b40ba4c8f8bbba88bce7dff377af51ecd18b32469a2a07064ebaf` |
| `ref_layers.py`, `fixtures/*.npz` | a numpy port of the text-model functions of `transformers/models/glm5_next/modeling_glm5_next.py`: `Glm5NextTextHyperConnection`, `recurrent_kimi_delta_attention`, `chunk_kimi_delta_attention`, `Glm5NextTextForgetGate`, `Glm5NextTextRMSNormGated`, `Glm5NextTextLinearAttention.forward`, `Glm5NextTextIndexer`, `select_compression_indices`, `Glm5NextTextAttention.forward`, `Glm5NextTextTopkRouter`, `Glm5NextTextExperts`, `Glm5NextTextMLP`, `Glm5NextTextDecoderLayer.forward`; two deliberate departures, the serving kernels' form (ruling 6): MLA attention absorbed (q through kv_b's key rows into the latent, the result through its value rows) with scores and softmax in F32 and P rounded to BF16 (upstream expands every cached token and rounds the scores to BF16) | transformers commit `6829bfa6a398c5c0cfab26a4f652586c2a2641c2` (2026-12-17); file sha256 `7402e4992be6b4803007fb677218c458817d41c2bec7970f0d4cd10950442483` |
| `text/tokens.jsonl`, `text/chat.jsonl`, `text/decode.jsonl` | `text_refs.py`: token ids and detokenized text from the Hugging Face `tokenizers` library (0.23.3) on the checkpoint's `tokenizer.json`; chat renderings from its `chat_template.jinja` by jinja2 (3.1.6) in transformers' environment (trim_blocks, lstrip_blocks), with the engine's decisions named per case | `tokenizer.json` sha256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`; `chat_template.jinja` sha256 `34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891`; `generation_config.json` EOS ids 154820, 154827, 154829 |

Reproduce: `python3 tests/glm53/ref_layers.py --write` (numpy, seed 20261218, ~1 min on one CPU core);
`python3 tests/glm53/ref_layers.py` re-derives and compares bit for bit.
`python3 tests/glm53/text_refs.py <checkpoint files>` (tokenizers and jinja2) rewrites `text/`; `ragon-glm53-text-tests`
(ctest `glm53_chat_template`, `glm53_tokenizer`) compares the engine with it.

Not yet done (owner of the next step: the engine lane): the port is checked by its own invariants (chunked KDA
equals the recurrence to 1e-9, sparse DSA equals dense inside the budget, Sinkhorn converges, router weights sum
to 2.5); a one-off cross-check of the port against the upstream functions themselves needs torch on a box where
installing it in a scratch environment is allowed, and its result belongs in this file.
