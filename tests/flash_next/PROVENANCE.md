# Fixtures of the DeltaNet block of Qwen3.8-Flash-Next

Written by `tests/tools/flash_next/make_fixtures.py` from the published model code (transformers 5.27.1,
`modeling_qwen4_exp.py`, sha256 `9ed655aaff545e7d0d42587c5824ab595fe9864cca94cff78a476dc42848e04b`), in float32, with
the MXFP8 projections' weights as the checkpoint packs them and their inputs rounded to the same format.

- `tiny.safetensors`: a small block with seeded weights, four different streams in, 12 tokens in chunks of 7, 1, 3, 1.
  Also activation rounding (`round.*`) and the n-gram table's row numbers (`ngram.*`).
- `layer0.safetensors`: layer 0 of `Qwen3.8-Flash-Next-NVFP4`, revision `6c01ac378d22f6652c9f392c87700496eca8e5dc`, on
  600 tokens in chunks of 512, 85, 1, 1, 1: the block's output and the four injection weights of 12 rows. A stream after
  the block is the token's embedding plus the output times the stream's weight; the script checks that this is exact.
  The weights are not here: the tests take the checkpoint's directory.

`make_fixtures.py tiny OUT`, `make_fixtures.py layer0 CHECKPOINT OUT`.
