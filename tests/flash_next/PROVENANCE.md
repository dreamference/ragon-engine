# Fixtures of Qwen3.8-Flash-Next's layers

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

- `tiny_layers.safetensors`: two small whole layers with seeded weights, written by
  `make_layer_fixtures.py OUT` from the same model code: a DeltaNet layer with the n-gram table's injection, and a
  sparse-attention layer whose budget of 32 tokens is passed at token 36 of 60. The streams after each layer, the ten
  experts of every token and the key groups it reads. The experts' NVFP4 matrices read inputs rounded to NVFP4 under the
  checkpoint's input scales (`round4.*`): scale byte E4M3 of the block's largest value over 6, values to E2M1, ties to
  even, one rounding. That is the format's definition, not a server's code: a server that takes BF16 inputs and
  multiplies by a rounded reciprocal can end one code away, so equal bits with a server are not shown by these files.
- `chat.json`: conversations as the checkpoint's own `chat_template.jinja` renders them (revision
  `c7905098299b9db92f4fa6814759be6e609632f7`, sha256 `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`), written by
  `make_chat.py CHAT_TEMPLATE_JINJA OUT`. That template and the `tokenizer.json` beside it are byte for byte
  Qwen3.8-27B's (`tests/server/qwen38_text`).
- Ranges of the checkpoint's own layers are not here: `gather_table_rows.py CHECKPOINT CHECKPOINT/table_rows.safetensors`,
  then one of these, and the layer tests take the directory and OUT:
  - `double_layers.py alone CHECKPOINT OUT LAST`: single layers in float64 from given streams, every token. The published code
    in float32 is off these by more than 2^-9 of a stream's rms in a third to nine tenths of the tokens, because
    activations are rounded to 4 and 8 bits on the way into the packed matrices. `over.I`: how many of its tokens are off
    by that, choose other experts, and read other key groups; the kernels may not have more. `half.I`: the median token's distance;
    the kernels' may be twice that.
  - `double_layers.py chain CHECKPOINT OUT FIRST LAST STREAMS_IN STREAMS_OUT`: a range without that rounding, for kernels built with
    `mxfp8_round`, `nvfp4_round` and `moe_round` copying their input. Float64, float32 and the kernels all start from the
    same float32 streams. Each layer is also run alone, from the float64 streams before it: every value finite and every
    token within 2^-9, but for at most two of 2,600 that took another expert or key group. The test names each with its ids and the gap
    between them in float64, which must be a tie: at most 2^-14 of the token's largest value (`flash_next_range_rule.hpp`).
    Over the whole range such a tie moves all later tokens, in the published float32 as in the kernels, and no earlier one:
    so the tokens before the first are held to 2^-9 after every layer. For six tokens, wherever they lie, `worst` is the
    bound: how far the published float32's worst token gets from float64 after each layer. `out.logits.bound` is the same
    for their logits, at least 2^-9.
  - `double_layers.py routers CHECKPOINT OUT OUT2`: that file with float64's router values and key groups' scores of every token
    and layer, which the Metal test takes the gaps from: a kernel's own values would vouch for the choice they caused. The test needs OUT2.
  - `double_layers.py margin CHECKPOINT OUT LAYER:TOKEN`: float64's own gap at such a token.
- `whole_model.py on CHECKPOINT OUT TEXT.json ...`: the first tokens a run of the three stages must give, all 48 layers and the
  head by the published code with the rounding of activations. Float64 names the token; float32, and both with the streams
  in BF16 between the stages, show what arithmetic alone does to its lead. A token whose lead is not larger than that
  cannot judge a kernel. `off` leaves the rounding out and gives the logits of `double_layers.py chain` again.
  `ragon-mac-stage-turn` runs the three stages one after the other on one Mac; the split over three Macs must give its digests.
  `first_tokens.py` compares the two and ends with 1 when anything differs.
