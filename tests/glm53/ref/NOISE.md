# The rented GLM-5.3-Flash reference and its noise floor

`prompts.jsonl`: 60 public prompts (20 short, 20 code, 10 long context from 3K to 31K tokens, 10 with tools and a
forced tool call), each with the token count and SHA-256 of its rendering by the model's published chat template at
reasoning effort low and high, rendered as transformers renders it (trim_blocks, lstrip_blocks). Long contexts are public-domain books (Project Gutenberg, header and licence footer
removed) and this repository's own source at fd37dc3. All 60 renderings have exactly the prompt token count that
both providers report.

`rented.jsonl.gz`: greedy answers of the rented model (temperature 0, top_p 1, seed 1234), three repeats per
prompt and effort at each of two providers, Pareto (pinned) and CoreWeave, both NVFP4: 720 answers, 442 distinct.
Each distinct answer holds its token ids (the provider's text rebuilt through the chat template; for 660 of 720
answers the id count equals the provider's completion-token count; the rest are CoreWeave's tool calls, which it
counts 2 to 5 tokens lower, and spelled-out words),
the captures that gave it and one logprob window. The first line is the meta record compare.py reads (near-tie bound,
stop ids, settings). Re-capture: tests/tools/glm53_ref (about 0.15 USD for all 720 calls).

## What the providers allow
- Thinking cannot be switched off ("Reasoning is mandatory"): the two settings are reasoning effort low and high.
- Pareto returns top-20 logprobs for answer tokens only (not for thinking); CoreWeave refuses top-k logprobs and
  returns the chosen token's only. Pareto's chosen token is the top-1 of its own list at all 19,524 positions, and
  CoreWeave never chose a token below p = 0.1: both decode greedily.
- Both providers render the chat template the way transformers does (trim_blocks, lstrip_blocks): the prompt
  token counts of all 60 prompts at both efforts equal the providers' usage.prompt_tokens.

## Noise floor: the rented model does not repeat itself
### Agreement

| class | effort | Pareto 3/3 same | CoreWeave 3/3 same | Pareto modal == CoreWeave modal |
|---|---|---|---|---|
| code | high | 0/20 | 7/20 | 0/20 |
| code | low | 0/20 | 13/20 | 2/20 |
| long | high | 0/10 | 0/10 | 0/10 |
| long | low | 0/10 | 1/10 | 2/10 |
| short | high | 2/20 | 10/20 | 2/20 |
| short | low | 5/20 | 14/20 | 7/20 |
| tool | high | 9/10 | 10/10 | 8/10 |
| tool | low | 10/10 | 10/10 | 7/10 |

### First divergences between distinct answers

| pair | kind | n | max gap | median gap | thinking / answer |
|---|---|---|---|---|---|
| coreweave repeats | boundary | 7 | - | - | 0 / 0 |
| coreweave repeats | lower_bound | 89 | 3.235 | 0.115 | 2 / 87 |
| coreweave repeats | none | 71 | - | - | 62 / 9 |
| pareto repeats | boundary | 12 | - | - | 0 / 0 |
| pareto repeats | exact | 210 | 4.125 | 0.375 | 2 / 208 |
| pareto repeats | none | 198 | - | - | 170 / 28 |
| pareto v coreweave | boundary | 31 | - | - | 0 / 0 |
| pareto v coreweave | exact | 217 | 4.625 | 0.500 | 6 / 211 |
| pareto v coreweave | lower_bound | 204 | 3.253 | 0.250 | 7 / 197 |
| pareto v coreweave | none | 425 | - | - | 375 / 50 |

Near-tie bound T = 4.6250 nats (largest exact gap). Pareto windows where the chosen token was not the top-1 of its own list: 0.

### Exact gaps (largest first)

| prompt | effort | pair | token | gap | region | ref token | other token |
|---|---|---|---|---|---|---|---|
| code-17 | low | pareto v coreweave | 38 | 4.6250 | answer | ',' | ']' |
| code-19 | low | pareto v coreweave | 29 | 4.1250 | answer | ' $(' | ' main' |
| code-19 | low | pareto repeats | 29 | 4.1250 | answer | ' $(' | ' main' |
| code-04 | high | pareto v coreweave | 65 | 3.1250 | answer | ' let' | ' (' |
| long-04 | low | pareto v coreweave | 36 | 2.7500 | answer | ' uses' | ' can' |
| code-18 | low | pareto repeats | 24 | 2.6250 | answer | '):\n' | ':' |
| short-12 | high | pareto v coreweave | 31 | 2.6250 | answer | '(n' | ' ×' |
| short-12 | high | pareto repeats | 31 | 2.6250 | answer | '(n' | ' ×' |
| code-12 | low | pareto v coreweave | 65 | 2.5000 | answer | ' n' | ' i' |
| code-19 | low | pareto v coreweave | 29 | 2.3750 | answer | ' $(' | ' main' |
| code-19 | low | pareto repeats | 29 | 2.3750 | answer | ' $(' | ' main' |
| long-00 | high | pareto v coreweave | 10 | 2.3750 | answer | ' close' | ' past' |
| long-04 | high | pareto repeats | 24 | 2.3750 | answer | ' introduces' | ' visits' |
| long-05 | low | pareto v coreweave | 20 | 2.3750 | answer | ' a' | ' Weight' |
| long-05 | low | pareto v coreweave | 20 | 2.3750 | answer | ' a' | ' Weight' |
| short-04 | high | pareto repeats | 27 | 2.3750 | answer | ' morning' | ' day' |
| short-11 | high | pareto v coreweave | 23 | 2.3750 | answer | ' (' | ' meaning' |
| short-19 | high | pareto v coreweave | 14 | 2.0625 | answer | ' rooft' | ' red' |
| code-00 | low | pareto v coreweave | 107 | 2.0000 | answer | ' and' | ' with' |
| short-09 | high | pareto repeats | 18 | 2.0000 | answer | ' other' | ' alternative' |
| long-02 | low | pareto v coreweave | 13 | 1.8750 | answer | ' describing' | ' in' |
| long-02 | low | pareto v coreweave | 13 | 1.8750 | answer | ' describing' | ' in' |
| long-02 | low | pareto repeats | 13 | 1.8750 | answer | ' describing' | ' in' |
| long-04 | low | pareto v coreweave | 34 | 1.8750 | answer | ' before' | ',' |
| code-00 | low | pareto v coreweave | 107 | 1.7500 | answer | ' and' | ' with' |

Median first divergence (token) between two answers to the same prompt: Pareto repeats 21.5 (low) / 15 (high),
CoreWeave repeats 34 / 27, Pareto against CoreWeave 19 / 13. At the same prefix one Pareto repeat gave ',' -0.01 and
']' -4.64, the next ']' -0.43 and ',' -1.05 (code-17, low): the spread is far beyond rounding noise.

Calibration of compare.py's rule on the provider itself: with Pareto's third repeat as the "engine" and the other
five answers as the reference, 46 of 120 prompts are BUG (27 with no logprobs at the divergence, which is the
thinking text, 10 lower bounds, 9 token-boundary cases); CoreWeave's third repeat against the other five gives 21 BUG.

## Rung f calibration (f2, leave-one-out)

2026-12-18:

    compare.py --leave-one-out --refs tests/glm53/ref/rented.jsonl.gz --tokenizer <model>/tokenizer.json --noise-md tests/glm53/ref/NOISE.md

The command appends this section to the --noise-md file: a re-run adds a second one.

Each of the 6 captures of the 120 items plays the engine against the other 5 with compare.py's rule. BUG items per
held-out capture: coreweave:0 23, coreweave:1 16, coreweave:2 21, pareto:0 47, pareto:1 40, pareto:2 46. F0 = 32.17; the
f3 bound F0 + 2.33 * sqrt(F0 * (1 - F0 / 120)) = 43.47 (the engine passes f3 when Fe is at most this). D0 in tokens (the
median over the roles of the held-out capture's agreement length): min 2, quartiles 20 / 34.75 / 81.875, max 385.5.

| prompt | D0 high | D0 low |
|---|---|---|
| code-00 | 137.5 | 246 |
| code-01 | 25 | 188.5 |
| code-02 | 183 | 137 |
| code-03 | 131.5 | 159 |
| code-04 | 66 | 100 |
| code-05 | 238 | 90.5 |
| code-06 | 385.5 | 338 |
| code-07 | 136 | 87 |
| code-08 | 25 | 49.5 |
| code-09 | 76 | 245.5 |
| code-10 | 20 | 222.5 |
| code-11 | 14 | 155.5 |
| code-12 | 85 | 284.5 |
| code-13 | 50 | 53.5 |
| code-14 | 21 | 196 |
| code-15 | 285.5 | 107 |
| code-16 | 317.5 | 201 |
| code-17 | 93.5 | 61 |
| code-18 | 2 | 207.5 |
| code-19 | 37 | 85 |
| long-00 | 42 | 49 |
| long-01 | 20 | 40 |
| long-02 | 34 | 35 |
| long-03 | 29 | 47 |
| long-04 | 28.5 | 41 |
| long-05 | 38 | 41 |
| long-06 | 23 | 13 |
| long-07 | 37 | 34.5 |
| long-08 | 22 | 40 |
| long-09 | 10 | 13 |
| short-00 | 11 | 6 |
| short-01 | 6 | 6 |
| short-02 | 30 | 16 |
| short-03 | 51 | 19 |
| short-04 | 38.5 | 45 |
| short-05 | 51 | 50 |
| short-06 | 111 | 26 |
| short-07 | 16 | 33.5 |
| short-08 | 109.5 | 67.5 |
| short-09 | 27 | 21 |
| short-10 | 34 | 23 |
| short-11 | 47.5 | 17.5 |
| short-12 | 81.5 | 82 |
| short-13 | 45 | 33 |
| short-14 | 64 | 20 |
| short-15 | 26.5 | 31 |
| short-16 | 72 | 19 |
| short-17 | 29 | 57 |
| short-18 | 37.5 | 30 |
| short-19 | 14 | 20 |
| tool-00 | 19 | 15.5 |
| tool-01 | 20 | 20 |
| tool-02 | 17.5 | 17.5 |
| tool-03 | 28 | 28 |
| tool-04 | 20 | 20 |
| tool-05 | 25 | 25 |
| tool-06 | 25 | 25 |
| tool-07 | 14 | 14 |
| tool-08 | 13 | 13 |
| tool-09 | 25 | 25 |

The 46 in the paragraph above is one role (pareto:2) and reproduces here; the rule's worked example (F0 = 46, so
Fe <= 58) took that one role for F0. Averaged over the 6 roles as the rule defines it, F0 is 32.17 and the bound 43.47.
Agreement length: compare.py's first-divergence token in the capture the answer follows longest, or the whole answer
when it agrees to the end. No held-out capture is TRUNCATED.
