# The rented GLM-5.3-Flash reference and its noise floor

`prompts.jsonl`: 60 public prompts (20 short, 20 code, 10 long context from 3K to 31K tokens, 10 with tools and a
forced tool call), each with the token count and SHA-256 of its rendering by the model's published chat template at
reasoning effort low and high. Long contexts are public-domain books (Project Gutenberg, header and licence footer
removed) and this repository's own source at fd37dc3. All 60 renderings have exactly the prompt token count that
both providers report.

`rented.jsonl.gz`: greedy answers of the rented model (temperature 0, top_p 1, seed 1234), three repeats per
prompt and effort at each of two providers, Pareto (pinned) and CoreWeave, both NVFP4: 720 answers, 442 distinct.
Each distinct answer holds its token ids (the provider's text rebuilt through the chat template; for 600 of 720
answers the id count equals the provider's completion-token count, the rest are tool calls and spelled-out words),
the captures that gave it and one logprob window. The first line is the meta record compare.py reads (near-tie bound,
stop ids, settings). Re-capture: tests/tools/glm53_ref (about 0.15 USD for all 720 calls).

## What the providers allow
- Thinking cannot be switched off ("Reasoning is mandatory"): the two settings are reasoning effort low and high.
- Pareto returns top-20 logprobs for answer tokens only (not for thinking); CoreWeave refuses top-k logprobs and
  returns the chosen token's only. Pareto's chosen token is the top-1 of its own list at all 19,524 positions, and
  CoreWeave never chose a token below p = 0.1: both decode greedily.
- A tool with properties but no required parameter is rendered one token shorter than the published template renders
  it, at both providers (7 of 7 probes; a tool without properties matched; the model's copy of the tool block shows
  the same JSON, so the cause is not visible); the set gives every tool a required parameter.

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
