# The rented GLM-5.3-Flash reference: rung f noise floor, version 2 (across providers)

Rung f's pass rule version 2 (docs/glm53-advisor-seq.md, section 7, owner ruling 12-19 22:11Z) judges the noise floor
across providers: each capture of `rented.jsonl.gz` is held out and judged with compare.py's rule against only the other
provider's 3 captures (a Pareto capture against the 3 CoreWeave captures, and the reverse), pinned to that provider, a
logprob window kept only when it came from one of those 3 captures. Computed on the reference alone, before the
engine's confirmatory run. NOISE.md's leave-one-out section (F0 = 32.17) is the version 1 floor and stays as it was.

## Rung f calibration, version 2 (f2x, across providers)

2026-12-19, reference sha256 ded309d059b186bba9043fc20ad252893fd4cb17f91d48747310bc4bddb6efae:

    compare.py --cross-provider --refs tests/glm53/ref/rented.jsonl.gz --tokenizer <model>/tokenizer.json --noise-md tests/glm53/ref/NOISE-v2.md

The command appends this section to the --noise-md file: a re-run adds a second one.

Each of the 6 captures of the 120 items is held out and judged with compare.py's rule against only the other provider's
captures (pinned to that provider; a logprob window kept only when it came from one of them). BUG items per held-out
capture: coreweave:0 44, coreweave:1 42, coreweave:2 43, pareto:0 92, pareto:1 88, pareto:2 92. Statuses over the 720
roles: BUG 401, MATCH 161, NEAR_TIE 138, SEEN 20. F0x = 66.83; the f3x bound F0x + 2.33 * sqrt(F0x * (1 - F0x / 120)) =
79.51 (the engine passes f3x when Fex is at most this). D0x in tokens (the median over the roles of the held-out
capture's agreement length): min 0, quartiles 11.625 / 20.25 / 30, max 137.

| prompt | D0x high | D0x low |
|---|---|---|
| code-00 | 6 | 107 |
| code-01 | 25 | 50 |
| code-02 | 11 | 137 |
| code-03 | 5 | 20.5 |
| code-04 | 65 | 21 |
| code-05 | 16 | 55 |
| code-06 | 9 | 2.5 |
| code-07 | 3 | 27 |
| code-08 | 25 | 23 |
| code-09 | 8 | 90 |
| code-10 | 18 | 8 |
| code-11 | 14 | 24 |
| code-12 | 11 | 65 |
| code-13 | 50 | 11.5 |
| code-14 | 18 | 8 |
| code-15 | 23 | 107 |
| code-16 | 4 | 3.5 |
| code-17 | 74 | 61 |
| code-18 | 1 | 119 |
| code-19 | 23 | 37 |
| long-00 | 33 | 49 |
| long-01 | 20 | 23 |
| long-02 | 19.5 | 20 |
| long-03 | 23 | 47 |
| long-04 | 27.5 | 35 |
| long-05 | 20 | 28 |
| long-06 | 16 | 13 |
| long-07 | 9 | 6 |
| long-08 | 22 | 22 |
| long-09 | 7 | 13 |
| short-00 | 11 | 0 |
| short-01 | 6 | 6 |
| short-02 | 30 | 16 |
| short-03 | 33 | 19 |
| short-04 | 26 | 38 |
| short-05 | 44 | 22 |
| short-06 | 111 | 26 |
| short-07 | 9 | 13 |
| short-08 | 38 | 26 |
| short-09 | 19 | 20 |
| short-10 | 1 | 23 |
| short-11 | 35 | 12 |
| short-12 | 34 | 16 |
| short-13 | 6 | 33 |
| short-14 | 33 | 20 |
| short-15 | 0 | 4 |
| short-16 | 46 | 19 |
| short-17 | 26 | 33 |
| short-18 | 37.5 | 30 |
| short-19 | 13 | 4 |
| tool-00 | 19 | 10 |
| tool-01 | 20 | 20 |
| tool-02 | 12 | 12 |
| tool-03 | 28 | 28 |
| tool-04 | 20 | 20 |
| tool-05 | 25 | 25 |
| tool-06 | 25 | 25 |
| tool-07 | 9 | 9 |
| tool-08 | 13 | 13 |
| tool-09 | 25 | 25 |
