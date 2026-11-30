# Contributing to ragon-engine

Thank you for your interest. Two things to know before you open a pull request:

1. **Every contributor signs the [Contributor License Agreement](CLA.md) once.** A check on each pull request
   asks for it, and the pull request cannot be merged until it is signed. The agreement lets Dreamference
   relicense the code (for example, to offer it under terms other than the AGPL), which keeps the project's
   ownership simple. You keep the copyright in what you write.
2. **The engine is C++20 and CUDA, built with GCC 13 and CMake.** See [specs/README.md](specs/README.md) for the design and
   the build rules. Builds and tests run on a DGX Spark (GB10, `sm_121`).

Bugs and ideas are welcome as issues, no agreement needed.

## How we change the engine

Eight rules. Each says what a change must do and why; the ones a machine can check are checked, and the review
checklist below covers the rest.

1. **A change deletes the mechanism it supersedes.** One rule for every case: no special cases, no environment
   variables or flags kept "just in case", no dead code or dead data left loaded. Every switch is one more path that
   the tests run only half the time. A switch needed for a measurement is named in the plan, and the same change
   removes it, or the pull request lists it under "to delete" with an owner.
2. **A fixed rule with measured feedback comes first.** A cleverer estimator or heuristic replaces it only after an
   A/B shows that it beats the simple rule, and the pass rule of that A/B is written down before measuring. A
   heuristic without its A/B is a guess that every later change has to work around.
3. **Layers.** frontend (HTTP API, chat template, tokenizer, grammars, tools) -> engine (requests, scheduling,
   memory, cache) -> model -> operators -> kernels; each depends only on the layer below it, plus the platform's
   runtime headers. New code does not reach across layers. `tools/check_layers.py` checks every quoted include (ctest
   `layers`, and CI against the pull request's base); the 11 crossings of 30 November 2026 are listed in
   `tools/layer_exceptions.txt`, and that list only shrinks: a new crossing fails, and so does a line whose crossing
   is gone. A new source file gets its layer in `LAYERS` in the same script.
4. **Two kinds of test, both required for a change that touches output.** The quick check needs no model weights
   and runs anywhere, CI included: `cmake --build build --target check`. The real-model check runs the model against
   pinned references: token-exact output on the pinned prompts, the image-understanding fixture, and the record of
   the weights as loaded: `cmake --build build --target validate`, on the box [docs/validate.md](docs/validate.md)
   names for each platform. Tests assert behaviour (the tokens, the bytes, what a caller sees), not implementation.
5. **The serving benchmark and the memory-pressure gate are release gates.** A change to scheduling, memory or
   cache states, with numbers, what it does under memory pressure and with several simultaneous requests
   ([docs/serving-gate.md](docs/serving-gate.md)).
6. **Release notes lead with what the user gets**, in one plain line per change: "A long conversation answers
   again in 0.4 s after an hour away", not "the paged KV evictor gained an LRU tier". A pull request's summary line
   is written the same way.
7. **Every benchmark number is reproducible.** With the number come the box, the build (commit), the model files
   (repository and revision), the prompts, the repetitions and the one command that re-runs it, and whether the
   output agreed with the reference.
8. **Comments give the rule, its reason and one number, and cite nothing outside the repository.** A reader of the
   code has the repository, not the chat, the ticket or the paper it came from. `src/core/draft_guard.hpp` is the
   model: the guard switches the drafter off below 1.5 tokens per step, because a speculative step costs 1.11-1.12
   plain steps (95.3 against 84.9 ms at 4K), so below that the drafter loses.

## Review checklist

Before asking for review, and when reviewing:

- [ ] What does this change replace, and is the old path deleted? Any new switch is named with its removal (rule 1).
- [ ] A new heuristic comes with its A/B against the simple rule, and the pass rule predates the measurement (rule 2).
- [ ] `layers` passes and `tools/layer_exceptions.txt` did not grow; a new file has its layer (rule 3).
- [ ] `check` passes. A change to output also passes `validate` on each platform it touches, or says which platform
      job runs it (rule 4).
- [ ] A change to scheduling, memory or cache gives its numbers under memory pressure and with several requests
      (rule 5).
- [ ] The summary line says what the user gets (rule 6).
- [ ] Each benchmark number names box, build, model files, prompts, repetitions, the command, and agreement with
      the reference (rule 7).
- [ ] Each new comment gives a rule, its reason and a number, and links nothing outside the repository (rule 8).
