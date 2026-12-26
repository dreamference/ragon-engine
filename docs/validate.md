# The two kinds of test

CONTRIBUTING.md, rule 4: a change that touches output passes both.

## check: no model weights, any box

```
cmake -S . -B build-check -DCMAKE_CUDA_COMPILER=
cmake --build build-check --target check -j 4
```

These are the commands CI runs (`.github/workflows/check.yml`). Without a CUDA compiler the build holds only the host
half: the scheduler's and the server's policies, the fair-pairing gate, the serving gate's pass rule, the layer check and
its own test, and the validate comparator's test (10 tests, about 2 s). On a GPU box, a plain `cmake -S . -B build` adds the GPU unit tests,
which still need no weights: `--target check` runs all 27 there. Every test that is not a validate test is labelled
`check`, so a new test is a check test unless it says otherwise.

The advisor's tests need OpenSSL 3, nlohmann_json 3, Python 3.11, ssh-keygen, PCRE2 and ICU. A build that has to leave
some of them out names each one when it is configured, and CTest shows each one as Skipped. With a CUDA compiler, and in
`scripts/build_windows_hip.ps1`, a missing OpenSSL or nlohmann_json ends the configuration instead.

## validate: the real model against pinned references

```
cmake --build build --target validate          # ctest -L validate: validate.py --platform gb10 --build build
tests/validate/validate.py --platform gb10 --build build [--model DIR] [--record]
```

The pinned set is `tests/validate/pinned.json`:

| check | what is compared | input |
| --- | --- | --- |
| `text` | the token ids of each prompt, greedy, 64 tokens, every token | `tests/validate/prompts.jsonl` (6 prompts: completion, code, chat with and without thinking, German, numpy) |
| `vision` | the token ids of the image-understanding fixture | `tests/validate/vision.jsonl` (`bench/vision/images/chart.png`) |
| `weights` | the record of the weights as loaded: one line per tensor, name, dtype, shape, bytes, SHA-256 | the platform's loader |

The model is the repository and revision the manifest names for the platform, read from the Hugging Face cache
unless `--model` is given. The references live in `tests/validate/<platform>/{text,vision,weights}.txt`, with
`recorded.json` (box, build, model, date). `--record` writes them on the platform's box; they are reviewed and
committed like code, and a change that moves them says why in its description.

A check fails, never skips, when its command is not defined, the model is absent, the tool fails, the reference is
missing or the output differs; the failure names the first differing token.

## Which box runs each platform

Each platform has one validate box, a machine of the release train assigned to that role (the release tooling holds
the assignment, so the repository names no machine); the references are recorded there and compared there.

| platform | tools | state on 6 December 2026 |
| --- | --- | --- |
| `gb10` | `ragon-run` (`text`, `vision`), `ragon-tensor-hash` (`weights`) | references recorded in `tests/validate/gb10/` |
| `mac` | the Metal branch's runner | commands and references to add with the Metal branch |
| `windows` | the HIP branch's `ragon-run` and `ragon-tensor-hash` | commands and references to add with the HIP branch |

The weights record: `ragon-tensor-hash` writes each tensor as the loader reads it from the checkpoint. The record of
the weights as loaded, after the loader repacks them for the device, is the step after that; until a platform defines
its `weights` command, that check fails with "no weights command".
