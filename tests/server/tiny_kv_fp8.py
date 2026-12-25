"""--kv-fp8 on a real server: answers read from the FP8 KV cache are right. The control gives the one FP8 layer scales
that round every key and value to zero: its answers must be wrong, or the cache was not read as FP8. The answer walks
records all over the prompt (tiny_recall.py). Run with RAGON_SERVE_BIN."""

import json

import pytest

from tiny_recall import cycle, prompt, walk, write_target
from tiny_serve import complete, serve

LENGTH, TOKENS = 640, 120
FLAGS = ["--sessions", 1, "--batch", 1, "--max-context", 1024, "--prefix-kv-mb", 0]


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("kv-fp8")
    # The first and the last full-attention layer always read BF16: the lookup is in the one between them.
    write_target(path, 1024, blank_around=True)
    return path


# The FP8 copy of whole pages, each read rounded alone, and the cache without pages.
@pytest.mark.parametrize("flags, env, mirror", [
    ([], {}, True), ([], {"RAGON_KV_FP8_MIRROR": "0"}, False), (["--no-kv-pages"], {}, False),
], ids=["mirror", "rounded", "flat"])
def test_answers_from_the_fp8_cache(target, tmp_path, flags, env, mirror):
    cases = [cycle(seed) for seed in range(3)]
    right = [(walk(records, TOKENS), "length", TOKENS) for records in cases]
    for scale in (1.0, 1e9):  # keys and values are far below FP8's 448; at 1e9 the smallest code is above them all
        scales = tmp_path / f"scales-{scale:g}.json"
        scales.write_text(json.dumps({"k_scale": [scale] * 3, "v_scale": [scale] * 3, "source": "test"}))
        with serve(target, *FLAGS, *flags, "--kv-fp8", "--kv-fp8-scales", scales, env=env) as client:
            answers = [complete(client, prompt(records, LENGTH, seed), TOKENS) for seed, records in enumerate(cases)]
            log = client.log()
        assert "kv-fp8: E4M3 reads in 1 of 3 full-attention layers" in log
        assert ("kv-fp8: E4M3 page mirror" in log) == mirror
        if scale == 1.0:
            assert answers == right
        else:
            assert all(got[0] != want[0] for got, want in zip(answers, right)), "the FP8 scales changed nothing"
