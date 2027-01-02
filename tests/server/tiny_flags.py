"""What ragon-serve's flags and variables change on a started server. Each start takes several that do not disturb each
other; each is judged by an answer, a count, the step trace or what the engine says it set up.
Run with RAGON_SERVE_BIN and RAGON_CUDA_WATCH (the library of tests/cuda_watch.cpp)."""

import base64
import json
import os
import re
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from tiny_http import write_adapter
from tiny_kv_pool import REJECTED, gauges
from tiny_recall import ANSWER, HIDDEN, SYMBOLS, VOCAB, Tensors, cycle, prompt, walk, write_drafter, write_target
from tiny_serve import complete, serve

KEY, OTHER = "tiny-key-5f1d", "tiny-key-77aa"
CONTEXT, LENGTH = 16384, 640
PAIR = 600  # the id of "12", which only the checkpoint's own pattern leaves whole
# A grey JPEG of 64 x 64.
JPEG = ("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABsSFBcUERsXFhceHBsgKEIrKCUlKFE6PTBCYFVlZF9VXVtqeJmBanGQc1tdhbWGkJ6j"
        "q62rZ4C8ybqmx5moq6T/wAALCABAAEABAREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAI"
        "AQEAAD8AAAAAAAAAAAAAAAAAAAAAAP/Z")


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    path = tmp_path_factory.mktemp("flags")
    write_target(path, CONTEXT)
    write_drafter(path / "drafter")
    tokenizer = json.loads((path / "tokenizer.json").read_text())
    tokenizer["model"]["vocab"]["12"] = PAIR
    tokenizer["model"]["merges"] = ["1 2"]
    (path / "tokenizer.json").write_text(json.dumps(tokenizer))
    for name in ("first", "second", "third"):
        write_adapter(path / "library" / name)
    return path


def flags(sessions: int, *more) -> list:
    return ["--sessions", sessions, "--batch", sessions, "--max-context", CONTEXT, "--prefix-kv-mb", 0, *more]


def at_once(client, cases, tokens: int, before: str = "") -> None:
    """Every case is asked at the same time and answered right. `before`: for each case, see walk."""
    befores = before or [""] * len(cases)
    texts = [prompt(records, LENGTH, seed, befores[seed]) for seed, records in enumerate(cases)]
    ready = threading.Barrier(len(texts))

    def ask(text):
        ready.wait(timeout=20)
        return complete(client, text, tokens)

    with ThreadPoolExecutor(len(texts)) as pool:
        assert list(pool.map(ask, texts)) == [
            (walk(records, tokens, befores[seed]), "length", tokens) for seed, records in enumerate(cases)]


def steps(trace) -> list:
    return [json.loads(line) for line in trace.read_text().splitlines()]


def long_prompt_beside(client, streams: int, length: int) -> None:
    """A prompt of `length` tokens is read while `streams` requests decode; every answer is right."""
    started = [threading.Event() for _ in range(streams)]

    def stream(seed):
        text = ""
        body = {"model": client.model, "prompt": prompt(cycle(seed), LENGTH, seed), "max_tokens": 4000,
                "temperature": 0, "repetition_detection": False, "stream": True}
        with client.open_stream("/v1/completions", body) as lines:
            for line in lines:
                if line.startswith(b"data: {"):
                    text += "".join(choice["text"] for choice in json.loads(line[6:])["choices"])
                    started[seed].set()
        return text

    with ThreadPoolExecutor(streams) as pool:
        decoding = [pool.submit(stream, seed) for seed in range(streams)]
        assert all(event.wait(30) for event in started)
        answer = complete(client, prompt(cycle(9), length, 9), 20)
        assert [future.result() for future in decoding] == [walk(cycle(seed), 4000) for seed in range(streams)]
    assert answer == (walk(cycle(9), 20), "length", 20)


def adapter_route(client, action: str, name: str, key: str | None):
    headers = {} if key is None else {"Authorization": f"Bearer {key}"}
    return client.request(f"/v1/{action}_lora_adapter", {"lora_name": name}, headers=headers)


# One adapter beside the base in a batch, or two. The key comes from the variable, or from the flag over the variable.
@pytest.mark.parametrize("together, key_flag", [(False, []), (True, ["--api-key", KEY])], ids=["variable", "flag"])
def test_key_keepalive_and_adapter_limits(target, tmp_path, together, key_flag):
    trace = tmp_path / "steps"
    env = {"RAGON_API_KEY": OTHER if key_flag else KEY, "RAGON_KEEPALIVE_SECONDS": "7", "RAGON_STEP_TRACE": str(trace)}
    with serve(target, *flags(2, "--keepalive-seconds", 3, "--lora-library", target / "library", "--max-loaded-loras", 2,
                              "--max-loras-per-batch", 3 if together else 2, *key_flag), env=env) as client:
        assert client.get("/v1/models")["data"][0]["marks_every_s"] == 7
        for key in (None, "wrong", *([OTHER] if key_flag else [])):
            status, answer = adapter_route(client, "load", "first", key)
            assert status == 401 and answer["error"]["code"] == "invalid_api_key", (key, answer)
        assert [adapter_route(client, "load", name, KEY)[0] for name in ("first", "second")] == [200, 200]
        status, answer = adapter_route(client, "load", "third", KEY)
        assert status == 400 and "holds 2 adapters" in answer["error"]["message"], answer

        def ask(case):
            seed, name = case
            return client.post("/v1/completions", {
                "model": f"{client.model}+{name}", "prompt": prompt(cycle(seed), LENGTH, seed), "max_tokens": 1500,
                "temperature": 0, "repetition_detection": False})["choices"][0]["text"]

        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(ask, enumerate(("first", "second")))) == [walk(cycle(seed), 1500) for seed in (0, 1)]
        assert adapter_route(client, "unload", "first", KEY)[0] == adapter_route(client, "load", "third", KEY)[0] == 200
    assert any(len(step["sessions"]) == 2 for step in steps(trace) if step["kind"] == "decode") == together


SAID = {"--graphs": "step graphs on", "--pdl": "programmatic dependent launch on",
        "--attn-bulk": "attention: bulk-copy tiles", "--prefill-bf16": "prefill: BF16 DeltaNet intermediates"}


def watched(log, **more) -> dict:
    """The environment of a server whose kernel launches are written to `log`."""
    return {"LD_PRELOAD": os.environ["RAGON_CUDA_WATCH"], "CUDA_WATCH_LOG": str(log), **more}


def launched(log) -> tuple:
    """Whether the attention kernels that ran were the bulk-copy ones, a set: both answers in it mean that both kinds
    ran. And whether any other kernel was launched with programmatic dependent launch: the load launches without it."""
    kernels = [line.split(maxsplit=1) for line in log.read_text().splitlines()]
    tiles = [re.search(r"attention_(?:mma|mma_seqs|shared|suffix)_kernelI(?:Li\d+E){3}Lb([01])E", name)
             for _, name in kernels]
    bulk = {found[1] == "1" for found in tiles if found}
    return bulk, any(attributes == "1" for attributes, name in kernels if "attention_" not in name)


@pytest.mark.parametrize("on", [False, True], ids=["default", "on"])
def test_kernel_choices_leave_the_answers(target, tmp_path, on):
    """The engine says which of these it runs, with the drafter's default tree, and runs the kernels that --attn-bulk and
    --pdl name; --draft-bf16 and --attn-prefetch only have to leave the answers."""
    more = [*SAID, "--draft-bf16", "--attn-prefetch", 0] if on else []
    with serve(target, *flags(2, "--draft", target / "drafter", "--draft-head", "full", *more),
               env=watched(tmp_path / "kernels")) as client:
        at_once(client, [cycle(1), cycle(2)], 200)
        assert client.get("/spec_stats")["accepted"] > 0
        assert {flag: text in client.log() for flag, text in SAID.items()} == dict.fromkeys(SAID, on)
    assert launched(tmp_path / "kernels") == ({on}, on)


def three_answers(client) -> list:
    """The status and the text, or the error, of three requests one after the other."""
    out = []
    for seed in (3, 5, 6):
        status, body = client.request("/v1/completions", {
            "model": client.model, "prompt": prompt(cycle(seed), LENGTH, seed), "max_tokens": 160, "temperature": 0,
            "repetition_detection": False})
        out.append((status, body["choices"][0]["text"] if status == 200 else body))
    return out


THREE = [(200, walk(cycle(seed), 160)) for seed in (3, 5, 6)]


@pytest.mark.parametrize("flag, variable", [([], "1"), (["--attn-bulk"], "0")], ids=["variable-on", "variable-off"])
def test_the_variable_decides_over_attn_bulk(target, tmp_path, flag, variable):
    """RAGON_ATTN_BULK wins over the flag for the kernels and for the drafts alike: the bulk-copy attention verifies
    chains, the other one trees."""
    bulk = variable == "1"
    with serve(target, *flags(1, "--draft", target / "drafter", "--draft-head", "full", "--draft-off-below", 0,
                              "--lookup", 0, *flag),
               env=watched(tmp_path / "kernels", RAGON_ATTN_BULK=variable)) as client:
        assert three_answers(client) == THREE
        stats = client.get("/spec_stats")
        assert stats["accepted"] > 0 and (stats["tree_steps"] == 0) == bulk, stats
        assert (SAID["--attn-bulk"] in client.log()) == bulk
    assert launched(tmp_path / "kernels")[0] == {bulk}


def test_a_failed_graph_capture_leaves_the_answers(target, tmp_path):
    """A launch fails while the first verify is captured, the second capture after the draft's. The step and the requests
    after it run without graphs."""
    with serve(target, *flags(1, "--draft", target / "drafter", "--draft-head", "full", "--draft-off-below", 0,
                              "--lookup", 0, "--graphs"),
               env=watched(tmp_path / "kernels", CUDA_WATCH_FAIL_CAPTURE="2")) as client:
        answers = three_answers(client)
        assert "step graphs off: capturing the verify failed" in client.log()
        assert answers == THREE
        assert client.get("/spec_stats")["accepted"] > 0


@pytest.mark.parametrize("capture, what", enumerate(("draft", "verify", "commit state", "commit"), 1))
def test_a_failed_capture_of_a_batch_leaves_its_answers(target, tmp_path, capture, what):
    """Two sessions draft together and one capture of their first step fails: that step and the ones after it give both
    their answers. Every symbol names both its neighbours, so the recurrent state alone tells which way the walk goes.
    The C library overwrites what the server frees (with its thread cache off: what goes there stays as it was), so a
    step that still uses it does not pass by luck."""
    ways = [cycle(3), cycle(5)]
    before = "".join(key for way in ways for key, value in way if value == SYMBOLS[0])
    with serve(target, *flags(2, "--draft", target / "drafter", "--draft-head", "full", "--draft-off-below", 0,
                              "--lookup", 0, "--graphs"),
               env=watched(tmp_path / "kernels", CUDA_WATCH_COUNT_FROM="draft_qk_rope_seqs_kernel",
                           CUDA_WATCH_FAIL_CAPTURE=str(capture),
                           GLIBC_TUNABLES="glibc.malloc.perturb=165:glibc.malloc.tcache_count=0",
                           RAGON_COMMIT_STATE_BATCH="0", RAGON_COMMIT_DRAFT_BATCH="0")) as client:
        try:
            at_once(client, [way + [(value, key) for key, value in way] for way in ways], 400, before)
        finally:
            assert f"step graphs off: capturing the {what} failed" in client.log()
        stats = client.get("/spec_stats")
        assert stats["accepted"] > 0 and stats["batched_steps"] > 20, stats


def write_sparse_head(directory) -> None:
    """The output weights of the sixteen symbols, in the factors the drafter's sparse head reads."""
    directory.mkdir()
    t = Tensors()
    t.bf16("us", [VOCAB, 256], {ord(symbol) * 256 + i: 1.0 for i, symbol in enumerate(SYMBOLS)})
    t.bf16("vt", [256, HIDDEN], {i * HIDDEN + ANSWER + i: 1.0 for i in range(16)})
    t.add("fixed", "I32", [1], struct.pack("<i", 0))
    t.write(directory)


def test_sparse_head_and_lookup_limits(target, tmp_path):
    write_sparse_head(tmp_path / "head")
    with serve(target, *flags(2, "--draft", target / "drafter", "--draft-off-below", 0, "--sparse-head-dir",
                              tmp_path / "head", "--sparse-head-dynamic", 32, "--sparse-head-batch", 1, "--lookup", 2,
                              "--lookup-min", 10000)) as client:
        assert " + 32 chosen rows per step" in client.log()
        at_once(client, [cycle(1)], 200)
        alone = client.get("/spec_stats")
        assert alone["sparse_steps"] > 0 and alone["accepted"] > 0, alone
        at_once(client, [cycle(2), cycle(3)], 400)
        both = client.get("/spec_stats")
    # Two that draft in one step are more than --sparse-head-batch: they take the full head.
    grown = {name: both[name] - alone[name] for name in ("steps", "sparse_steps", "batched_steps")}
    assert grown["batched_steps"] > 20 and grown["sparse_steps"] < grown["steps"] / 10, grown
    assert both["lookup_steps"] == 0, both


def test_a_contended_chunk_eviction_branch_and_pretokenizer(target, tmp_path):
    trace = tmp_path / "steps"
    with serve(target, *flags(2, "--side-prefill", 0, "--prefill-chunk-contended", 64, "--session-protect-seconds", 0,
                              "--branch-checkpoint-min", 64, "--pretokenizer", "checkpoint"),
               env={"RAGON_STEP_TRACE": str(trace)}) as client:
        assert client.post("/tokenize", {"prompt": "12"})["tokens"] == [PAIR]
        assert gauges(client)["prefill_chunk_contended"] == 64
        long_prompt_beside(client, 1, 4096)

        def cached(seed, more="", **key):
            usage = client.post("/v1/completions", {
                "model": client.model, "prompt": prompt(cycle(seed), LENGTH, seed) + more, "max_tokens": 1,
                "temperature": 0, **key})["usage"]
            return usage["prompt_tokens_details"]["cached_tokens"]

        # The second prompt moves its conversation on; the third leaves it at the end of the first.
        assert [cached(11), cached(11, "x" * 80) > 0, cached(11, "y" * 80) >= LENGTH - 64] == [0, True, True]
        # A conversation with a key, the oldest of two, makes room for a third at once.
        agent = {"prompt_cache_key": "agent"}
        assert [cached(12, **agent), cached(13), cached(14), cached(12, **agent)] == [0, 0, 0, 0]
    left = [step["left"][0] for step in steps(trace) if step["kind"] == "chunk" and step["left"][0] > 0]
    cuts = [a - b for a, b in zip(left, left[1:]) if a > b]
    assert cuts.count(64) > 20 and "side_launch" not in {step["kind"] for step in steps(trace)}, cuts


def test_side_chunks_take_their_share(target, tmp_path):
    """With the floor switched off by the variable, five decode passes run between two chunks beside two streams."""
    trace = tmp_path / "steps"
    with serve(target, *flags(3, "--side-share", 5, "--decode-floor", 10_000_000),
               env={"RAGON_DECODE_FLOOR": "off", "RAGON_STEP_TRACE": str(trace)}) as client:
        long_prompt_beside(client, 2, 12000)
    rows = [step for step in steps(trace) if step["kind"] in ("side_launch", "side_finish", "hold", "floor")]
    kinds = {row["kind"] for row in rows}
    assert "hold" in kinds and "floor" not in kinds, kinds
    gaps = [b["pass"] - a["pass"] for a, b in zip(rows_of(rows, "side_finish"), rows_of(rows, "side_launch")[1:])]
    assert gaps and all(5 <= gap < 16 for gap in gaps), gaps


def rows_of(rows, kind) -> list:
    return [row for row in rows if row["kind"] == kind]


@pytest.mark.parametrize("wide", [0, 1])
def test_many_streams_draft_with_their_block(target, tmp_path, wide):
    """Eight streams are more than 64 / --draft-block: each drafts a block of three. Every draft is wrong: the guard
    stops drafting among them only with --draft-off-wide 1, and --fanout-gang-above 0 never reads two prompts
    together."""
    trace = tmp_path / "steps"
    with serve(target, *flags(8, "--draft", target / "drafter", "--draft-head", "full", "--draft-block", 12,
                              "--tree", 0, "--lookup", 0, "--draft-off-below", 20, "--draft-off-wide", wide,
                              "--fanout-draft-block", 3, "--fanout-gang-above", wide),
               env={"RAGON_STEP_TRACE": str(trace)}) as client:
        at_once(client, [REJECTED] * 8, 300)
        stats = client.get("/spec_stats")
    rows = steps(trace)
    full = [step["rows"] for step in rows if step["kind"] == "decode" and len(step["sessions"]) == 8]
    assert full and {3} <= {row for step in full for row in step} <= {1, 3}, full[:5]
    assert ("joint" in {step["kind"] for step in rows}) == bool(wide)
    assert (stats["drafter_off_steps"] > stats["steps"]) == bool(wide), stats


def write_tower(directory) -> None:
    """The target with a vision tower of zeros, in a file of its own."""
    hidden, inter, merged, v = 1152, 4304, 4608, "model.visual."
    shapes = {"patch_embed.proj.weight": [hidden, 1536], "patch_embed.proj.bias": [hidden],
              "pos_embed.weight": [48 * 48, hidden], "merger.norm.weight": [hidden], "merger.norm.bias": [hidden],
              "merger.linear_fc1.weight": [merged, merged], "merger.linear_fc1.bias": [merged],
              "merger.linear_fc2.weight": [5120, merged], "merger.linear_fc2.bias": [5120]}
    for i in range(27):
        for name, shape in {"norm1": [hidden], "norm2": [hidden], "attn.qkv": [3 * hidden, hidden],
                            "attn.proj": [hidden, hidden], "mlp.linear_fc1": [inter, hidden],
                            "mlp.linear_fc2": [hidden, inter]}.items():
            shapes |= {f"blocks.{i}.{name}.weight": shape, f"blocks.{i}.{name}.bias": shape[:1]}
    write_target(directory, CONTEXT)
    (directory / "model.safetensors").rename(directory / "model-1.safetensors")
    Tensors().write(directory, holes={v + name: shape for name, shape in shapes.items()})
    (directory / "model.safetensors").rename(directory / "model-2.safetensors")
    weights = {}
    for name in ("model-1.safetensors", "model-2.safetensors"):
        with (directory / name).open("rb") as stream:
            weights |= dict.fromkeys(json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0])), name)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))


def png(side: int) -> str:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = (b"\0" + b"\x80" * (3 * side)) * side
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")).decode()


@pytest.fixture(scope="module")
def seeing(tmp_path_factory):
    path = tmp_path_factory.mktemp("seeing")
    write_tower(path)
    return path


@pytest.mark.parametrize("decoder", ["cpu", "gpu"])
def test_pictures(seeing, decoder):
    """A picture of 512 x 512 takes 256 tokens, and 64 once it may have only 65,536 pixels. nvJPEG is opened for the
    first JPEG that --jpeg-decoder gpu decodes."""
    small = decoder == "cpu"
    more = ["--vision-max-pixels", 65536, "--vision-cache-mb", 3] if small else []
    with serve(seeing, *flags(1, "--vision", "on", "--jpeg-decoder", decoder, *more)) as client:
        def tokens(*urls):
            parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
            answer = client.post("/v1/chat/completions", {
                "model": client.model, "max_tokens": 1, "temperature": 0,
                "messages": [{"role": "user", "content": [*parts, {"type": "text", "text": "a"}]}]})
            return answer["usage"]["prompt_tokens"]

        assert f"embedding cache {3 if small else 512} MB" in client.log()
        one = tokens("data:image/png;base64," + png(256))
        assert tokens("data:image/png;base64," + png(512)) - one == (0 if small else 192)
        assert tokens("data:image/jpeg;base64," + JPEG) == one
        with open(f"/proc/{client.proc.pid}/maps") as maps:
            assert ("libnvjpeg" in maps.read()) == (not small)
