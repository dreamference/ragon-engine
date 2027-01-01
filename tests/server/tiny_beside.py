"""One chat request alone and in a changing batch. Pass --beside-full for the whole matrix."""

import itertools
import json
import math
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pytest

from tiny_drafter import TWINS, blocks
from tiny_http import ids_of
from tiny_kv_pool import exact_prompt, gauges, request_body
from tiny_recall import SYMBOLS, cycle, prompt, write_drafter, write_target
from tiny_serve import serve


CONTEXT = 8192
TOKENS = 1024
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
LIGHTER_TWINS = TWINS[::2]
TIED_IDS = {ord(twin) for twin in TWINS if twin not in LIGHTER_TWINS}
RECORDS = blocks(1)
PREFIX = prompt(RECORDS, 4160, 37)
TAIL = dict(RECORDS)["A"] + "x" * 64
# Unlike the tool grammar, which leaves an argument's text free, this binds on every token: a row without its mask
# goes on with the walk instead of the next quote or comma.
SCHEMA = {"type": "array", "items": {"enum": list(SYMBOLS)}, "minItems": TOKENS}
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


@dataclass(frozen=True)
class Case:
    store: str
    draft: bool
    grammar: bool
    sampled: bool
    partners: int
    prefix: str
    host_draw: bool = False
    penalized_partners: bool = False
    schema: bool = False

    @property
    def plain_sampling(self):
        return self.sampled and not (self.draft or self.grammar or self.host_draw or self.schema)

    @property
    def pool_mb(self):
        if self.store == "tight":
            return 8 if self.partners == 1 else 12
        return 48

    def name(self):
        return "-".join((self.store, "draft" if self.draft else "plain", "tool" if self.grammar else "text",
                         "sample" if self.sampled else "greedy", str(self.partners), self.prefix)
                        + ("host-draw",) * self.host_draw + ("penalized-partners",) * self.penalized_partners
                        + ("schema",) * self.schema)


def pytest_generate_tests(metafunc):
    if "case" not in metafunc.fixturenames:
        return
    if metafunc.config.getoption("--beside-full"):
        cases = [Case(*args) for args in itertools.product(
            ("paged", "flat"), (False, True), (False, True), (False, True), (1, 3, 7), ("shared", "separate"))]
        # Repeat the shared-page arm with cascade disabled. A finite pool can also hold the subject
        # while an independently prefilling request waits; flat has the same arrivals and no page wait.
        cases.extend(Case("cascade-off", c.draft, c.grammar, c.sampled, c.partners, c.prefix)
                     for c in list(cases) if c.store == "paged" and c.prefix == "shared")
        cases.extend(Case("tight", *args, "separate") for args in itertools.product(
            (False, True), (False, True), (False, True), (1, 3, 7)))
        cases.append(Case("paged", False, False, True, 1, "shared", host_draw=True))
        cases.append(Case("paged", True, False, False, 3, "separate", penalized_partners=True))
    else:
        cases = [Case("paged", False, False, False, 1, "shared"),
                 Case("flat", True, True, True, 3, "separate"),
                 Case("paged", False, False, True, 1, "shared")]
    # Partners with other pages and other sampling settings than the subject: a row that takes either from its
    # neighbour shows here. Shared pages and equal settings would hide it.
    cases.append(Case("paged", False, False, False, 3, "separate", penalized_partners=True))
    cases.extend(Case("paged", draft, False, False, 3, "shared", schema=True) for draft in (False, True))
    metafunc.parametrize("case", cases, ids=Case.name)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("beside")
    write_target(path, CONTEXT, twins=TWINS)
    write_drafter(path / "drafter", twins=TWINS)
    write_target(path / "mixed", CONTEXT, twins=TWINS, lighter_twins=LIGHTER_TWINS)
    return path


def subject_body(client, case):
    body = {"model": client.model, "messages": [{"role": "user", "content": PREFIX + TAIL}],
            "max_tokens": TOKENS, "seed": 41, "temperature": int(case.sampled), "top_k": 2,
            "logprobs": True, "enable_thinking": False, "repetition_detection": False}
    if case.plain_sampling:
        body["temperature"] = 2
    if case.host_draw:
        # A nonzero penalty selects the full host row. It rounds away on both winning logits.
        body["presence_penalty"] = 1e-20
    if case.grammar:
        body.update(tools=[TOOL], tool_choice="required")
    if case.schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "symbols", "schema": SCHEMA}}
    return body


def response_rows(result, model):
    """The made tokenizer is one-to-one on bytes and added tokens. Chat reports the exact bytes at each step."""
    token_ids = {bytes([i]): i for i in range(256)}
    for entry in json.loads((model / "tokenizer.json").read_text())["added_tokens"]:
        token_ids[entry["content"].encode()] = entry["id"]
    choice, = result["choices"]
    rows = [(token_ids[bytes(e["bytes"])], e["logprob"]) for e in choice["logprobs"]["content"]]
    assert rows and len(rows) == result["usage"]["completion_tokens"]
    assert all(math.isfinite(score) and score <= 0 for _, score in rows)
    return rows, choice["finish_reason"]


def check_output(response, case):
    rows, _ = response
    assert len(rows) == TOKENS
    if case.grammar:
        # The function header uses only the made tokenizer's single-byte tokens.
        header = b"<tool_call>\n<function=lookup>"
        prefix = [token for token, _ in rows[:len(header) + 2]]
        while prefix and prefix[0] == ord("\n"):
            prefix.pop(0)
        assert prefix[:len(header)] == list(header), prefix
    elif case.schema:
        items = json.loads("".join(chr(token) for token, _ in rows).rpartition(",")[0] + "]")
        assert items and set(items) <= set(SYMBOLS), items
    else:
        following = dict(RECORDS)
        symbol = "A"
        for token, _ in rows:
            symbol = following[symbol]
            assert token in (ord(symbol), ord(TWINS[SYMBOLS.index(symbol)])), (token, symbol)
        if case.sampled:
            spellings = {chr(token) in TWINS for token, _ in rows}
            assert spellings == {False, True}, "seeded walk did not sample both spellings"
        if case.plain_sampling:
            assert any(chr(token) in LIGHTER_TWINS for token, _ in rows), "ranked pairs never sampled the lower logit"


def warm(client, ids, key):
    answer = client.post(TEXT, request_body(client, ids, 1), headers={"thread-id": key})
    return ids + ids_of(answer["choices"][0]["text"])


def prepare(client, case, count):
    body = subject_body(client, case)
    encoded = client.post("/tokenize", body)["tokens"]
    suffix = ids_of(TAIL)
    split = next(i for i in range(4096, len(encoded)) if encoded[i:i + len(suffix)] == suffix)
    parent = warm(client, encoded[:split], "parent")
    assert encoded[:len(parent)] == parent
    partners = []
    for i in range(count):
        key = f"partner-{i}"
        if case.prefix == "shared":
            start, records = parent, RECORDS
        else:
            records = cycle(i + 11)
            start = exact_prompt(records, split, i)
        ids = start + [ord("x")] * 64 + [ord(SYMBOLS[i + 1])]
        partners.append((key, request_body(client, ids, 192 + 8 * i, temperature=int(case.sampled),
                                           seed=101 + i, top_k=2, presence_penalty=int(case.penalized_partners)),
                         dict(records)))
    return body, partners


def check_partner(text, ask, following, case):
    """A partner's answer is known too: its own records, walked from its own symbol."""
    assert len(text) == ask["max_tokens"]
    symbol = chr(ask["prompt"][-1])
    seen = set()
    for token in text:
        symbol = following[symbol]
        twin = TWINS[SYMBOLS.index(symbol)]
        if case.sampled:
            assert token in (symbol, twin), (token, symbol)
        else:
            # Presence counts each generated spelling once. With both seen, greedy picks the lower ID again.
            expected = twin if case.penalized_partners and symbol in seen and twin not in seen else symbol
            assert token == expected, (token, expected)
        seen.add(token)


def decode_started(trace, offset, subject):
    """Wait for a complete subject decode record, including when a tool parser buffers its first text chunk."""
    with trace.open("rb") as stream:
        stream.seek(offset)
        pending = b""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            lines = (pending + stream.read()).split(b"\n")
            pending = lines.pop()
            if any(json.loads(line)["kind"] == "decode" for line in lines):
                return
            assert not subject.done(), "subject ended before the partners could be submitted"
            time.sleep(0.002)
    pytest.fail("the scheduler trace did not record the start of the subject's decode")


def run_requests(client, body, partners, trace, offset, case):
    waited = False
    with ThreadPoolExecutor(1 + len(partners)) as pool:
        subject = pool.submit(client.post, CHAT, body, headers={"thread-id": "subject"})
        if partners:
            decode_started(trace, offset, subject)
            barrier = threading.Barrier(len(partners))

            def partner(item):
                key, ask, _ = item
                barrier.wait(timeout=15)
                return client.post(TEXT, ask, headers={"thread-id": key})

            others = [pool.submit(partner, item) for item in partners]
            if case.store == "tight":
                while not subject.done():
                    state = gauges(client)
                    if state["num_queue_reqs"] and 0 < state["num_running_reqs"] < 8 and state["kv_pages_free"] < 64:
                        waited = True
                        break
            for (key, ask, following), future in zip(partners, others, strict=True):
                answer = future.result()
                assert answer["usage"]["completion_tokens"] == ask["max_tokens"]
                assert answer["choices"][0]["finish_reason"] == "length"
                check_partner(answer["choices"][0]["text"], ask, following, case)
                cached = answer["usage"]["prompt_tokens_details"]["cached_tokens"]
                assert (cached >= 4096) == (case.prefix == "shared"), (key, cached)
        return subject.result(), waited


def run_arm(model, tmp_path, case, count):
    trace = tmp_path / f"{case.name()}-{count}.steps"
    flags = ["--sessions", 9, "--batch", 8, "--max-context", CONTEXT, "--session-protect-seconds", 0,
             "--prefix-kv-mb", 0, "--prefill-chunk-contended", 1024, "--lookup", 0]
    if case.store == "flat":
        flags.append("--no-kv-pages")
    else:
        flags.extend(["--kv-pool-mb", case.pool_mb])
    if case.draft:
        flags.extend(["--draft", model / "drafter", "--draft-head", "full", "--draft-block", 8,
                      "--draft-off-below", 0, "--fanout-plain-above", 0])
    env = {"RAGON_STEP_TRACE": str(trace), "RAGON_CASCADE": "0" if case.store == "cascade-off" else "1"}
    with serve(model, *flags, env=env) as client:
        body, partners = prepare(client, case, count)
        before = gauges(client)
        assert before["sessions"] == 9 and (before.get("kv_pages_total", 0) > 0) == (case.store != "flat")
        deadline = time.monotonic() + 5
        while before["num_running_reqs"]:
            assert time.monotonic() < deadline, "fixture requests did not finish"
            before = gauges(client)
        offset = trace.stat().st_size
        result, waited = run_requests(client, body, partners, trace, offset, case)
        after = gauges(client)
        drafted = after["spec_drafted_tokens_total"] - before["spec_drafted_tokens_total"]
        assert (drafted > 0) == case.draft, drafted
        assert after.get("kv_pool_exhausted_total", 0) == 0, after
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] >= 4096
        if case.prefix == "shared":
            assert after["session_forks_total"] - before["session_forks_total"] == count + 1
    with trace.open("rb") as stream:
        stream.seek(offset)
        passes = [row for row in map(json.loads, stream) if row["kind"] == "decode"]
    # The first decoder is the subject; subsequent steps are matched by admission number even if a slot is reused.
    sid, admission, *_ = passes[0]["cand"][0]
    selected = [row for row in passes if sid in row["sessions"] and
                any(c[:2] == [sid, admission] for c in row["cand"])]
    widths = [len(row["sessions"]) for row in selected]
    peers = {number for row in selected for slot, number, *_ in row["cand"]
             if slot in row["sessions"] and number != admission}
    peak = max(widths)
    if case.store == "tight" and count:
        assert waited, "no partner observed waiting for pages while the subject was running"
        if count > 1:
            assert 1 < peak < count + 1 and len(peers) >= 2, (peak, peers)
    else:
        assert peak == count + 1, (peak, count, trace)
        assert widths[0] == widths[-1] == 1, "partners must start and finish inside the subject's decode"
    evidence = {"peak": peak, "peers_decoded_beside": len(peers), "page_wait": waited, "drafted": int(drafted),
                "evictions": int(after.get("kv_session_evictions_total", 0) - before.get("kv_session_evictions_total", 0)),
                "skipped_for_pages": sum(c[2] == 2 for row in passes for c in row["cand"])}
    # Prefill emits token 0. A decode pass can deliver several tokens, up to the request limit.
    token_widths = [1]
    for row in selected:
        token_widths.extend([len(row["sessions"])] * row["tokens"][row["sessions"].index(sid)])
    response = response_rows(result, model)
    assert len(token_widths) >= len(response[0])
    return response, evidence, token_widths[:len(response[0])]


@pytest.fixture(scope="module")
def isolated():
    return {}


def compare(alone, beside):
    a, a_finish = alone
    b, b_finish = beside
    pairs = list(zip(a, b))
    different = [i for i, (x, y) in enumerate(pairs) if x[0] != y[0]]
    different.extend(range(len(pairs), max(len(a), len(b))))
    # Only scores of the same token following the same history are comparable. Scores are binary32 on the server.
    same_history = pairs[:different[0] if different else len(a)]
    ulps = [abs(bits(x[1]) - bits(y[1])) for x, y in same_history]
    max_ulps = max(ulps, default=0)
    status = ("different tokens" if different else "different scores" if max_ulps > 4
              else "last bits" if max_ulps else "equal")
    first = different[0] if different else next((i for i, u in enumerate(ulps) if u), None)
    return {"result": status, "tokens": [len(a), len(b)], "finish": [a_finish, b_finish],
            "different_ids": len(different), "different_scores": sum(bool(u) for u in ulps),
            "same_history": len(same_history), "different_scores_all": sum(x[1] != y[1] for x, y in pairs),
            "max_ulps": max_ulps, "first": first,
            "alone": a[first] if first is not None and first < len(a) else None,
            "beside": b[first] if first is not None and first < len(b) else None}


def bits(score):
    # All log probabilities are nonpositive. Taking magnitudes also makes +0 and -0 equal.
    return struct.unpack("!I", struct.pack("!f", abs(score)))[0]


def test_subject_beside_partners(model, tmp_path, case, isolated):
    if case.plain_sampling:
        model = model / "mixed"
    key = case.store, case.pool_mb, case.draft, case.grammar, case.sampled, case.host_draw, case.schema
    if key not in isolated:
        isolated[key] = run_arm(model, tmp_path, case, 0)[0]
    beside, evidence, widths = run_arm(model, tmp_path, case, case.partners)
    diff = compare(isolated[key], beside)
    first = diff["first"]
    measurement = {"case": case.name(), **evidence, **diff,
                   "first_width": widths[first] if first is not None and first < len(widths) else None}
    (tmp_path / "subject.json").write_text(json.dumps({"measurement": measurement,
                                                       "isolated": isolated[key], "loaded": beside, "widths": widths}))
    print("BESIDE " + json.dumps(measurement), flush=True)
    check_output(isolated[key], case)
    check_output(beside, case)
    assert diff["finish"][0] == diff["finish"][1], diff
    assert diff["max_ulps"] <= 4, diff
    if diff["different_ids"]:
        # Identical embeddings keep the walk and its scores comparable after either spelling. Only a joint
        # draw from an equal pair may differ. The ranked pairs still check the request's own seeded draw.
        assert case.plain_sampling, diff
        for (a, pa), (b, pb), width in zip(isolated[key][0], beside[0], widths, strict=True):
            assert pa == pb, (a, pa, b, pb)
            if a != b:
                assert width > 1 and (a in TIED_IDS or b in TIED_IDS), (a, b, width)
