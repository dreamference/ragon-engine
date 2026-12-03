#!/usr/bin/env python3
"""Identical-output checker: a fixed request schedule against a running server, recorded per label, then every
label's outputs compared with a reference label's. Output neutrality (automatic prefix sharing design §2.7, N1): at
temperature 0 and a fixed seed, a sharing feature switched on or off, or a different pool size, must not change one
token or logprob.

  ident.py run URL LABEL OUT [--suites base,share] [--long-tokens 100000] [--fillers 10] [--filler-tokens N]
                             [--no-images] [--model NAME] [--max-tokens 384]
  ident.py compare OUT [--ref LABEL] [--on LABEL,...]
  ident.py selftest      (CPU only: a stub server, two labels, 0 differ; then a planted difference must be found)

Suite `base` (eng-paged-ab-reps3, unchanged, so its recorded runs still compare): 8 chat prompts (deterministic
agent histories of about 2K, 8K and 30K tokens with fixed nonces x 2 instructions, plus 2 short), temperature 0,
seed 1234, thinking off, max 384 tokens, in three passes: `seq` one at a time streamed (text kept), `lp` one at a time
with logprobs (the token strings and their logprobs), `conc` the first 4 at once (batched decode).

Suite `share` (the design's extensions), each a scripted sequence whose every output is compared:
  midpage  /v1/completions with token ids: two prompts sharing 64*200 + 17 tokens (a match ending mid-page), then
           the first again;
  park     a --long-tokens conversation, then --fillers other conversations (so its slot and pages go to others: park,
           trim), a short return (the reply plus a short user turn, D + U < 2048: the window rung), another round of
           fillers, and a long return (a tool output of about 3K tokens: the end rung);
  forkmix  a 30K conversation forked three ways under one thread-id (true fork), the same conversation continued by
           a client without the header (automatic matching), half a round of fillers (partial eviction), then the
           first fork and the unkeyed client return;
  images   (unless --no-images; the server needs --vision on) the same text with two different images at one place
           (no hit past the image), then the first image again (a hit through it).
Each label's run also records /metrics before and after (pass `metrics`): the sharing counters of design §2.9.

Run the schedule once per arm against the same build and pool (`--auto-prefix` off and on, each server with
`--kv-pages --kv-pool-mb M`, M small enough that 10 fillers overflow it: --filler-tokens defaults to 1.5 x the pool's
positions / --fillers when the server reports ragon:kv_pages_total, else 20000). `compare` exits 1 when any stream
differs from the reference, and, for the labels in --on, when prefix_hit_tokens_total, kv_tail_evictions_total or
session_reattaches_total did not move, or kv_audit_violations_total did (so the check cannot pass vacuously). Usage
and cached-token counts are recorded, never compared: they are what sharing changes.
"""
import argparse
import base64
import hashlib
import http.server
import json
import os
import random
import re
import struct
import sys
import tempfile
import threading
import time
import urllib.request
import zlib

SEED, CPT = 1234, 3.0  # the sampling seed; characters per token of the synthetic histories
TOPICS = ["the retry policy", "the cache eviction order", "the error paths", "the config loader", "the test gaps",
          "the locking", "the public API", "the logging", "the memory use", "the start-up sequence"]
VERBS = ["Write a detailed review of", "Explain step by step", "Propose a refactor of", "List every risk in",
         "Write unit tests for", "Document", "Find the bugs in", "Describe a migration plan for"]
WORDS = ("request session cache token buffer queue worker config retry limit handler error state index offset page "
         "block stream reader writer parse value result count timeout lock thread pool entry table record file path "
         "update commit check flush merge split scope owner model layer").split()
SHARE_COUNTERS = ["ragon:prefix_hit_tokens_total", "ragon:prefix_hits_total", "ragon:kv_tail_evictions_total",
                  "ragon:kv_tail_evicted_tokens_total", "ragon:session_parks_total", "ragon:session_reattaches_total",
                  "ragon:reattach_reprefill_tokens_total", "ragon:prefix_state_drops_total",
                  "ragon:kv_audit_violations_total", "ragon:kv_session_evictions_total", "ragon:session_forks_total",
                  "ragon:session_evictions_total", "sglang:cached_tokens_total", "sglang:prompt_tokens_total",
                  "ragon:kv_pages_total"]
MUST_MOVE = ["ragon:prefix_hit_tokens_total", "ragon:kv_tail_evictions_total", "ragon:session_reattaches_total"]


# ---------------------------------------------------------------- synthetic prompts (bench/fanout's generator)

def history(target_tokens, nonce, chars_per_token=CPT):
    """A deterministic agent-like transcript of about target_tokens tokens; the nonce opens the system message."""
    rng = random.Random(int(hashlib.sha256(nonce.encode()).hexdigest()[:16], 16))
    msgs = [{"role": "system", "content": f"[run {nonce}] You are a coding agent working in a large repository. "
                                          "Answer precisely and keep going until the task is done."}]
    budget = int(target_tokens * chars_per_token)
    used, turn = len(msgs[0]["content"]), 0
    while used < budget:
        name = f"src/{rng.choice(WORDS)}_{rng.choice(WORDS)}_{turn}.py"
        user = f"Open {name} and tell me what {rng.choice(WORDS)} does."
        lines = []
        for i in range(rng.randint(30, 60)):
            a, b, c = rng.choice(WORDS), rng.choice(WORDS), rng.choice(WORDS)
            lines.append(f"    {a}_{b} = {c}.{rng.choice(WORDS)}({a}, {rng.randint(0, 999)})  # {b} {c} {i}")
        code = f"def {rng.choice(WORDS)}_{turn}({rng.choice(WORDS)}, {rng.choice(WORDS)}):\n" + "\n".join(lines)
        assistant = f"Here is {name}:\n```python\n{code}\n```\nIt updates the {rng.choice(WORDS)} {rng.choice(WORDS)}."
        msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        used += len(user) + len(assistant)
        turn += 1
    return msgs


def instructions(k, salt):
    rng = random.Random(salt)
    out, seen = [], set()
    while len(out) < k:
        v, t = rng.choice(VERBS), rng.choice(TOPICS)
        if (v, t) not in seen:
            seen.add((v, t))
            out.append(f"{v} {t} in the files above. Be thorough: at least 400 words, no summary at the end.")
    return out


def tool_output(target_tokens, nonce):
    """A long tool result (a file listing) as one user turn of about target_tokens tokens."""
    h = history(target_tokens, nonce)
    return "Tool output:\n" + "\n".join(m["content"] for m in h[2::2])[: int(target_tokens * CPT)]


def png(w, h, seed):
    """A small deterministic RGB PNG (no imaging library needed)."""
    rng = random.Random(seed)
    rows = b"".join(b"\0" + bytes(rng.randrange(256) for _ in range(3 * w)) for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- the client

class Client:
    def __init__(self, url, model, max_tokens):
        self.url, self.model, self.max_tokens = url.rstrip("/"), model, max_tokens

    def post(self, path, body, headers=None, on_line=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), h)
        with urllib.request.urlopen(req, timeout=3600) as r:
            if on_line is None:
                return json.load(r)
            for line in r:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    on_line(json.loads(line[6:]))
        return None

    def body(self, msgs, lp, max_tokens=None):
        b = {"model": self.model, "messages": msgs, "max_tokens": max_tokens or self.max_tokens, "temperature": 0,
             "seed": SEED, "stream": not lp, "stream_options": {"include_usage": True},
             "chat_template_kwargs": {"enable_thinking": False}}
        if lp:
            b.pop("stream_options")
            b["logprobs"] = True
        return b

    def chat(self, msgs, lp=False, max_tokens=None, thread=None):
        """One request: streamed text (lp False) or the chosen tokens and their logprobs (lp True)."""
        hdr = {"thread-id": thread} if thread else None
        b = self.body(msgs, lp, max_tokens)
        try:
            if lp:
                c = self.post("/v1/chat/completions", b, hdr)
                ch = c["choices"][0]
                content = (ch.get("logprobs") or {}).get("content") or []
                return {"text": ch["message"].get("content") or "", "tokens": [t.get("token") for t in content],
                        "lps": [t.get("logprob") for t in content], "finish": ch.get("finish_reason"),
                        "usage": c.get("usage")}
            rec = {"text": "", "deltas": [], "finish": None, "usage": None}
            t0 = time.monotonic()
            def on(d):
                if d.get("usage"):
                    rec["usage"] = d["usage"]
                for ch in d.get("choices") or []:
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
                    s = (ch.get("delta") or {}).get("content") or ""
                    if s:
                        rec.setdefault("first_s", round(time.monotonic() - t0, 4))
                        rec["text"] += s
                        rec["deltas"].append(s)
            self.post("/v1/chat/completions", b, hdr, on)
            rec["total_s"] = round(time.monotonic() - t0, 4)  # with first_s: the speed line of `compare`
            return rec
        except Exception as e:  # recorded; an error is a difference
            return {"error": f"{type(e).__name__}: {e}"[:300]}

    def complete(self, ids, max_tokens=64):
        b = {"model": self.model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "seed": SEED}
        try:
            c = self.post("/v1/completions", b)
            ch = c["choices"][0]
            return {"text": ch.get("text") or "", "finish": ch.get("finish_reason"), "usage": c.get("usage")}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"[:300]}

    def metrics(self):
        """Each wanted series summed over its labels; {} when the server has no /metrics."""
        out = {}
        try:
            with urllib.request.urlopen(self.url + "/metrics", timeout=10) as r:
                text = r.read().decode()
        except Exception:
            return out
        pat = re.compile(r'^([a-zA-Z_:]+)(\{[^}]*\})?\s+([-+0-9.eE]+)$')
        for line in text.splitlines():
            m = pat.match(line.strip())
            if m and m.group(1) in SHARE_COUNTERS:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
        return out


def model_of(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as r:
            return json.load(r)["data"][0]["id"]
    except Exception:
        return "default"


# ---------------------------------------------------------------- the schedule

def base_prompts():
    ps = []
    for size in (2000, 8000, 30000):
        h = history(size, f"ident/{size}")
        for j, instr in enumerate(instructions(2, size)):
            ps.append((f"h{size}-{j}", h + [{"role": "user", "content": instr}]))
    ps.append(("short-0", [{"role": "user", "content": "Write a Python function that merges two sorted lists, with a "
                                                       "docstring and three tests."}]))
    ps.append(("short-1", [{"role": "user", "content": "Explain how a B-tree insert splits nodes, step by step."}]))
    return ps


def suite_base(c, emit):
    ps = base_prompts()
    for name, m in ps:
        emit("seq", name, c.chat(m))
    for name, m in ps:
        emit("lp", name, c.chat(m, lp=True))
    res = {}
    th = [threading.Thread(target=lambda n=n, m=m: res.__setitem__(n, c.chat(m))) for n, m in ps[:4]]
    [t.start() for t in th]
    [t.join() for t in th]
    for name, _ in ps[:4]:
        emit("conc", name, res[name])


def fillers(c, emit, tag, n, tokens):
    """n other conversations of about `tokens` each (short answers): they take the slots and the pages."""
    for i in range(n):
        m = history(tokens, f"ident/fill-{tag}-{i}") + [{"role": "user", "content": instructions(1, i)[0]}]
        emit("fill", f"{tag}-{i}", c.chat(m, lp=True, max_tokens=16))


def follow(msgs, reply, user):
    return msgs + [{"role": "assistant", "content": reply.get("text", "")}, {"role": "user", "content": user}]


def suite_share(c, emit, a):
    nf, ft = a.fillers, a.filler_tokens
    # midpage: a match ending 17 tokens into a page.
    rng = random.Random(SEED)
    shared = [rng.randrange(1000, 100000) for _ in range(64 * 200 + 17)]
    tail_a = [rng.randrange(1000, 100000) for _ in range(2000)]
    tail_b = [rng.randrange(1000, 100000) for _ in range(2000)]
    emit("midpage", "a", c.complete(shared + tail_a))
    emit("midpage", "b", c.complete(shared + tail_b))
    emit("midpage", "a-again", c.complete(shared + tail_a))
    # park: a long conversation pushed out by fillers, then a short and a long return.
    conv = history(a.long_tokens, "ident/park") + [{"role": "user", "content": instructions(1, "park")[0]}]
    r1 = c.chat(conv, lp=True)
    emit("park", "turn1", r1)
    fillers(c, emit, "p1", nf, ft)
    conv2 = follow(conv, r1, "Now name the three riskiest lines, one sentence each.")
    r2 = c.chat(conv2, lp=True)
    emit("park", "return-short", r2)
    fillers(c, emit, "p2", nf, ft)
    conv3 = follow(conv2, r2, tool_output(3000, "ident/park-tool") + "\nWhat changed in this output?")
    emit("park", "return-long", c.chat(conv3, lp=True))
    # forkmix: true forks under one thread, an unkeyed client on the same conversation, partial eviction, returns.
    base = history(30000, "ident/fork") + [{"role": "user", "content": instructions(1, "fork")[0]}]
    p = c.chat(base, lp=True, thread="ident-fork")
    emit("forkmix", "parent", p)
    asks = instructions(4, "fork-asks")
    res = {}
    th = [threading.Thread(target=lambda i=i: res.__setitem__(i, c.chat(follow(base, p, asks[i]), lp=True,
                                                                          thread="ident-fork"))) for i in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    for i in range(3):
        emit("forkmix", f"fork-{i}", res[i])
    auto = follow(base, p, asks[3])
    ra = c.chat(auto, lp=True)
    emit("forkmix", "unkeyed", ra)
    fillers(c, emit, "f1", max(1, nf // 2), ft)
    emit("forkmix", "fork-0-return",
         c.chat(follow(follow(base, p, asks[0]), res[0], "Continue."), lp=True, thread="ident-fork"))
    emit("forkmix", "unkeyed-return", c.chat(follow(auto, ra, "Continue."), lp=True))
    # images: an image is part of the match (I1).
    if not a.no_images:
        def with_image(seed):
            url = "data:image/png;base64," + base64.b64encode(png(64, 64, seed)).decode()
            return [{"role": "user", "content": [
                {"type": "text", "text": "Here is a picture from the build dashboard."},
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Describe its colours and layout in detail."}]}]
        emit("images", "img-1", c.chat(with_image(1), lp=True, max_tokens=128))
        emit("images", "img-2", c.chat(with_image(2), lp=True, max_tokens=128))
        emit("images", "img-1-again", c.chat(with_image(1), lp=True, max_tokens=128))


def cmd_run(a):
    model = a.model or model_of(a.url)
    c = Client(a.url, model, a.max_tokens)
    m0 = c.metrics()
    if a.filler_tokens is None:
        pool = m0.get("ragon:kv_pages_total", 0) * 64
        a.filler_tokens = max(4000, min(60000, int(1.5 * pool / a.fillers))) if pool else 20000
    suites = a.suites.split(",")
    with open(a.out, "a") as f:
        def emit(ps, rid, rec):
            f.write(json.dumps({"label": a.label, "pass": ps, "id": rid, **rec}) + "\n")
            f.flush()
        t0 = time.time()
        if "base" in suites:
            suite_base(c, emit)
        if "share" in suites:
            suite_share(c, emit, a)
        emit("metrics", "run", {"before": m0, "after": c.metrics(), "seconds": round(time.time() - t0, 1),
                                "suites": suites, "filler_tokens": a.filler_tokens, "fillers": a.fillers,
                                "long_tokens": a.long_tokens})
    print("ident done", a.label, suites)


# ---------------------------------------------------------------- compare

def first_diff(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def compare(rows, ref=None, on=(), out=print):
    """Returns (streams compared, streams that differ, sharing check failures)."""
    by, labels, mets = {}, [], {}
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
        if r["pass"] == "metrics":
            mets[r["label"]] = r
            continue
        by.setdefault((r["pass"], r["id"]), {})[r["label"]] = r
    ref = ref or labels[0]
    tot = nd = 0
    for (ps, rid), d in sorted(by.items()):
        rr = d.get(ref)
        if not rr or rr.get("error"):
            out(f"  {ps} {rid}: no reference ({(rr or {}).get('error', 'missing')[:80]})")
            nd += 1
            continue
        for lb in labels:
            if lb == ref:
                continue
            tot += 1
            r = d.get(lb)
            if r is None or r.get("error"):
                nd += 1
                out(f"  {ps} {rid} {lb}: {'missing' if r is None else 'error ' + r['error'][:80]}")
                continue
            if rr.get("tokens") is not None and r.get("tokens") is not None:
                i = first_diff(rr["tokens"], r["tokens"])
                if i is not None:
                    nd += 1
                    out(f"  {ps} {rid} {lb}: tokens differ at {i} of {len(rr['tokens'])}/{len(r['tokens'])}: "
                        f"{rr['tokens'][i:i + 3]} vs {r['tokens'][i:i + 3]}")
                    continue
                if rr.get("lps") is not None and r.get("lps") is not None:
                    i = first_diff(rr["lps"], r["lps"])
                    if i is not None:
                        nd += 1
                        out(f"  {ps} {rid} {lb}: logprobs differ at token {i}: {rr['lps'][i]} vs {r['lps'][i]}")
                        continue
            i = first_diff(rr.get("text", ""), r.get("text", ""))
            if i is not None:
                nd += 1
                out(f"  {ps} {rid} {lb}: text differs at char {i}: {rr['text'][i:i + 20]!r} vs {r['text'][i:i + 20]!r}")
    out(f"compared {tot} streams against {ref}, {nd} differ")
    # Speed, from the streamed `seq` pass (each prompt new to the server, one at a time): read = prompt tokens over
    # the time to the first token, write = the tokens after the first over the time after it.
    for lb in labels:
        seq = [d[lb] for (ps, _), d in by.items() if ps == "seq" and lb in d and d[lb].get("first_s") and
               d[lb].get("usage")]
        if seq:
            rd = sum(r["usage"]["prompt_tokens"] for r in seq) / sum(r["first_s"] for r in seq)
            wr = sum(r["usage"]["completion_tokens"] - 1 for r in seq) / sum(r["total_s"] - r["first_s"] for r in seq)
            out(f"  {lb} speed (seq, {len(seq)} prompts): read {rd:.0f} tok/s, write {wr:.2f} tok/s")
    bad = 0
    for lb in labels:
        m = mets.get(lb)
        if not m:
            if lb in on:
                bad += 1
                out(f"  {lb}: no metrics row")
            continue
        delta = {k: m["after"].get(k, 0) - m["before"].get(k, 0) for k in set(m["after"]) | set(m["before"])}
        shown = ", ".join(f"{k.split(':')[1]} {delta[k]:g}" for k in SHARE_COUNTERS if k in delta and
                          not k.endswith("pages_total"))
        out(f"  {lb} metrics: {shown or 'none'}")
        if delta.get("ragon:kv_audit_violations_total", 0) != 0:
            bad += 1
            out(f"  {lb}: kv_audit_violations_total moved by {delta['ragon:kv_audit_violations_total']:g}")
        if lb in on:
            for k in MUST_MOVE:
                if not delta.get(k, 0) > 0:
                    bad += 1
                    out(f"  {lb}: {k} did not move (the schedule did not exercise sharing)")
    if on:
        out(f"sharing checks on {','.join(on)}: {bad} failed")
    return tot, nd, bad


def cmd_compare(a):
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    if a.labels:
        keep = a.labels.split(",")
        rows = [r for r in rows if r["label"] in keep]
    on = tuple(x for x in (a.on or "").split(",") if x)
    tot, nd, bad = compare(rows, a.ref, on)
    sys.exit(0 if tot > 0 and nd == 0 and bad == 0 else 1)


# ---------------------------------------------------------------- the CPU dry mode

class Stub(http.server.ThreadingHTTPServer):
    """A deterministic fake server: the reply is a function of the request's content only. `share` makes its
    /metrics report sharing (the counters move); `perturb` (pass id substring) changes one token of matching replies,
    as a broken cache would."""
    daemon_threads = True

    def __init__(self, share=False, perturb=None):
        super().__init__(("127.0.0.1", 0), StubHandler)
        self.share, self.perturb, self.n, self.lock = share, perturb, 0, threading.Lock()


class StubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        if self.path == "/v1/models":
            return self.reply(200, {"data": [{"id": "stub"}]})
        if self.path == "/metrics":
            k = s.n if s.share else 0
            text = "".join(f"{name}{{model_name=\"stub\"}} {v}\n" for name, v in [
                ("ragon:prefix_hit_tokens_total", 100 * k), ("ragon:kv_tail_evictions_total", k),
                ("ragon:session_reattaches_total", k), ("ragon:kv_audit_violations_total", 0),
                ("ragon:kv_pages_total", 0), ("sglang:prompt_tokens_total", 10 * s.n)])
            return self.reply(200, text.encode(), "text/plain")
        self.reply(404, {"error": "no route"})

    def do_POST(self):
        s = self.server
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with s.lock:
            s.n += 1
        key = json.dumps(b.get("messages", b.get("prompt")), sort_keys=True)
        rng = random.Random(hashlib.sha256(key.encode()).hexdigest())
        toks = [" " + rng.choice(WORDS) for _ in range(b.get("max_tokens", 16))]
        if s.perturb and s.perturb in key:
            toks[len(toks) // 2] = " PERTURBED"
        lps = [-round(rng.random(), 6) for _ in toks]
        usage = {"prompt_tokens": len(key) // 3, "completion_tokens": len(toks)}
        if self.path == "/v1/completions":
            return self.reply(200, {"choices": [{"text": "".join(toks), "finish_reason": "length"}], "usage": usage})
        if not b.get("stream"):
            content = [{"token": t, "logprob": l} for t, l in zip(toks, lps)]
            return self.reply(200, {"choices": [{"message": {"content": "".join(toks)}, "finish_reason": "length",
                                                 "logprobs": {"content": content}}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for t in toks:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": t}}]}).encode() + b"\n\n")
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}],
                                                 "usage": usage}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def cmd_selftest(a):
    """Runs the whole schedule (small sizes) against stubs: off and on must give 0 differ with the sharing checks
    passed; a stub that perturbs the park returns must be caught; an `on` label whose counters stay still must fail."""
    out = os.path.join(tempfile.mkdtemp(prefix="ident-selftest-"), "ident.jsonl")
    def arm(label, **kw):
        s = Stub(**kw)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        ns = argparse.Namespace(url=f"http://127.0.0.1:{s.server_address[1]}", label=label, out=out, model=None,
                                max_tokens=24, suites="base,share", long_tokens=3000, fillers=3, filler_tokens=1000,
                                no_images=False)
        cmd_run(ns)
        s.shutdown()
    arm("off")
    arm("on", share=True)
    arm("broken", share=True, perturb="Now name the three riskiest")
    rows = [json.loads(l) for l in open(out)]
    quiet = lambda *x: None
    ok = True
    tot, nd, bad = compare([r for r in rows if r["label"] in ("off", "on")], "off", ("on",))
    ok &= tot > 0 and nd == 0 and bad == 0
    _, nd2, _ = compare([r for r in rows if r["label"] in ("off", "broken")], "off", (), quiet)
    ok &= nd2 > 0
    _, _, bad3 = compare([r for r in rows if r["label"] in ("off", "on")], "on", ("off",), quiet)
    ok &= bad3 > 0
    print(f"selftest: {tot} streams off vs on, {nd} differ, {bad} sharing failures; planted difference found in "
          f"{nd2} stream(s); a still 'on' label failed {bad3} check(s): {'PASS' if ok else 'FAIL'} ({out})")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("label")
    r.add_argument("out")
    r.add_argument("--suites", default="base,share")
    r.add_argument("--model")
    r.add_argument("--max-tokens", type=int, default=384)
    r.add_argument("--long-tokens", type=int, default=100000)
    r.add_argument("--fillers", type=int, default=10)
    r.add_argument("--filler-tokens", type=int)
    r.add_argument("--no-images", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("--ref")
    c.add_argument("--labels", help="compare only these labels (comma-separated)")
    c.add_argument("--on", help="labels run with sharing on: their sharing counters must move")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
