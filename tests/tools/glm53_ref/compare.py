#!/usr/bin/env python3
"""Compare the engine's greedy output with the rented GLM-5.3-Flash reference, by token position.

    compare.py --refs tests/glm53/ref/rented.jsonl.gz --tokenizer <model>/tokenizer.json --engine OUT [--effort E]
               [--json FILE]

OUT holds the engine's generated ids (after the prompt, the stop token included when the engine stopped):
either JSON lines {"prompt_id", "effort", "ids"} or, as validate.py's tools print them, one line of comma-separated
ids per prompt in the order of tests/glm53/ref/prompts.jsonl (then --effort names the setting).

The rule (written before the noise floor was measured): the engine's text is followed along the reference capture
it agrees with longest. If it agrees to the end with the pinned provider's modal answer it is MATCH (TEXT_MATCH when
only the tokenization differs); if it agrees to the end with another capture it is SEEN (the provider itself gave
that answer). Otherwise the first byte where it leaves every capture is the first divergence. It is NEAR_TIE when a
capture that shares the prefix gives the engine's token a logprob within T of its own token there (T: the largest
such gap among the captures themselves, stored in the reference's meta line); otherwise it is a BUG. A capture that
stopped at max_tokens is compared up to its end. An engine answer that is empty, or that has no stop token and is
shorter than the longest capture (so it did not run to the captures' budget), is TRUNCATED: never a match.
Exit code: 0 no BUG and no TRUNCATED, 1 at least one BUG, TRUNCATED or prompt without engine output, 2 bad input.

    compare.py --leave-one-out --refs ... --tokenizer ... [--engine OUT | --near-tie T] [--noise-md FILE] [--json FILE]

Rung f (docs/glm53-advisor-seq.md, section 7) on every prompt x effort of the reference (120 items, 6 captures
each). f2: each capture in turn plays the engine against the other 5 with the rule above; F0 = BUG items averaged
over the 6 roles, D0(item) = the median over the roles of the held-out capture's agreement length. Without --engine
it prints F0, the f3 bound and D0 per item (--noise-md appends them to a NOISE.md; --near-tie recomputes them at
another T). An engine is always judged at the meta line's T: f3's bound is registered at that T, so --near-tie with
--engine is bad input (raising T turns the engine's exact-gap BUGs into NEAR_TIE while F0 stays put). With --engine:
f1, every engine answer against all 6 captures, no TRUNCATED or missing answer; f3, Fe = engine BUG items averaged
over the 6 five-capture subsets, at most F0 + 2.33 * sqrt(F0 * (1 - F0 / N)); f4, De(item) = the median over the
subsets of the engine's agreement length, and over the n items with De != D0 at most n / 2 + 1.163 * sqrt(n) have
De < D0.
Exit code: 0 f2 computed (no engine) or f1, f3 and f4 pass, 1 one of them fails, 2 bad input. f5 (every engine BUG
listed with its cause) is not judged here: exit 0 is not a rung f pass.

    compare.py --cross-provider --refs ... --tokenizer ... [--engine OUT | --near-tie T] [--noise-md FILE] [--json FILE]

Rung f pass rule version 2 (docs/glm53-advisor-seq.md, section 7, owner ruling 12-19 22:11Z): the floor is judged
across providers. A provider's reference is the answers it gave with only its own 3 captures, pinned to itself (MATCH
v SEEN refer to it), and an answer's logprob window stays only when it came from one of those captures (else the
margin is unknown and a divergence is BUG, fail closed). f2x: each of the 6 captures in turn is held out and judged
against the OTHER provider's reference; F0x = BUG items averaged over the 6 roles, D0x(item) = the median over the
roles of the held-out capture's agreement length. With --engine: f1 as above (all 6 captures, the meta line's pinned
provider); f3x, the engine against each provider's reference (pinned provider first), Fex = BUG items averaged over
the 2, at most F0x + 2.33 * sqrt(F0x * (1 - F0x / N)); f4x, De(item) = the mean of the engine's agreement lengths
against the 2 references, and over the n items with De != D0x at most n / 2 + 1.163 * sqrt(n) have De < D0x. --json
rows carry each reference's status (refs) for f5_prep.py --cross-provider. Exit codes as --leave-one-out's; f5x is
not judged here.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
import textwrap
import time
from collections import Counter, defaultdict
from pathlib import Path

IDS = re.compile(r"^\d+(,\d+)*$")
EXPLAINED = ("MATCH", "TEXT_MATCH", "SEEN", "NEAR_TIE")


def _byte_decoder() -> dict[str, int]:
    """The byte-level BPE alphabet: each byte is one printable character in the vocabulary's token strings."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Vocab:
    """The bytes of every token id, read from a byte-level BPE tokenizer.json (added tokens are their text)."""

    def __init__(self, tokenizer_json: Path):
        t = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        bd = _byte_decoder()
        self.bytes_of = {i: bytes(bd[c] for c in s) for s, i in t["model"]["vocab"].items()}
        for a in t.get("added_tokens", []):
            self.bytes_of[a["id"]] = a["content"].encode()

    def tok(self, i: int) -> bytes:
        return self.bytes_of.get(i, b"<?%d>" % i)

    def spans(self, ids: list[int]) -> tuple[bytes, list[int]]:
        """The decoded bytes and the start offset of every token."""
        starts, out, n = [], [], 0
        for i in ids:
            starts.append(n)
            b = self.tok(i)
            out.append(b)
            n += len(b)
        return b"".join(out), starts


def lcp(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    lo, hi = 0, n
    while lo < hi:  # binary search on prefix equality: outputs run to thousands of tokens
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def token_at(starts: list[int], nbytes: int, c: int) -> int | None:
    """Index of the token whose bytes cover offset c (None past the end)."""
    if c >= nbytes:
        return None
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= c:
            lo = mid
        else:
            hi = mid - 1
    return lo


def gap_at(ref: dict, p: int, engine_tok: int) -> tuple[float | None, str]:
    """The reference's logprob gap between its own token at position p and the engine's token.
    exact: both in its top list; lower_bound: the engine's token is not in a top-k list, or only the chosen
    token's logprob is known (then the best other token has at most 1 - p(chosen))."""
    lp, off = ref.get("lp"), ref.get("lp_offset")
    if not lp or off is None or not (off <= p < off + len(lp)):
        return None, "none"
    chosen, top = lp[p - off]
    d = {i: v for i, v in top}
    if engine_tok in d:
        return max(0.0, chosen - d[engine_tok]), "exact"
    if len(top) >= 2:
        return chosen - min(d.values()), "lower_bound"
    pc = math.exp(chosen)
    return (math.inf if pc >= 1.0 else chosen - math.log1p(-pc)), "lower_bound"


def compare(engine_ids: list[int], refs: list[dict], vocab: Vocab, near_tie: float, pinned: str,
            eos: set[int]) -> dict:
    e_bytes, e_starts = vocab.spans(engine_ids)
    e_trunc = not engine_ids or engine_ids[-1] not in eos
    if not engine_ids or (e_trunc and len(engine_ids) < max(len(r["ids"]) for r in refs)):
        return {"status": "TRUNCATED", "engine_len": len(engine_ids), "captures": []}
    primary = max((r for r in refs if any(c.startswith(pinned + ":") for c in r["captures"])),
                  key=lambda r: sum(c.startswith(pinned + ":") for c in r["captures"]), default=refs[0])
    scored = []
    for r in refs:
        r_bytes, r_starts = vocab.spans(r["ids"])
        scored.append((lcp(e_bytes, r_bytes), r is primary, r, r_bytes, r_starts))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    c, _, best, b_bytes, b_starts = scored[0]
    r_trunc = best["finish"] == "length"
    agree = (c == len(e_bytes) == len(b_bytes)) or (c == len(b_bytes) and r_trunc) or (c == len(e_bytes) and e_trunc)
    res = {"byte": c, "captures": best["captures"]}
    if agree:
        if best is primary:
            n = min(len(engine_ids), len(best["ids"]))
            res["status"] = "MATCH" if engine_ids[:n] == best["ids"][:n] else "TEXT_MATCH"
        else:
            res["status"] = "SEEN"
        return res
    p = token_at(b_starts, len(b_bytes), c)
    q = token_at(e_starts, len(e_bytes), c)
    res.update({"pos": p, "engine_pos": q,
                "region": "answer" if best.get("think_end") is None or (p is not None and p > best["think_end"])
                else "thinking"})
    if p is not None:
        res["ref_token"] = vocab.tok(best["ids"][p]).decode("utf-8", "replace")
    if q is not None:
        res["engine_token"] = vocab.tok(engine_ids[q]).decode("utf-8", "replace")
    res["context"] = b_bytes[max(0, c - 60):c].decode("utf-8", "replace")
    gap, kind = None, "none"
    if p is not None and q is not None and b_starts[p] == e_starts[q]:
        # a clean choice between two tokens that start at the same byte: every capture sharing the prefix testifies
        for lc, _, r, r_bytes, r_starts in scored:
            if lc < c:
                break
            rp = token_at(r_starts, len(r_bytes), c)
            if rp is None or r_starts[rp] != e_starts[q]:
                continue
            g, k = gap_at(r, rp, engine_ids[q])
            if g is not None and (kind == "none" or (k == "exact" and (kind != "exact" or g < gap))):
                gap, kind = g, k
    else:
        kind = "boundary"
    res.update({"margin": None if gap is None or math.isinf(gap) else round(gap, 4), "margin_kind": kind})
    res["status"] = "NEAR_TIE" if kind == "exact" and gap <= near_tie else "BUG"
    return res


def load_refs(path: Path) -> tuple[dict, dict]:
    meta, groups = {}, defaultdict(list)
    raw = Path(path).read_bytes()
    text = (gzip.decompress(raw) if str(path).endswith(".gz") else raw).decode("utf-8")
    for line in text.splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if "meta" in o:
            meta = o["meta"]
        else:
            groups[(o["prompt_id"], o["effort"])].append(o)
    return meta, groups


def load_engine(path: Path, prompt_ids: list[str], effort: str | None) -> dict:
    out, plain = {}, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            o = json.loads(line)
            out[(o["prompt_id"], o["effort"])] = [int(x) for x in o["ids"]]
        elif IDS.match(line):
            plain.append([int(x) for x in line.split(",")])
        # any other line (timing, logs) is ignored, as validate.py does
    if plain:
        if effort is None:
            raise ValueError("plain id lines need --effort")
        if len(plain) != len(prompt_ids):
            raise ValueError(f"{len(plain)} id lines for {len(prompt_ids)} prompts")
        out.update({(pid, effort): ids for pid, ids in zip(prompt_ids, plain)})
    return out


def summary(rows: list[dict]) -> str:
    keys = sorted({(r["class"], r["effort"]) for r in rows})
    cols = ("MATCH", "TEXT_MATCH", "SEEN", "NEAR_TIE", "BUG", "TRUNCATED", "MISSING")
    lines = ["| class | effort | n | " + " | ".join(cols) + " | median first divergence (token) |",
             "|---" * (len(cols) + 4) + "|"]
    for k in keys + [("all", "all")]:
        rs = [r for r in rows if k == ("all", "all") or (r["class"], r["effort"]) == k]
        cnt = Counter(r["status"] for r in rs)
        pos = sorted(r["pos"] for r in rs if r.get("pos") is not None)
        med = str(pos[len(pos) // 2]) if pos else "-"
        lines.append(f"| {k[0]} | {k[1]} | {len(rs)} | " + " | ".join(str(cnt.get(c, 0)) for c in cols) + f" | {med} |")
    return "\n".join(lines)


# ---- rung f: leave-one-out calibration (f2) and the engine's f1, f3, f4 ----

def without(refs: list[dict], tag: str) -> list[dict]:
    """The reference with one capture left out: its tag leaves its answer's capture list, an answer no other capture
    gave leaves the reference, and the logprob window goes when it came from the left-out capture (no other capture's
    window was kept). f2 and f3 both build their 5-capture references here, so neither sees more than the other."""
    out = []
    for r in refs:
        caps = [c for c in r["captures"] if c != tag]
        if not caps:
            continue
        o = dict(r, captures=caps)
        if r.get("lp_from") == tag:
            o.update(lp_from=None, lp_offset=None, lp=None)
        out.append(o)
    return out


def agreement(res: dict, answer: list[int], refs: list[dict]) -> int:
    """Agreement length in tokens: where compare() left the capture it followed longest, its token index there (the
    capture tokens before the first divergence); the whole answer when it agrees to the end (MATCH, TEXT_MATCH, SEEN);
    the whole capture when the answer runs on past a capture that stopped. A TRUNCATED answer agrees for 0 tokens
    (it fails f1 anyway; none of the 720 captures is TRUNCATED as a held-out answer)."""
    st = res["status"]
    if st in ("MATCH", "TEXT_MATCH", "SEEN"):
        return len(answer)
    if st == "TRUNCATED":
        return 0
    if res.get("pos") is not None:
        return res["pos"]
    return len(next(r for r in refs if r["captures"] == res["captures"])["ids"])


def f3_bound(f0: float, n_items: int = 120) -> float:
    """One-sided 99 % binomial margin on F0 (z = 2.33): with F0 = 46 of 120 it is 58.4, so Fe <= 58 passes."""
    return f0 + 2.33 * math.sqrt(f0 * (1 - f0 / n_items))


def f4_limit(n: int) -> float:
    """One-sided 99 % sign test: at most n / 2 + 1.163 * sqrt(n) of the n items with De != D0 may have De < D0."""
    return n / 2 + 1.163 * math.sqrt(n)


def capture_tags(groups: dict) -> list[str]:
    """The capture tags every item has (pareto:0..2, coreweave:0..2); a ValueError when the items differ."""
    tags = None
    for key, refs in sorted(groups.items()):
        t = sorted(c for r in refs for c in r["captures"])
        if len(set(t)) != len(t) or (tags is not None and t != tags):
            raise ValueError(f"{key[0]} {key[1]}: captures {t}, expected {tags}")
        tags = t
    if not tags or len(tags) < 2:
        raise ValueError("leave-one-out needs at least 2 captures per item")
    return tags


def calibrate(groups: dict, vocab: Vocab, near_tie: float, pinned: str, eos: set[int]) -> dict:
    """f2: each capture plays the engine against the others. F0, the BUG count per role and D0 per item."""
    tags = capture_tags(groups)
    bugs, d0, status = Counter(), {}, Counter()
    for key, refs in sorted(groups.items()):
        lens = []
        for tag in tags:
            held = next(r for r in refs if tag in r["captures"])
            rest = without(refs, tag)
            res = compare(held["ids"], rest, vocab, near_tie, pinned, eos)
            status[res["status"]] += 1
            bugs[tag] += res["status"] == "BUG"
            lens.append(agreement(res, held["ids"], rest))
        d0[key] = statistics.median(lens)
    return {"tags": tags, "bugs": dict(bugs), "F0": sum(bugs.values()) / len(tags), "D0": d0, "status": dict(status),
            "n_items": len(groups)}


def judge(engine: dict, groups: dict, cal: dict, vocab: Vocab, near_tie: float, pinned: str, eos: set[int]) -> dict:
    """f1, f3 and f4 for the engine's answers, given the calibration."""
    tags, rows = cal["tags"], []
    bugs, de = Counter(), {}
    for key, refs in sorted(groups.items()):
        row = {"prompt_id": key[0], "effort": key[1], "D0": cal["D0"][key]}
        ids = engine.get(key)
        if ids is None:
            row.update(status="MISSING", De=0)
            rows.append(row)
            de[key] = 0
            continue
        # f1 against all 6 captures: a subset without the longest capture could hide a cut-short answer
        row["status"] = compare(ids, refs, vocab, near_tie, pinned, eos)["status"]
        lens, sub = [], []
        for tag in tags:
            rest = without(refs, tag)
            res = compare(ids, rest, vocab, near_tie, pinned, eos)
            bugs[tag] += res["status"] == "BUG"
            sub.append(res["status"])
            lens.append(agreement(res, ids, rest))
        de[key] = row["De"] = statistics.median(lens)
        row["subsets"] = sub
        rows.append(row)
    f1_bad = [r for r in rows if r["status"] in ("TRUNCATED", "MISSING")]
    fe = sum(bugs.values()) / len(tags)
    bound = f3_bound(cal["F0"], cal["n_items"])
    diff = [k for k in de if de[k] != cal["D0"][k]]
    earlier = sum(de[k] < cal["D0"][k] for k in diff)
    limit = f4_limit(len(diff))
    return {"rows": rows, "f1_bad": f1_bad, "Fe": fe, "bound": bound, "bugs": dict(bugs), "n": len(diff),
            "earlier": earlier, "limit": limit, "f1": not f1_bad, "f3": fe <= bound, "f4": earlier <= limit}


# ---- rung f version 2: the floor across providers (f2x) and the engine's f3x, f4x ----

def provider_of(tag: str) -> str:
    return tag.split(":")[0]


def providers(tags: list[str], meta: dict) -> list[str]:
    """The two providers of the captures, the meta line's pinned provider first (Pareto), then its second."""
    provs = sorted({provider_of(t) for t in tags})
    first = meta.get("pinned", "pareto")
    if len(provs) != 2 or first not in provs:
        raise ValueError(f"cross-provider needs exactly 2 providers, the pinned one among them: {provs}")
    second = next(p for p in provs if p != first)
    if meta.get("second", second) != second:
        raise ValueError(f"the meta line's second provider {meta['second']} is not among the captures {provs}")
    return [first, second]


def only(refs: list[dict], provider: str) -> list[dict]:
    """One provider's reference: the answers it gave, each with only that provider's captures; the logprob window
    stays only when it came from one of those captures (an answer both providers gave keeps its text, never the other
    provider's window)."""
    out = []
    for r in refs:
        caps = [c for c in r["captures"] if provider_of(c) == provider]
        if not caps:
            continue
        o = dict(r, captures=caps)
        if r.get("lp_from") not in caps:
            o.update(lp_from=None, lp_offset=None, lp=None)
        out.append(o)
    return out


def calibrate_x(groups: dict, vocab: Vocab, near_tie: float, provs: list[str], eos: set[int]) -> dict:
    """f2x: each capture held out against the other provider's reference. F0x, BUG count per role, D0x per item and
    every role's result (roles[(item, tag)])."""
    tags = capture_tags(groups)
    bugs, d0, status, roles = Counter(), {}, Counter(), {}
    for key, refs in sorted(groups.items()):
        lens = []
        for tag in tags:
            held = next(r for r in refs if tag in r["captures"])
            other = next(p for p in provs if p != provider_of(tag))
            ref = only(refs, other)
            res = compare(held["ids"], ref, vocab, near_tie, other, eos)
            roles[(key, tag)] = res
            status[res["status"]] += 1
            bugs[tag] += res["status"] == "BUG"
            lens.append(agreement(res, held["ids"], ref))
        d0[key] = statistics.median(lens)
    return {"tags": tags, "provs": provs, "bugs": dict(bugs), "F0": sum(bugs.values()) / len(tags), "D0": d0,
            "status": dict(status), "n_items": len(groups), "roles": roles}


def judge_x(engine: dict, groups: dict, cal: dict, vocab: Vocab, near_tie: float, pinned: str, eos: set[int]) -> dict:
    """f1 (all 6 captures, the meta line's pinned provider), f3x and f4x (each provider's reference, pinned to it)."""
    provs, rows = cal["provs"], []
    bugs, de = Counter(), {}
    for key, refs in sorted(groups.items()):
        row = {"prompt_id": key[0], "effort": key[1], "D0x": cal["D0"][key]}
        ids = engine.get(key)
        if ids is None:
            row.update(status="MISSING", De=0, refs={p: "MISSING" for p in provs})
            rows.append(row)
            de[key] = 0
            continue
        row["status"] = compare(ids, refs, vocab, near_tie, pinned, eos)["status"]
        lens, st = [], {}
        for p in provs:
            ref = only(refs, p)
            res = compare(ids, ref, vocab, near_tie, p, eos)
            bugs[p] += res["status"] == "BUG"
            st[p] = res["status"]
            lens.append(agreement(res, ids, ref))
        de[key] = row["De"] = sum(lens) / len(lens)
        row["refs"] = st
        rows.append(row)
    f1_bad = [r for r in rows if r["status"] in ("TRUNCATED", "MISSING")]
    fe = sum(bugs.values()) / len(provs)
    bound = f3_bound(cal["F0"], cal["n_items"])
    diff = [k for k in de if de[k] != cal["D0"][k]]
    earlier = sum(de[k] < cal["D0"][k] for k in diff)
    limit = f4_limit(len(diff))
    return {"rows": rows, "f1_bad": f1_bad, "Fe": fe, "bound": bound, "bugs": dict(bugs), "n": len(diff),
            "earlier": earlier, "limit": limit, "f1": not f1_bad, "f3": fe <= bound, "f4": earlier <= limit}


def noise_lines_x(cal: dict, argv: list[str], refs_sha: str) -> list[str]:
    argv = ["<model>/tokenizer.json" if i and argv[i - 1] == "--tokenizer" else x for i, x in enumerate(argv)]
    d0 = cal["D0"]
    vals = sorted(d0.values())
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else vals * 3
    eff = sorted({k[1] for k in d0})
    st = ", ".join(f"{k} {v}" for k, v in sorted(cal["status"].items()))
    text = (f"Each of the {len(cal['tags'])} captures of the {cal['n_items']} items is held out and judged with "
            f"compare.py's rule against only the other provider's captures (pinned to that provider; a logprob window "
            f"kept only when it came from one of them). BUG items per held-out capture: "
            + ", ".join(f"{t} {cal['bugs'].get(t, 0)}" for t in cal["tags"]) + f". Statuses over the "
            f"{len(cal['tags']) * cal['n_items']} roles: {st}. "
            f"F0x = {cal['F0']:.2f}; the f3x bound F0x + 2.33 * sqrt(F0x * (1 - F0x / {cal['n_items']})) = "
            f"{f3_bound(cal['F0'], cal['n_items']):.2f} (the engine passes f3x when Fex is at most this). "
            f"D0x in tokens (the median over the roles of the held-out capture's agreement length): min {vals[0]:g}, "
            f"quartiles {q[0]:g} / {q[1]:g} / {q[2]:g}, max {vals[-1]:g}.")
    L = ["", "## Rung f calibration, version 2 (f2x, across providers)", "",
         f"{time.strftime('%Y-%m-%d', time.gmtime())}, reference sha256 {refs_sha}:", "",
         f"    compare.py {' '.join(argv)}", "", NOISE_APPENDS, "",
         textwrap.fill(text, 120, break_on_hyphens=False), "",
         "| prompt | " + " | ".join(f"D0x {e}" for e in eff) + " |", "|---" * (len(eff) + 1) + "|"]
    for pid in sorted({k[0] for k in d0}):
        L.append(f"| {pid} | " + " | ".join(f"{d0[(pid, e)]:g}" if (pid, e) in d0 else "-" for e in eff) + " |")
    return L


def main_cross(a, meta: dict, groups: dict, prompts: list[dict], vocab: Vocab, argv: list[str]) -> int:
    t = a.near_tie if a.near_tie is not None else float(meta.get("near_tie", 0.0))
    eos = set(meta.get("eos_ids", []))
    pinned = meta.get("pinned", "pareto")
    try:
        provs = providers(capture_tags(groups), meta)
        cal = calibrate_x(groups, vocab, t, provs, eos)
        engine = load_engine(a.engine, [p["id"] for p in prompts], a.effort) if a.engine else None
    except (OSError, ValueError, KeyError) as e:
        print(f"compare: bad input: {e}", file=sys.stderr)
        return 2
    print(f"near-tie bound T = {t:g} nats; across providers: references {', '.join(provs)}, each pinned to itself; "
          f"{cal['n_items']} items x {len(cal['tags'])} captures")
    print("f2x: BUG items per held-out capture (against the other provider's captures): "
          + ", ".join(f"{k} {cal['bugs'].get(k, 0)}" for k in cal["tags"]))
    print("f2x: statuses over all roles: " + ", ".join(f"{k} {v}" for k, v in sorted(cal["status"].items())))
    print(f"f2x: F0x = {cal['F0']:.4f}; f3x bound = {f3_bound(cal['F0'], cal['n_items']):.4f}")
    if engine is None:
        print("f2x: D0x per item: " + " ".join(f"{p}/{e}={v:g}" for (p, e), v in sorted(cal["D0"].items())))
        if a.noise_md:
            sha = hashlib.sha256(Path(a.refs).read_bytes()).hexdigest()
            with open(a.noise_md, "a", encoding="utf-8") as f:
                f.write("\n".join(noise_lines_x(cal, argv, sha)) + "\n")
        if a.json:
            a.json.write_text("".join(json.dumps({"prompt_id": p, "effort": e, "D0x": v}) + "\n"
                                      for (p, e), v in sorted(cal["D0"].items())))
        return 0
    j = judge_x(engine, groups, cal, vocab, t, pinned, eos)
    if a.json:
        a.json.write_text("".join(json.dumps(r) + "\n" for r in j["rows"]))
    for r in j["f1_bad"][:40]:
        print(f"f1: {r['status']} {r['prompt_id']} {r['effort']}")
    ok = lambda b: "pass" if b else "FAIL"  # noqa: E731
    print(f"f1: {len(j['f1_bad'])} TRUNCATED or missing: {ok(j['f1'])}")
    print("f3x: engine BUG items per reference: " + ", ".join(f"{k} {j['bugs'].get(k, 0)}" for k in provs))
    print(f"f3x: Fex = {j['Fe']:.4f} <= {j['bound']:.4f}: {ok(j['f3'])}")
    print(f"f4x: n = {j['n']} items with De != D0x, {j['earlier']} with De < D0x <= {j['limit']:.4f}: {ok(j['f4'])}")
    print("f5x: not judged here (f5_prep.py --cross-provider, then f5_table.py --placebo)")
    return 0 if j["f1"] and j["f3"] and j["f4"] else 1


NOISE_APPENDS = "The command appends this section to the --noise-md file: a re-run adds a second one."


def noise_lines(cal: dict, argv: list[str]) -> list[str]:
    # the tokenizer lives outside the repository: the recorded command names it as the docstring does
    argv = ["<model>/tokenizer.json" if i and argv[i - 1] == "--tokenizer" else x for i, x in enumerate(argv)]
    d0 = cal["D0"]
    vals = sorted(d0.values())
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else vals * 3
    eff = sorted({k[1] for k in d0})
    text = (f"Each of the {len(cal['tags'])} captures of the {cal['n_items']} items plays the engine against the "
            f"other {len(cal['tags']) - 1} with compare.py's rule. BUG items per held-out capture: "
            + ", ".join(f"{t} {cal['bugs'].get(t, 0)}" for t in cal["tags"]) + ". "
            f"F0 = {cal['F0']:.2f}; the f3 bound F0 + 2.33 * sqrt(F0 * (1 - F0 / {cal['n_items']})) = "
            f"{f3_bound(cal['F0'], cal['n_items']):.2f} (the engine passes f3 when Fe is at most this). "
            f"D0 in tokens (the median over the roles of the held-out capture's agreement length): min {vals[0]:g}, "
            f"quartiles {q[0]:g} / {q[1]:g} / {q[2]:g}, max {vals[-1]:g}.")
    L = ["", "## Rung f calibration (f2, leave-one-out)", "", f"{time.strftime('%Y-%m-%d', time.gmtime())}:", "",
         f"    compare.py {' '.join(argv)}", "", NOISE_APPENDS, "",
         textwrap.fill(text, 120, break_on_hyphens=False), "",
         "| prompt | " + " | ".join(f"D0 {e}" for e in eff) + " |", "|---" * (len(eff) + 1) + "|"]
    for pid in sorted({k[0] for k in d0}):
        L.append(f"| {pid} | " + " | ".join(f"{d0[(pid, e)]:g}" if (pid, e) in d0 else "-" for e in eff) + " |")
    return L


def main_loo(a, meta: dict, groups: dict, prompts: list[dict], vocab: Vocab, argv: list[str]) -> int:
    t = a.near_tie if a.near_tie is not None else float(meta.get("near_tie", 0.0))
    eos = set(meta.get("eos_ids", []))
    pinned = meta.get("pinned", "pareto")
    try:
        cal = calibrate(groups, vocab, t, pinned, eos)
        engine = load_engine(a.engine, [p["id"] for p in prompts], a.effort) if a.engine else None
    except (OSError, ValueError, KeyError) as e:
        print(f"compare: bad input: {e}", file=sys.stderr)
        return 2
    print(f"near-tie bound T = {t:g} nats; pinned provider {pinned}; "
          f"{cal['n_items']} items x {len(cal['tags'])} captures")
    print("f2: BUG items per held-out capture: " + ", ".join(f"{k} {cal['bugs'].get(k, 0)}" for k in cal["tags"]))
    print(f"f2: F0 = {cal['F0']:.4f}; f3 bound = {f3_bound(cal['F0'], cal['n_items']):.4f}")
    if engine is None:
        print("f2: D0 per item: " + " ".join(f"{p}/{e}={v:g}" for (p, e), v in sorted(cal["D0"].items())))
        if a.noise_md:
            with open(a.noise_md, "a", encoding="utf-8") as f:
                f.write("\n".join(noise_lines(cal, argv)) + "\n")
        if a.json:
            a.json.write_text("".join(json.dumps({"prompt_id": p, "effort": e, "D0": v}) + "\n"
                                      for (p, e), v in sorted(cal["D0"].items())))
        return 0
    j = judge(engine, groups, cal, vocab, t, pinned, eos)
    if a.json:
        a.json.write_text("".join(json.dumps(r) + "\n" for r in j["rows"]))
    for r in j["f1_bad"][:40]:
        print(f"f1: {r['status']} {r['prompt_id']} {r['effort']}")
    ok = lambda b: "pass" if b else "FAIL"  # noqa: E731
    print(f"f1: {len(j['f1_bad'])} TRUNCATED or missing: {ok(j['f1'])}")
    print("f3: engine BUG items per 5-capture subset (named by the capture left out): "
          + ", ".join(f"{k} {j['bugs'].get(k, 0)}" for k in cal["tags"]))
    print(f"f3: Fe = {j['Fe']:.4f} <= {j['bound']:.4f}: {ok(j['f3'])}")
    print(f"f4: n = {j['n']} items with De != D0, {j['earlier']} with De < D0 <= {j['limit']:.4f}: {ok(j['f4'])}")
    print("f5: not judged here (each engine BUG listed with its cause, docs/glm53-advisor-seq.md section 7)")
    return 0 if j["f1"] and j["f3"] and j["f4"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refs", required=True, type=Path)
    ap.add_argument("--prompts", type=Path, help="default: prompts.jsonl beside --refs")
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--engine", type=Path, help="the engine's answers (required unless --leave-one-out)")
    ap.add_argument("--effort", help="the reasoning effort of plain id lines (low, high)")
    ap.add_argument("--near-tie", type=float,
                    help="f2 at another near-tie bound T (nats): --leave-one-out without --engine only")
    ap.add_argument("--json", type=Path, help="write every row as JSON lines here")
    ap.add_argument("--leave-one-out", action="store_true", help="rung f: f2, then f1, f3, f4 with --engine")
    ap.add_argument("--noise-md", type=Path, help="with --leave-one-out and no --engine: append f2 to this NOISE.md")
    ap.add_argument("--cross-provider", action="store_true",
                    help="rung f version 2: f2x across providers, then f1, f3x, f4x with --engine")
    a = ap.parse_args(argv)
    if a.engine is None and not (a.leave_one_out or a.cross_provider):
        print("compare: bad input: --engine is required (or --leave-one-out)", file=sys.stderr)
        return 2
    if a.leave_one_out and a.cross_provider:
        print("compare: bad input: --leave-one-out and --cross-provider are two rules: name one", file=sys.stderr)
        return 2
    if a.engine is not None and a.near_tie is not None:
        print("compare: bad input: --near-tie with --engine (an engine is judged at the meta line's T)",
              file=sys.stderr)
        return 2
    try:
        meta, groups = load_refs(a.refs)
        ppath = a.prompts or a.refs.parent / "prompts.jsonl"
        prompts = [json.loads(l) for l in ppath.read_text(encoding="utf-8").splitlines() if l.strip()]
        if a.cross_provider:
            return main_cross(a, meta, groups, prompts, Vocab(a.tokenizer), sys.argv[1:] if argv is None else argv)
        if a.leave_one_out:
            return main_loo(a, meta, groups, prompts, Vocab(a.tokenizer), sys.argv[1:] if argv is None else argv)
        engine = load_engine(a.engine, [p["id"] for p in prompts], a.effort)
        vocab = Vocab(a.tokenizer)
    except (OSError, ValueError, KeyError) as e:
        print(f"compare: bad input: {e}", file=sys.stderr)
        return 2
    t = float(meta.get("near_tie", 0.0))
    eos = set(meta.get("eos_ids", []))
    pinned = meta.get("pinned", "pareto")
    cls = {p["id"]: p["class"] for p in prompts}
    efforts = {e for (_, e) in engine} or set(meta.get("efforts", []))
    rows = []
    for (pid, eff), refs in sorted(groups.items()):
        if eff not in efforts:
            continue
        row = {"prompt_id": pid, "class": cls.get(pid, "?"), "effort": eff}
        if (pid, eff) not in engine:
            row["status"] = "MISSING"
        else:
            row.update(compare(engine[(pid, eff)], refs, vocab, t, pinned, eos))
        rows.append(row)
    if a.json:
        a.json.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"near-tie bound T = {t:g} nats; pinned provider {pinned}")
    print(summary(rows))
    bad = [r for r in rows if r["status"] not in EXPLAINED]
    for r in bad[:40]:
        print(f"{r['status']} {r['prompt_id']} {r['effort']}: token {r.get('pos')} ({r.get('region')}) "
              f"ref {r.get('ref_token')!r} engine {r.get('engine_token')!r} margin {r.get('margin')} "
              f"({r.get('margin_kind')}) after ...{r.get('context', '')[-40:]!r}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
