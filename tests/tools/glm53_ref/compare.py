#!/usr/bin/env python3
"""Compare the engine's greedy output with the rented GLM-5.3-Flash reference, by token position.

    compare.py --refs tests/glm53/ref/rented.jsonl.gz --tokenizer <model>/tokenizer.json --engine OUT [--effort E]
               [--near-tie T] [--json FILE]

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
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refs", required=True, type=Path)
    ap.add_argument("--prompts", type=Path, help="default: prompts.jsonl beside --refs")
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--effort", help="the reasoning effort of plain id lines (low, high)")
    ap.add_argument("--near-tie", type=float, help="override the meta line's near-tie bound T (nats)")
    ap.add_argument("--json", type=Path, help="write every row as JSON lines here")
    a = ap.parse_args(argv)
    try:
        meta, groups = load_refs(a.refs)
        ppath = a.prompts or a.refs.parent / "prompts.jsonl"
        prompts = [json.loads(l) for l in ppath.read_text(encoding="utf-8").splitlines() if l.strip()]
        engine = load_engine(a.engine, [p["id"] for p in prompts], a.effort)
        vocab = Vocab(a.tokenizer)
    except (OSError, ValueError, KeyError) as e:
        print(f"compare: bad input: {e}", file=sys.stderr)
        return 2
    t = a.near_tie if a.near_tie is not None else float(meta.get("near_tie", 0.0))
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
