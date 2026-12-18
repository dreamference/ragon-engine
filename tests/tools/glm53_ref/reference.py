#!/usr/bin/env python3
"""Fold the compact captures into the committed reference and measure its noise floor.

    reference.py --compact captures.jsonl --tokenizer <model>/tokenizer.json --prompts prompts.jsonl
                 --out tests/glm53/ref/rented.jsonl.gz --report noise.md [--meta-json extra.json]

One output record per distinct answer of a (prompt, effort): its ids, the captures that gave it ("pareto:0",
"coreweave:2", ...) and one logprob window (a Pareto top-20 window when any of its captures has one). The noise
floor compares every pair of distinct answers of the same prompt and effort the way compare.py compares the engine:
first differing byte, and the logprob gap there as the capture that has logprobs saw it. The near-tie bound T in the
meta line is the largest exact gap found; compare.py reads it. Top-list entries more than LP_FLOOR nats below the
chosen token are dropped (a gap that large is a BUG at any T measured so far: T is 4.6), which keeps the committed
file under 1 MB gzipped.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import Vocab, gap_at, lcp, token_at  # noqa: E402

LP_FLOOR = 8.0
EOS = [154820, 154827, 154829]  # <|endoftext|>, <|user|>, <|observation|> (generation_config.json)


def fold(compact: list[dict]) -> dict:
    groups = defaultdict(dict)
    for c in compact:
        g = groups[(c["prompt_id"], c["effort"])]
        key = tuple(c["ids"])
        tag = f"{c['provider']}:{c['repeat']}"
        if key not in g:
            g[key] = {"prompt_id": c["prompt_id"], "class": c["class"], "effort": c["effort"], "ids": c["ids"],
                      "finish": c["finish"], "think_end": c["think_end"], "captures": [], "lp_from": None,
                      "lp_offset": None, "lp": None}
        o = g[key]
        o["captures"].append(tag)
        better = c["lp"] is not None and (o["lp"] is None or (c["provider"] == "pareto" and
                                                             not o["lp_from"].startswith("pareto")))
        if better:
            o["lp_from"], o["lp_offset"], o["lp"] = tag, c["lp_offset"], c["lp"]
    for g in groups.values():
        for o in g.values():
            o["captures"].sort()
    return {k: sorted(g.values(), key=lambda o: (-len(o["captures"]), o["captures"])) for k, g in groups.items()}


def pair_gaps(vocab: Vocab, a: dict, b: dict) -> list[dict]:
    """The first divergence of two answers, with the gap each side's logprobs give for the other's token."""
    ab, ast = vocab.spans(a["ids"])
    bb, bst = vocab.spans(b["ids"])
    c = lcp(ab, bb)
    pa, pb = token_at(ast, len(ab), c), token_at(bst, len(bb), c)
    if pa is None or pb is None:
        return [{"kind": "end", "byte": c}]  # one is a prefix of the other: a truncation, not a choice
    if ast[pa] != bst[pb]:
        return [{"kind": "boundary", "byte": c, "pos": pa}]
    out = []
    for x, px, y, py in ((a, pa, b, pb), (b, pb, a, pa)):
        g, k = gap_at(x, px, y["ids"][py])
        region = "thinking" if x["think_end"] is not None and px <= x["think_end"] else "answer"
        out.append({"kind": k, "gap": g, "pos": px, "region": region, "from": x["lp_from"],
                    "tok": vocab.tok(x["ids"][px]).decode("utf-8", "replace"),
                    "other": vocab.tok(y["ids"][py]).decode("utf-8", "replace")})
    return out


def pair_type(a: dict, b: dict) -> str:
    pa = {c.split(":")[0] for c in a["captures"]}
    pb = {c.split(":")[0] for c in b["captures"]}
    if pa == pb and len(pa) == 1:
        return f"{next(iter(pa))} repeats"
    return "pareto v coreweave" if pa | pb == {"pareto", "coreweave"} else "mixed"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compact", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--meta-json", type=Path, help="extra meta fields (capture settings, dates)")
    a = ap.parse_args(argv)
    vocab = Vocab(a.tokenizer)
    compact = [json.loads(l) for l in a.compact.read_text().splitlines() if l.strip()]
    groups = fold(compact)
    rows, agree = [], Counter()
    for (pid, eff), outs in sorted(groups.items()):
        cls = outs[0]["class"]
        modal = {}
        for prov in ("pareto", "coreweave"):
            counts = Counter()
            for o in outs:
                counts[id(o)] += sum(c.startswith(prov + ":") for c in o["captures"])
            n = sum(counts.values())
            best = max(outs, key=lambda o: counts[id(o)])
            modal[prov] = best if counts[id(best)] else None
            agree[(cls, eff, prov, "self", n == counts[id(best)] and n > 0)] += 1
        agree[(cls, eff, "cross", "modal", modal["pareto"] is not None and modal["pareto"] is modal["coreweave"])] += 1
        for x, y in itertools.combinations(outs, 2):
            for g in pair_gaps(vocab, x, y):
                g.update({"prompt_id": pid, "effort": eff, "class": cls, "pair": pair_type(x, y)})
                rows.append(g)
    exact = [r for r in rows if r["kind"] == "exact"]
    t = max((r["gap"] for r in exact), default=0.0)
    greedy_viol = 0
    for c in compact:
        for chosen, top in c["lp"] or []:
            if top and len(top) > 1 and chosen < max(v for _, v in top) - 1e-6:
                greedy_viol += 1
    meta = {"model": "z-ai/glm-5.3-flash (rented, NVFP4)", "pinned": "pareto", "second": "coreweave",
            "providers": {"pareto": "pareto-inference/nvfp4", "coreweave": "coreweave/nvfp4"},
            "efforts": sorted({e for _, e in groups}), "eos_ids": EOS, "near_tie": round(t, 4),
            "near_tie_basis": f"largest exact logprob gap at a first divergence between captures ({len(exact)} exact gaps)",
            "prompts_sha256": hashlib.sha256(a.prompts.read_bytes()).hexdigest()}
    if a.meta_json:
        meta.update(json.loads(a.meta_json.read_text()))
    lines = [json.dumps({"meta": meta})]
    for k in sorted(groups):
        for o in groups[k]:
            if o["lp"]:
                o = dict(o, lp=[[round(ch, 3), [[i, round(v, 3)] for i, v in top if v >= ch - LP_FLOOR]]
                                for ch, top in o["lp"]])
            lines.append(json.dumps(o, separators=(",", ":")))
    data = ("\n".join(lines) + "\n").encode("utf-8")
    a.out.write_bytes(gzip.compress(data, 9, mtime=0) if str(a.out).endswith(".gz") else data)
    # the report
    L = [f"# Noise floor of the rented reference ({len(compact)} captures, {len(groups)} prompt x effort groups)", ""]
    L += ["## Agreement", "", "| class | effort | Pareto 3/3 same | CoreWeave 3/3 same | Pareto modal == CoreWeave modal |",
          "|---|---|---|---|---|"]
    for cls, eff in sorted({(k[0], k[1]) for k in agree}):
        def frac(prov, kind):
            y, n = agree[(cls, eff, prov, kind, True)], agree[(cls, eff, prov, kind, False)]
            return f"{y}/{y + n}"
        L.append(f"| {cls} | {eff} | {frac('pareto', 'self')} | {frac('coreweave', 'self')} | {frac('cross', 'modal')} |")
    L += ["", "## First divergences between distinct answers", "",
          "| pair | kind | n | max gap | median gap | thinking / answer |", "|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[(r["pair"], r["kind"])].append(r)
    for (pt, kind), rs in sorted(by.items()):
        gs = sorted(r["gap"] for r in rs if r.get("gap") is not None and r["gap"] != float("inf"))
        reg = Counter(r.get("region") for r in rs)
        L.append(f"| {pt} | {kind} | {len(rs)} | {gs[-1]:.3f} | {gs[len(gs) // 2]:.3f} | "
                 f"{reg.get('thinking', 0)} / {reg.get('answer', 0)} |" if gs else
                 f"| {pt} | {kind} | {len(rs)} | - | - | {reg.get('thinking', 0)} / {reg.get('answer', 0)} |")
    L += ["", f"Near-tie bound T = {t:.4f} nats (largest exact gap). Pareto windows where the chosen token was not the "
          f"top-1 of its own list: {greedy_viol}.", "", "## Exact gaps (largest first)", "",
          "| prompt | effort | pair | token | gap | region | ref token | other token |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(exact, key=lambda r: -r["gap"])[:25]:
        L.append(f"| {r['prompt_id']} | {r['effort']} | {r['pair']} | {r['pos']} | {r['gap']:.4f} | {r['region']} | "
                 f"{r['tok']!r} | {r['other']!r} |")
    a.report.write_text("\n".join(L) + "\n")
    print(f"{sum(len(g) for g in groups.values())} distinct answers in {len(groups)} groups; T = {t:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
