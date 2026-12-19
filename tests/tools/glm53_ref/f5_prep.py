#!/usr/bin/env python3
"""Rung f's f5 inputs (docs/glm53-advisor-seq.md section 7, "f5 counting rule"): for every item of M, the capture's
prefix up to the engine's first divergence (force.jsonl, for ragon-glm53-pair --force) and the facts of that
divergence (items.json, for f5_table.py). No model weights, no network.

M is every item that is BUG in at least one 5-capture subset of `compare.py --leave-one-out --json` (LOO_JSONL). An
item's divergence is compare()'s against all captures when it is BUG there, else against the first 5-capture subset
(capture order) where it is BUG; the prefix is that reference's best capture up to the divergence (p = 0 gives an
empty prefix: the probe is then one free step). The captured tokens are the tokens at p of that reference's captures
whose ids equal the prefix, so an item that is SEEN over all captures never counts the capture the engine matched.
The near-tie bound is the reference's own (meta), as compare.py's: there is no override.

  f5_prep.py --engine PAIR_JSONL --loo LOO_JSONL --tokenizer TOKENIZER_JSON --out DIR [--refs rented.jsonl.gz]

Exit 0 written, 2 bad input (LOO_JSONL disagrees with compare() on these answers: another tool, bound or answer file).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402


def prepare(loo_rows: list[dict], groups: dict, engine_lines: dict, vocab, meta: dict) -> tuple[list[dict], list[dict]]:
    """items.json's records and force.jsonl's lines, in LOO_JSONL's order; a ValueError when the rows disagree."""
    t, eos, pinned = float(meta.get("near_tie", 0.0)), set(meta.get("eos_ids", [])), meta.get("pinned", "pareto")
    tags = C.capture_tags(groups)
    items, force = [], []
    for row in loo_rows:
        key = (row["prompt_id"], row["effort"])
        subsets = row.get("subsets") or []
        if "BUG" not in subsets:
            continue
        if len(subsets) != len(tags) or key not in groups or key not in engine_lines:
            raise ValueError(f"{key[0]} {key[1]}: not in the references or the answers, or not {len(tags)} subsets")
        eo = engine_lines[key]
        e = [int(x) for x in eo["ids"]]
        refs = groups[key]
        whole = C.compare(e, refs, vocab, t, pinned, eos)
        if whole["status"] != row["status"]:
            raise ValueError(f"{key[0]} {key[1]}: compare() says {whole['status']} over all captures, the rows "
                             f"{row['status']}")
        if whole["status"] == "BUG":
            used, ref_name, r = refs, "all", whole
        else:
            tag = tags[subsets.index("BUG")]
            used, ref_name = C.without(refs, tag), "without " + tag
            r = C.compare(e, used, vocab, t, pinned, eos)
            if r["status"] != "BUG":
                raise ValueError(f"{key[0]} {key[1]}: compare() says {r['status']} {ref_name}, the rows BUG")
        best = next(g for g in used if g["captures"] == r["captures"])
        item = {"prompt_id": key[0], "effort": key[1], "status_all": whole["status"], "reference": ref_name,
                "region": r.get("region"), "byte": r["byte"], "best": best["captures"]}
        p = r.get("pos")
        if p is None:
            item["skip"] = "the capture ends at the divergence (no capture token there)"
            items.append(item)
            continue
        prefix = best["ids"][:p]
        captured: dict[int, list[str]] = {}
        for g in used:
            if g["ids"][:p] == prefix and len(g["ids"]) > p:
                captured.setdefault(g["ids"][p], []).extend(g["captures"])
        q = r.get("engine_pos")
        own = q == p and e[:p] == prefix
        item.update({"p": p, "prefix": prefix, "engine_pos": q,
                     "captured": {str(k): v for k, v in captured.items()},
                     "captured_text": {str(k): vocab.tok(k).decode("utf-8", "replace") for k in captured},
                     "provider_margin": r.get("margin"), "margin_kind": r.get("margin_kind"),
                     "engine_token": e[q] if q is not None and q < len(e) else None,
                     "engine_gap": eo["gaps"][q] if q is not None and q < len(eo.get("gaps", [])) else None,
                     "prefix_is_engine": own,
                     "engine_digests": eo["digests"][:p + 1] if own else None,
                     "context": r.get("context", "")[-40:]})
        items.append(item)
        force.append({"prompt_id": key[0], "effort": key[1], "prefix": prefix})
    return items, force


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", type=Path, required=True, help="the rung f answers (ragon-glm53-pair --out)")
    ap.add_argument("--loo", type=Path, required=True, help="compare.py --leave-one-out --json's rows")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refs", type=Path, default=HERE.parents[1] / "glm53/ref/rented.jsonl.gz")
    a = ap.parse_args(argv)
    try:
        meta, groups = C.load_refs(a.refs)
        engine = {}
        for line in a.engine.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                engine[(o["prompt_id"], o["effort"])] = o
        rows = [json.loads(line) for line in a.loo.read_text().splitlines() if line.strip()]
        items, force = prepare(rows, groups, engine, C.Vocab(a.tokenizer), meta)
    except (OSError, ValueError, KeyError) as e:
        print(f"f5_prep: bad input: {e}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "force.jsonl").write_text("".join(json.dumps(f) + "\n" for f in force))
    (a.out / "items.json").write_text(json.dumps(items, indent=1))
    n = sum(len(f["prefix"]) for f in force)
    print(f"M = {len(items)} items: {sum(i['reference'] == 'all' for i in items)} BUG over all captures, "
          f"{sum(i['reference'] != 'all' for i in items)} BUG only in a subset; {len(force)} probed "
          f"({sum(i.get('prefix_is_engine', False) for i in items)} with the engine's own prefix, "
          f"{sum(i.get('p') == 0 for i in items)} at p = 0), {len(items) - len(force)} with no capture token; "
          f"{n} forced tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
