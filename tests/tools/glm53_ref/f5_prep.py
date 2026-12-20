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
  f5_prep.py --cross-provider --engine PAIR_JSONL --loo CROSS_JSONL --tokenizer TOKENIZER_JSON --out DIR [--refs ...]

--cross-provider (rule version 2, f5x): CROSS_JSONL is `compare.py --cross-provider --engine --json`'s rows. M is
every item that is BUG against at least one provider's reference (its 3 captures, pinned to it, a logprob window only
from them); the divergence, prefix and captured tokens are those of the provider reference where it is BUG, the
pinned provider (Pareto) first when both. Items carry both_bug for f5_table.py's second test.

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


def item_at(key, e: list[int], eo: dict, used: list[dict], r: dict, vocab, base: dict) -> tuple[dict, dict | None]:
    """An item's record from compare()'s BUG result r against the reference used, and its force line (None when the
    capture ends at the divergence)."""
    best = next(g for g in used if g["captures"] == r["captures"])
    item = dict(base, region=r.get("region"), byte=r["byte"], best=best["captures"])
    p = r.get("pos")
    if p is None:
        item["skip"] = "the capture ends at the divergence (no capture token there)"
        return item, None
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
    return item, {"prompt_id": key[0], "effort": key[1], "prefix": prefix}


def prepare_x(rows: list[dict], groups: dict, engine_lines: dict, vocab, meta: dict) -> tuple[list[dict], list[dict]]:
    """Rule version 2: items.json's records and force.jsonl's lines for every item BUG against at least one provider's
    reference, in CROSS_JSONL's order; a ValueError when a row disagrees with compare() on the answers.

    Fail closed on the rows' shape: every row, BUG or not, carries the status over all captures and exactly one status
    per provider, and the rows cover every item of the reference once (120 in the rented one). Another tool's rows
    (the floor's D0x-only rows, version 1's leave-one-out rows) would otherwise give M = 0 and a passing f5x."""
    t, eos, pinned = float(meta.get("near_tie", 0.0)), set(meta.get("eos_ids", [])), meta.get("pinned", "pareto")
    provs = C.providers(C.capture_tags(groups), meta)
    if not rows:
        raise ValueError("no rows: CROSS_JSONL is empty")
    items, force, seen = [], [], set()
    for row in rows:
        key = (row.get("prompt_id"), row.get("effort"))
        st = row.get("refs")
        if (not isinstance(st, dict) or sorted(st) != sorted(provs)
                or not all(isinstance(s, str) and s for s in [row.get("status"), *st.values()])):
            raise ValueError(f"{key[0]} {key[1]}: not a row of compare.py --cross-provider --engine --json (the "
                             f"status over all captures and one status per provider {provs})")
        if key not in groups or key in seen:
            raise ValueError(f"{key[0]} {key[1]}: not an item of the references, or a second row for it")
        seen.add(key)
        if "BUG" not in st.values():
            continue
        if key not in engine_lines:
            raise ValueError(f"{key[0]} {key[1]}: BUG in the rows but not in the answers")
        eo = engine_lines[key]
        e = [int(x) for x in eo["ids"]]
        refs = groups[key]
        whole = C.compare(e, refs, vocab, t, pinned, eos)
        if whole["status"] != row["status"]:
            raise ValueError(f"{key[0]} {key[1]}: compare() says {whole['status']} over all captures, the rows "
                             f"{row['status']}")
        res = {}
        for pv in provs:
            used = C.only(refs, pv)
            res[pv] = (used, C.compare(e, used, vocab, t, pv, eos))
            if res[pv][1]["status"] != st[pv]:
                raise ValueError(f"{key[0]} {key[1]}: compare() says {res[pv][1]['status']} against {pv}, the rows "
                                 f"{st[pv]}")
        ref_name = next(pv for pv in provs if st[pv] == "BUG")
        used, r = res[ref_name]
        base = {"prompt_id": key[0], "effort": key[1], "status_all": whole["status"], "reference": ref_name,
                "refs": {pv: st[pv] for pv in provs}, "both_bug": all(st[pv] == "BUG" for pv in provs)}
        item, f = item_at(key, e, eo, used, r, vocab, base)
        items.append(item)
        if f is not None:
            force.append(f)
    if len(seen) != len(groups):
        raise ValueError(f"the rows cover {len(seen)} of the references' {len(groups)} items")
    return items, force


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", type=Path, required=True, help="the rung f answers (ragon-glm53-pair --out)")
    ap.add_argument("--loo", type=Path, required=True, help="compare.py --leave-one-out --json's rows")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refs", type=Path, default=HERE.parents[1] / "glm53/ref/rented.jsonl.gz")
    ap.add_argument("--cross-provider", action="store_true",
                    help="rule version 2: --loo holds compare.py --cross-provider's rows (f5x)")
    a = ap.parse_args(argv)
    try:
        meta, groups = C.load_refs(a.refs)
        engine = {}
        for line in a.engine.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                engine[(o["prompt_id"], o["effort"])] = o
        rows = [json.loads(line) for line in a.loo.read_text().splitlines() if line.strip()]
        items, force = (prepare_x if a.cross_provider else prepare)(rows, groups, engine, C.Vocab(a.tokenizer), meta)
    except (OSError, ValueError, KeyError) as e:
        print(f"f5_prep: bad input: {e}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "force.jsonl").write_text("".join(json.dumps(f) + "\n" for f in force))
    (a.out / "items.json").write_text(json.dumps(items, indent=1))
    n = sum(len(f["prefix"]) for f in force)
    if a.cross_provider:
        print(f"M = {len(items)} items: {sum(i['both_bug'] for i in items)} BUG against both references, "
              + ", ".join(f"{sum(i['reference'] == pv and not i['both_bug'] for i in items)} against {pv} only"
                          for pv in C.providers(C.capture_tags(groups), meta))
              + f"; {len(force)} probed ({sum(i.get('prefix_is_engine', False) for i in items)} with the engine's "
              f"own prefix, {sum(i.get('p') == 0 for i in items)} at p = 0), {len(items) - len(force)} with no "
              f"capture token; {sum(len(f['prefix']) for f in force)} forced tokens")
        return 0
    print(f"M = {len(items)} items: {sum(i['reference'] == 'all' for i in items)} BUG over all captures, "
          f"{sum(i['reference'] != 'all' for i in items)} BUG only in a subset; {len(force)} probed "
          f"({sum(i.get('prefix_is_engine', False) for i in items)} with the engine's own prefix, "
          f"{sum(i.get('p') == 0 for i in items)} at p = 0), {len(items) - len(force)} with no capture token; "
          f"{n} forced tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
