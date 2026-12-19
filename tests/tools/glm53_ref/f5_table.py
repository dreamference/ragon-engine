#!/usr/bin/env python3
"""Rung f's f5 count (docs/glm53-advisor-seq.md section 7, "f5 counting rule"): f5_prep.py's items with the probe's
answers (ragon-glm53-pair --force) in the absorbed form (the line's binary) and the upstream form (BF16 MLA scores).

N = items where the upstream form's pick after the prefix is a captured token, K = the same for the absorbed form,
both out of M = every item (one with no capture token counts in M and in neither). N > K fails rung f (change 2 is
revisited); N <= K does not. The same count over the items BUG against all captures alone fails it too: an item M
adds (BUG only in a subset) whose prefix is not the engine's can add to K, and must not hide an N > K there. Reported beside it, never offsetting N > K: the first position along the prefix where
each form's pick leaves the forced (captured) tokens, and whether the absorbed probe reproduces the rung f run's
digests where the prefix is the engine's own ids (if not, the probe is not the engine of rung f: the table means
nothing).

  f5_table.py ITEMS_JSON ABSORBED_JSONL UPSTREAM_JSONL > table.md

  f5_table.py --placebo ITEMS_JSON ABSORBED_JSONL UPSTREAM_JSONL PLACEBO_JSONL > table.md

--placebo (rule version 2, f5x; ITEMS_JSON from f5_prep.py --cross-provider): the three forms absorbed (K), upstream
(N) and PLACEBO (P, the absorbed engine with one BF16 ulp added at one embedding column). b = items where the
upstream pick is a captured token and the placebo's is not, c = the reverse. f5x FAILS iff the one-sided sign test
P(Bin(b + c, 1/2) >= b) < 0.01 on M, or on the items BUG against both references alone. N, K, P and the K v P count
are reported beside and never offset it. Exit codes as below (1 = the sign test fails on either set).

Exit 0 N <= K on both sets; 1 N > K on either; 2 an item of M has no probe line in a form, or a line was forced with another prefix (no
count is printed: a missing line would shrink M); 3 the absorbed probe does not reproduce the rung f run.
"""
import json
import math
import sys


def load(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                if "picks" in o:
                    out[(o["prompt_id"], o["effort"])] = o
    return out


def check(items: list[dict], forms: dict) -> list[str]:
    """Every probed item has, in every form, a line forced with its prefix and one free step after it."""
    bad = []
    for it in items:
        if "skip" in it:
            continue
        k, p = (it["prompt_id"], it["effort"]), it["p"]
        for name, lines in forms.items():
            o = lines.get(k)
            if o is None:
                bad.append(f"{k[0]} {k[1]}: no {name} probe line")
            elif o.get("forced") != p or o["ids"][:p] != it["prefix"] or len(o["picks"]) != p + 1:
                bad.append(f"{k[0]} {k[1]}: the {name} line is not forced with the item's prefix (p = {p})")
    return bad


def leaves(o: dict, prefix: list[int]) -> int | None:
    """The first position along the prefix where the form's pick is not the forced token (None: it follows it)."""
    return next((i for i, t in enumerate(prefix) if o["picks"][i] != t), None)


def count(items: list[dict], ab: dict, up: dict) -> dict:
    res = {"M": len(items), "N": 0, "K": 0, "M_all": 0, "N_all": 0, "K_all": 0, "leave_ab": 0, "leave_up": 0, "repro": 0, "repro_n": 0, "rows": []}
    for it in items:
        k = (it["prompt_id"], it["effort"])
        res["M_all"] += it["reference"] == "all"
        if "skip" in it:
            res["rows"].append(f"| {k[0]} {k[1]} | {it['reference']} | | skipped: {it['skip']} | | | | |")
            continue
        p, cap = it["p"], {int(t) for t in it["captured"]}
        a, u = ab[k], up[k]
        la, lu = leaves(a, it["prefix"]), leaves(u, it["prefix"])
        res["K"] += a["picks"][p] in cap
        res["N"] += u["picks"][p] in cap
        if it["reference"] == "all":
            res["K_all"] += a["picks"][p] in cap
            res["N_all"] += u["picks"][p] in cap
        res["leave_ab"] += la is not None
        res["leave_up"] += lu is not None
        dg = ""
        if it["prefix_is_engine"]:
            res["repro_n"] += 1
            same = a["digests"][:p + 1] == it["engine_digests"] and a["picks"][p] == it["engine_token"]
            res["repro"] += same
            dg = "= rung f run" if same else "DIFFER"

        def cell(o, lv):
            return f"{o['picks'][p]} ({o['gaps'][p]:.3f}){'' if lv is None else f', leaves at {lv}'}"

        capt = "; ".join(f"{t} {it['captured_text'][t]!r} ({len(c)})" for t, c in it["captured"].items())
        res["rows"].append(f"| {k[0]} {k[1]} | {it['reference']} | {it['region']} {p} | {capt} | "
                           f"{it['provider_margin']} ({it['margin_kind']}) | {cell(a, la)} | {cell(u, lu)} | {dg} |")
    return res


def sign_p(b: int, c: int) -> tuple[float, bool]:
    """The one-sided sign test of b against c: P(Bin(b + c, 1/2) >= b) and whether it is below 0.01 (exact integers;
    b + c = 0 gives 1)."""
    n = b + c
    tail = sum(math.comb(n, i) for i in range(b, n + 1))
    return tail / 2 ** n, tail * 100 < 2 ** n


def count_x(items: list[dict], forms: dict) -> dict:
    """K, N, P over M and over the both-BUG items; b/c (upstream v placebo) and K v P on each set; the digest check."""
    names = ("absorbed", "upstream", "placebo")
    sets = {"M": {"n": 0}, "both": {"n": 0}}
    for st in sets.values():
        st.update({f: 0 for f in names}, b=0, c=0, kp_k=0, kp_p=0)
    res = {"sets": sets, "repro": 0, "repro_n": 0, "rows": [], "leave": {f: 0 for f in names}}
    for it in items:
        k = (it["prompt_id"], it["effort"])
        tags = ["M"] + (["both"] if it["both_bug"] else [])
        for t in tags:
            sets[t]["n"] += 1
        if "skip" in it:
            res["rows"].append(f"| {k[0]} {k[1]} | {it['reference']} | | skipped: {it['skip']} | | | | | |")
            continue
        p, cap = it["p"], {int(t) for t in it["captured"]}
        hit = {f: forms[f][k]["picks"][p] in cap for f in names}
        for t in tags:
            st = sets[t]
            for f in names:
                st[f] += hit[f]
            st["b"] += hit["upstream"] and not hit["placebo"]
            st["c"] += hit["placebo"] and not hit["upstream"]
            st["kp_k"] += hit["absorbed"] and not hit["placebo"]
            st["kp_p"] += hit["placebo"] and not hit["absorbed"]
        for f in names:
            res["leave"][f] += leaves(forms[f][k], it["prefix"]) is not None
        dg = ""
        if it["prefix_is_engine"]:
            a = forms["absorbed"][k]
            res["repro_n"] += 1
            same = a["digests"][:p + 1] == it["engine_digests"] and a["picks"][p] == it["engine_token"]
            res["repro"] += same
            dg = "= rung f run" if same else "DIFFER"

        def cell(f):
            o = forms[f][k]
            lv = leaves(o, it["prefix"])
            return f"{o['picks'][p]} ({o['gaps'][p]:.3f}){'' if lv is None else f', leaves at {lv}'}"

        capt = "; ".join(f"{t} {it['captured_text'][t]!r} ({len(c)})" for t, c in it["captured"].items())
        both = "both" if it["both_bug"] else "only"
        res["rows"].append(f"| {k[0]} {k[1]} | {it['reference']} ({both}) | {it['region']} {p} | {capt} | "
                           f"{it['provider_margin']} ({it['margin_kind']}) | {cell('absorbed')} | {cell('upstream')} | "
                           f"{cell('placebo')} | {dg} |")
    for st in sets.values():
        st["p"], st["fail"] = sign_p(st["b"], st["c"])
    return res


def main_x(argv: list[str]) -> int:
    with open(argv[0], encoding="utf-8") as f:
        items = json.load(f)
    forms = {"absorbed": load(argv[1]), "upstream": load(argv[2]), "placebo": load(argv[3])}
    bad = check(items, forms)
    if bad:
        print(f"f5_table: {len(bad)} probe lines missing or wrong, no count:", file=sys.stderr)
        for b in bad[:40]:
            print("  " + b, file=sys.stderr)
        return 2
    r = count_x(items, forms)
    print("| item | reference | region, p | captured (captures) | provider margin | absorbed: pick, gap | "
          "upstream: pick, gap | placebo: pick, gap | digests |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(r["rows"]))
    print()
    for name, label in (("M", "M (BUG against at least one reference)"), ("both", "the items BUG against both")):
        st = r["sets"][name]
        print(f"{label}: {st['n']} items; captured token: upstream N = {st['upstream']}, absorbed K = "
              f"{st['absorbed']}, placebo P = {st['placebo']}")
        print(f"  upstream v placebo: b = {st['b']}, c = {st['c']}, one-sided p = {st['p']:.4g}: "
              f"{'FAIL (p < 0.01)' if st['fail'] else 'pass'}")
        kp_p, _ = sign_p(st["kp_k"], st["kp_p"])
        print(f"  reported beside only: absorbed v placebo b = {st['kp_k']}, c = {st['kp_p']} (p = {kp_p:.4g})")
    fail = r["sets"]["M"]["fail"] or r["sets"]["both"]["fail"]
    print("f5x FAILS: change 2 is revisited before rung f is called passed" if fail else "f5x passes")
    print("control, reporting only: a pick other than the forced token before p: "
          + ", ".join(f"{f} {v}" for f, v in r["leave"].items()) + f" of {r['sets']['M']['n']}")
    print(f"absorbed probe reproduces the rung f run's digests (prefix = the engine's own ids): "
          f"{r['repro']} of {r['repro_n']}")
    if r["repro"] != r["repro_n"]:
        print("the absorbed probe is not the engine of rung f: the count means nothing", file=sys.stderr)
        return 3
    return 1 if fail else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--placebo":
        if len(argv) != 5:
            print(__doc__, file=sys.stderr)
            return 2
        return main_x(argv[1:])
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        items = json.load(f)
    ab, up = load(argv[1]), load(argv[2])
    bad = check(items, {"absorbed": ab, "upstream": up})
    if bad:
        print(f"f5_table: {len(bad)} probe lines missing or wrong, no count:", file=sys.stderr)
        for b in bad[:40]:
            print("  " + b, file=sys.stderr)
        return 2
    r = count(items, ab, up)
    print("| item | reference | region, p | captured (captures) | provider margin | absorbed: pick, gap | "
          "upstream: pick, gap | digests |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(r["rows"]))
    print()
    fail = r["N"] > r["K"] or r["N_all"] > r["K_all"]
    print(f"upstream form gives a captured token at N = {r['N']} of M = {r['M']}, absorbed form at K = {r['K']}")
    print(f"over the {r['M_all']} items BUG against all captures: N = {r['N_all']}, K = {r['K_all']}")
    print("N > K on either: rung f FAILS on f5 (change 2 is revisited)" if fail else "N <= K on both: f5's check passes")
    print(f"control, reporting only: a pick other than the forced token before p: absorbed {r['leave_ab']} of "
          f"{r['M']}, upstream {r['leave_up']} of {r['M']}")
    print(f"absorbed probe reproduces the rung f run's digests (prefix = the engine's own ids): "
          f"{r['repro']} of {r['repro_n']}")
    if r["repro"] != r["repro_n"]:
        print("the absorbed probe is not the engine of rung f: the count means nothing", file=sys.stderr)
        return 3
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
