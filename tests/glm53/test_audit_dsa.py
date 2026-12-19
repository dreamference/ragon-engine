#!/usr/bin/env python3
"""audit_dsa.py on a crafted DSA dump of a tiny synthetic checkpoint (no weights, no GPU).

The clean dump is what an exact kernel writes: every step the BF16 rounding of its float64 value from the dumped
inputs, so the audit prints ok. Edited copies must FAIL at the step that names the edit:
- one attn element set to NaN (a NaN compares false against every tolerance, so it must count as unexplained);
- one BF16 ulp added to every 5th o_lat element: about half of them land more than one step from float64, so the
  o_lat step (one step, as core and attn) flags at least a quarter of them; at two steps it would flag none.
Run: python3 tests/glm53/test_audit_dsa.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import g53bin  # noqa: E402
from ref_layers import bf16, rmsnorm  # noqa: E402
from test_ref_real import P, write_ckpt  # noqa: E402

L, T, D, H, DN, R, RQ, TOPK = 3, 7, 64, 4, 16, 32, 24, 8
S = TOPK + 3  # kDsaMaxAttend


def weights(rng):
    r = lambda *s, sc=0.1: bf16(rng.standard_normal(s) * sc)  # noqa: E731
    w = dict(q_a=r(RQ, D), q_a_norm=1 + r(RQ), q_b=r(H * DN, RQ), kv_a=r(R, D), kv_a_norm=1 + r(R),
             kv_b=r(H * 2 * DN, R), o_proj=r(D, H * DN))
    w = {k: bf16(v) for k, v in w.items()}
    a = f"{P}layers.{L}.self_attn."
    names = dict(q_a="q_a_proj.weight", q_a_norm="q_a_layernorm.weight", q_b="q_b_proj.weight",
                 kv_a="kv_a_proj_with_mqa.weight", kv_a_norm="kv_a_layernorm.weight", kv_b="kv_b_proj.weight",
                 o_proj="o_proj.weight")
    return w, {a + names[k]: g53bin.bf16_bits(v) for k, v in w.items()}


def clean_dump(x, w):
    """The dump an exact kernel writes, in the checker's order: q, q_abs, o_lat, core, attn, latents, q_resid, P."""
    def chain(Wa, nw):
        return bf16(bf16(rmsnorm(bf16(x @ Wa.T))) * nw)

    qr, c = chain(w["q_a"], w["q_a_norm"]), chain(w["kv_a"], w["kv_a_norm"])
    q = bf16((qr @ w["q_b"].T).reshape(T, H, DN))
    kvb = w["kv_b"].reshape(H, 2 * DN, R)
    wk, wv = kvb[:, :DN], kvb[:, DN:]
    qabs = bf16(np.einsum("thd,hdr->thr", q, wk))
    p_bits = np.full((T, H, S), 0xFFFF, np.uint16)
    olat = np.zeros((T, H, R))
    for t in range(T):
        s = qabs[t] @ c[: t + 1].T * DN ** -0.5
        e = np.exp(s - s.max(-1, keepdims=True))
        p = bf16(e / e.sum(-1, keepdims=True))
        p_bits[t, :, : t + 1] = g53bin.bf16_bits(p)
        olat[t] = p @ c[: t + 1]
    olat = bf16(olat)
    core = bf16(np.einsum("thr,hvr->thv", olat, wv))
    attn = bf16(core.reshape(T, -1) @ w["o_proj"].T)
    parts = [g53bin.bf16_bits(a).ravel() for a in (q, qabs, olat, core, attn, c, qr)] + [p_bits.ravel()]
    return parts


def audit(d, parts, name):
    dump = os.path.join(d, name)
    os.makedirs(dump)
    np.concatenate(parts).astype(np.uint16).tofile(os.path.join(dump, f"dsa_{L}.bin"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "audit_dsa.py"), HERE, os.path.join(d, "ck"),
                        os.path.join(d, "ref"), dump, str(L)], capture_output=True, text=True)
    steps = {m[0]: int(m[1]) for m in re.findall(r"^\s+(\S+)\s.*unexplained (\d+)", r.stdout, re.M)}
    return r.returncode, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr, steps


def main() -> int:
    rng = np.random.default_rng(20261219)
    w, tensors = weights(rng)
    x = bf16(rng.standard_normal((T, D)))
    fails = []
    with tempfile.TemporaryDirectory() as d:
        ck, ref = os.path.join(d, "ck"), os.path.join(d, "ref")
        os.makedirs(ck)
        os.makedirs(ref)
        write_ckpt(ck, tensors)
        cfg = dict(num_attention_heads=H, qk_nope_head_dim=DN, kv_lora_rank=R, q_lora_rank=RQ, index_topk=TOPK)
        json.dump(dict(text_config=cfg), open(os.path.join(ck, "config.json"), "w"))
        g53bin.write(os.path.join(ref, f"layer_{L}.g53"), {"attn_in": g53bin.Bf16(x)})
        parts = clean_dump(x, w)

        code, last, steps = audit(d, parts, "clean")
        if code != 0 or last != "ok":
            fails.append(f"clean dump: exit {code}, '{last}' (want ok): {steps}")

        nan = [a.copy() for a in parts]
        nan[4][5] = 0x7FC0  # one attn element NaN
        code, last, steps = audit(d, nan, "nan")
        if code != 1 or steps.get("attn", 0) < 1:
            fails.append(f"NaN attn element: exit {code}, attn unexplained {steps.get('attn')} (want FAIL, >= 1)")

        moved = [a.copy() for a in parts]
        moved[2][::5] += 1  # one BF16 ulp up in magnitude on every 5th o_lat element
        n = moved[2][::5].size
        code, last, steps = audit(d, moved, "olat")
        if code != 1 or steps.get("o_lat", 0) < n // 4:
            fails.append(f"o_lat +1 ulp on {n} elements: exit {code}, o_lat unexplained {steps.get('o_lat')} "
                         f"(want FAIL, >= {n // 4})")
        else:
            print(f"o_lat +1 ulp on {n} elements: {steps['o_lat']} unexplained at the o_lat step")
    for f in fails:
        print("FAIL:", f)
    print("ok" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
