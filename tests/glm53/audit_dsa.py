# Audit of the DSA layers in a rung c stage check: each step of the absorbed attention recomputed in float64 from the
# kernel's OWN input to that step, so one rounding flip does not cascade into the next step.
# Usage: RAGON_GLM53_DUMP=DIR ragon-glm53-stage-check CKPT REF FIRST LAST, then
#   python3 tests/glm53/audit_dsa.py tests/glm53 CKPT REF DIR L1,L2,...
# The checker dumps per DSA layer (dsa_L.bin, BF16): q, q_abs, o_lat, core, attn, the cached latents, the kernel's
# q_resid and its rounded softmax weights P [T][H][index_topk + 3] (entries past a row's selection left at 0xFFFF).
# Steps: q_resid and the latents: the reference's rounded chain (x . W, norm, weight) or within two steps of the float64
# chain (three roundings); q = q_resid . q_b from the kernel's own q_resid; q_abs = q . kv_b_k; P against the float64 softmax of the
# kernel's own scores q_abs . latents / 16; o_lat = P . latents from the kernel's own P (within two steps, as judged
# before P was dumped); core = o_lat . kv_b_v; attn = core . o_proj^T.
# Rule (the kernels' unit-test rule for an F32 dot product): an element is explained when it equals the BF16 rounding
# of the float64 value or lies within one BF16 step + 2^-20 * sum|terms| of it (F32 accumulation in another order).
# The allowance follows each value through what the kernel does to it:
# - a normed value c = v * r * w (r = 1/rms of v's row) gets 2^-20 * sum|terms of v| * r * |w|: real layer 39 of
#   short-03, token 25, latent 249 has sum|terms| 1.53 cancelling to v = -4.4e-11, an allowance of 4.2e-5, and the
#   kernel's value is 6.2e-8 from float64;
# - p_j = softmax(s)_j with s_k = (q_abs . c_k) / 16 accumulated in F32: |dp_j| <= p_j (|ds_j| + sum_k p_k |ds_k|),
#   so sum|terms| of p_j is p_j (A_j + sum_k p_k A_k), A_k = sum_r |q_abs_r c_kr| / 16; below 2^-126 (F32's
#   smallest normal) the kernel's exp may flush to zero.
# Anything else is a kernel bug: the script prints it and exits 1.
import json, os, sys
import numpy as np

G = sys.argv[1]
sys.path.insert(0, G)
import g53bin, ref_real as rr  # noqa: E402
from ref_layers import EPS, bf16, rmsnorm  # noqa: E402

ckpt, ref, dump = sys.argv[2:5]
cfg = json.load(open(os.path.join(ckpt, "config.json")))
cfg = cfg.get("text_config", cfg)
H, dn, R, Rq = cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["kv_lora_rank"], cfg["q_lora_rank"]
S = cfg["index_topk"] + 3  # kDsaMaxAttend: the top tokens plus the unfinished group of 4
W = rr.Weights(ckpt)
O_LAT_STEPS = 2


def u2f(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def step(v):
    return 2.0 ** (np.floor(np.log2(np.abs(v) + 1e-300)) - 7)


def judge(name, got, raw, terms, steps=1, floor=0.0, want=None):
    """got: the kernel's BF16 values; raw: float64 recomputation from the kernel's inputs; terms: sum |a_i b_i|;
    want: the rounded value that is always explained (default BF16(raw))."""
    want = bf16(raw) if want is None else want
    d = got != want
    tol = steps * step(raw) + 2.0 ** -20 * terms + floor
    bad = d & (np.abs(got - raw) > tol)
    print(f"  {name:7s} {d.mean():.5f} differ ({d.sum()}), unexplained {bad.sum()}"
          + (f", worst |got-raw| {np.abs(got - raw)[d].max():.3e} at sum|terms| {terms[d][np.abs(got - raw)[d].argmax()]:.3e}" if d.any() else ""))
    return int(bad.sum())


def normed(x, Wa, w):
    """The float64 chain rmsnorm(x . Wa^T) * w, the reference's rounded chain and the allowance terms (sum|terms| of
    x . Wa^T times r |w|)."""
    v = x @ Wa.T
    r = 1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + EPS)
    return v * r * w, bf16(bf16(rmsnorm(bf16(v))) * w), (np.abs(x) @ np.abs(Wa).T) * r * np.abs(w)


fails = 0
for L in [int(a) for a in sys.argv[5].split(",")]:
    Wm = rr.mla_weights(W, L)
    x = np.asarray(g53bin.read(f"{ref}/layer_{L}.g53")["attn_in"], np.float64)
    T = x.shape[0]
    raw = np.fromfile(f"{dump}/dsa_{L}.bin", np.uint16)
    sizes = [T * H * dn, T * H * R, T * H * R, T * H * dn, T * x.shape[1], T * R, T * Rq, T * H * S]
    if raw.size != sum(sizes):
        print(f"layer {L}: dsa_{L}.bin holds {raw.size} values, the audit reads {sum(sizes)}: dump it again with this "
              f"checker\nFAIL")
        sys.exit(1)
    parts = np.split(raw, np.cumsum(sizes)[:-1])
    p_bits = parts[7].reshape(T, H, S)
    q_k, qabs_k, olat_k, core_k, attn_k, c_k, qr_k, p_k = (u2f(a) for a in parts)
    q_k, qabs_k, olat_k, core_k = (q_k.reshape(T, H, dn), qabs_k.reshape(T, H, R), olat_k.reshape(T, H, R),
                                   core_k.reshape(T, H, dn))
    attn_k, c_k, qr_k, p_k = attn_k.reshape(T, -1), c_k.reshape(T, R), qr_k.reshape(T, Rq), p_k.reshape(T, H, S)
    print(f"layer {L} (DSA): {T} tokens, {H} heads")
    # In the stage check every row attends all its causal tokens (T <= index_topk), so P's row t holds t + 1 entries.
    causal = np.arange(S)[None, :] <= np.arange(T)[:, None]
    wrote = p_bits != 0xFFFF
    layout = int((wrote != causal[:, None, :]).sum())
    if layout:
        print(f"  P      {layout} entries written outside the causal rows (or missing)")
        fails += layout
    for name, got, Wa, w in (("q_resid", qr_k, Wm["q_a"], Wm["q_a_norm"]), ("latent", c_k, Wm["kv_a"], Wm["kv_a_norm"])):
        val, chain, terms = normed(x, Wa, w)
        fails += judge(name, got, val, terms, steps=2, want=chain)
    fails += judge("q", q_k, (qr_k @ Wm["q_b"].T).reshape(T, H, dn), (np.abs(qr_k) @ np.abs(Wm["q_b"]).T).reshape(T, H, dn))
    kvb = Wm["kv_b"].reshape(H, 2 * dn, R)
    wk, wv = kvb[:, :dn], kvb[:, dn:]
    fails += judge("q_abs", qabs_k, np.einsum("thd,hdr->thr", q_k, wk), np.einsum("thd,hdr->thr", np.abs(q_k), np.abs(wk)))
    pg, pr, pt = [], [], []
    olat, oterms = np.zeros((T, H, R)), np.zeros((T, H, R))
    for t in range(T):
        s = qabs_k[t] @ c_k[: t + 1].T * dn ** -0.5
        a = np.abs(qabs_k[t]) @ np.abs(c_k[: t + 1]).T * dn ** -0.5
        e = np.exp(s - s.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        pg.append(p_k[t, :, : t + 1].ravel())
        pr.append(p.ravel())
        pt.append((p * (a + (p * a).sum(-1, keepdims=True))).ravel())
        p_t = np.nan_to_num(p_k[t, :, : t + 1])
        olat[t], oterms[t] = p_t @ c_k[: t + 1], p_t @ np.abs(c_k[: t + 1])
    fails += judge("P", np.concatenate(pg), np.concatenate(pr), np.concatenate(pt), floor=2.0 ** -126)
    fails += judge("o_lat", olat_k, olat, oterms, steps=O_LAT_STEPS)
    fails += judge("core", core_k, np.einsum("thr,hvr->thv", olat_k, wv), np.einsum("thr,hvr->thv", np.abs(olat_k), np.abs(wv)))
    cf = core_k.reshape(T, -1)
    fails += judge("attn", attn_k, cf @ Wm["o_proj"].T, np.abs(cf) @ np.abs(Wm["o_proj"]).T)
# 2026-12-18 (box 1): the real DSA layers of short-00 and short-03 (3 to 43) print ok, P bit-exact or one-step flips;
# on the synthetic checkpoint the clean kernel prints ok, a softmax scale off by 0.2 % leaves 434 P elements
# unexplained, a scale of 1/8 5,737, kv_b's key and value rows swapped 425,193 q_abs and 212,592 core elements.
print("ok" if fails == 0 else f"FAIL: {fails} unexplained elements")
sys.exit(1 if fails else 0)
