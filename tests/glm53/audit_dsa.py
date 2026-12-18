# Audit of the DSA layers in a rung c stage check: each step of the absorbed attention recomputed in float64 from the
# kernel's OWN input to that step, so one rounding flip does not cascade into the next step.
# Usage: RAGON_GLM53_DUMP=DIR ragon-glm53-stage-check CKPT REF FIRST LAST, then
#   python3 tests/glm53/audit_dsa.py tests/glm53 CKPT REF DIR L1,L2,...
# Steps: q = q_resid . q_b (q_resid from the reference's attn_in, as the kernel's); the cached latents against the
# float64 chain kv_a, norm, weight (within two steps: three roundings); q_abs = q . kv_b_k;
# o_lat = BF16(P) . latents with P = softmax of q_abs . latents / 16 (P is rounded to BF16 inside the kernel and not
# dumped, so o_lat is judged within 1 ulp); core = o_lat . kv_b_v; attn = core . o_proj^T.
# Rule (the kernels' unit-test rule for an F32 dot product): an element is explained when it equals the BF16 rounding
# of the float64 value or lies within one BF16 step + 2^-20 * sum|terms| of it (F32 accumulation in another order).
# Anything else is a kernel bug: the script prints it and exits 1.
import json, os, sys
import numpy as np

G = sys.argv[1]
sys.path.insert(0, G)
import g53bin, ref_real as rr  # noqa: E402
from ref_layers import bf16, rmsnorm  # noqa: E402

ckpt, ref, dump = sys.argv[2:5]
cfg = json.load(open(os.path.join(ckpt, "config.json")))
cfg = cfg.get("text_config", cfg)
H, dn, R = cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["kv_lora_rank"]
W = rr.Weights(ckpt)


def u2f(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def step(v):
    return 2.0 ** (np.floor(np.log2(np.abs(v) + 1e-300)) - 7)


def judge(name, got, raw, terms, within_ulp=False):
    """got: the kernel's BF16 values; raw: float64 recomputation from the kernel's inputs; terms: sum |a_i b_i|."""
    want = bf16(raw)
    d = got != want
    tol = (2 if within_ulp else 1) * step(raw) + 2.0 ** -20 * terms
    bad = d & (np.abs(got - raw) > tol)
    print(f"  {name:6s} {d.mean():.5f} differ ({d.sum()}), unexplained {bad.sum()}"
          + (f", worst |got-raw| {np.abs(got - raw)[d].max():.3e} at sum|terms| {terms[d][np.abs(got - raw)[d].argmax()]:.3e}" if d.any() else ""))
    return int(bad.sum())


fails = 0
for L in [int(a) for a in sys.argv[5].split(",")]:
    Wm = rr.mla_weights(W, L)
    x = np.asarray(g53bin.read(f"{ref}/layer_{L}.g53")["attn_in"], np.float64)
    T = x.shape[0]
    raw = np.fromfile(f"{dump}/dsa_{L}.bin", np.uint16)
    sizes = [T * H * dn, T * H * R, T * H * R, T * H * dn, T * x.shape[1], T * R]
    q_k, qabs_k, olat_k, core_k, attn_k, c_k = (u2f(a) for a in np.split(raw, np.cumsum(sizes)[:-1]))
    q_k, qabs_k, olat_k, core_k = (q_k.reshape(T, H, dn), qabs_k.reshape(T, H, R), olat_k.reshape(T, H, R),
                                   core_k.reshape(T, H, dn))
    attn_k, c_k = attn_k.reshape(T, -1), c_k.reshape(T, R)
    print(f"layer {L} (DSA): {T} tokens, {H} heads")
    q_resid = bf16(bf16(rmsnorm(bf16(x @ Wm["q_a"].T))) * Wm["q_a_norm"])
    c_ref = bf16(bf16(rmsnorm(bf16(x @ Wm["kv_a"].T))) * Wm["kv_a_norm"])
    # Latents: three roundings (kv_a, the norm, the weight) from one float64 chain; a flip moves an element by at most
    # two steps of the unrounded value (a kv_a flip also moves its row's rms by < 2^-8 / sqrt(R) relative).
    c_raw = rmsnorm(x @ Wm["kv_a"].T) * Wm["kv_a_norm"]
    d = c_k != c_ref
    bad = d & (np.abs(c_k - c_raw) > 2 * step(c_raw))
    print(f"  latent {d.mean():.5f} differ from the reference's ({d.sum()}), unexplained {bad.sum()}")
    fails += int(bad.sum())
    fails += judge("q", q_k, (q_resid @ Wm["q_b"].T).reshape(T, H, dn), (np.abs(q_resid) @ np.abs(Wm["q_b"]).T).reshape(T, H, dn))
    kvb = Wm["kv_b"].reshape(H, 2 * dn, R)
    wk, wv = kvb[:, :dn], kvb[:, dn:]
    fails += judge("q_abs", qabs_k, np.einsum("thd,hdr->thr", q_k, wk), np.einsum("thd,hdr->thr", np.abs(q_k), np.abs(wk)))
    olat, oterms = np.zeros((T, H, R)), np.zeros((T, H, R))
    for t in range(T):
        s = qabs_k[t] @ c_k[: t + 1].T * dn ** -0.5
        p = np.exp(s - s.max(-1, keepdims=True))
        p = bf16(p / p.sum(-1, keepdims=True))
        olat[t], oterms[t] = p @ c_k[: t + 1], p @ np.abs(c_k[: t + 1])
    fails += judge("o_lat", olat_k, olat, oterms, within_ulp=True)
    fails += judge("core", core_k, np.einsum("thr,hvr->thv", olat_k, wv), np.einsum("thr,hvr->thv", np.abs(olat_k), np.abs(wv)))
    cf = core_k.reshape(T, -1)
    fails += judge("attn", attn_k, cf @ Wm["o_proj"].T, np.abs(cf) @ np.abs(Wm["o_proj"]).T)
# Synthetic run 2026-12-18 (real sizes, random weights, 13 tokens): attn 97.9 % within 1 ulp of ref_real.py, all of
# it explained: q 0.06 % flips (seeds), o_lat bit-exact from the kernel's own q_abs, every later step only seed flips.
print("ok" if fails == 0 else f"FAIL: {fails} unexplained elements")
sys.exit(1 if fails else 0)
