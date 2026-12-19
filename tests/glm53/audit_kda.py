# Audit of the KDA layers in a rung c stage check: where does the kernel leave the reference, and why.
# Usage: RAGON_GLM53_DUMP=DIR ragon-glm53-stage-check CKPT REF FIRST LAST, then
#   python3 tests/glm53/audit_kda.py tests/glm53 CKPT REF DIR L1,L2,...
# Per KDA layer it prints: the projections' BF16 flips against a float64 product (seeds; distance from the BF16
# midpoint in steps), the reference downstream of the kernel's own projections against the kernel's output (with the
# unit test's midpoint rule), the kernel's F32 state against the reference per head (relative error, and the error's
# singular values: one dominant value = one seed), and every conv + SiLU output within 2e-3 of a step of a BF16
# midpoint. A deviation that no seed explains is a kernel bug. Synthetic run 2026-12-18: layer 2's 2.2 % inexact
# attn came from two projection flips (downstream of them bit-exact); layer 4's one 2-ulp element from v head 0
# channel 15's conv output at 4.3e-6 of a step from a midpoint (state error rank one in that column); every other
# head's state within 1.2e-7 relative.
# Verdict (design note section 7), each step from the kernel's own input to it (the checker dumps the kernel's conv
# outputs and o in kda_L.trace): the projections, conv + SiLU, the recurrence (decay and beta as the kernel forms
# them) and the gated norm. An element is explained when it is the BF16 rounding of the float64 value or lies within
# one BF16 step + 2^-20 * sum|terms| of it; anything else is a kernel bug: the script prints it and exits 1, and
# prints ok and exits 0 otherwise.
import sys, json, os, numpy as np
G = sys.argv[1]; sys.path.insert(0, G)
import g53bin, ref_real as rr
from ref_layers import bf16, causal_conv_silu, l2n, kda_recurrent, gated_rmsnorm, sigmoid
ckpt, ref, dump = sys.argv[2:5]
cfg = json.load(open(os.path.join(ckpt, "config.json"))); cfg = cfg.get("text_config", cfg)
W = rr.Weights(ckpt); H = cfg["linear_num_heads"]
def bfbits(a): return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
def u2f(u): return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
fails = 0
def seeds(name, a, Wm, got):
    global fails
    raw = a @ Wm.T; terms = np.abs(a) @ np.abs(Wm).T
    want = bf16(raw); d = got != want
    if not d.any(): return f"{name}: 0 flips"
    st = 2.0 ** (np.floor(np.log2(np.abs(raw) + 1e-300)) - 7)
    bad = d & (np.abs(got - raw) > st + 2.0 ** -20 * terms); fails += int(bad.sum())
    if bad.any(): name += f" ({bad.sum()} UNEXPLAINED)"
    step = np.abs(want) * 0 + 2.0 ** (np.floor(np.log2(np.abs(raw) + 1e-300)) - 7)
    mid = np.floor(raw / step) * step + step / 2
    off = np.abs(raw - mid)[d] / step[d]
    big = np.abs(got - want)[d] / step[d]
    return f"{name}: {d.sum()} flips, max |raw-midpoint| {off.max():.2e} step, max move {big.max():.1f} ulp"
def judge(name, got, raw, terms):
    """An element is explained when it is the BF16 rounding of the float64 value or lies within one BF16 step +
    2^-20 * sum|terms| of it (F32 arithmetic in another order); returns the count of the others."""
    want = bf16(raw); d = got != want
    st = 2.0 ** (np.floor(np.log2(np.abs(raw) + 1e-300)) - 7)
    bad = d & ~(np.abs(got - raw) <= st + 2.0 ** -20 * terms)  # a NaN is never explained
    print(f"  {name:5s} {d.mean():.5f} differ ({d.sum()}), unexplained {bad.sum()}"
          + (f", worst |got-raw| {np.abs(got - raw)[d].max():.3e}" if d.any() else ""))
    for t, c in list(zip(*np.nonzero(bad)))[:8]:
        print(f"   UNEXPLAINED {name} [{t},{c}]: got {got[t, c]:.6g}, float64 {raw[t, c]:.6g}")
    return int(bad.sum())
for L in [int(a) for a in sys.argv[5].split(",")]:
    Wk = rr.kda_weights(W, L); x = np.asarray(g53bin.read(f"{ref}/layer_{L}.g53")["attn_in"], np.float64)
    T = x.shape[0]; C = Wk["q_proj"].shape[0]; K = C // H
    b = np.fromfile(f"{dump}/kda_{L}.bin", np.uint16); off = 0
    def take(n):
        global off; a = u2f(b[off:off + T * n]).reshape(T, n); off += T * n; return a
    kq, kk, kv, kf, kgate, kfa, kga, kb = take(C), take(C), take(C), take(C), take(C), take(K), take(K), take(H)
    kout = take(C)
    print(f"== layer {L}  (T={T}, H={H}, K={K})")
    print(" ", seeds("q", x, Wk["q_proj"], kq), "|", seeds("k", x, Wk["k_proj"], kk), "|", seeds("v", x, Wk["v_proj"], kv))
    print(" ", seeds("f_a", x, Wk["f_a"], kfa), "|", seeds("f", kfa, Wk["f_b"], kf), "|", seeds("g_a", x, Wk["g_a"], kga),
          "|", seeds("gate", kga, Wk["g_b"], kgate), "|", seeds("b", x, Wk["b_proj"], kb))
    # The reference downstream of the kernel's own projections.
    qkv, _ = causal_conv_silu(np.concatenate([kq, kk, kv], 1), np.concatenate([Wk["q_conv"], Wk["k_conv"], Wk["v_conv"]], 0), None)
    q, k, v = (a.reshape(T, H, -1) for a in np.split(bf16(qkv), 3, 1))
    g = -5.0 * sigmoid(np.exp(Wk["A_log"])[None, :, None] * (kf + Wk["dt_bias"]).reshape(T, H, -1))
    beta = bf16(sigmoid(kb))
    o, _ = kda_recurrent(l2n(q), l2n(k), v, g, beta, None)
    o = o.reshape(T, -1)
    want = bf16(gated_rmsnorm(bf16(o).reshape(T, H, K), Wk["o_norm"], kgate.reshape(T, H, K))).reshape(T, -1)
    ulp = 2.0 ** (np.floor(np.log2(np.abs(want) + 1e-300)) - 7)
    mv = np.abs(kout - want) > ulp
    step = 2.0 ** (np.floor(np.log2(np.abs(o) + 1e-300)) - 7); mid = np.floor(o / step) * step + step / 2
    at_mid = np.abs(o - mid) <= 2e-6 * np.abs(o)
    print(f"  out from kernel projections: exact {np.mean(kout == want):.4f}, beyond 1 ulp {mv.sum()} of {mv.size}, "
          f"of which not at a midpoint {np.sum(mv & ~at_mid)}, max {np.max(np.abs(kout - want) / ulp):.1f} ulp")
    if mv.any():
        t, c = np.nonzero(mv); print("   where (token, head):", sorted(set(zip(t.tolist(), (c // K).tolist())))[:12])
    if mv.any():
        for t, c in zip(*np.nonzero(mv)):
            h = c // K; oh = o[t, h * K:(h + 1) * K]
            s = 2.0 ** (np.floor(np.log2(abs(o[t, c]))) - 7); m = np.floor(o[t, c] / s) * s + s / 2
            print(f"   [{t},{c}] o {o[t, c]:.6e} (head rms {np.sqrt(np.mean(oh ** 2)):.3e}), |o-mid| {abs(o[t, c] - m) / s:.2e} step "
                  f"= {abs(o[t, c] - m) / abs(o[t, c]):.2e} rel; out got {kout[t, c]:.6g} want {want[t, c]:.6g}")
    f32 = lambda a: np.asarray(a, np.float32)
    o32, _ = kda_recurrent(f32(l2n(q)), f32(l2n(k)), f32(v), f32(g), f32(beta), None)
    o32 = np.asarray(o32, np.float64).reshape(T, -1)
    rel = np.abs(o32 - o) / (np.sqrt(np.mean(o.reshape(T, H, K) ** 2, -1)).repeat(K, -1) + 1e-30)
    print(f"  float32 recurrence vs float64: max error {rel.max():.2e} of the head rms; flips of bf16(o): {np.sum(bf16(o32) != bf16(o))}")
    for t, c in zip(*np.nonzero(mv)):
        print(f"   [{t},{c}] float32 o {o32[t, c]:.6e} vs float64 {o[t, c]:.6e}: bf16 {'same' if bf16(o32[t, c]) == bf16(o[t, c]) else 'FLIPS'}")
    _, S = kda_recurrent(l2n(q), l2n(k), v, g, beta, None)
    ks = np.fromfile(f"{dump}/kda_{L}.state", np.float32).astype(np.float64).reshape(S.shape)
    for h in range(H):
        e = np.abs(ks[h] - S[h]); print(f"  state head {h}: max |err| {e.max():.2e}, |S| max {np.abs(S[h]).max():.2e}, rel {e.max() / np.abs(S[h]).max():.2e}")
    for h in range(H):
        gc = np.cumsum(g[:, h, :], 0)          # [T, K] cumulative log decay
        e = np.abs(ks[h] - S[h]).max(1)        # per key channel
        bad = np.argsort(-e)[:3]
        print(f"  head {h}: cum decay min {gc[-1].min():.1f}, per-step g min {g[:, h, :].min():.2f}; worst channels "
              + ", ".join(f"{c}: err {e[c]:.1e} cumdecay {gc[-1, c]:.1f} beta.. " for c in bad))
    print("  beta per token head 0:", np.round(beta[:, 0], 3).tolist())
    kn = l2n(k)
    for h in range(H):
        cs = kn[:, h, :] @ kn[:, h, :].T; np.fill_diagonal(cs, 0)
        i, j = np.unravel_index(np.argmax(np.abs(cs)), cs.shape)
        print(f"  head {h}: max |cos(k_i,k_j)| {abs(cs[i, j]):.4f} at tokens {i},{j}")
    raw, _ = causal_conv_silu(np.concatenate([kq, kk, kv], 1), np.concatenate([Wk["q_conv"], Wk["k_conv"], Wk["v_conv"]], 0), None)
    st = 2.0 ** (np.floor(np.log2(np.abs(raw) + 1e-300)) - 7); md = np.floor(raw / st) * st + st / 2
    near = np.abs(raw - md) / st
    for t, cc in zip(*np.nonzero(near < 2e-3)):
        part = "qkv"[cc // C]; ch = cc % C
        print(f"  conv out near a midpoint: token {t} {part} head {ch // K} ch {ch % K}: {near[t, cc]:.1e} step")
    E = ks - S
    for h in range(H):
        u, sv, vt = np.linalg.svd(E[h]); print(f"  head {h} state error: singular values {np.round(sv[:3] / (sv[0] + 1e-30), 3).tolist()} (rank-1 = one seed), top v column {np.argmax(np.abs(vt[0]))}, top k row {np.argmax(np.abs(u[:, 0]))}")
    # The verdict, step by step from the kernel's own input to each step (kda_L.trace: the kernel's BF16 conv + SiLU
    # outputs and its o before the gated norm), as audit_dsa.py does for DSA: no seed search, no cascade.
    tr = u2f(np.fromfile(f"{dump}/kda_{L}.trace", np.uint16)).reshape(T, 4, C)
    xin = np.concatenate([kq, kk, kv], 1)
    wc = np.concatenate([Wk["q_conv"], Wk["k_conv"], Wk["v_conv"]], 0)
    Wn = wc.shape[1]
    xx = np.concatenate([np.zeros((Wn - 1, 3 * C)), xin], 0)
    pre = np.stack([(xx[t:t + Wn] * wc.T).sum(0) for t in range(T)])
    pterms = np.stack([(np.abs(xx[t:t + Wn]) * np.abs(wc.T)).sum(0) for t in range(T)])
    sg = sigmoid(pre)
    fails += judge("conv", tr[:, :3].reshape(T, 3 * C), pre * sg, pterms * np.abs(sg * (1 + pre * (1 - sg))) + np.abs(pre * sg))
    qn, kn = l2n(tr[:, 0].reshape(T, H, K)) * K ** -0.5, l2n(tr[:, 1].reshape(T, H, K))
    vt = tr[:, 2].reshape(T, H, K)
    St = np.zeros((H, K, K))
    o_raw, o_terms = np.zeros((T, H, K)), np.zeros((T, H, K))
    for t in range(T):  # the recurrence in float64 from the kernel's own q, k, v (decay and beta as the kernel forms them)
        St = St * np.exp(g[t])[:, :, None]
        u = (vt[t] - (St * kn[t][:, :, None]).sum(1)) * beta[t][:, None]
        St = St + kn[t][:, :, None] * u[:, None, :]
        o_raw[t] = (St * qn[t][:, :, None]).sum(1)
        o_terms[t] = (np.abs(St) * np.abs(qn[t])[:, :, None]).sum(1)
    o_k = tr[:, 3].reshape(T, H, K)
    fails += judge("o", o_k.reshape(T, C), o_raw.reshape(T, C), o_terms.reshape(T, C))
    out_raw = (Wk["o_norm"] * o_k / np.sqrt((o_k * o_k).mean(-1, keepdims=True) + 1e-5)
               * sigmoid(kgate.reshape(T, H, K))).reshape(T, C)
    fails += judge("out", kout, out_raw, 8 * np.abs(out_raw))
print("ok" if fails == 0 else f"FAIL: {fails} unexplained elements")
sys.exit(1 if fails else 0)
