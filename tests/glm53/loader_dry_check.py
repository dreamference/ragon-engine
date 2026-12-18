# Dry check of the GLM-5.3 loader against the real checkpoint before (or while) it downloads: every tensor
# src/core/glm53_weights.cpp requests, by the same shape rules, must be in the index, and in every complete shard
# already on disk its dtype and shape must match the header. Also prints the weight bytes per stage at the cut.
# Usage: python3 loader_dry_check.py SNAPSHOT_DIR [INDEX_JSON]
import json, os, struct, sys, glob
snap = sys.argv[1]
c = json.load(open(os.path.join(snap, "config.json"))); c = c.get("text_config", c)
D, V, Hc = c["hidden_size"], c["vocab_size"], c["hc_mult"]; NW = (2 + Hc) * Hc
KD = c["linear_num_heads"] * c["linear_head_dim"]; R = c["linear_head_dim"]
QH, OH = c["num_attention_heads"] * c["qk_nope_head_dim"], c["num_attention_heads"] * c["v_head_dim"]
QR, KR, IH, ID = c["q_lora_rank"], c["kv_lora_rank"], c["index_n_heads"] * c["index_head_dim"], c["index_head_dim"]
E, I, SI = c["n_routed_experts"], c["moe_intermediate_size"], c["moe_intermediate_size"] * c["n_shared_experts"]
P = "model.language_model."
exp = {P + "embed_tokens.weight": ("BF16", [V, D]), P + "norm.weight": ("BF16", [D]), "lm_head.weight": ("BF16", [V, D])}
def nv(n, N, K):
    exp[n + ".weight"] = ("U8", [N, K // 2]); exp[n + ".weight_scale"] = ("F8_E4M3", [N, K // 16])
    exp[n + ".weight_scale_2"] = ("F32", None); exp[n + ".input_scale"] = ("F32", None)
for L, t in enumerate(c["layer_types"][: c["num_hidden_layers"]]):
    p = f"{P}layers.{L}."
    for w in ("attn", "ffn"):
        exp[p + f"hc_{w}_fn"] = ("BF16", [NW, Hc * D]); exp[p + f"hc_{w}_base"] = ("F32", [NW]); exp[p + f"hc_{w}_scale"] = ("F32", [3])
    exp[p + "input_layernorm.weight"] = ("BF16", [D]); exp[p + "post_attention_layernorm.weight"] = ("BF16", [D])
    a = p + "self_attn."
    if t == "linear_attention":
        for n in "qkv":
            exp[a + f"{n}_proj.weight"] = ("BF16", [KD, D]); exp[a + f"{n}_conv1d.weight"] = ("F32", [KD, 1, c["linear_conv_kernel_dim"]])
        for n in "fg":
            exp[a + f"{n}_a_proj.weight"] = ("BF16", [R, D]); exp[a + f"{n}_b_proj.weight"] = ("BF16", [KD, R])
        exp[a + "b_proj.weight"] = ("BF16", [c["linear_num_heads"], D]); exp[a + "dt_bias"] = ("F32", [KD])
        exp[a + "A_log"] = ("F32", [c["linear_num_heads"]]); exp[a + "o_norm.weight"] = ("BF16", [R]); exp[a + "o_proj.weight"] = ("BF16", [D, KD])
    else:
        x = a + "indexer."
        exp.update({a + "q_a_proj.weight": ("BF16", [QR, D]), a + "q_a_layernorm.weight": ("BF16", [QR]), a + "q_b_proj.weight": ("BF16", [QH, QR]),
                    a + "kv_a_proj_with_mqa.weight": ("BF16", [KR, D]), a + "kv_a_layernorm.weight": ("BF16", [KR]),
                    a + "kv_b_proj.weight": ("BF16", [QH + OH, KR]), a + "o_proj.weight": ("BF16", [D, OH]),
                    x + "wq_b.weight": ("BF16", [IH, QR]), x + "wk.weight": ("BF16", [ID, D]), x + "k_norm.weight": ("BF16", [ID]),
                    x + "k_norm.bias": ("BF16", [ID]), x + "index_kpool_compress_gate": ("BF16", [ID, D]),
                    x + "index_kpool_compress_ape": ("BF16", [c["index_kpool"], ID]), x + "weights_proj.weight": ("BF16", [c["index_n_heads"], D])})
    m = p + "mlp."
    if L < c["first_k_dense_replace"]:
        for n in ("gate", "up"): nv(m + f"{n}_proj", c["intermediate_size"], D)
        nv(m + "down_proj", D, c["intermediate_size"])
    else:
        exp[m + "gate.weight"] = ("BF16", [E, D]); exp[m + "gate.e_score_correction_bias"] = ("F32", [E])
        for e in range(E):
            for n in ("gate", "up"): nv(m + f"experts.{e}.{n}_proj", I, D)
            nv(m + f"experts.{e}.down_proj", D, I)
        for n, s in (("gate", [SI, D]), ("up", [SI, D]), ("down", [D, SI])): exp[m + f"shared_experts.{n}_proj.weight"] = ("BF16", s)
idx = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
missing = [n for n in exp if n not in idx]
seen, bad, nbytes = 0, [], {}
for f in sorted(set(idx.values())):
    path = os.path.join(snap, f)
    if not os.path.exists(path) or os.path.realpath(path).endswith(".incomplete"): continue
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hdr = json.loads(h.read(n))
    if os.path.getsize(path) != 8 + n + max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"): continue
    for k, v in hdr.items():
        if k not in exp: continue
        seen += 1; dt, sh = exp[k]
        if v["dtype"] != dt or (sh is not None and v["shape"] != sh) or (sh is None and v["shape"] not in ([], [1])):
            bad.append(f"{k}: {v['dtype']} {v['shape']}, loader expects {dt} {sh if sh is not None else 'scalar'}")
print(f"expected {len(exp)} tensors (layers 0-{c['num_hidden_layers'] - 1}, no MTP); absent from the index: {len(missing)}; "
      f"checked in complete shards: {seen}; mismatches: {len(bad)}")
for b in missing[:5]: print("  not in index:", b)
for b in bad[:15]: print("  ", b)
size = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}
import re
def stage_bytes(lo, hi, extra):
    tot = 0
    for k, (dt, sh) in exp.items():
        m = re.search(r"layers\.(\d+)\.", k)
        if (m and lo <= int(m.group(1)) < hi) or (not m and k in extra):
            n = 1
            for d in (sh or [1]): n *= d
            tot += n * size[dt]
    return tot
cut = 24
s0 = stage_bytes(0, cut, {P + "embed_tokens.weight"}); s1 = stage_bytes(cut, c["num_hidden_layers"], {P + "norm.weight", "lm_head.weight"})
print(f"weights without MTP: stage 0 (layers 0-{cut - 1} + embedding) {s0 / 1e9:.1f} GB, stage 1 (layers {cut}-{c['num_hidden_layers'] - 1} + head) {s1 / 1e9:.1f} GB")
