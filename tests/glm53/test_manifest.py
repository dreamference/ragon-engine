"""Weight-free checks of the rung (a) manifest tool and of the checked-in manifest (python3 -m unittest)."""
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_manifest as cm  # noqa: E402


def write_shard(path, tensors):
    header, off = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = cm.DTYPE_BYTES[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    blob = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + b"\0" * off)


TINY = {
    "model.language_model.embed_tokens.weight": ("BF16", [8, 4]),
    "lm_head.weight": ("BF16", [8, 4]),
    "model.language_model.norm.weight": ("BF16", [4]),
}
for layer in range(cm.TARGET_LAYERS + 1):
    TINY[f"model.language_model.layers.{layer}.input_layernorm.weight"] = ("BF16", [4])
    TINY[f"model.language_model.layers.{layer}.mlp.experts.0.up_proj.weight"] = ("U8", [4, 2])
    TINY[f"model.language_model.layers.{layer}.mlp.experts.1.up_proj.weight_scale"] = ("F8_E4M3", [4, 1])


class ManifestTool(unittest.TestCase):
    def make_dir(self, tensors):
        d = tempfile.mkdtemp()
        names = sorted(tensors)
        half = len(names) // 2
        write_shard(os.path.join(d, "a.safetensors"), {n: tensors[n] for n in names[:half]})
        write_shard(os.path.join(d, "b.safetensors"), {n: tensors[n] for n in names[half:]})
        wm = {n: ("a.safetensors" if i < half else "b.safetensors") for i, n in enumerate(names)}
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": wm}, f)
        return d

    def test_identical_dir_passes(self):
        m = cm.build_manifest(cm.read_dir_headers(self.make_dir(TINY)))
        self.assertEqual(cm.check_entries(cm.read_dir_headers(self.make_dir(TINY)), m), [])

    def test_changed_scale_shape_fails(self):
        m = cm.build_manifest(cm.read_dir_headers(self.make_dir(TINY)))
        bad = dict(TINY)
        bad["model.language_model.layers.7.mlp.experts.1.up_proj.weight_scale"] = ("F8_E4M3", [4, 2])
        self.assertNotEqual(cm.check_entries(cm.read_dir_headers(self.make_dir(bad)), m), [])

    def test_missing_tensor_fails(self):
        m = cm.build_manifest(cm.read_dir_headers(self.make_dir(TINY)))
        bad = dict(TINY)
        del bad["model.language_model.layers.30.input_layernorm.weight"]
        self.assertNotEqual(cm.check_entries(cm.read_dir_headers(self.make_dir(bad)), m), [])

    def test_renamed_tensor_fails(self):
        m = cm.build_manifest(cm.read_dir_headers(self.make_dir(TINY)))
        bad = dict(TINY)
        bad["model.language_model.layers.30.post_attention_layernorm.weight"] = bad.pop(
            "model.language_model.layers.30.input_layernorm.weight")
        self.assertNotEqual(cm.check_entries(cm.read_dir_headers(self.make_dir(bad)), m), [])


class CheckedInManifest(unittest.TestCase):
    """The manifest of the published checkpoint: the facts the design note and the loader rely on."""

    @classmethod
    def setUpClass(cls):
        with open(cm.MANIFEST) as f:
            cls.m = json.load(f)
        cls.rows = {(r["pattern"].replace("model.language_model.", ""), r["dtype"]): r for r in cls.m["patterns"]}

    def row(self, p, dtype):
        return self.rows[(p, dtype)]

    def test_totals(self):
        self.assertEqual(self.m["tensors"], 147661)
        self.assertEqual(self.m["bytes"], 204419115456)

    def test_layer_kinds(self):
        kda = self.row("layers.L.self_attn.A_log", "F32")["layers"]
        dsa = self.row("layers.L.self_attn.kv_a_proj_with_mqa.weight", "BF16")["layers"]
        self.assertEqual(dsa, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 45])
        self.assertEqual(len(kda), 34)
        self.assertFalse(set(kda) & set(dsa))
        self.assertEqual(self.row("layers.L.mlp.gate_proj.weight", "U8")["layers"], [0, 1, 2])

    def test_experts(self):
        r = self.row("layers.L.mlp.experts.E.gate_proj.weight", "U8")
        self.assertEqual((r["shape"], r["count"]), ([2048, 2048], 42 * 288))
        mtp = self.row("layers.L.mlp.experts.E.gate_proj.weight", "BF16")
        self.assertEqual((mtp["layers"], mtp["count"]), ([45], 288))

    def test_hyper_connections_on_target_layers_only(self):
        r = self.row("layers.L.hc_attn_fn", "BF16")
        self.assertEqual((r["shape"], r["layers"]), ([24, 16384], list(range(45))))

    def stage_totals(self):
        """Stage bytes recomputed from the pattern rows through stage_of; layer 45 separately."""
        totals, mtp = [0, 0], 0
        for r in self.m["patterns"]:
            per_layer = r["bytes"] // len(r["layers"])
            for layer in r["layers"]:
                name = r["pattern"].replace("layers.L.", f"layers.{layer}.").replace("experts.E.", "experts.0.")
                s = cm.stage_of(name)
                if s is None:
                    continue
                totals[s] += per_layer
                if layer == cm.TARGET_LAYERS:
                    mtp += per_layer
        return totals, mtp

    def test_stage_split_fits_both_boxes(self):
        (s0, s1), mtp = self.stage_totals()
        self.assertEqual([s0, s1], self.m["stage_bytes"])
        safe = 113.4e9 - 4e9                    # the safe limit less cache and scratch (design note section 6)
        self.assertLess(s0, safe)               # embed + layers 0..23: 94.74 GB
        self.assertLess(s1 - mtp, safe)         # layers 24..44 + norm + head: 93.68 GB (M1 loads no layer 45)
        self.assertGreater(s1, safe - 1e9)      # the raw BF16 layer 45 would leave under 1 GB: M1 skips it
        self.assertLess(abs(s0 - (s1 - mtp)) / s0, 0.03)  # the cut at 24 balances the boxes within 3 %

    def test_stage_of(self):
        self.assertEqual(cm.stage_of("model.language_model.embed_tokens.weight"), 0)
        self.assertEqual(cm.stage_of("model.language_model.layers.23.mlp.gate.weight"), 0)
        self.assertEqual(cm.stage_of("model.language_model.layers.24.mlp.gate.weight"), 1)
        self.assertEqual(cm.stage_of("model.language_model.layers.45.eh_proj.weight"), 1)
        self.assertEqual(cm.stage_of("lm_head.weight"), 1)
        self.assertIsNone(cm.stage_of("model.visual.blocks.0.attn.qkv.weight"))


if __name__ == "__main__":
    unittest.main()
