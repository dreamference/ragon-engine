"""whole_model.py on the two small layers of tests/flash_next/tiny_layers.safetensors, which the published code wrote one text
at a time. No checkpoint; needs torch and transformers 5.27.1, so it is run by hand and is no CTest:

    python3 -m pytest tests/tools/flash_next/test_whole_model.py"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whole_model as whole  # noqa: E402

FILE = load_file(Path(__file__).resolve().parents[2] / "flash_next/tiny_layers.safetensors")
ON, OFF = (whole.PRECISIONS[r] for r in ("on", "off"))


def get(name, ask=False):
    return name in FILE if ask else FILE[name]


def behind(how, i, texts, monkeypatch, dtype=torch.float32):
    """Layer i on several texts at once: the fixture's own, and the same tokens in the opposite order."""
    monkeypatch.setattr(whole, "chunks", lambda n: FILE["chunks"].tolist())
    before = FILE["in.streams"] if i == 0 else FILE["out.streams.0"]
    streams, table = (torch.stack([x, x.flip(0)][:texts]).to(dtype) for x in (before, FILE["in.table"]))
    return whole.layer(i, how, whole.fixtures.tiny_config(), get, table, streams)


@pytest.mark.parametrize("i", [0, 1])
def test_a_text_gets_the_published_streams_whatever_is_beside_it(i, monkeypatch):
    want = FILE[f"out.streams.{i}"]
    assert whole.layers.apart(behind(ON["f32"], i, 1, monkeypatch)[0], want).max() < 2**-9
    both = behind(ON["f32"], i, 2, monkeypatch)
    assert whole.layers.apart(both[0], want).max() < 2**-9
    assert whole.layers.apart(both[1], want).max() > 0.1


@pytest.mark.parametrize("i", [0, 1])
def test_without_the_rounding_the_streams_are_others(i, monkeypatch):
    assert whole.layers.apart(behind(OFF["f32"], i, 1, monkeypatch)[0], FILE[f"out.streams.{i}"]).max() > 2**-9


@pytest.mark.parametrize("holes", [".weight", ""])
def test_a_layer_whose_weights_are_holes_is_refused(holes, monkeypatch):
    """The matrices alone, or their scales too."""
    zeros = {k: torch.zeros_like(v) if ".layers.0." in k and k.endswith(holes) else v for k, v in FILE.items()}
    monkeypatch.setitem(globals(), "FILE", zeros)
    with pytest.raises(ValueError, match="layer 0 changes nothing or gives no numbers"):
        behind(ON["f32"], 0, 1, monkeypatch)


@pytest.mark.parametrize("i", [0, 1])
def test_float64_is_carried_in_float64(i, monkeypatch):
    y = behind(ON["f64"], i, 1, monkeypatch, torch.float64)[0]
    assert (y != y.float().double()).any() and whole.layers.apart(y, FILE[f"out.streams.{i}"]).median() < 2**-9


def test_the_hand_over_with_rounding_keeps_the_exact_texts_and_adds_bf16_ones():
    x = torch.tensor([[[1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-20, 3.0]]], dtype=torch.float64)  # two ties, one below half a step
    a = whole.hand_over({"f64": x, "f32": x.float()}, 1, "on", 0)
    assert a["f64"].dtype == torch.float64 and torch.equal(a["f64"][0], x[0])
    for p in a:
        assert a[p][1].tolist() == [[1.0, 1 + 2**-6, -1.0, 3.0]]
    b = whole.hand_over({p: torch.cat((s[:1], s[1:] + 2**-20)) for p, s in a.items()}, 1, "on", 1)
    assert torch.equal(b["f64"][0], x[0]) and torch.equal(b["f64"][1], a["f64"][1])


def test_the_hand_over_without_rounding_starts_both_from_float64s_streams():
    y = whole.hand_over({"f64": torch.tensor([1 + 2**-30], dtype=torch.float64), "f32": torch.tensor([7.0])}, 1, "off", 0)
    assert y["f64"].tolist() == [1.0] and y["f32"].tolist() == [1.0]


def test_prompts_are_taken_512_tokens_at_a_time():
    assert whole.chunks(1100) == [512, 512, 76] and whole.chunks(1024) == [512, 512] and whole.chunks(3) == [3]
    assert whole.chunks(2600) == whole.fixtures.CHUNKS


def test_the_table_rows_of_other_tokens(tmp_path, monkeypatch):
    """One shard of 40 rows whose bytes say which row they are, and a hash that is the token itself."""
    import subprocess
    name = "model.language_model.layers.1.ple.ple_embedding."
    rows = 40
    parts = {"layer_multipliers": struct.pack("<3q", 1, 0, 0), "ngram_heads_vocab_sizes": struct.pack("<16q", *[rows] * 16),
             "ngram_heads_offsets": struct.pack("<16q", *[0] * 16), "ngram_embedding.weight_scale_2": struct.pack("<f", 1),
             "ngram_embedding.shard_0.weight": bytes(r for r in range(rows) for _ in range(80)),
             "ngram_embedding.shard_0.weight_scale": bytes(r for r in range(rows) for _ in range(10))}
    header, data = {}, b""
    for k, v in parts.items():
        header[name + k] = {"dtype": "U8", "shape": [len(v)], "data_offsets": [len(data), len(data) + len(v)]}
        data += v
    text = json.dumps(header).encode()
    (tmp_path / "a.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in header}}))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": 1}}))
    (tmp_path / "t.json").write_text("[7, 39, 41]")
    tool = Path(__file__).resolve().parent / "gather_table_rows.py"
    subprocess.run([sys.executable, str(tool), str(tmp_path), str(tmp_path / "t.safetensors"), str(tmp_path / "t.json")], check=True)
    codes = load_file(tmp_path / "t.safetensors")["codes"]
    assert codes.shape == (48, 80) and codes[::16, 0].tolist() == [7, 39, 1]
