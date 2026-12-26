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


def behind(how, i, texts, monkeypatch, dtype=torch.float32, text=0):
    """Layer i on `texts` texts at once from number `text` on: 0 is the fixture's own, 1 the same tokens in the opposite order."""
    monkeypatch.setattr(whole, "chunks", lambda n: FILE["chunks"].tolist())
    before = FILE["in.streams"] if i == 0 else FILE["out.streams.0"]
    streams, table = (torch.stack([x, x.flip(0)][text : text + texts]).to(dtype) for x in (before, FILE["in.table"]))
    return whole.layer(i, how, whole.fixtures.tiny_config(), get, table, streams)


@pytest.mark.parametrize("i", [0, 1])
def test_a_text_gets_the_published_streams_whatever_is_beside_it(i, monkeypatch):
    want = FILE[f"out.streams.{i}"]
    assert whole.layers.apart(behind(ON["f32"], i, 1, monkeypatch)[0], want).max() < 2**-9
    both = behind(ON["f32"], i, 2, monkeypatch)
    assert whole.layers.apart(both[0], want).max() < 2**-9
    assert whole.layers.apart(both[1], want).max() > 0.1
    alone = behind(ON["f32"], i, 1, monkeypatch, text=1)
    assert torch.equal(both[1], alone[0])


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


def text(folder, name, step):
    """45 tokens and their table rows, as gather_table_rows.py leaves them."""
    g = torch.Generator().manual_seed(step)
    rows = dict(codes=torch.randint(0, 256, (45, 1, 32), generator=g).to(torch.uint8), scales=torch.randint(40, 60, (45, 1, 4), generator=g).to(torch.uint8), scale=torch.ones(1) / 8)
    whole.layers.packed.save(rows, str(folder / f"{name}.safetensors"))
    (folder / f"{name}.json").write_text(json.dumps([(i * step + 5) % 128 for i in range(45)]))
    return str(folder / f"{name}.json")


@pytest.fixture
def model(tmp_path, monkeypatch):
    """The two small layers as a whole model of their own: a checkpoint with an embedding, a mixer and a head."""
    config, root = whole.fixtures.tiny_config(), whole.fixtures.ROOT
    monkeypatch.setattr(whole.fixtures, "text_config", lambda directory: config)
    g, tensors = torch.Generator().manual_seed(4426), {k: v for k, v in FILE.items() if k.startswith(root)}
    with torch.device("meta"):
        mixer = whole.fixtures.published.Qwen4ExpTextModel(config).hyper_connection_mixer
    shapes = {root + "hyper_connection_mixer." + k: p.shape for k, p in mixer.named_parameters()}
    shapes |= {root + "embed_tokens.weight": (128, config.hidden_size), "lm_head.weight": (128, config.hidden_size)}
    tensors |= {k: (torch.randn(*s, generator=g) * 0.4).bfloat16() for k, s in shapes.items()}

    def write(tensors):
        whole.layers.packed.save(tensors, str(tmp_path / "a.safetensors"))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "a.safetensors")}))

    write(tensors)
    return tmp_path, tensors, write


def stopped(rounding, folder, out, monkeypatch, *files):
    """A run that ends behind layer 0."""
    one = whole.layer

    def layer(i, *a):
        if i:
            raise KeyboardInterrupt
        return one(i, *a)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(whole, "layer", layer)
        whole.main(rounding, str(folder), out, *files)


def test_a_stopped_run_goes_on_to_the_numbers_of_a_fresh_one(model, monkeypatch):
    folder, file = model[0], text(model[0], "t", 37)
    stopped("on", folder, str(folder / "b"), monkeypatch, file)
    one, computed = whole.layer, []
    monkeypatch.setattr(whole, "layer", lambda i, *a: (computed.append(i), one(i, *a))[1])
    whole.main("on", str(folder), str(folder / "b"), file)
    assert computed == [1, 1]
    whole.main("on", str(folder), str(folder / "a"), file)
    a, b = load_file(folder / "a"), load_file(folder / "b")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("other", ["rounding", "tokens", "table", "config", "weight", "format"])
def test_a_stopped_run_of_something_else_is_refused(other, model, monkeypatch):
    folder, tensors, write = model
    file, out, rounding, says = text(folder, "t", 37), str(folder / "out"), "on", f"from a run with another {other}"
    stopped("on", folder, out, monkeypatch, file)
    if other == "rounding":
        rounding = "off"
    if other == "tokens":
        (folder / "t.json").write_text(json.dumps([(i * 41 + 5) % 128 for i in range(45)]))
    if other == "table":
        ids = (folder / "t.json").read_text()
        text(folder, "t", 41)
        (folder / "t.json").write_text(ids)
    if other == "config":
        whole.fixtures.text_config("").rms_norm_eps = 1e-5
    if other == "weight":  # one byte of a tensor of the layer that is done; file, index and sizes stay
        name = next(k for k in tensors if ".layers.0.mlp.experts." in k and k.endswith("weight"))
        write(tensors | {name: tensors[name] ^ (torch.arange(tensors[name].numel()).view_as(tensors[name]) == 0)})
        says = f"{name} is not the tensor"
    if other == "format":
        saved = torch.load(out + ".part")
        torch.save((1, saved["streams"], saved["results"]) if isinstance(saved, dict) else saved, out + ".part")
    before = Path(out + ".part").read_bytes()
    with pytest.raises(ValueError, match=says):
        whole.main(rounding, str(folder), out, file)
    assert not Path(out).exists() and Path(out + ".part").read_bytes() == before


def test_two_prompts_are_not_one_of_both(model, monkeypatch):
    """The same tokens and rows in the same order: only where the first prompt ends differs."""
    folder, out = model[0], str(model[0] / "out")
    files = [text(folder, "t", 37), text(folder, "u", 41)]
    stopped("on", folder, out, monkeypatch, *files)
    ids, rows = [json.load(open(f)) for f in files], [load_file(folder / f"{n}.safetensors") for n in "tu"]
    (folder / "both.json").write_text(json.dumps(ids[0] + ids[1]))
    whole.layers.packed.save({k: torch.cat([r[k] for r in rows]) if k != "scale" else rows[0][k] for k in rows[0]}, str(folder / "both.safetensors"))
    before = Path(out + ".part").read_bytes()
    with pytest.raises(ValueError, match="from a run with another tokens, table"):
        whole.main("on", str(folder), out, str(folder / "both.json"))
    assert not Path(out).exists() and Path(out + ".part").read_bytes() == before


def test_a_whole_run_leaves_nothing_the_next_one_could_go_on_from(model):
    folder, file = model[0], text(model[0], "t", 37)
    out = str(folder / "out")
    whole.main("on", str(folder), out, file)
    assert not list(folder.glob("out.*"))
    whole.main("off", str(folder), out, file)
    whole.main("off", str(folder), str(folder / "fresh"), file)
    a, b = load_file(out), load_file(folder / "fresh")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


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
