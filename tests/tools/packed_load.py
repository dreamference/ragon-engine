"""Generate two independent #203 stage directories and inspect every uploaded value and slice."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FMT = "ragon-advisor-nvfp4-i8-v2"
PROJ = ("gate_proj", "up_proj", "down_proj")


def document(path, data):
    path.write_text(json.dumps(data, sort_keys=True))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root, stage):
    root.mkdir()
    prefix = f"model.language_model.layers.{24 if stage else 0}.mlp."
    key = "lm_head.weight" if stage else "model.language_model.embed_tokens.weight"
    tensors = {}
    groups = []

    def tensor(name, dtype, shape, raw, scales=()):
        tensors[name] = dtype, shape, raw, list(scales)

    tensor(key, "I8", [3, 32], bytes(range(96)), [key + ".ragon_row_scale"])
    tensor(key + ".ragon_row_scale", "F32", [3], struct.pack("<3f", 1, 2, 3))
    for e in range(2 if stage else 1):
        group = []
        groups.append(group)
        for j, proj in enumerate(PROJ):
            p = prefix + (f"experts.{e}." if stage else "") + proj + "."
            w = p + "weight"
            sc = [w + "_scale", w + "_scale_2", p + "input_scale"]
            tensor(w, "U8", [4, 16], bytes((i + j + e) % 256 for i in range(64)), sc)
            tensor(sc[0], "F8_E4M3", [4, 2], bytes(range(50, 58)))
            tensor(sc[1], "F32", [], struct.pack("<f", 3 + j))
            tensor(sc[2], "F32", [], struct.pack("<f", 1 + (j == 2)))
            group.append(w)
    index, header, payload = {}, {"__metadata__": {"format": FMT}}, bytearray()
    shard = root / f"stage-{stage}-00000.safetensors"
    for name, (dtype, shape, raw, scales) in sorted(tensors.items()):
        index[name] = {"file": shard.name, "dtype": dtype, "shape": shape}
        if scales:
            index[name]["scales"] = scales
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload.extend(raw)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    shard.write_bytes(struct.pack("<Q", len(h)) + h + payload)
    idx = root / f"stage-{stage}.index.json"
    document(idx, {"format": FMT, "stage": stage, "tensors": index})
    config = root / "config.json"
    document(config, {})
    manifest = root / "manifest.json"

    def sign():
        document(
            manifest,
            {
                "format": FMT,
                "cuts": [24],
                "files": [
                    {
                        "name": p.name,
                        "half": None if p == config else stage,
                        "sha256": sha(p),
                    }
                    for p in (config, idx, shard)
                ],
            },
        )
        return sha(manifest)

    return key, tensors, groups, shard, sign


def inspect(exe, root, stage):
    key, ts, groups, shard, sign = generate(root, stage)

    def run(digest, success, which=stage):
        r = subprocess.run(
            [exe, root, str(which), digest], check=False, capture_output=True, text=True
        )
        assert (r.returncode == 0) == success, (r.returncode, r.stderr)
        return r.stdout.splitlines()

    lines = run(sign(), True)
    # Two regular slices, one per expert, and the set's pointer and scalar slices.
    held = (2 + len(groups) + 2) * 4096
    rows = 512 * (4 * 4096 * 2 + 4) + stage * 154880 * 4
    peak = held + [508638720, 428354816][stage] + 244320768 + rows + 6 * (64 << 20)
    assert list(map(int, lines[0].split())) == [held, peak, 32]
    entries = {
        name: (int(off), bytes.fromhex(raw))
        for name, off, raw in (l.split() for l in lines[1:])
    }
    assert entries[key] == (0, ts[key][2])
    assert entries[key + ".ragon_row_scale"] == (4096, ts[key + ".ragon_row_scale"][2])
    for i, group in enumerate(groups):
        offset = (2 + i) * 4096
        for j, w in enumerate(group):
            v, s = ts[w][2], ts[w + "_scale"][2]
            tile = b"".join(v[k * 8 : k * 8 + 8] + s[k : k + 1] for k in range(len(s)))
            assert entries[w] == (offset, tile)
            offset += len(tile)
            assert entries[w + "_scale_2"] == (
                (3 + len(groups)) * 4096 + (3 * i + j) * 4,
                ts[w + "_scale_2"][2],
            )
    run("0" * 64, False)
    run(sign(), False, 1 - stage)
    shard.write_bytes(shard.read_bytes()[:-1])
    run(sign(), False)


def full_plans(exe, root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "glm53"))
    from packed_inventory import inventories

    for stage, inventory in enumerate(inventories()):
        tensors = {}
        for name, (dtype, shape) in inventory.items():
            entry = {"dtype": dtype, "shape": shape}
            if dtype == "I8":
                entry["scales"] = [name + ".ragon_row_scale"]
            if dtype == "U8":
                entry["scales"] = [name + "_scale", name + "_scale_2"]
                activation = name.removesuffix("weight") + "input_scale"
                if activation in inventory:
                    entry["scales"].append(activation)
            tensors[name] = entry
        idx = root / f"full-{stage}.json"
        data = {"format": FMT, "stage": stage, "tensors": tensors}
        document(idx, data)
        got = subprocess.check_output([exe, "plan", str(stage), idx], text=True).split()
        # Independent totals of the accepted planner at the fixed 24/45 layer cut.
        weights = (88671735808, 88188108800)[stage]
        runtime = (
            (508638720, 428354816)[stage]
            + 244320768
            + 512 * (4 * 4096 * 2 + 4)
            + stage * 154880 * 4
        )
        assert list(map(int, got)) == [weights, weights + runtime + (384 << 20)]
        del tensors[next(iter(tensors))]
        document(idx, data)
        bad = subprocess.run(
            [exe, "plan", str(stage), idx], check=False, capture_output=True
        )
        assert bad.returncode != 0


def planner_cases(exe):
    """The product's planner has a copy of this table, so its answers must be the engine's own."""
    path = Path(__file__).with_name("windows_pair_memory.json")
    table = json.loads(path.read_text(encoding="utf-8"))
    said = json.loads(subprocess.check_output([exe, "planner", path], text=True))
    assert said["planned_bytes"] == table["planned_bytes"], said["planned_bytes"]
    assert table["cases"], "the table has no case"
    wrong = [
        f"{row['name']}: the engine says: {own['refusal'] or 'yes'}"
        for row, own in zip(table["cases"], said["cases"], strict=True)
        if row["refusal"] != own["refusal"]
    ]
    assert not wrong, "\n".join(wrong)
    # A missing reading is never a yes. Only the page file's size may be unknown: it is no limit.
    readings = ("dedicated", "in_use", "host", "commit", "process_commit")
    for row in table["cases"]:
        missing = any(row[f"{name}_mib"] is None for name in readings)
        assert row["refusal"] or not missing, row["name"]
        assert "cut" not in row["refusal"], row["name"]


if __name__ == "__main__":
    for case in ("pressure", "peer"):
        subprocess.run([sys.argv[1], case], check=True)
    planner_cases(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        full_plans(sys.argv[1], Path(d))
        for i in range(2):
            inspect(sys.argv[1], Path(d) / str(i), i)
