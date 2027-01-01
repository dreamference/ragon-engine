"""Write what load_memory_tests.cpp loads: a small target with an adapter-sized hidden width, a drafter with its sparse
head, and a vision tower of the real shapes whose zeros take no space on the disk, also with the target in one checkpoint.
Usage: tiny_load_ckpts.py DIR"""

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "server"))
from tiny_recall import HIDDEN, VOCAB, Tensors, write_drafter, write_target  # noqa: E402


def vision_shapes() -> dict:
    hidden, inter, merged = 1152, 4304, 4608
    shapes = {"patch_embed.proj.weight": [hidden, 1536], "patch_embed.proj.bias": [hidden],
              "pos_embed.weight": [48 * 48, hidden], "merger.norm.weight": [hidden], "merger.norm.bias": [hidden],
              "merger.linear_fc1.weight": [merged, merged], "merger.linear_fc1.bias": [merged],
              "merger.linear_fc2.weight": [5120, merged], "merger.linear_fc2.bias": [5120]}
    for i in range(27):
        for name, shape in {"norm1.weight": [hidden], "norm1.bias": [hidden], "norm2.weight": [hidden],
                            "norm2.bias": [hidden], "attn.qkv.weight": [3 * hidden, hidden],
                            "attn.qkv.bias": [3 * hidden], "attn.proj.weight": [hidden, hidden],
                            "attn.proj.bias": [hidden], "mlp.linear_fc1.weight": [inter, hidden],
                            "mlp.linear_fc1.bias": [inter], "mlp.linear_fc2.weight": [hidden, inter],
                            "mlp.linear_fc2.bias": [hidden]}.items():
            shapes[f"blocks.{i}.{name}"] = shape
    return {"model.visual." + name: shape for name, shape in shapes.items()}


def main(root: Path) -> None:
    write_target(root / "target", 1024)
    write_drafter(root / "drafter")
    for name in ("sparse", "vision"):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "config.json").write_text(json.dumps({}))
    sparse = Tensors()
    sparse.bf16("us", [VOCAB, 256])
    sparse.bf16("vt", [256, HIDDEN])
    sparse.add("fixed", "I32", [2], struct.pack("<2i", 0, 1))
    sparse.write(root / "sparse")
    Tensors().write(root / "vision", vision_shapes())
    write_target(root / "images", 1024)  # both in one checkpoint
    tower = root / "images" / "vision.safetensors"
    tower.unlink(missing_ok=True)
    tower.symlink_to("../vision/model.safetensors")
    shards = {"text": "model.safetensors", "tower": tower.name}
    (root / "images" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
