"""Generate the #203 packed schema identity from the pinned checkpoint inventory."""

import hashlib
import json
import re
from pathlib import Path


def inventories():
    stages = [{}, {}]
    inventory = json.loads(Path(__file__).with_name("manifest.json").read_text())
    for item in inventory["patterns"]:
        path, dtype, shape = (item[key] for key in ("pattern", "dtype", "shape"))
        if path.startswith("model.visual."):
            continue
        for layer in item["layers"]:
            if layer >= 45:
                continue
            key = path.replace(".L.", f".{layer}.")
            names = (
                [key.replace(".E.", f".{i}.") for i in range(288)]
                if ".E." in key
                else [key]
            )
            for name in names:
                stage = int(
                    layer >= 24
                    or name in {"lm_head.weight", "model.language_model.norm.weight"}
                )
                parts = {name: (dtype, shape)}
                if dtype == "BF16" and len(shape) == 2:
                    rows, cols = shape
                    if re.fullmatch(
                        r"model\.language_model\.layers\.\d+\.(self_attn\.[\w.]+|mlp\.shared_experts\.\w+)\.weight",
                        name,
                    ):
                        parts = {
                            name: ("U8", [rows, cols // 2]),
                            name + "_scale": ("F8_E4M3", [rows, cols // 16]),
                            name + "_scale_2": ("F32", []),
                        }
                    else:
                        parts = {
                            name: ("I8", shape),
                            name + ".ragon_row_scale": ("F32", [rows]),
                        }
                stages[stage].update(parts)
    return stages


def identities():
    for stage in inventories():
        signature = "".join(
            f"{n} {t}" + "".join(f" {d}" for d in dims) + "\n"
            for n, (t, dims) in sorted(stage.items())
        )
        yield hashlib.sha256(signature.encode()).hexdigest()


if __name__ == "__main__":
    import sys

    Path(sys.argv[1]).write_text(
        "constexpr const char* packed_schema[] = {"
        + ", ".join(json.dumps(key) for key in identities())
        + "};\n"
    )
