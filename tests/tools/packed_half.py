"""Run the product's half check on small packs: every layer kind, both halves, whole prompts and single tokens.

packed_half.py PROBE          against the committed references
packed_half.py PROBE --long   one sparse layer past 2,051 positions, its reference computed here (needs numpy)
packed_half.py --write        rewrite the committed references (needs numpy)
"""

import hashlib
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from packed_fixture import dense, half

GLM53 = Path(__file__).resolve().parents[1] / "glm53"
COMMITTED = GLM53 / "packed_half_reference.zip"
# 26 tokens complete six groups with two to spare; the packs choose four.
TOKENS = random.Random(26).choices(range(64), k=26)
CASES = {
    "dense": (0, dense, [1, 5, 2]),
    "front": (0, lambda root: half(root, 0, 16), TOKENS),
    "back": (1, lambda root: half(root, 1, 16), TOKENS),
}


def check(probe, pack, stage, pin, reference):
    digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    # A chunk of five never lines up with the groups of four.
    for chunk in (32, 5, 1):
        args = [probe, pack, str(stage), pin, reference, digest, str(chunk)]
        if chunk == 5:
            args.append(pack / "work")
        subprocess.run(args, check=True)


def rows(count, seed):
    """Captured rows for a back half: BF16 values of either sign between 1/8 and 2."""
    rng = random.Random(seed)
    values = (
        rng.randrange(0x3E00, 0x4000) | rng.randrange(2) << 15 for _ in range(count)
    )
    return b"".join(v.to_bytes(2, "little") for v in values)


def reference(pack, out, stage, pin, tokens, placebo=False):
    sys.path.insert(0, str(GLM53))
    from packed_reference import write

    captured = None
    if stage:
        captured = pack / "captured.bf16"
        captured.write_bytes(rows(len(tokens) * 4 * 32, 24))
    least = write(pack, out, stage, tokens, pin, captured)
    if placebo:
        write(pack, out, stage, tokens, pin, captured, nudge=True)
    return least


def write_committed():
    with zipfile.ZipFile(COMMITTED, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, (stage, make, tokens) in CASES.items():
            with tempfile.TemporaryDirectory() as tmp:
                pack, out = Path(tmp) / "pack", Path(tmp) / "reference"
                pack.mkdir()
                # Loud experts at this width turn one rounding into a large error a layer later, on some machines.
                # So the free run of these packs is judged by the placebo; the long prompt has the strict bound.
                least = reference(pack, out, stage, make(pack), tokens, name != "dense")
                # A choice this clear cannot fall differently on another machine.
                assert least > 1e-3, f"{name}: a choice is only {least} clear"
                for file in sorted(out.iterdir()):
                    entry = zipfile.ZipInfo(f"{name}/{file.name}")
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, file.read_bytes())


def run(probe, long):
    if long:
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("skipped: no numpy")
            sys.exit(77)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if long:
            # 2,080 tokens complete 520 groups; the pack chooses 512, as the model does.
            tokens = random.Random(2080).choices(range(64), k=2080)
            pack, out = root / "pack", root / "reference"
            pack.mkdir()
            # At this width one activation code moves an expert's output by several percent, and codes sit near a
            # rounding boundary somewhere in 2,080 tokens. The short prompts judge the experts; here they count little.
            pin = half(pack, 1, 2048, share=0.01)
            reference(pack, out, 1, pin, tokens)
            check(probe, pack, 1, pin, out)
            return
        zipfile.ZipFile(COMMITTED).extractall(root / "reference")
        for name, (stage, make, _) in CASES.items():
            pack = root / name
            pack.mkdir()
            check(probe, pack, stage, make(pack), root / "reference" / name)


if __name__ == "__main__":
    if sys.argv[1] == "--write":
        write_committed()
    else:
        run(sys.argv[1], "--long" in sys.argv)
