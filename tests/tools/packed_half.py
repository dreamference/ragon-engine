"""Run the product's half check on small packs: every layer kind, both halves, whole prompts and single tokens.

packed_half.py PROBE          against the committed references
packed_half.py PROBE --long   one sparse layer past 2,051 positions, its reference computed here, and the placebo's
                              refusals. Needs numpy; without it nothing runs and the exit code is 77, not a pass.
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
    "silent": (1, lambda root: half(root, 1, 16, silent=True), TOKENS),
}
# A fault the CPU probe makes in a pack and what its output must then say. No stream of the silent pack shows one.
FAULTS = {
    "silent": {
        "none": "",
        "score": "router_scores_wrong=1 ",
        "rows": "router_scores_wrong=34 router_picks_wrong=23 ",
        "scale": "router_scores_wrong=20 router_picks_wrong=0 ",
        "sigmoid": "router_scores_wrong=34 router_picks_wrong=22 ",
        "pick": " DIFFERS FAIL",
        "bias": "router_scores_wrong=0 router_picks_wrong=",
        "expert": "decode_equals_prefill=1 decode_chooses_alike=0 FAIL",
        "group": "decode_equals_prefill=1 decode_chooses_alike=0 FAIL",
    },
    "back": {
        "none": "",
        "group key": "decode_equals_prefill=0 decode_chooses_alike=0 FAIL",
        "latent": "decode_equals_prefill=0 ",
    },
}


def check(probe, pack, stage, pin, reference):
    digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    # A chunk of five never lines up with the groups of four.
    for chunk in (32, 5, 1):
        args = [probe, pack, str(stage), pin, reference, digest, str(chunk)]
        if chunk == 5:
            args.append(pack / "work")
        run = subprocess.run(args, check=False, stdout=subprocess.PIPE, text=True)
        print(run.stdout, end="", flush=True)
        # A small pack leaves no choice near a cutoff, so a right run differs from the reference nowhere.
        layers = [x for x in run.stdout.splitlines() if " picks_differ=" in x]
        exact = all(" picks_differ=0 groups_differ=0 " in x for x in layers)
        if run.returncode or not layers or not exact:
            sys.exit(f"chunk {chunk}: exit {run.returncode}, choices equal: {exact}")


def faulty(probe, pack, stage, pin, reference, fault, said):
    """The check must fail on the fault, for the reason named, and pass without one."""
    digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    run = subprocess.run(
        [probe, pack, str(stage), pin, reference, digest, "32", "--fault=" + fault],
        check=False,
        capture_output=True,
        text=True,
    )
    wanted = int(fault != "none")
    if run.returncode != wanted or said not in run.stdout:
        sys.exit(f"fault {fault}: exit {run.returncode}\n{run.stdout}{run.stderr}")
    print(f"fault {fault}: exit {run.returncode}")


def on_cpu(probe):
    return "gpu" not in Path(probe).name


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
        write(pack, out, stage, tokens, pin, nudge=True)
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
                    if file.name == "reference-plain.json":
                        continue
                    entry = zipfile.ZipInfo(f"{name}/{file.name}")
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, file.read_bytes())


def nudge(root):
    """The placebo starts from the input the first run recorded and is measured against that run's last layer."""
    from packed_reference import write

    pack, out = root / "small", root / "small-reference"
    pack.mkdir()
    pin = half(pack, 1, 16)
    reference(pack, out, 1, pin, TOKENS)
    captured = pack / "captured.bf16"

    def refused(why, *captured):
        try:
            write(pack, out, 1, TOKENS, pin, *captured, nudge=True)
        except ValueError as error:
            if why in str(error):
                return
            raise
        sys.exit(f"the nudge was not refused: {why}")

    refused("takes no other", captured)
    for name in ("input.bf16", "layer_27.bf16"):
        own = (out / name).read_bytes()
        (out / name).write_bytes(bytes([own[0], own[1] ^ 0x80]) + own[2:])
        refused(f"changed since the run the nudge repeats: {name}")
        (out / name).write_bytes(own)
    write(pack, out, 1, TOKENS, pin, nudge=True)
    try:
        reference(pack, out, 1, pin, TOKENS)
    except ValueError as error:
        assert "needs a new directory" in str(error)
    else:
        sys.exit("a reference was written over")
    print("placebo: pass")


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
            if on_cpu(probe):
                faulty(probe, pack, 1, pin, out, "swap", "router_scores_wrong=1 ")
            nudge(root)
            return
        zipfile.ZipFile(COMMITTED).extractall(root / "reference")
        for name, (stage, make, _) in CASES.items():
            pack = root / name
            pack.mkdir()
            pin = make(pack)
            check(probe, pack, stage, pin, root / "reference" / name)
            if on_cpu(probe):
                for fault, said in FAULTS.get(name, {}).items():
                    faulty(
                        probe, pack, stage, pin, root / "reference" / name, fault, said
                    )


if __name__ == "__main__":
    if sys.argv[1] == "--write":
        write_committed()
    else:
        run(sys.argv[1], "--long" in sys.argv)
