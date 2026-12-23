"""Run the product's half check on small packs: every layer kind, both halves, whole prompts and single tokens.

packed_half.py PROBE          against the committed references
packed_half.py PROBE --long   one sparse layer past 2,051 positions, close router cutoffs and missing groups, with
                              their references computed here, and the reference's refusals. Needs numpy; without it nothing runs and the exit code is 77, not a pass.
packed_half.py --write        rewrite the committed references (needs numpy)
"""

import hashlib
import json
import random
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from packed_fixture import SILENT_SEED, Pack, config, dense, half, layers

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
        "scale": "router_scores_wrong=34 router_picks_wrong=0 ",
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
# What the check says when query 15 of a silent pack loses attended tokens. It has four whole groups and no choice. Of 128
# tokens one may differ from the reference, so the count of differing tokens alone excuses it.
MISSING = {
    name: "groups_differ=1 groups_with_clear_margin=1 groups_wrong=1 "
    for name in ("last group", "first group", "half group", "one token")
} | {
    "none": "",
    "free group": "groups_differ=0 groups_with_clear_margin=0 groups_wrong=1 ",
}
# Experts 2 and 3 stand at the cutoff: the one with a logit, the logit, the bias of the other, and the one the reference
# picks. These are the cases of router_check() in packed_half_tests.cpp, with 5 taken from the expert numbers.
CUTOFFS = (
    (2, float.fromhex("0x1.001cbep-3"), float.fromhex("0x1.ff8fp-6"), 3),
    (3, float.fromhex("0x1p-3"), float.fromhex("0x1.ff558p-6"), 3),
    (3, 0.0, 0.0, 2),
)
ROUNDED = "router_scores_wrong=0 router_picks_wrong=34 picks_differ=34 "


class Cutoff(Pack):
    """A silent back half whose layer 24 has experts 2 and 3 at the cutoff on every token."""

    def __init__(self, root, special, logit, bias):
        super().__init__(root, 1, SILENT_SEED, True)
        self.special, self.logit, self.bias = special, logit, bias

    def put(self, n, t, shape, raw, scales=()):
        gate = "layers.24.mlp.gate."
        if n.endswith(gate + "weight"):
            codes = bytearray(len(raw))
            codes[self.special * shape[1]] = self.logit != 0
            raw = bytes(codes)
        elif n.endswith(gate + "weight.ragon_row_scale"):
            scale = [1.0] * 6
            scale[self.special] = self.logit or 1.0  # a pack holds no scale of 0
            raw = struct.pack("<6f", *scale)
        elif n.endswith(gate + "e_score_correction_bias"):
            sums = [0.75, 0.75, 0.0, 0.0, -0.4, -0.4]
            sums[5 - self.special] = self.bias
            raw = struct.pack("<6f", *sums)
        super().put(n, t, shape, raw, scales)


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


def faulty(probe, pack, stage, pin, reference, fault, said, wanted=None):
    """The check must fail on the fault, for the reason named, and pass without one."""
    digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    run = subprocess.run(
        [probe, pack, str(stage), pin, reference, digest, "32", "--fault=" + fault],
        check=False,
        capture_output=True,
        text=True,
    )
    if wanted is None:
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


def reference(pack, out, stage, pin, tokens, placebo=False, captured_rows=None):
    sys.path.insert(0, str(GLM53))
    from packed_reference import write

    captured = None
    if stage:
        captured = pack / "captured.bf16"
        count = len(tokens) * 4 * 32
        captured.write_bytes(captured_rows or rows(count, 24))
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


def collision(root):
    """A file that takes the record's name while the reference is computed stays, and the reference is refused."""
    import packed_reference

    pack, out = root / "late", root / "late-reference"
    pack.mkdir()
    pin = half(pack, 1, 16)
    compute = packed_reference.half

    def beside(*args):
        (out / "reference.json").write_text("sentinel")
        return compute(*args)

    packed_reference.half = beside
    try:
        reference(pack, out, 1, pin, TOKENS)
    except FileExistsError:
        assert (out / "reference.json").read_text() == "sentinel"
    else:
        sys.exit("a file made during the calculation was written over")
    finally:
        packed_reference.half = compute
    print("collision: pass")


def cutoffs(probe, root):
    """The router's choice at a close cutoff is the reference's, and a choice by rounded scores is a miss."""
    import numpy as np
    from ref_layers import router

    for i, (special, logit, bias, last) in enumerate(CUTOFFS):
        gate, sums = [[0.0] for _ in range(6)], [0.75, 0.75, 0.0, 0.0, -0.4, -0.4]
        gate[special][0], sums[5 - special] = logit, bias
        own = router(np.ones((1, 1)), np.array(gate), np.array(sums), 3)[0]
        assert sorted(own[0].tolist()) == [0, 1, last], "the case is not the model's"
        pack, out = root / f"cutoff-{i}", root / f"cutoff-{i}-reference"
        pack.mkdir()
        made = Cutoff(pack, special, logit, bias)
        layers(made, (24, 27))
        made.near("model.language_model.norm.weight", 32, 1)
        made.int8("lm_head.weight", 64, 32)
        pin = made.seal(config(16))
        ones = b"\x80\x3f" * (len(TOKENS) * 4 * 32)
        reference(pack, out, 1, pin, TOKENS, captured_rows=ones)
        picks = struct.unpack("<3H", (out / "picks_24.u16").read_bytes()[:6])
        assert picks == (0, 1, last), f"the reference picks {picks}"
        check(probe, pack, 1, pin, out)
        # Rounding e^-x turns the first case. All 26 tokens and 8 replays stand at the cutoff.
        if on_cpu(probe) and not i:
            faulty(probe, pack, 1, pin, out, "rounded score", ROUNDED)
            contradicted(probe, pack, pin, out)


def contradicted(probe, pack, pin, reference):
    """The reference has the last word: over the picks on its own row, and over the row the router received."""
    steps = "router_scores_wrong=0 router_picks_wrong=0 "
    zeros = "groups_differ=0 groups_with_clear_margin=0 groups_wrong=0 "
    for name, first, changed, said in (
        # Token 0 has another third expert.
        (
            "picks_24.u16",
            4,
            b"\x02\x00",
            f"{steps}picks_differ=1 {zeros}picks_against_reference=1 ",
        ),
        # Token 0's row differs where the gate is zero, so no pick can show it.
        (
            "routed_24.bf16",
            2,
            b"\x88\x3f" * 31,
            f"{steps}picks_differ=0 {zeros}picks_against_reference=0 ",
        ),
    ):
        path, record = reference / name, reference / "reference.json"
        own, signed = path.read_bytes(), record.read_bytes()
        raw = own[:first] + changed + own[first + len(changed) :]
        assert raw != own
        path.write_bytes(raw)
        metadata = json.loads(signed)
        metadata["arrays"][name] = hashlib.sha256(raw).hexdigest()
        record.write_bytes(json.dumps(metadata).encode())
        faulty(probe, pack, 1, pin, reference, "none", said, wanted=1)
        path.write_bytes(own)
        record.write_bytes(signed)


def missing(probe, root):
    pack, out = root / "missing", root / "missing-reference"
    pack.mkdir()
    pin = half(pack, 1, 16, silent=True)
    reference(pack, out, 1, pin, random.Random(206).choices(range(64), k=128))
    check(probe, pack, 1, pin, out)
    if on_cpu(probe):
        for fault, said in MISSING.items():
            faulty(probe, pack, 1, pin, out, fault, said)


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
            cutoffs(probe, root)
            missing(probe, root)
            nudge(root)
            collision(root)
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
