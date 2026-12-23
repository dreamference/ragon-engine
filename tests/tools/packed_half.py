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
from contextlib import contextmanager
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
    "free group": "groups_differ=1 groups_with_clear_margin=1 groups_wrong=1 ",
    "free every group": "groups_differ=1 groups_with_clear_margin=1 groups_wrong=1 picks_against_reference=0 group_scores_invalid=0 ",
    "free invalid score": "groups_differ=0 groups_with_clear_margin=0 groups_wrong=0 picks_against_reference=0 group_scores_invalid=1 ",
    "free invalid score, no group": "groups_differ=1 groups_with_clear_margin=1 groups_wrong=1 picks_against_reference=0 group_scores_invalid=1 ",
}
# Other rows for the router of layer 24 in the free run alone, where the reference has no placebo. Every value 1/128 larger
# is within the bounds and turns every pick at the cutoff, which is counted. One value of 32 larger by 3/32 is outside.
FREE = {
    "free drift": (
        0,
        (
            "layer=24 free router_scores_wrong=0 router_picks_wrong=0 picks_differ=34 groups_differ=0 "
            "groups_with_clear_margin=0 groups_wrong=0 picks_against_reference=0 group_scores_invalid=0 "
            "router_input_l2=0.0078125 "
        ),
    ),
    "free jump": (1, "routed row layer=24 has no placebo"),
}
# Experts 2 and 3 stand at the cutoff: the one with a logit, the logit, the bias of the other, and the one the reference
# picks. These are the cases of router_check() in packed_half_tests.cpp, with 5 taken from the expert numbers.
CUTOFFS = (
    (2, float.fromhex("0x1.001cbep-3"), float.fromhex("0x1.ff8fp-6"), 3),
    (3, float.fromhex("0x1p-3"), float.fromhex("0x1.ff558p-6"), 3),
    (3, 0.0, 0.0, 2),
)
# Tokens 3 and 15 of the silent pack's first router row in the free run, larger by so many thousandths. Twice their own
# placebos are 0.030 and 0.008: token 3 needs its allowance, and token 15 is inside the bounds and past twice its own.
TOKEN_ROWS = {
    "free tokens 0 12": (0, None),
    "free tokens 20 0": (0, "over=0 excused=1"),
    "free tokens 20 12": (0, "over=0 excused=1"),
    "free tokens 20 100": (1, "over=1 excused=1"),
    "free tokens 0 100": (1, "over=1 excused=0"),
}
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
        # A small pack leaves no choice near a cutoff, so a right run differs from the reference nowhere. In the free run
        # of 2,080 tokens some rows drift across one, which the check counts.
        layers = [x for x in run.stdout.splitlines() if " picks_differ=" in x]
        exact = all(
            " picks_differ=0 groups_differ=0 " in x for x in layers if own_rows(x)
        )
        if run.returncode or not layers or not exact:
            sys.exit(f"chunk {chunk}: exit {run.returncode}, choices equal: {exact}")


def own_rows(line):
    """Whether the layer's router received the reference's own rows: always in the forced run, or nearly."""
    return " forced " in line or " router_input_l2=0 " in line


def half_run(probe, pack, stage, pin, reference, fault="none"):
    digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    return subprocess.run(
        [probe, pack, str(stage), pin, reference, digest, "32", "--fault=" + fault],
        check=False,
        capture_output=True,
        text=True,
    )


def faulty(probe, pack, stage, pin, reference, fault, said, wanted=None):
    """The check must fail on the fault, for the reason named, and pass without one."""
    run = half_run(probe, pack, stage, pin, reference, fault)
    if wanted is None:
        wanted = int(fault != "none")
    if run.returncode != wanted or said not in run.stdout + run.stderr:
        sys.exit(f"fault {fault}: exit {run.returncode}\n{run.stdout}{run.stderr}")
    print(f"fault {fault}: exit {run.returncode}")
    return run.stdout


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
    import numpy as np
    from packed_reference import moved_by, write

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
    for name in ("input.bf16", "routed_24.bf16", "layer_27.bf16"):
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
    for moved in (np.ones((1, 4)), np.zeros((1, 4))):
        try:
            moved_by(moved, np.zeros((1, 4)))
        except ValueError as error:
            assert "has no placebo" in str(error)
        else:
            sys.exit("a row of zeros has a placebo")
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
            for fault, (wanted, said) in FREE.items():
                faulty(probe, pack, 1, pin, out, fault, said, wanted)
            contradicted(probe, pack, pin, out)


@contextmanager
def changed(reference, name, change):
    """The reference with other bytes, or none, for one array, under a record that names them."""
    path, record = reference / name, reference / "reference.json"
    own, signed = path.read_bytes(), record.read_bytes()
    raw, metadata = change(own), json.loads(signed)
    assert raw != own
    if raw is None:
        del metadata["arrays"][name]
    else:
        path.write_bytes(raw)
        metadata["arrays"][name] = hashlib.sha256(raw).hexdigest()
    record.write_bytes(json.dumps(metadata).encode())
    yield
    path.write_bytes(own)
    record.write_bytes(signed)


def louder(own, step=0x80):
    """BF16 rows with the first eight values doubled, or moved by another step of their bits."""
    values = struct.unpack("<8H", own[:16])
    return struct.pack("<8H", *(v + step for v in values)) + own[16:]


def placebos(probe, front, front_pin, silent, silent_pin, references):
    """A free row outside the bounds passes only within twice its own placebo. The front pack has such rows."""
    row, inf = "placebo_routed_4.f32", struct.pack("<f", float("inf"))
    said = "routed row layer=4 against twice the placebo: over=0 excused="
    out = references / "front"
    faulty(probe, front, 0, front_pin, out, "none", said)
    for name, change, said in (
        (row, lambda own: None, "routed row layer=4 has no placebo"),
        (
            row,
            lambda own: bytes(len(own)),
            "routed row layer=4 against twice the placebo: over=",
        ),
        (row, lambda own: own[:-4] + inf, "a placebo that is not finite: " + row),
        (
            "placebo.f32",
            lambda own: own[:-4] + inf,
            "a placebo that is not finite: placebo.f32",
        ),
    ):
        with changed(out, name, change):
            faulty(probe, front, 0, front_pin, out, "none", said, wanted=1)
    # Without its allowance a token fails the run exactly when it is one of the counted ones, here and at the boundary.
    for name, label in ((row, "routed row layer=4"), ("placebo.f32", "boundary")):
        label += " against twice the placebo: over="
        shown = faulty(probe, front, 0, front_pin, out, "none", label + "0 excused=")
        count = int(shown.split(label + "0 excused=")[1].split()[0])
        failed = 0
        for t in range(len(TOKENS)):
            with changed(
                out, name, lambda own, a=4 * t: own[:a] + bytes(4) + own[a + 4 :]
            ):
                run = half_run(probe, front, 0, front_pin, out)
            failed += (
                run.returncode == 1 and f"{label}1 excused={count - 1}\n" in run.stdout
            )
            if run.returncode not in (0, 1):
                sys.exit(f"{name} token {t}: exit {run.returncode}\n{run.stderr}")
        print(f"{name}: {count} tokens need their allowance, {failed} fail without it")
        if failed != count or not 0 < count < len(TOKENS):
            sys.exit(f"{name}: a token was judged by another one's row")
    # The first token's row of the query projection is another one in the reference.
    with changed(out, "q_0.bf16", louder):
        said = "q row layer=0 against twice the placebo: over=1 excused=0"
        faulty(probe, front, 0, front_pin, out, "none", said, wanted=1)
    # A placebo that excuses such a row in the free run excuses nothing in the forced run.
    out = references / "silent"
    ones = struct.pack("<f", 1) * len(TOKENS)
    with (
        changed(out, "placebo_routed_24.f32", lambda own: ones),
        changed(out, "routed_24.bf16", lambda own: louder(own, 16)),
    ):
        # Values 6 to 12 % larger (L2 0.030) turn no pick, so nothing but the row can fail.
        said = "picks_against_reference=0 group_scores_invalid=0 router_input_l2=0.0"
        faulty(probe, silent, 1, silent_pin, out, "none", said, wanted=1)
    said = "routed row layer=24 against twice the placebo: over=26 excused=0"
    faulty(probe, silent, 1, silent_pin, out, "free double", said)
    asked = "routed row layer=24 against twice the placebo: "
    for fault, (wanted, counts) in TOKEN_ROWS.items():
        said = asked + counts + "\n" if counts else "router_input_l2=0.01"
        shown = faulty(probe, silent, 1, silent_pin, out, fault, said, wanted)
        if not counts and asked in shown:
            sys.exit(
                f"fault {fault}: a token inside the bounds was held to its placebo"
            )
    # Nothing leaves the bounds here, and the file is refused all the same.
    for name in ("placebo_routed_24.f32", "placebo.f32"):
        for value in ("inf", "nan"):
            last = struct.pack("<f", float(value))
            with changed(out, name, lambda own, x=last: own[:-4] + x):
                said = "a placebo that is not finite: " + name
                faulty(probe, silent, 1, silent_pin, out, "none", said, wanted=1)


def contradicted(probe, pack, pin, reference):
    """The reference has the last word: over the picks on its own row, and over the row the router received."""
    steps = "router_scores_wrong=0 router_picks_wrong=0 "
    zeros = "groups_differ=0 groups_with_clear_margin=0 groups_wrong=0 "
    for name, first, other, said in (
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
        end = first + len(other)
        with changed(
            reference, name, lambda own, a=first, b=end, x=other: own[:a] + x + own[b:]
        ):
            faulty(probe, pack, 1, pin, reference, "none", said, wanted=1)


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
        pins = {}
        for name, (stage, make, _) in CASES.items():
            pack = root / name
            pack.mkdir()
            pin = pins[name] = make(pack)
            check(probe, pack, stage, pin, root / "reference" / name)
            if on_cpu(probe):
                for fault, said in FAULTS.get(name, {}).items():
                    faulty(
                        probe, pack, stage, pin, root / "reference" / name, fault, said
                    )
        if on_cpu(probe):
            placebos(
                probe,
                root / "front",
                pins["front"],
                root / "silent",
                pins["silent"],
                root / "reference",
            )


if __name__ == "__main__":
    if sys.argv[1] == "--write":
        write_committed()
    else:
        run(sys.argv[1], "--long" in sys.argv)
