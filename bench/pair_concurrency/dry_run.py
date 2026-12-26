"""Exercise both service guards on a CPU using fresh temporary homes and programs."""
import json
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from check import ARMS, NAMES, PLAIN, PLANS, check

HERE = Path(__file__).resolve().parent
SOURCES = ("spark.py", "spark_box.py", "records.py", "stage.py", "lease.py", "rec.py",
           "measure.py", "measure_box.py")
STANDIN = '''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
if "--preflight-only" in sys.argv:
    sys.exit(0)
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
width = int(args.get("--conversations", 1))
if width == 5:
    print("--conversations must be 1 through 4, got 5", file=sys.stderr)
    sys.exit(64)
stage = int(args["--stage"])
print(f"stage {stage}: layers loaded in 1.0 s", file=sys.stderr, flush=True)
if stage:
    print("listening on port", file=sys.stderr, flush=True)
    time.sleep(120)
else:
    if Path("fail").exists():
        sys.exit(2)
    print("stop set: none", file=sys.stderr, flush=True)
    if width == 4:
        time.sleep(2)
    for name in ("code-11", "code-12", "code-09", "code-15"):
        with open(args["--out"], "a") as out:
            print(json.dumps({"prompt_id": name, "ids": [7]}), file=out)
        print(f"{name} high: 12 prompt tokens, 1 generated (stop)", file=sys.stderr, flush=True)
'''


def executable(path, text):
    path.write_text(text)
    path.chmod(stat.S_IRWXU)


def guarded(root, fail):
    controller = root / "controller"
    boxes = []
    for path in (controller, root / "left", root / "right"):
        path.mkdir()
        for source in SOURCES:
            shutil.copyfile(HERE / source, path / source)
        if path == controller:
            continue
        executable(path / "base", STANDIN)
        executable(path / "head", STANDIN)
        # A separate HOME prevents this test taking the build box's lock.
        executable(path / "python", '#!/bin/sh\nexport HOME="$(dirname "$0")"\nexec python3 "$@"\n')
        (path / "prod.sh").write_text('''cd "$(dirname "$0")" || exit 1
case "$1" in
idle|check) test ! -f down ;;
stop) touch hold.json down ;;
restore) test -f down && rm down && touch restored ;;
*) exit 1 ;;
esac
''')
        (path / "config.json").write_text("{}")
        (path / "keys").mkdir()
        (path / "keys/peers").touch()
        boxes.append(dict(folder=str(path), python=str(path / "python"), ckpt=str(path)))
    facts = dict(hold_s=160, restore_s=30, silent_s=60, idle_s=1, memory_s=1,
                 available_mb=0, load_s=1, last_question_s=1)
    for path in (controller, root / "left", root / "right"):
        (path / "kit.json").write_text(json.dumps({"spark": facts}))
        (path / "spark.json").write_text(json.dumps({"address": "fixture:1", "boxes": boxes}))
    if fail:
        (root / "left" / "fail").touch()
    run = subprocess.run([sys.executable, str(controller / "measure.py"), str(root / "results"),
                          str(time.time() + 150), "--local"], capture_output=True, timeout=160)
    if bool(run.returncode) != fail:
        raise RuntimeError(run.stderr.decode()[-1500:])
    for box in boxes:
        path = Path(box["folder"])
        assert (path / "restored").exists() and not (path / "down").exists()
        assert not (path / "hold.json").exists()
    if not fail:
        for arm in ARMS:
            assert len((root / "left" / f"{arm}.jsonl").read_text().splitlines()) == 4


def fixtures(path):
    (path / "identity.json").write_text(json.dumps(dict(base="base", head="head", ckpt="fixture")))
    events = []
    for arm in ARMS:
        width = {"two": 2, "four": 4}.get(arm, 1)
        plan = PLAIN if arm.startswith("plain") else PLANS[width]
        events.append([0, 0, dict(arm=arm, event="stop set:", monotonic=0)])
        role = "base" if arm in {"plain_base", "base_first", "base_last"} else "head"
        identity = dict(build=role, ckpt="fixture", weights="bf16", cut=24, layers=45, max_chunk=512)
        if not arm.startswith("plain"):
            identity.update(draft=3, reuse_mb=1040)
        answers = []
        for i, name in enumerate(NAMES):
            start = i // width
            answers.append(dict(run=identity, prompt_id=name, ids=[1, 2], end="stop", effort="high", max_new=128,
                                prompt_sha256=name, n_prompt=12, gaps=[], digests=[], steps=1,
                                drafted=1, accepted=1, proposed=[], reused=0,
                                prefill_ms=100, decode_ms=900, start_ms=start * 1000))
            events.append([0, 0, dict(arm=arm, event=f"{name} high: 12 prompt tokens, 2 generated",
                                      monotonic=start + 1)])
        (path / f"{arm}.jsonl").write_text("".join(json.dumps(q) + "\n" for q in answers))
        for stage in range(2):
            (path / f"{arm}.{stage}.log").write_text(f"stage {stage}: plans {plan[stage]/2**30:.2f} GiB\n"
                                                     f"stage {stage}: layers loaded in 1.0 s\n")
            samples = [[i, 9000, 80000, 256000, []] for i in range(6)]
            (path / f"{arm}.{stage}.mem").write_text("".join(json.dumps(q) + "\n" for q in samples))
    for stage in range(2):
        events.extend([[0, stage, {"refusal": "--conversations: 5", "rc": 64}],
                       [0, stage, {"state": "restored"}]])
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for fail in (False, True):
            root = path / str(fail)
            root.mkdir()
            guarded(root, fail)
        fixtures(path)
        assert not check(path)["failures"]
        for file, before, after, reason in [
            ("two.jsonl", '"ids": [1, 2]', '"ids": [2, 1]', "ids mismatch"),
            ("four.jsonl", '"start_ms": 0', '"start_ms": 2000', "overlap"),
            ("four.1.mem", "9000", "8192", "floor"),
            ("four.1.mem", "80000", "83000", "growth"),
        ]:
            target = path / file
            original = target.read_text()
            target.write_text(original.replace(before, after, 1))
            assert any(reason in f for f in check(path)["failures"]), reason
            target.write_text(original)
    print("Both guards restored on success and stage failure. Valid fixture passed. Four corrupted fixtures rejected.")


if __name__ == "__main__":
    main()
