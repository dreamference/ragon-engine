"""Run the actual coordinator and recovery owners with temporary services on a CPU."""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from check import NAMES, check
from measure_box import ARMS

HERE = Path(__file__).resolve().parent
SOURCES = ("spark.py", "spark_box.py", "stage.py", "lease.py", "records.py", "rec.py",
           "measure.py", "measure_box.py")

PROGRAM = '''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
from measure_box import MINIMUM
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
role = Path(sys.argv[0]).name
form, depth, rank = a["--weights"], int(a["--draft"]), int(a["--stage"])
Path("loaded").touch()
plan = (MINIMUM[form, depth][rank] - 10240) / 1024
print(f"stage {rank}: plans {plan:.2f} GiB (1 conversations, {form} weights)", file=sys.stderr, flush=True)
print(f"stage {rank}: layers loaded in 0.1 s", file=sys.stderr, flush=True)
if rank:
    print("listening on port", file=sys.stderr, flush=True)
    time.sleep(120)
else:
    if Path("stall").exists():
        time.sleep(120)
    if Path("fail").exists():
        sys.exit(2)
    print("stop set: 154820 154827 154829", file=sys.stderr, flush=True)
    for line in Path(a["--prompts"]).read_text().splitlines():
        p = json.loads(line); meta = p["render"]["high"]; ids = [1, 2, 3, 154820]
        for token in ids:
            print(token, flush=True)
        run = dict(build=role, ckpt="fixture", cut=24, layers=45, max_chunk=512,
                   weights=form, stop=[154820,154827,154829])
        if depth:
            run["draft"] = depth
        q = dict(prompt_id=p["id"], effort="high", run=run, max_new=512, ids=ids, end="stop",
                 n_prompt=meta["n_tokens"], prompt_sha256=meta["ids_sha256"], prefill_ms=100, decode_ms=150)
        if depth:
            q.update(steps=1, proposed=[[1,2,3],[2,3,4]], accepted=2, drafted=3)
        print(json.dumps(q), flush=True)
'''

PROD = '''cd "$(dirname "$0")" || exit 1
case "$1" in
idle|check) test ! -f down ;;
stop) touch hold.json down ;;
restore) test -f down && rm down && touch restored ;;
*) exit 1 ;;
esac
'''


def executable(path, text):
    path.write_text(text)
    path.chmod(0o700)


def run(root, scenario):
    folders = [root / n for n in ("control", "left", "right")]
    for path in folders:
        path.mkdir()
        for source in SOURCES:
            shutil.copyfile(HERE / source, path / source)
        (path / "items.jsonl").write_text("".join(json.dumps(dict(id=n, render={"high": {
            "ids_sha256": n, "n_tokens": 12}})) + "\n" for n in NAMES))
    boxes = []
    for path in folders[1:]:
        # Only the kernel/driver readings and production service are stand-ins.
        with (path / "spark_box.py").open("a") as out:
            out.write("\ndef available_mb():\n    return int((HERE / 'low').read_text()) if (HERE / 'low').exists() else 120000\n")
        with (path / "rec.py").open("a") as out:
            out.write("\nclass Gpu:\n    def read(self):\n        return []\n")
        for role in ("base", "head"):
            executable(path / role, PROGRAM)
        executable(path / "python", '#!/bin/sh\nexport HOME="$(dirname "$0")"\nexec python3 "$@"\n')
        (path / "prod.sh").write_text(PROD)
        (path / "config.json").write_text("{}")
        (path / "keys").mkdir()
        (path / "keys/peers").touch()
        boxes.append(dict(folder=str(path), python=str(path / "python"), ckpt=str(path)))
    if scenario == "failure":
        (folders[1] / "fail").touch()
    if scenario == "deadline":
        (folders[1] / "stall").touch()
    if scenario == "low":
        (folders[2] / "low").write_text("100")
    if scenario == "bf16_low":
        (folders[2] / "low").write_text("108069")
    facts = dict(hold_s=160, restore_s=30, silent_s=60, idle_s=1, memory_s=1,
                 available_mb=0, load_s=1, last_question_s=1, seconds_per_arm=1)
    for path in folders:
        (path / "kit.json").write_text(json.dumps({"spark": facts}))
        (path / "spark.json").write_text(json.dumps({"address": "fixture:1", "boxes": boxes}))
    results = root / "results"
    duration = 38 if scenario == "deadline" else 150
    proc = subprocess.run([sys.executable, str(folders[0]/"measure.py"), str(results), str(time.time()+duration),
                           "--local"], capture_output=True, timeout=160)
    assert (proc.returncode == 0) == (scenario in {"success", "bf16_low"}), (scenario, proc.stderr[-1500:])
    for path in folders[1:]:
        assert (path/"restored").exists() and not (path/"hold.json").exists() and not (path/"down").exists()
        if scenario == "deadline":
            assert (path/"loaded").exists(), "clock test never reached a live stage"
        if scenario == "low":
            assert not (path/"loaded").exists(), "stage loaded despite peer admission refusal"
    if scenario not in {"success", "bf16_low"}:
        return
    for rank, path in enumerate(folders[1:]):
        for tag, (_, form, _) in ARMS.items():
            if scenario == "bf16_low" and form == "bf16":
                assert not any(path.glob(f"{tag}.*")), "refused BF16 arm loaded"
                continue
            names = [f"{tag}.{rank}.mem", f"{tag}.{rank}.log"]
            if not rank:
                names += [f"{tag}.jsonl", f"{tag}.stream"]
            for name in names:
                shutil.copyfile(path/name, results/name)
    (results/"identity.json").write_text(json.dumps(dict(base="base", head="head", ckpt="fixture")))
    (folders[0]/"tokenizer.json").write_text(json.dumps({"model":{"vocab":{"think":1, "word":3}},
        "added_tokens":[{"id":2,"content":"</think>"},{"id":154820,"content":"<end>"}]}))
    verdict = check(results, folders[0])
    assert not verdict["failures"], verdict["failures"]
    if scenario == "bf16_low":
        assert set(verdict["summary"]) == {"B8", "D8", "plain"} and len(verdict["refused"]) == 6
        return
    assert len(verdict["summary"]) == 5
    # Preserve the emitted stream and final record agreement while changing a W8 answer.
    p = results/"D8-1.jsonl"
    q = [json.loads(l) for l in p.read_text().splitlines()]
    q[0]["ids"][0] = 3
    p.write_text("".join(json.dumps(row)+"\n" for row in q))
    p = results/"D8-1.stream"
    marks = [json.loads(l) for l in p.read_text().splitlines()]
    next(row for row in marks if row[1] == 1)[1] = 3
    p.write_text("".join(json.dumps(row)+"\n" for row in marks))
    assert any("token mismatch against plain" in f for f in check(results, folders[0])["failures"])


def transfer_fixture(root):
    import booked_run
    remote = root / "files"
    output = root / "copy"
    remote.mkdir()
    output.mkdir()
    (remote/"D8-1.0.mem").write_bytes(b"partial evidence\n")
    (remote/"unrelated").write_text("outside collection")
    # Only the transport is replaced. Run the exact remote archive command on the fixture.
    old_shell = booked_run.shell
    try:
        booked_run.shell = lambda box, command, **kw: subprocess.run(["sh", "-c", command], check=True, **kw)
        booked_run.collect({"folder": str(remote)}, 0, output)
    finally:
        booked_run.shell = old_shell
    assert [p.name for p in output.iterdir()] == ["D8-1.0.mem"]
    assert (output/"D8-1.0.mem").read_bytes() == (remote/"D8-1.0.mem").read_bytes()

    args = [sys.executable, str(HERE/"crossing.py")]
    with subprocess.Popen([*args, "receive", "localhost", "0"], stdout=subprocess.PIPE, text=True) as server:
        try:
            status, port = server.stdout.readline().split()
            assert status == "ready"
            raw = subprocess.check_output([*args, "send", "localhost", port], timeout=30)
            proof = json.loads(raw)
            assert all(len(v) == 51 and min(v) > 0 for v in proof["samples_ms"].values())
            assert server.wait(timeout=10) == 0
        finally:
            if server.poll() is None:
                server.terminate()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        transfer_fixture(Path(tmp))
    print("evidence collection and loopback crossing passed", flush=True)
    for scenario in ("success", "failure", "deadline", "bf16_low", "low"):
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp), scenario)
        print(scenario, "passed", flush=True)
