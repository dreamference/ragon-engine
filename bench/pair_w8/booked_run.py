"""Install a sealed measurement kit into fresh directories during an authorized pair booking."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from check import check
from crossing import measure
from measure import Run
from measure_box import ARMS
from spark import SSH

HERE = Path(__file__).resolve().parent
FILES = ("spark_box.py", "prod.sh", "records.py", "lease.py", "stage.py", "spark.py", "rec.py",
         "measure_box.py", "measure.py", "crossing.py", "kit.json", "spark.json", "base", "head", "items.jsonl", "tokenizer.json")


def shell(box, command, **kwargs):
    kwargs.setdefault("timeout", 180)
    return subprocess.run(["ssh", *SSH, box["ssh"], command], check=True, **kwargs)


def stage_files(box, packet, stage):
    folder = shlex.quote(box["folder"])
    checkpoint = shlex.quote(box["ckpt"])
    # The exclusive directory prevents a retry overwriting evidence or a recovery mark.
    script = f"set -eu; umask 077; test -s {checkpoint}/config.json; mkdir {folder}; cd {folder}; " \
             "tar xf -; sha256sum --quiet -c SHA256; test ! -e hold.json; " \
             "./base --help >/dev/null 2>&1; ./head --help >/dev/null 2>&1; date -u +%s"
    before = time.time()
    with packet.open("rb") as source:
        clock = int(shell(box, script, stdin=source, stdout=subprocess.PIPE).stdout.strip())
    if not before - 5 <= clock <= time.time() + 5:
        raise RuntimeError(f"stage {stage}: clock disagrees")


def worker(box, *args, **kwargs):
    words = [box.get("python", "python3"), str(Path(box["folder"]) / "measure_box.py"), *args]
    return shell(box, shlex.join(words), **kwargs)


def collect(box, stage, target):
    # Transfer only the named evidence files, including partial files after a refusal.
    common = ("prod.log", "facts.before", "facts.after")
    names = list(common)
    for arm in ARMS:
        names.extend([f"{arm}.{stage}.mem", f"{arm}.{stage}.log"])
        if stage == 0:
            names.extend([f"{arm}.jsonl", f"{arm}.stream"])
    script = ('cd "$1" || exit 1; shift; for f do if test -f "$f"; then printf "%s\\0" "$f"; fi; done'
              ' | tar -cf - --null -T -')
    packet = shell(box, shlex.join(["sh", "-c", script, "collect", box["folder"], *names]), stdout=subprocess.PIPE)
    with tarfile.open(fileobj=io.BytesIO(packet.stdout), mode="r:") as archive:
        for member in archive:
            if member.name not in names or not member.isfile():
                raise ValueError("unexpected evidence entry")
            name = f"{stage}.{member.name}" if member.name in common else member.name
            with (target / name).open("xb") as out:
                out.write(archive.extractfile(member).read())


def health(box):
    query = {"model": "RadixArk/Qwen3.8-27B-NVFP4",
             "messages": [{"role": "user", "content": "What is 17 times 23? Answer with the number only."}],
             "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}}
    reply = shell(box, "curl -fsS -m 100 -H 'Content-Type: application/json' --data-binary @- "
                  "localhost:8000/v1/chat/completions", input=json.dumps(query).encode(), stdout=subprocess.PIPE)
    content = json.loads(reply.stdout)["choices"][0]["message"]["content"].strip()
    if not re.search(r"(?<![0-9])391(?![0-9])", content):
        raise RuntimeError("restored service did not answer the arithmetic question")
    return {"utc": time.time(), "answer": content}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("start", type=float)
    parser.add_argument("restore_by", type=float)
    args = parser.parse_args()
    if not args.start <= time.time() <= args.restore_by - 3600:
        raise SystemExit("outside the authorized start window")
    args.out.mkdir(parents=True, exist_ok=False)
    boxes = json.loads((HERE / "spark.json").read_text())["boxes"]
    sums = {}
    for name in FILES:
        with (HERE / name).open("rb") as stream:
            sums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (HERE / "SHA256").write_text("".join(f"{digest}  {name}\n" for name, digest in sums.items()))
    identities = {key: sums[key] for key in ("base", "head")}
    identities["ckpt"] = json.loads((HERE / "expected_checkpoint.json").read_text())
    (args.out / "identity.json").write_text(json.dumps(identities))
    packet = args.out / "kit.tar"
    with tarfile.open(packet, "w") as archive:
        archive.dereference = True
        for name in (*FILES, "SHA256"):
            archive.add(HERE / name, arcname=name)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda i: stage_files(boxes[i], packet, i), (0, 1)))
        link = measure(json.loads((HERE / "spark.json").read_text()))
        (args.out / "link.json").write_text(json.dumps(link))
        public = [worker(box, "key", stdout=subprocess.PIPE).stdout for box in boxes]
        for stage, box in enumerate(boxes):
            worker(box, "peer", input=public[1-stage], stdout=subprocess.DEVNULL)
        try:
            # Leave time after local service restoration for the independent chat and evidence copy.
            Run(args.out, args.restore_by - 180, False).run()
        finally:
            try:
                def assure(box):
                    try:
                        return health(box)
                    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError):
                        # A recovery marker belongs to this exclusive kit directory and its local guard.
                        worker(box, "restore", "30", stdout=subprocess.DEVNULL, timeout=900)
                        return health(box)
                pending = [pool.submit(assure, box) for box in boxes]
                replies = []
                for i, future in enumerate(pending):
                    try:
                        replies.append(future.result())
                    except Exception as err:
                        replies.append({"stage": i, "failure": str(err)})
                (args.out / "health.json").write_text(json.dumps(replies))
                if any("failure" in reply for reply in replies):
                    raise RuntimeError(f"real-question recovery incomplete: {replies}")
            finally:
                list(pool.map(lambda i: collect(boxes[i], i, args.out), (0, 1)))
    for box in boxes:
        shell(box, shlex.join(["sh", "-c", 'cd "$1" && test ! -e hold.json && rm -f keys/own',
                                   "cleanup", box["folder"]]), stdout=subprocess.DEVNULL)
    verdict = check(args.out)
    (args.out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print("END", json.dumps({"failures": verdict["failures"], "health": replies}))
    sys.exit(bool(verdict["failures"]))


if __name__ == "__main__":
    main()
