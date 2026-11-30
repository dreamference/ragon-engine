#!/usr/bin/env python3
"""The real-model check (CONTRIBUTING.md, rule 4): run a platform's commands from pinned.json and compare what they
print with the references under tests/validate/<platform>/, token for token.

    validate.py --platform gb10 --build build [--model DIR] [--record]

Three checks per platform, each with its own reference file:
    text     the token ids of every prompt in prompts.jsonl, one line of comma-separated ids per prompt
    vision   the same for the image-understanding fixture, vision.jsonl
    weights  the record of the weights as loaded: one line per tensor (name, dtype, shape, bytes, SHA-256)

A check fails when its command is not defined yet, when the model is not found, when the command fails, when its
reference is missing, or when the output differs; nothing is skipped, so a missing piece is never a pass.
--record writes the references instead (and recorded.json: box, build, model, date), on the box the manifest names;
the recorded files are reviewed and committed like code.

The model is --model, else the snapshot of the manifest's repo and revision in the Hugging Face cache
($HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = ("text", "vision", "weights")
IDS = re.compile(r"^\d+(,\d+)*$")


def hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot(model: dict) -> Path:
    org, name = model["repo"].split("/", 1)
    return hub_cache() / f"models--{org}--{name}" / "snapshots" / model["revision"]


def output_of(check: str, stdout: str) -> list[str]:
    """The lines a check compares: the id lines for text and vision (the tools print timing to stderr, but any other
    stdout line is ignored too), every non-empty line for the weights record."""
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    return lines if check == "weights" else [l for l in lines if IDS.match(l)]


def first_difference(got: list[str], want: list[str]) -> str:
    if len(got) != len(want):
        return f"{len(got)} lines, the reference has {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            gs, ws = g.split(","), w.split(",")
            pos = next((k for k, (a, b) in enumerate(zip(gs, ws)) if a != b), min(len(gs), len(ws)))
            return f"line {i + 1} differs at item {pos}: got {','.join(gs[pos:pos + 4])}, want {','.join(ws[pos:pos + 4])}"
    return ""


def run_check(check: str, plat: dict, subst: dict, ref: Path, record: bool) -> tuple[bool, str]:
    argv = plat.get(check)
    if not argv:
        return False, f"no {check} command for this platform in pinned.json (the platform's job defines it)"
    argv = [a.format(**subst) for a in argv]
    try:
        p = subprocess.run(argv, capture_output=True, text=True)
    except OSError as e:
        return False, f"cannot run {argv[0]}: {e}"
    if p.returncode != 0:
        tail = " | ".join(p.stderr.strip().splitlines()[-3:])
        return False, f"{' '.join(argv[:1])} exited {p.returncode}: {tail}"
    got = output_of(check, p.stdout)
    if not got:
        return False, "the command printed nothing to compare"
    if record:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text("\n".join(got) + "\n")
        return True, f"recorded {len(got)} lines in {ref.parent.name}/{ref.name}"
    if not ref.is_file():
        return False, f"no reference {ref.parent.name}/{ref.name}: record it on {plat['box']} with --record"
    diff = first_difference(got, [l.strip() for l in ref.read_text().splitlines() if l.strip()])
    return (not diff), (diff or f"{len(got)} lines token-exact")


def main(argv: list[str] | None = None, manifest: Path = HERE / "pinned.json") -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--platform", required=True)
    ap.add_argument("--build", required=True, help="the build directory with the platform's tools")
    ap.add_argument("--model", help="the model directory (default: the pinned snapshot in the Hugging Face cache)")
    ap.add_argument("--record", action="store_true", help="write the references instead of comparing")
    a = ap.parse_args(argv)
    pinned = json.loads(manifest.read_text())
    plat = pinned["platforms"].get(a.platform)
    if plat is None:
        print(f"validate: no platform {a.platform!r} in {manifest.name} ({', '.join(pinned['platforms'])})")
        return 1
    model = Path(a.model) if a.model else snapshot(plat["model"])
    if not model.is_dir():
        print(f"validate {a.platform}: FAIL, no model at {model} ({plat['model']['repo']}@{plat['model']['revision']})")
        return 1
    subst = {"build": str(Path(a.build).resolve()), "model": str(model), "max_tokens": str(pinned["max_tokens"]),
             "prompts": str(manifest.parent / pinned["prompts"]), "vision": str(manifest.parent / pinned["vision"])}
    refs = manifest.parent / a.platform
    failed = 0
    for check in CHECKS:
        ok, what = run_check(check, plat, subst, refs / f"{check}.txt", a.record)
        failed += not ok
        print(f"validate {a.platform} {check}: {'ok' if ok else 'FAIL'}, {what}")
    if a.record and not failed:
        build = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        (refs / "recorded.json").write_text(json.dumps({
            "box": plat["box"],
            "build": build.strip(), "model": plat["model"], "max_tokens": pinned["max_tokens"],
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}, indent=2) + "\n")
    print(f"validate {a.platform}: {'ok' if not failed else f'{failed} check(s) failed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
