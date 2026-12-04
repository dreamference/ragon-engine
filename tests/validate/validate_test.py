#!/usr/bin/env python3
"""validate.py without a model: a stand-in tool prints fixed ids, so every way a check can fail is seen to fail.

    python3 tests/validate/validate_test.py       (ctest: validate_selftest; no build, no model)
"""
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))


def setup(tool_body: str, commands: dict) -> tuple[Path, Path]:
    """A manifest beside a stand-in tool; returns (manifest, model directory)."""
    d = Path(tempfile.mkdtemp(prefix="validate-"))
    tool = d / "tool.py"
    tool.write_text("import sys\n" + tool_body)
    (d / "model").mkdir()
    (d / "p.jsonl").write_text('"a"\n')
    (d / "v.jsonl").write_text("{}\n")
    cmd = [sys.executable, str(tool), "{model}", "{max_tokens}"]
    plat = {"box": "test-box", "model": {"repo": "o/m", "revision": "r"}}
    plat.update({c: (cmd + [c] if commands.get(c) else None) for c in validate.CHECKS})
    manifest = d / "pinned.json"
    manifest.write_text(json.dumps({"max_tokens": 4, "prompts": "p.jsonl", "vision": "v.jsonl",
                                    "platforms": {"t": plat}}))
    return manifest, d / "model"


def run(manifest: Path, model: Path | None, *extra: str) -> tuple[int, str]:
    out = io.StringIO()
    args = ["--platform", "t", "--build", str(manifest.parent)] + (["--model", str(model)] if model else []) + list(extra)
    with redirect_stdout(out):
        code = validate.main(args, manifest)
    return code, out.getvalue()


ALL = {"text": 1, "vision": 1, "weights": 1}
PRINTS = ('kind = sys.argv[-1]\n'
          'print("decode: 4 tokens", file=sys.stderr)\n'
          'print("w.0 BF16 [4] 8 abcd" if kind == "weights" else "1,2,3,4\\n5,6,7,8")\n')

m, model = setup(PRINTS, ALL)
code, out = run(m, model)
check("a missing reference fails", code == 1 and "no reference t/text.txt: record it on test-box" in out, out)
code, out = run(m, model, "--record")
check("--record writes every reference", code == 0 and (m.parent / "t" / "weights.txt").read_text() == "w.0 BF16 [4] 8 abcd\n"
      and json.loads((m.parent / "t" / "recorded.json").read_text())["box"] == "test-box", out)
code, out = run(m, model)
check("the same output passes", code == 0 and "text: ok, 2 lines token-exact" in out, out)
(m.parent / "t" / "text.txt").write_text("1,2,3,4\n5,6,9,8\n")
code, out = run(m, model)
check("one token different fails at its position", code == 1 and "line 2 differs at item 2: got 7,8, want 9,8" in out, out)
(m.parent / "t" / "text.txt").write_text("1,2,3,4\n")
code, out = run(m, model)
check("a missing line fails", code == 1 and "2 lines, the reference has 1" in out, out)

m, model = setup(PRINTS, {"text": 1})
code, out = run(m, model, "--record")
check("an undefined command fails", code == 1 and "no vision command for this platform" in out, out)

m, model = setup("sys.exit(3)\n", ALL)
code, out = run(m, model)
check("a failing tool fails", code == 1 and "exited 3" in out, out)

m, model = setup(PRINTS, ALL)
code, out = run(m, model.parent / "absent")
check("a missing model fails", code == 1 and "no model at" in out, out)

pinned = json.loads((HERE / "pinned.json").read_text())
check("the manifest names a box, a model revision and every check for each platform",
      all(p["box"] and p["model"]["repo"] and len(p["model"]["revision"]) == 40 and all(c in p for c in validate.CHECKS)
          for p in pinned["platforms"].values()) and set(pinned["platforms"]) == {"gb10", "mac", "windows"})
prompts = [json.loads(l) for l in (HERE / pinned["prompts"]).read_text().splitlines() if l]
images = [part["image_url"]["url"] for l in (HERE / pinned["vision"]).read_text().splitlines() if l
          for part in json.loads(l)["messages"][0]["content"] if part["type"] == "image_url"]
check("the pinned prompts and the vision fixture's image exist",
      len(prompts) >= 6 and all(isinstance(p, str) for p in prompts) and images
      and all((HERE / i).is_file() for i in images))

print(f"validate: {failures} failure(s)")
sys.exit(1 if failures else 0)
