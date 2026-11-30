#!/usr/bin/env python3
"""tools/check_layers.py on small trees: it passes a clean tree and fails each kind of violation.

    python3 tests/check_layers_test.py       (ctest: layers_selftest; no build, no model)
"""
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_layers  # noqa: E402

failures = 0


def tree(files: dict[str, str], exceptions: str = "") -> Path:
    root = Path(tempfile.mkdtemp(prefix="layers-"))
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "tools").mkdir(exist_ok=True)
    (root / check_layers.EXCEPTIONS).write_text(exceptions)
    return root


def expect(name: str, root: Path, want: list[str], base: str | None = None) -> None:
    """want: substrings, one per expected error line, in order; [] means clean."""
    global failures
    base_file = None
    if base is not None:
        base_file = root / "base.txt"
        base_file.write_text(base)
    out = io.StringIO()
    with redirect_stdout(out):
        code = check_layers.main(["--root", str(root), "--base", ""] +
                                 (["--base-list", str(base_file)] if base_file else []))
    lines = out.getvalue().splitlines()[:-1]
    ok = code == (1 if want else 0) and len(lines) == len(want) and all(w in l for w, l in zip(want, lines))
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": exit {code}, got {lines}"))


CLEAN = {
    "src/serve/api.cpp": '#include "core/engine.hpp"\n#include "tokenizer/tokenizer.hpp"\n',
    "src/tokenizer/tokenizer.hpp": "",
    "src/core/engine.hpp": '#include "model.hpp"\n#include <vector>\n#include "generated.h"\n',
    "src/core/model.hpp": '#include "kernels.cuh"\n#include "backend/backend.hpp"\n',
    "src/core/kernels.cuh": '#include "elem.cuh"\n',
    "src/core/elem.cuh": "",
    "src/backend/backend.hpp": "",
}

expect("clean tree", tree(CLEAN), [])
expect("upward include", tree({**CLEAN, "src/core/model.hpp": '#include "engine.hpp"\n'}),
       ["src/core/model.hpp: model includes src/core/engine.hpp (engine)"])
expect("skips a layer", tree({**CLEAN, "src/serve/api.cpp": '#include "core/model.hpp"\n'}),
       ["src/serve/api.cpp: frontend includes src/core/model.hpp (model)"])
expect("platform reaches up", tree({**CLEAN, "src/backend/backend.hpp": '#include "core/elem.cuh"\n'}),
       ["src/backend/backend.hpp: platform includes src/core/elem.cuh (kernels)"])
expect("file in no layer", tree({**CLEAN, "src/core/new_thing.cpp": ""}), ["src/core/new_thing.cpp: in no layer"])
listed = "src/serve/api.cpp src/core/model.hpp  # reason\n"
expect("listed crossing passes", tree({**CLEAN, "src/serve/api.cpp": '#include "core/model.hpp"\n'}, listed), [])
expect("stale entry fails", tree(CLEAN, listed), ["stale entry 'src/serve/api.cpp src/core/model.hpp'"])
expect("list grows against its base",
       tree({**CLEAN, "src/serve/api.cpp": '#include "core/model.hpp"\n'}, listed), ["new entry"], base="")
expect("list as long as its base passes",
       tree({**CLEAN, "src/serve/api.cpp": '#include "core/model.hpp"\n'}, listed), [], base=listed)
expect("this repository", Path(__file__).resolve().parents[1], [])

print(f"check_layers: {failures} failure(s)")
sys.exit(1 if failures else 0)
