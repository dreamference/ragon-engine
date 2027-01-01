"""docs/V0.md's apt line installs every library that the build looks for on the development machine. Needs no compiler."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# What CMake looks for, and the Ubuntu package that has it. A new name needs its line here.
PACKAGE = {"ICU": "libicu-dev", "JPEG": "libjpeg-dev", "OpenSSL": "libssl-dev", "PCRE2": "libpcre2-dev",
           "PNG": "libpng-dev", "PkgConfig": "pkg-config", "WebP": "libwebp-dev", "icu-uc": "libicu-dev",
           "libjpeg": "libjpeg-dev", "libpcre2-8": "libpcre2-dev", "libpng": "libpng-dev", "libwebp": "libwebp-dev",
           "nlohmann_json": "nlohmann-json3-dev"}
# Part of Ubuntu or of the C library, of NVIDIA's or AMD's toolkit, or built by the recipe's own step.
ELSEWHERE = {"CUDAToolkit", "Python3", "Threads", "hip", "proxygen"}


def looked_for():
    text = "\n".join(re.sub(r"#.*", "", path.read_text(encoding="utf-8"))
                     for path in [ROOT / "CMakeLists.txt", *sorted((ROOT / "cmake").glob("*.cmake"))])
    names = set(re.findall(r"\bfind_package\(\s*(\w+)", text))
    for words in re.findall(r"\bpkg_check_modules\(\s*\w+([^)]*)\)", text):
        names |= {w for w in words.split() if re.fullmatch(r"[a-z][\w.+-]*", w)}
    return names


@pytest.mark.xfail(strict=True, reason="bug #3836: the apt line leaves out the image libraries")
def test_the_recipe_installs_what_the_build_looks_for():
    line, = re.findall(r"^sudo apt install (.+)$", (ROOT / "docs/V0.md").read_text(encoding="utf-8"), re.M)
    names = looked_for()
    assert {"ICU", "libjpeg", "libpng", "libwebp"} <= names
    assert names <= PACKAGE.keys() | ELSEWHERE, "no package is known for these"
    assert {PACKAGE[name] for name in names - ELSEWHERE} <= set(line.split())
