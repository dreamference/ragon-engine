"""Copies ragon-serve's Responses route out of src/serve/main.cpp for a test without a GPU (request_span_tests.cpp).

route_text.py SRC OUT writes OUT/route_parts.hpp (the types and functions the route uses beside it) and
OUT/generate_responses.hpp (the member function itself), as they stand in SRC. main.cpp compiles only with the engine
and its device; its text compiles anywhere. A block that is not there exactly once stops the build.
"""

import sys
from pathlib import Path

PARTS = [("serve/image_input.hpp", "struct ImageError :"), ("serve/main.cpp", "struct JobSink {"),
         ("serve/main.cpp", "void keepalive_tick("), ("serve/main.cpp", "void arm_keepalive("),
         ("serve/main.cpp", "void stop_keepalive(")]
ROUTE = [("serve/main.cpp", "  void generate_responses() {")]


def block(path, start):
    """The definition whose first line starts with `start`: up to the closing brace in the column it starts in."""
    lines = path.read_text(encoding="utf-8").splitlines()
    first = [i for i, line in enumerate(lines) if line.startswith(start)]
    if len(first) != 1:
        sys.exit(f"route_text.py: {path} has {len(first)} lines that start with {start!r}, not one")
    indent = start[:len(start) - len(start.lstrip())]
    last = next(i for i in range(first[0], len(lines)) if lines[i] in (indent + "}", indent + "};"))
    return "\n".join([f'#line {first[0] + 1} "{path.as_posix()}"', *lines[first[0]:last + 1], ""])


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, blocks in (("route_parts.hpp", PARTS), ("generate_responses.hpp", ROUTE)):
        (out / name).write_text("\n".join(block(src / file, start) for file, start in blocks), encoding="utf-8")


main()
