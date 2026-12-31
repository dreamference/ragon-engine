"""Copies parts of ragon-serve's handler out of src/serve/main.cpp for tests without a GPU (request_span_tests.cpp,
image_wait_tests.cpp, pick_room_tests.cpp).

route_text.py SRC OUT writes into OUT, as they stand in SRC: generate_responses.hpp, the Responses route (member
functions); handler_parts.hpp, the types and functions it uses beside it; route_parts.hpp, the same with the one type of
image_input.hpp it needs, for a build without that file's libraries; image_wait.hpp, the member functions with which a
request waits for room for its pictures, is answered and ends; pick.hpp, the member functions that choose the next job
and make room for it in the page pool. main.cpp compiles only with the engine and its device; its
text compiles anywhere. With --glm53-picks STAGE OUT, copy the CUDA stage's check and picks definitions for its host test,
and with --outage-wait PAIR OUT the definition of OutageWait::gave_up for its own.
A block that is not there exactly once stops the build.
"""

import sys
from pathlib import Path

PARTS = [("serve/main.cpp", "struct JobSink {")]
FILES = {
    "spec_sampling.hpp": [("core/speculate.cpp", "bool Engine::can_speculate(")],
    "spec_plan.hpp": [("core/speculate.cpp", start) for start in ("struct Engine::StepPlan {", "void Engine::plan_walk(",
                                                                  "void Engine::plan_fixed(", "void Engine::plan_accept(",
                                                                  "void Engine::plan_accept_penalized(",
                                                                  "std::vector<int> Engine::output_with(")],
    "spec_ride.hpp": [("core/speculate.cpp", "      if (sp.ride) {")],
    "handler_parts.hpp": PARTS,
    "route_parts.hpp": [("serve/image_input.hpp", "struct ImageError :"), *PARTS],
    "generate_responses.hpp": [("serve/main.cpp", "  std::string take_body() {"),
                               ("serve/main.cpp", "  void generate_responses() {")],
    "image_wait.hpp": [("serve/main.cpp", start) for start in ("  void answer() noexcept {", "  void finish(bool delivered) {",
                                                               "  bool has_images(const Job& job) const {",
                                                               "  bool attach_images(Job& job) {")],
    "pick.hpp": [("serve/main.cpp", start) for start in ("  bool pick(Job& out) {", "  KvPoolView kv_view(", "  bool kv_make_room(",
                                                         "  int run_reserve() const {", "  bool kv_admission_room(",
                                                         "  bool kv_admit_room(", "  bool kv_fork_room(")],
}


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
    if len(sys.argv) == 4 and sys.argv[1] == "--glm53-picks":
        stage, out = map(Path, sys.argv[2:])
        out.write_text(block(stage, "void check(") + block(stage, "std::vector<Pick> Glm53StageModel::picks("),
                       encoding="utf-8")
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--outage-wait":
        pair, out = map(Path, sys.argv[2:])
        out.write_text(block(pair, "bool OutageWait::gave_up("), encoding="utf-8")
        return
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or [name for name in FILES if not name.startswith("spec_")]
    for name in names:
        blocks = FILES[name]
        (out / name).write_text("\n".join(block(src / file, start) for file, start in blocks), encoding="utf-8")


main()
