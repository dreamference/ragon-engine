#!/usr/bin/env python3
"""The layer check (CONTRIBUTING.md, rule 3): every production source sits in one layer, and its quoted includes
reach only its own layer, the layer directly below it, or the platform headers.

    frontend   HTTP API, chat template, tokenizer, grammars, the command-line tools
    engine     requests, scheduling, memory and cache (the scheduler's policies included)
    model      the model, the drafter, the vision tower, adapters, checkpoint reading
    operators  the host-callable operators and the translation units that implement them
    kernels    device code the operators include
    platform   the backend's runtime and type headers, usable from every layer

An include that crosses the order (upward, or past the layer below) is an error unless it is on the exception list,
tools/layer_exceptions.txt. That list only shrinks, so the check also fails when:
- an entry is stale: its source is gone, no longer includes the header, or the include no longer crosses a layer;
- the list has an entry that the base's copy (--base REF, default origin/main) does not have. Without a base copy
  (the list is new, or the ref is missing) the growth check is skipped and says so.

    tools/check_layers.py [--root DIR] [--base REF | --base-list FILE]

Exit 0 when clean, 1 with one line per error. ctest runs it as the test `layers`; CI runs it with the pull
request's base.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ORDER = ("frontend", "engine", "model", "operators", "kernels")
PLATFORM = "platform"
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".m", ".mm", ".metal"}
PRODUCTION_ROOTS = ("src", "tools")
EXCEPTIONS = "tools/layer_exceptions.txt"

# Layer members: a file path, or a directory ending in "/". The longest member that holds a path wins, so a file
# named here overrides its directory. A source that no member holds is an error: a new file gets a line here.
LAYERS: dict[str, tuple[str, ...]] = {
    "frontend": (
        "src/serve/",
        "src/tokenizer/",
        "src/grammar/",
        "tools/",
    ),
    "engine": (
        "src/core/engine.hpp", "src/core/engine.cpp", "src/core/engine_fanout.cpp", "src/core/engine_lora.cpp",
        "src/core/own_memory.cpp", "src/core/speculate.cpp", "src/core/walk.hpp",
        "src/core/constraint.hpp", "src/core/draft_guard.hpp", "src/core/session_slots.hpp",
        "src/core/prefill_stop.hpp", "src/core/spec_stats.hpp",
        "src/core/meminfo.hpp",  # Host memory input to both node and advisor admission.
        "src/core/mac_memory.hpp",  # The same for a Mac.
        "src/core/kv_pool.hpp", "src/core/kv_pool.cpp", "src/core/prefix_kv.hpp", "src/core/prefix_kv.cpp",
        # The scheduler's policies live beside the server but decide scheduling and memory.
        "src/serve/admission.hpp", "src/serve/floor.hpp", "src/serve/kv_policy.hpp", "src/serve/pairing.hpp",
        "src/serve/step_trace.hpp", "src/serve/host_memory.hpp",
        # What a Mac plans for pictures, and the rows its text model takes for one.
        "src/backend/metal/pictures.hpp",
        # Where a joint prefill chunk ends and where a request starts (a resumed session or a fresh one).
        "src/core/joint_cut.hpp", "src/core/session_start.hpp", "src/core/checkpoint_plan.hpp",
        # The advisor engine's stage link and its stand-in stage (docs/stage-link.md).
        "src/link/",
        # The advisor pair: the greedy loop and the stage server over the link, and the model behind each stage.
        "src/advisor/",
    ),
    "model": (
        "src/core/model.hpp", "src/core/model_config.hpp", "src/core/model.cu",
        "src/core/drafter.hpp", "src/core/drafter.cpp",
        "src/core/glm53_config.hpp", "src/core/glm53_config.cpp", "src/core/glm53_weights.hpp", "src/core/glm53_weights.cpp",
        "src/core/glm53_model.hpp", "src/core/glm53_model.cu",
        "src/core/vision.hpp", "src/core/vision.cu", "src/core/vision_config.hpp", "src/core/vision_positions.hpp",
        "src/core/lora.hpp", "src/core/lora.cpp",
        "src/core/safetensors.hpp", "src/core/safetensors.cpp", "src/core/load_profile.hpp",
        "src/backend/metal/model.hpp", "src/backend/metal/model.mm", "src/backend/metal/projection.hpp",
        "src/backend/metal/vision_weights.hpp", "src/backend/metal/vision_weights.cpp",
        "src/backend/metal/vision.hpp", "src/backend/metal/vision.mm",
        # One stage of the Mac advisor chain: its checkpoint ranges and the buffers over them.
        "src/backend/metal/stage_ranges.hpp", "src/backend/metal/stage_ranges.cpp",
        "src/backend/metal/stage_buffers.hpp", "src/backend/metal/stage_buffers.mm",
        # Its layers over those buffers: the DeltaNet block, the experts, sparse attention, the n-gram table's injection and
        # the rows it looks up, and a range of whole layers.
        "src/backend/metal/flash_next.hpp", "src/backend/metal/flash_next.mm", "src/backend/metal/ngram_rows.hpp",
        "src/backend/metal/flash_next_encode.hpp", "src/backend/metal/flash_next_moe.hpp",
        "src/backend/metal/flash_next_moe.mm", "src/backend/metal/flash_next_sparse.hpp",
        "src/backend/metal/flash_next_sparse.mm", "src/backend/metal/flash_next_table.hpp",
        "src/backend/metal/flash_next_table.mm", "src/backend/metal/flash_next_stage.hpp",
        "src/backend/metal/flash_next_stage.mm",
        # Drafting on the host: the draft tree's shape, the context lookup, the acceptance rule that checks a draft
        # against the model's rows, and the Metal arguments built from them. The engine calls them; both backends' models use them.
        "src/core/tree.hpp", "src/core/tree.cpp", "src/core/lookup.hpp", "src/core/lookup.cpp", "src/core/accept.hpp",
        "src/core/accept.cpp", "src/core/penalty_rows.hpp", "src/backend/metal/args.hpp",
    ),
    "operators": (
        # The launch API and the translation units behind it; host sampling of a row of logits.
        "src/core/kernels.cuh", "src/core/kernels.cu", "src/core/launch.cuh", "src/core/lora_kernels.cuh",
        "src/core/lora_kernels.cu", "src/core/stream_gemm.cu", "src/core/prefill_gemm.cu", "src/core/gemm_bf16.cu",
        "src/core/prefill_gdn.cu", "src/core/topk.cu", "src/core/sparse_head.cu", "src/core/draft_kernels.cu",
        "src/core/sampling.hpp", "src/core/sampling.cpp",
        # The HIP build's translation units, each beside its CUDA twin.
        "src/core/stream_gemm_hip.cu", "src/core/prefill_gemm_hip.cu", "src/core/gemm_bf16_hip.cu",
        "src/core/prefill_gdn_hip.cu", "src/core/launch_log_hip.cu",
        "src/backend/metal/device.hpp", "src/backend/metal/device.mm",
        # GLM-5.3-Flash layer kernels, one header and translation unit per layer kind.
        "src/core/glm53/",
    ),
    "kernels": (
        "src/core/attention_body.cuh", "src/core/attention_body_hip.cuh", "src/core/elem.cuh",
        "src/backend/metal/kernels.metal", "src/backend/metal/vision.metal",
    ),
    PLATFORM: (
        "src/backend/",
        # A prompt's pictures and the rotary positions of its rows: types and arithmetic, one rule from the server to the kernels.
        "src/core/prompt_image.hpp", "src/core/picture_rope.hpp",
    ),
}
ALLOWED = {layer: {layer, PLATFORM} | ({ORDER[i + 1]} if i + 1 < len(ORDER) else set())
           for i, layer in enumerate(ORDER)}
ALLOWED[PLATFORM] = {PLATFORM}

INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*"([^"]+)"', re.MULTILINE)


def layer_of(path: str) -> str | None:
    best = (0, None)
    for layer, members in LAYERS.items():
        for m in members:
            if (path == m or (m.endswith("/") and path.startswith(m))) and len(m) > best[0]:
                best = (len(m), layer)
    return best[1]


def sources(root: Path) -> list[str]:
    out = []
    for top in PRODUCTION_ROOTS:
        for p in sorted((root / top).rglob("*")):
            if p.is_file() and p.suffix in SOURCE_SUFFIXES:
                out.append(p.relative_to(root).as_posix())
    return out


def includes(root: Path, src: str) -> list[str]:
    """The repository paths a source's quoted includes resolve to: beside the source first, then under src/.
    An include that resolves to no file in the repository (a system or generated header) is not checked."""
    text = (root / src).read_text(errors="replace")
    out = []
    for name in INCLUDE.findall(text):
        for cand in ((root / src).parent / name, root / "src" / name):
            if cand.is_file():
                out.append(cand.resolve().relative_to(root.resolve()).as_posix())
                break
    return out


def crosses(src: str, dep: str) -> bool:
    a, b = layer_of(src), layer_of(dep)
    return b is not None and a is not None and b not in ALLOWED[a]


def parse_exceptions(text: str) -> set[tuple[str, str]]:
    out = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            src, dep = line.split()
            out.add((src, dep))
    return out


def base_list(root: Path, ref: str | None, path: str | None) -> tuple[set[tuple[str, str]] | None, str]:
    if path:
        return parse_exceptions(Path(path).read_text()), path
    if not ref:
        return None, "no base given"
    try:
        text = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{EXCEPTIONS}"], capture_output=True,
                              text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, f"{ref} has no {EXCEPTIONS}"
    return parse_exceptions(text), ref


def check(root: Path, base: set[tuple[str, str]] | None) -> list[str]:
    errors = []
    listed = parse_exceptions((root / EXCEPTIONS).read_text()) if (root / EXCEPTIONS).is_file() else set()
    for src in sources(root):
        layer = layer_of(src)
        if layer is None:
            errors.append(f"{src}: in no layer (add it to LAYERS in tools/check_layers.py)")
            continue
        for dep in includes(root, src):
            if crosses(src, dep) and (src, dep) not in listed:
                errors.append(f"{src}: {layer} includes {dep} ({layer_of(dep)})")
    for src, dep in sorted(listed):
        if not (root / src).is_file() or dep not in includes(root, src) or not crosses(src, dep):
            errors.append(f"{EXCEPTIONS}: stale entry '{src} {dep}': the crossing is gone, remove the line")
    if base is not None:
        for src, dep in sorted(listed - base):
            errors.append(f"{EXCEPTIONS}: new entry '{src} {dep}': the list only shrinks, fix the include instead")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--base", default="origin/main", help="git ref whose exception list is the ceiling")
    ap.add_argument("--base-list", help="a file to use as the base's exception list instead of a git ref")
    a = ap.parse_args(argv)
    root = Path(a.root)
    base, where = base_list(root, a.base, a.base_list)
    errors = check(root, base)
    for e in errors:
        print(e)
    n = len(parse_exceptions((root / EXCEPTIONS).read_text())) if (root / EXCEPTIONS).is_file() else 0
    growth = f"against {where}" if base is not None else f"not checked ({where})"
    print(f"layers: {len(sources(root))} sources, {n} listed exceptions, growth {growth}: "
          f"{'FAIL' if errors else 'ok'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
