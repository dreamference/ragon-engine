"""Launch one advisor stage using the product's [features] advisor_windows_pair setting."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path


def shared_runtime_enabled(config: Path) -> bool:
    try:
        with config.open("rb") as stream:
            settings = (
                json.load(stream) if config.suffix == ".json" else tomllib.load(stream)
            )
            features = settings.get("features", {})
    except FileNotFoundError:
        features = {}
    if not isinstance(features, dict):
        raise TypeError("[features] must be a table")
    return features.get("advisor_windows_pair") is True


def stage_args(config: Path, cuts: str, args: list[str]) -> list[str]:
    """Resolve the opt-in before passing any stage topology to the native engine."""
    if "--stage-cuts" in args:
        raise ValueError("specify cuts with the launcher's --cuts")
    if not shared_runtime_enabled(config):
        if cuts:
            raise ValueError(
                "stage cuts require [features] advisor_windows_pair = true"
            )
        return args
    if not cuts:
        raise ValueError(
            "supply --cuts with the first layer of each stage after stage zero"
        )
    return [*args, "--stage-cuts", cuts]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Pass the native --stage and --layers range on each host. A middle stage listens with "
        "--listen and --link-peers for its predecessor, and dials --peer with --next-link-peers.",
    )
    parser.add_argument(
        "--config", type=Path, help="override the product settings file"
    )
    parser.add_argument(
        "--cuts", default="", help="ordered cut indices, e.g. 24 or 12,24,36"
    )
    parser.add_argument(
        "--print-enabled",
        action="store_true",
        help="report the local switch for remote stage launchers",
    )
    parser.add_argument(
        "--packed-check",
        choices=("inventory", "load", "projection", "prefill", "decode"),
        help="run a packed Windows stage check",
    )
    parser.add_argument("--engine", help="override the selected engine executable")
    options, native = parser.parse_known_args()
    config = options.config or os.environ.get("DREAMFERENCE_CONFIG_PATH")
    if not config:
        candidates = [
            Path("dreamference.toml"),
            Path("dreamference.json"),
            Path.home() / ".config/dreamference/config.toml",
        ]
        config = next((path for path in candidates if path.is_file()), candidates[-1])
    if options.print_enabled:
        print("on" if shared_runtime_enabled(Path(config)) else "off")
        return 0
    args = stage_args(Path(config), options.cuts, native)
    env = os.environ.copy()
    env.pop("RAGON_ADVISOR_WINDOWS_PAIR", None)
    if "--stage-cuts" in args:
        env["RAGON_ADVISOR_WINDOWS_PAIR"] = "1"
    if options.packed_check and (options.cuts != "24" or "--stage-cuts" not in args):
        raise ValueError("the packed stage requires the enabled feature and --cuts 24")
    if options.packed_check:
        args.extend(["--mode", options.packed_check])
    engine = options.engine or (
        "ragon-advisor-packed" if options.packed_check else "ragon-glm53-pair"
    )
    command = [engine, *args]
    if os.name == "nt":
        return subprocess.call(command, env=env)
    os.execvpe(engine, command, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, TypeError, ValueError) as error:
        sys.exit(str(error))
