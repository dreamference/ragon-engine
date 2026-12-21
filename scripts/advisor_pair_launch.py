"""Launch one advisor stage using the product's [features] advisor_windows_pair setting."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib


def stage_args(config: Path, cuts: str, args: list[str]) -> list[str]:
    """Resolve the opt-in before passing any stage topology to the native engine."""
    if "--stage-cuts" in args:
        raise ValueError("specify cuts with the launcher's --cuts")
    try:
        with config.open("rb") as stream:
            settings = json.load(stream) if config.suffix == ".json" else tomllib.load(stream)
            features = settings.get("features", {})
    except FileNotFoundError:
        features = {}
    if not isinstance(features, dict):
        raise ValueError("[features] must be a table")
    if features.get("advisor_windows_pair") is not True:
        if cuts:
            raise ValueError("stage cuts require [features] advisor_windows_pair = true")
        return args
    if not cuts:
        raise ValueError("supply --cuts with the first layer of each stage after stage zero")
    return [*args, "--stage-cuts", cuts]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Pass the native --stage and --layers range on each host. A middle stage listens with "
               "--listen and --link-peers for its predecessor, and dials --peer with --next-link-peers.",
    )
    parser.add_argument("--config", type=Path, help="override the product settings file")
    parser.add_argument("--cuts", default="", help="ordered cut indices, e.g. 24 or 12,24,36")
    parser.add_argument("--engine", default="ragon-glm53-pair")
    options, native = parser.parse_known_args()
    config = options.config or os.environ.get("DREAMFERENCE_CONFIG_PATH")
    if not config:
        candidates = [Path("dreamference.toml"), Path("dreamference.json"), Path.home() / ".config/dreamference/config.toml"]
        config = next((path for path in candidates if path.is_file()), candidates[-1])
    args = stage_args(Path(config), options.cuts, native)
    env = os.environ.copy()
    env.pop("RAGON_ADVISOR_WINDOWS_PAIR", None)
    if "--stage-cuts" in args:
        env["RAGON_ADVISOR_WINDOWS_PAIR"] = "1"
    command = [options.engine, *args]
    if os.name == "nt":
        return subprocess.call(command, env=env)
    os.execvpe(options.engine, command, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
