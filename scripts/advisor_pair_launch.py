"""Launch one advisor stage under the product's [features] advisor switches.

advisor_windows_pair opens the two-stage split (one cut), advisor_mac_chain a chain of three or more stages.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib


PAIR = "advisor_windows_pair"
CHAIN = "advisor_mac_chain"
ENV = {PAIR: "RAGON_ADVISOR_WINDOWS_PAIR", CHAIN: "RAGON_ADVISOR_MAC_CHAIN"}


def enabled(config: Path, switch: str) -> bool:
    try:
        with config.open("rb") as stream:
            settings = json.load(stream) if config.suffix == ".json" else tomllib.load(stream)
            features = settings.get("features", {})
    except FileNotFoundError:
        features = {}
    if not isinstance(features, dict):
        raise ValueError("[features] must be a table")
    return features.get(switch) is True


def switch_for(cuts: str) -> str:
    return CHAIN if "," in cuts else PAIR


def stage_args(config: Path, cuts: str, args: list[str]) -> list[str]:
    """Resolve the opt-in before passing any stage topology to the native engine."""
    if "--stage-cuts" in args:
        raise ValueError("specify cuts with the launcher's --cuts")
    if not cuts:
        if enabled(config, PAIR):
            raise ValueError("supply --cuts with the first layer of each stage after stage zero")
        return args
    switch = switch_for(cuts)
    if not enabled(config, switch):
        raise ValueError(f"stage cuts {cuts} require [features] {switch} = true")
    return [*args, "--stage-cuts", cuts]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Pass the native --stage and --layers range on each host. A middle stage listens with "
               "--listen and --link-peers for its predecessor, and dials --peer with --next-link-peers. "
               "The last stage only listens: its replies return through its predecessor.",
    )
    parser.add_argument("--config", type=Path, help="override the product settings file")
    parser.add_argument("--cuts", default="", help="ordered cut indices, e.g. 24 or 16,32")
    parser.add_argument("--print-enabled", action="store_true",
                        help="report the local pair switch for the two-box Spark launcher")
    parser.add_argument("--engine", default="ragon-glm53-pair")
    options, native = parser.parse_known_args()
    config = options.config or os.environ.get("DREAMFERENCE_CONFIG_PATH")
    if not config:
        candidates = [Path("dreamference.toml"), Path("dreamference.json"), Path.home() / ".config/dreamference/config.toml"]
        config = next((path for path in candidates if path.is_file()), candidates[-1])
    if options.print_enabled:
        print("on" if enabled(Path(config), PAIR) else "off")
        return 0
    args = stage_args(Path(config), options.cuts, native)
    env = os.environ.copy()
    for name in ENV.values():
        env.pop(name, None)
    if options.cuts:
        env[ENV[switch_for(options.cuts)]] = "1"
    command = [options.engine, *args]
    if os.name == "nt":
        return subprocess.call(command, env=env)
    os.execvpe(options.engine, command, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
