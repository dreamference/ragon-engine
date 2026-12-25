"""Launch one advisor stage under the product's [features] advisor switches.

advisor_windows_pair opens every split. advisor_mac_chain opens the Mac chain preview, three or more stages: with it on,
more than one cut runs as that chain, whose ends take no direct link to each other.
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

PAIR = "advisor_windows_pair"
CHAIN = "advisor_mac_chain"
ENV = {PAIR: "RAGON_ADVISOR_WINDOWS_PAIR", CHAIN: "RAGON_ADVISOR_MAC_CHAIN"}


def enabled(config: Path, switch: str) -> bool:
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
    return features.get(switch) is True


def switch_for(config: Path, cuts: str) -> str:
    """The one switch a launch runs under: the Mac chain's only when that is on and there is more than one cut."""
    if "," in cuts and enabled(config, CHAIN):
        return CHAIN
    if enabled(config, PAIR):
        return PAIR
    raise ValueError(
        f"stage cuts require [features] {PAIR} = true (or {CHAIN} = true for more than two stages)"
    )


def stage_launch(
    config: Path, cuts: str, args: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Resolve the opt-in before passing any stage topology to the native engine: its arguments and its switch."""
    if "--stage-cuts" in args:
        raise ValueError("specify cuts with the launcher's --cuts")
    if not cuts:
        if enabled(config, PAIR):
            raise ValueError(
                "supply --cuts with the first layer of each stage after stage zero"
            )
        return args, {}
    return [*args, "--stage-cuts", cuts], {ENV[switch_for(config, cuts)]: "1"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Pass the native --stage and --layers range on each host. A middle stage listens with "
        "--listen and --link-peers for its predecessor, and dials --peer with --next-link-peers. "
        "Replies return through the predecessor, so the last stage needs no --peer.",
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
        help="report the local pair switch for the two-box Spark launcher",
    )
    parser.add_argument(
        "--packed-check",
        choices=("inventory", "load", "half", "serve", "drive"),
        help="run a packed Windows stage or one of its checks",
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
        print("on" if enabled(Path(config), PAIR) else "off")
        return 0
    args, switch = stage_launch(Path(config), options.cuts, native)
    env = os.environ.copy()
    for name in ENV.values():
        env.pop(name, None)
    env.update(switch)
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
