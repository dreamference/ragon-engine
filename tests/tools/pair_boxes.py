"""Two stand-in boxes for the advisor pair's night, and what can happen to them.

  pair_boxes.py reach ROOT COMMAND...    the connection to a box: it ends when the box is cut off or down, its commands do not
  pair_boxes.py admin ROOT WORDS...      a small `ragon-admin advisor`: the files, the service and its program, without a model
  pair_boxes.py probe WORDS...           the link probe's two sides, with readings that the test gives
  pair_boxes.py night FOLDER WHAT        the controlling host, as a process that can be killed

test_advisor_pair_recovery.py runs nights on these. advisor_pair_standin.py has the product's own programs on its boxes and uses
the connection and the restart from here.
"""

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "scripts")]
import advisor_pair_box as pair_box  # noqa: E402

OFF = "Enable [features] advisor_windows_pair for Windows Advisor Preview."
WITHOUT = "Sessions can continue without advice."
SETTINGS = b"[server]\r\nport = 1\r\n"
FAST = {"beat_s": 0.5, "lease_s": 6, "tick_s": 1, "return_s": 40, "pause_s": 0.1, "load_s": 20}
# For the nights that a test cuts: the cut itself ends the guard's lease (`lapse`), so no clock here runs out before it, also on
# a host with far more work than it can do.
PATIENT = {"lease_s": 240, "tick_s": 10, "load_s": 240}


def reach(root, argv):
    """As a remote shell does it: the command outlives its connection."""
    root = Path(root)

    def cut():
        return (root / "cut").exists() or (root / "down").exists()

    if cut():
        return 255
    given = sys.stdin.buffer.read()
    if (root / "slow").exists():  # as on a host with more work than it can do: seconds before each command
        time.sleep(float((root / "slow").read_text()))
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True, env={**os.environ, "PAIR_BOX": str(root)})

    def carry():
        while data := os.read(child.stdout.fileno(), 1 << 16):
            os.write(1, data)

    passing = threading.Thread(target=carry, daemon=True)
    with contextlib.suppress(BrokenPipeError), child.stdin:
        child.stdin.write(given)
    passing.start()
    while passing.is_alive():
        if cut():
            os._exit(255)
        passing.join(0.05)
    return child.wait()


def of_box(root):
    """Every process of a box: its folder is in the command, the program or the environment."""
    found, mark = [], str(root).encode() + b"/"
    for entry in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            env = (entry / "environ").read_bytes()
            if int(entry.name) != os.getpid() and (mark in (entry / "cmdline").read_bytes() + b"/" or f"PAIR_BOX={root}".encode() in env.split(b"\0")):
                found.append(int(entry.name))
    return found


def end_all(root):
    while found := of_box(root):
        for pid in found:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)


def lapse(root):
    """As if the controlling host had been silent for the guard's whole lease: a test does not wait for it."""
    work = Path(root) / "work"
    with pair_box.alone(work):
        pair_box.save(work / "hold.json", {**pair_box.hold_of(work), "lease_s": 0})


def restart(root, down_s=1.0, lapsed=False):
    """The box loses its power, and its scheduler runs again when it is back. `lapsed`: after longer than the guard's lease."""
    root = Path(root)
    (root / "down").touch()
    end_all(root)
    time.sleep(down_s)
    if lapsed:
        lapse(root)
    scheduler(root)
    (root / "down").unlink()


CUTS = ("the controlling host is killed", "a connection is lost", "a box restarts", "the time is up")


def cut_off(folder, how, host, box, lapsed=False):
    """What ends a night in its middle: `host` is its process, `box` the one that it happens to. `lapsed`: and it lasts longer than
    the guard's lease.
    """
    folder = Path(folder)
    if how == CUTS[0]:
        os.killpg(host.pid, signal.SIGKILL)
        for name in ("front", "back") if lapsed else ():
            lapse(folder / name)
    elif how == CUTS[1]:
        (folder / box / "cut").touch()
        if lapsed:
            lapse(folder / box)
    elif how == CUTS[2]:
        restart(folder / box, lapsed=lapsed)
    else:
        for name in ("front", "back"):
            work = folder / name / "work"
            with pair_box.alone(work):
                pair_box.save(work / "hold.json", {**pair_box.hold_of(work), "ends": time.time() - 1})


def home(folder):
    """Whether both boxes say that they are back. A controlling host that is still there has deleted the folder by then."""
    works = [Path(folder) / name / "work" for name in ("front", "back")]
    return all(not (work / "armed").exists() and (not work.exists() or pair_box.hold_of(work)["state"] == "returned") for work in works)


def until(holds, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with contextlib.suppress(OSError, ValueError, TypeError):
            if holds():
                return True
        time.sleep(0.05)
    return False


def born(pid):
    """What Linux itself says of a process: its id, this start of the box, and when in it the process was made. None when it has ended."""
    try:
        fields = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else [pid, Path("/proc/sys/kernel/random/boot_id").read_text().strip(), int(fields[19])]


def scheduler(root):
    work = Path(root) / "work"
    if (work / "armed").exists():
        subprocess.Popen([sys.executable, work / "box.py", "ticks", work], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, "PAIR_BOX": str(root)})  # fmt: skip


def admin(root, words):
    """What the kit needs of the product. ROOT/fault holds what goes wrong."""
    root, service = Path(root), Path(root) / "service.json"  # what the service manager knows: whose the service is, and its process
    fault = (root / "fault").read_text() if (root / "fault").exists() else ""
    system = json.loads((root / "system.json").read_text())
    with (root / "asked.log").open("a") as log:
        log.write(" ".join(words) + "\n")

    def end_program():
        known = json.loads(service.read_text())
        if known["process"] and born(known["process"][0]) == known["process"]:
            os.kill(known["process"][0], signal.SIGKILL)
        service.write_text(json.dumps({**known, "process": None}))
        system["programs"] = 0

    def said(text, code):
        (root / "system.json").write_text(json.dumps(system))
        print(text)
        return code

    def hangs(where):
        """Once: what is asked for again later goes on."""
        if fault == where:
            (root / "fault").write_text("")
            (root / "hangs").touch()
            time.sleep(600)

    if words[0] == "setup":
        if "advisor_windows_pair = true" not in (root / "config.toml").read_text():
            return said(OFF, 1)
        (root / "machine/pair").mkdir(parents=True, exist_ok=True)
        (root / "machine/pair/offer.json").write_text("{}")
        hangs("in setup")
        if not (root.parent / words[4] / "machine/pair/offer.json").exists():
            return said(f"The other box offers no key yet. {WITHOUT}", 1)
        (root / "machine/link").mkdir(exist_ok=True)
        build = hashlib.sha256((root / "engine").read_bytes()).hexdigest()
        (root / "machine/link/stage.json").write_text(json.dumps({"engine": str(root / "engine"), "build": build, "manifest": (root / "pin").read_text(), "split": "24"}))
        (root / "state").mkdir(exist_ok=True)
        name = json.loads(service.read_text())["setup"] if service.exists() else uuid.uuid4().hex
        (root / "state/state.json").write_text(json.dumps({"installed": True, "half": int(words[2]), "url": "http://127.0.0.1:1", "setup_id": name}))
        system.update(service=1, rules=["Ragon-Advisor-Link"], programs=1)
        made = subprocess.Popen([str(root / "engine"), "600"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        service.write_text(json.dumps({"setup": name, "process": born(made.pid)}))
        return said("Advisor is set up", 0)
    if words[0] == "start":
        hangs("in start")
        return said("started", 0)
    if words[0] == "stop":
        if fault == "a stop that fails":
            return said("the service did not stop", 1)
        if not system["service"]:
            return said("Set up the Windows Advisor stage first.", 1)
        end_program()
        return said("stopped", 0)
    if words[0] == "remove":
        hangs("in remove")
        if fault == "a removal that fails" or (fault == "a removal that fails twice" and (root / "asked.log").read_text().count("remove") < 3):
            return said("the service could not be removed", 1)
        if service.exists():
            end_program()
            service.unlink()
        shutil.rmtree(root / "machine", ignore_errors=True)
        (root / "state/state.json").write_text("{}") if (root / "state").exists() else None
        system.update(service=0, rules=[], programs=0)
        return said("Advisor removed", 0)
    half = json.loads((root / "state/state.json").read_text()).get("half") if (root / "state/state.json").exists() else None
    if half is None:
        return said("Advisor: not set up", 3)
    return said(f"Stage {half} on this box: ready, and connected to the other half.", 0)


def probe(words):
    if words[0] == "serve":
        print("serving", flush=True)
        time.sleep(600)
    ms = {"p50_ms": 0.4, "p99_ms": 0.9}
    print(json.dumps({"verdict": "good", "reason": "", "lost": None, "goodput_MBps": 280.0, "step_1row": {**ms, "n": 200, "wire_bytes": 33176},
                      "step_4rows": {**ms, "n": 200}, "reconnect": {**ms, "n": 5}, "ping_idle": {**ms, "n": 10}, "ping_load": {**ms, "n": 10}}))  # fmt: skip
    return 0


def make(folder, fixed=None):
    """Two boxes and the kit that names them, in a new folder."""
    folder = Path(folder)
    pack = b'{"format": "a small pack"}'
    pin = hashlib.sha256(pack).hexdigest()
    kit = {"label": "stand-in", "pin": pin, "probe_port": 47611}
    for n, (name, peer) in enumerate((("front", "back"), ("back", "front"))):
        root = folder / name
        (root / "lanes").mkdir(parents=True)
        shutil.copy("/bin/sleep", root / "engine")
        (root / "probe").write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'pair_boxes.py'} probe \"$@\"\n")
        (root / "probe").chmod(0o755)
        (root / "pin").write_text(pin)
        (root / "state/model").mkdir(parents=True)
        (root / "state/model/manifest.json").write_bytes(pack)
        (root / "config.toml").write_bytes(SETTINGS)
        (root / "system.json").write_text(json.dumps({"service": 0, "rules": [], "programs": 0}))
        text = f"PASS all\nVERDICT stage {n}: PASS, 14 rules\n"
        (root / "verdict.txt").write_text(text)
        kit[name] = {
            "reach": [sys.executable, str(HERE / "pair_boxes.py"), "reach", str(root)], "python": [sys.executable], "peer": peer, "address": f"127.0.0.{n + 1}",
            "advisor": [sys.executable, str(HERE / "pair_boxes.py"), "admin", str(root)], "hook": ["true"],
            "verdict": str(root / "verdict.txt"), "verdict_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "paths": {"separator": "/", "state": str(root / "state"), "machine": str(root / "machine"), "work": str(root / "work"), "engine": str(root / "engine"),
                      "probe": str(root / "probe"), "settings": str(root / "config.toml"), "lock": str(root / "lanes/box")},
        }  # fmt: skip
        kit["engine_sha256"], kit["probe_sha256"] = (hashlib.sha256((folder / "front" / p).read_bytes()).hexdigest() for p in ("engine", "probe"))
    (folder / "kit.json").write_text(json.dumps(kit))
    (folder / "fixed.json").write_text(json.dumps({**FAST, **(fixed or {})}))
    return kit


def night_of(folder):
    """The night of these boxes, with an adapter whose readings the test's boxes can have."""
    import advisor_pair_night as night

    class Box(night.Box):
        bytes = 0

        def interface(self, other):
            self.bytes += 5_000_000_000
            return {"Name": "cable", "medium": "802.3", "bps": 2_500_000_000, "sent": self.bytes, "received": self.bytes, "route": "cable"}

    class Night(night.Night):
        box = Box

    folder = Path(folder)
    return Night(json.loads((folder / "kit.json").read_text()), folder / "records", json.loads((folder / "fixed.json").read_text()), folder / "kit.json")


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "night":
        made = night_of(rest[0])
        sys.exit({"all": made.all, "trial": made.trial, "remove": made.bring}[rest[1]]())
    sys.exit({"reach": lambda: reach(rest[0], rest[1:]), "admin": lambda: admin(rest[0], rest[1:]), "probe": lambda: probe(rest)}[what]())
