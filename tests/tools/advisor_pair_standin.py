"""Runs the advisor pair's night (scripts/advisor_pair_night.py) on two stand-in boxes of one Linux machine.

advisor_pair_standin.py PRODUCT CHAIN PROBE STANDIN WORK [FAULT...]

PRODUCT is a checkout of the product repository, CHAIN and PROBE are ragon-packed-chain-tests and ragon-link-probe, and
STANDIN is advisor_pair_standin.rs built with the product's crates. Without a FAULT it runs the night as it should be, once
with each of FAULTS, which changes one thing and must fail exactly its own rule, once with each of REFUSED, which must not
start, and once with each cut at PLACES, after which each box must be as before by itself; eight at a time. Before them it
shows the product's status starts of a service as Windows names them (`starts`), and that a wrong double would be seen.

Real here: the kit, `ragon-admin advisor` and its files, the service, its HTTP front, the hook, the link and its keys, and two
packed halves as two processes. Stand-ins: Windows' service manager and firewall, the small random model with its tokenizer
and stop token, the memory readings and the network adapter. A relay delays the link, so that an answer lasts long enough
to be cut.
"""

import hashlib
import json
import os
import pickle
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
import advisor_pair_box as pair_box  # noqa: E402
import pair_boxes as boxes  # noqa: E402

PIN = hashlib.sha256(b"the pack of the stand-in boxes").hexdigest()
IDS = {"front": "a" * 32, "back": "b" * 32}
DELAY_S = 0.05  # each way
RETURN_S = 180  # a box has twice as long for its programs as on a quiet machine
# Each fault and the one rule that it breaks.
FAULTS = {
    "another verdict of a half": "halves",
    "wireless": "wire",
    "a slow link": "link",
    "the switch leaves a trace": "switch",
    "an engine that is changed after the start": "setup",
    "status says no": "health",
    "another question": "prompt",
    "a wrong token": "answer",
    "an answer that changes": "repeat",
    "a slow second run": "speed",
    "too little memory": "memory",
    "the loss comes too late": "lost",
    "a silent session": "continue",
    "the half does not come back": "recovery",
    "a restart that shows the old start": "recovery",
    "the firewall stays open": "removed",
    "a block without end": "blocks",
}
NEVER_READY = ("status says no", "the half does not come back", "a restart that shows the old start")  # nobody waits long for these
GATED = ("halves", "wire", "link", "switch")  # after a miss in these no half is loaded
REFUSED = {"a half alone failed": "its half alone has not passed", "another engine on one box": "back: engine is", "an advisor's rule is there": "firewall rule is there"}
# Where a night is cut, the box that is cut off, and how it is seen that the night is there.
PLACES = {
    "setup": ("back", lambda root: (root / "records/setup.json").exists()),
    "answer": ("front", lambda root: (root / "records/job.json").exists() and pair_box.processes(root / "front/chain")),
    "loss": ("back", lambda root: (root / "front/asked twice").exists()),
    "remove": ("front", lambda root: (root / "front/removing").exists()),
}


def admin(root, words):
    """`ragon-admin advisor` of the product, on a box whose service manager is the product's own test double."""
    os.environ["SYSTEMROOT"] = str(root)
    box = json.loads((root / "box.json").read_text())
    sys.path[:0] = [box["product"], box["product"] + "/tests"]
    import test_advisor_command as double

    from dreamference.advisor import AdvisorEnv, service, windows_access_list, windows_service_manager
    from dreamference.advisor.packed_advisor_source import PackedAdvisorSource
    from dreamference.advisor.store import ModelStore
    from dreamference.cli.advisor_command import AdvisorCommand

    manager = windows_service_manager.WindowsServiceManager
    machine, node, record, service_file = root / "machine", root / "node", root / "scm.pickle", root / "service.json"
    service.DEFAULT_PORT = box["front_port"]

    def folder():
        machine.mkdir(exist_ok=True)
        return machine

    manager.machine_folder = staticmethod(folder)
    manager.machine_path = staticmethod(lambda: machine)
    manager.node_folder = staticmethod(lambda: node)

    class Services(double.FakeWindowsSCM):
        """The double, which forgets nothing between two commands and starts the real service.

        Which process the service has it knows by itself, as Windows' service manager does: ROOT/service.json has the process
        that it started, with the time that the system gives for it. It never reads what the service says of itself.
        """

        def __init__(self):
            super().__init__()
            self.child = self.first = None  # the service's process, and that of its first start
            if record.exists():
                self.__dict__.update(pickle.loads(record.read_bytes()))

        def keep(self):
            """What the service manager has registered, for the next command and for the kit."""
            record.write_bytes(pickle.dumps({name: value for name, value in vars(self).items() if name != "commands"}))
            if self.image is None:
                service_file.unlink(missing_ok=True)
            else:
                pair_box.save(service_file, {"setup": self.name.rsplit(" ", 1)[-1], "process": self.child})

        def run(self, *args, **given):
            try:
                return super().run(*args, **given)
            finally:
                self.keep()

        def tell(self, *_):
            pass

        def _powershell(self, args):
            script = args[-1]
            if "Start-Service" in script and not self.up():
                self.launch()
            if "Stop-Service" in script and self.up():
                (root / "stop").touch()
                while self.up():
                    time.sleep(0.05)
            if "Remove-NetFirewallRule" in script and box["fault"] == "the firewall stays open" and "New-Net" not in script:
                return ""
            self.running = self.up()
            return super()._powershell(args) if "-Service" not in script else "Running\n" if self.running else "Stopped\n"

        def up(self):
            """Whether the process that was started is there: the same id, made at the same time."""
            return bool(self.child) and boxes.born(self.child[0]) == self.child

        @property
        def start(self):
            """What the product compares with the service's own word. Outside Windows a service has no creation time to say, and says 0."""
            known = self.first if box["fault"] == "a restart that shows the old start" and (root / "lost").exists() else self.child
            return f"{known[0]} 0"

        def since_start(self):
            """Milliseconds since the service's process was made: outside Windows the service counts from its own first reading."""
            return int((time.clock_gettime(time.CLOCK_BOOTTIME) - self.child[2] / os.sysconf("SC_CLK_TCK")) * 1000) if self.up() else 0

        def launch(self):
            if box["fault"] == "the half does not come back" and (root / "lost").exists():
                return
            (root / "stop").unlink(missing_ok=True)
            words = self.image.split(" node advisor-stage ", 1)[1]
            argv = [box["standin"], "service", machine, root / "stop", str(box["link_port"]), str(box["front_port"]), *words.split()]
            with (root / "service.log").open("ab") as log:
                made = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            self.child = boxes.born(made.pid)
            self.first = self.first or self.child

    scm = Services()
    plain = subprocess.run

    def run(args, **given):
        windows = str(args[0]).endswith(("sc.exe", "icacls.exe", "powershell.exe"))
        return scm.run(args, **given) if windows else plain(args, **given)

    subprocess.run = run
    manager.since_boot = staticmethod(scm.since_start)
    windows_access_list.windows_dacl, windows_access_list.set_windows_dacl = scm.dacl, scm.set_dacl
    pack = PackedAdvisorSource(Path(box["pack"]))
    env = AdvisorEnv(root=root / "state", engine=double.FailingEngine(), source=pack, system=double.BrokenSystem(), probe=double.FakeProbe(),
                     keys=Keys(root, root.parent / box["peer"]), manifest_sha256=ModelStore.manifest_digest(pack.manifest()),
                     stage_manifest=PIN, peer_id=lambda peer: IDS[peer], windows=True, windows_service=manager(),
                     windows_pair_enabled=(switch := "advisor_windows_pair = true" in (root / "config.toml").read_text()))
    if words == ["status"] and box["fault"] == "status says no" and not (root / "asked").exists():
        manager.running_start = lambda _: "1 0"  # another process than the service's
    code = AdvisorCommand.run(words, env)
    scm.keep()
    rules = [scm.port] if scm.port or (box["fault"] == "the switch leaves a trace" and not switch and words[0] == "setup") else []
    (root / "system.json").write_text(json.dumps({"service": int(scm.image is not None), "rules": rules, "programs": int(scm.up())}))
    return code


START = (4000, 134_000_000_000_000_001)  # a process as Windows names it: its id, and when it was made in units of 100 ns
# How a double can go wrong that does not read the process itself: each has to spoil one of the cases of `starts`.
SWAPS = {
    "the id alone": lambda real, told: f"{real.split()[0]} {told.split()[-1]}",
    "copied from the service's own file": lambda real, told: told,
    "any process with the id": lambda real, told: told if int(told.split()[0]) in (START[0], START[0] + 1) else real,
}


def starts(product, swap):
    """The cases in which the product's status does not say what it should, with starts as Windows has them: the service's own
    word and the service manager's, each an id and a time. On Linux the service says 0 for the time, so no night shows this.
    """
    os.environ["SYSTEMROOT"] = "/"
    sys.path[:0] = [product, product + "/tests"]
    import test_advisor_command as double

    from dreamference.advisor.state import AdvisorState
    from dreamference.advisor.windows_pair_files import WindowsPairFiles
    from dreamference.advisor.windows_service_manager import WindowsServiceManager

    (pid, made), said = START, ""

    class Services(double.FakeWindowsSCM):
        @property
        def start(self):
            real = f"{self.process} {self.created}".strip()
            return SWAPS[swap](real, said) if swap else real

    scm, wrong = Services(), []
    scm.image, scm.running, subprocess.run = "registered", True, scm.run
    with tempfile.TemporaryDirectory() as folder:
        machine = Path(folder)
        WindowsServiceManager.machine_path = staticmethod(lambda: machine)
        WindowsServiceManager.since_boot = staticmethod(lambda: scm.clock)
        (machine / "pair").mkdir()
        manager, state = WindowsServiceManager(), AdvisorState(half=0, build="b", manifest="m", split="24")
        # What the service wrote, what the service manager says of the process that runs, and whether that is the half that is ready.
        for case, said, runs, ready in (
            ("the start that runs", f"{pid} {made}", (pid, made), True),
            ("the service gives no time", f"{pid}", (pid, made), False),
            ("the service manager gives no time", f"{pid} {made}", (pid, ""), False),
            ("the id was given again, and the old word is still there", f"{pid} {made}", (pid, made + 10_000_000), False),
            ("the smallest difference in time", f"{pid} {made}", (pid, made + 1), False),
            ("a restart that is shown with the old start", f"{pid + 1} {made + 10_000_000}", (pid, made), False),
            ("after the restart", f"{pid + 1} {made + 10_000_000}", (pid + 1, made + 10_000_000), True),
        ):
            scm.process, scm.created = runs
            (machine / "pair/state.json").write_text(json.dumps({"half": 0, "build": "b", "manifest": "m", "split": "24", "state": "up", "why": "",
                                                                 "start": said, "at": scm.clock}))  # fmt: skip
            try:
                health = WindowsPairFiles(manager).health(state, manager.running_start())[0]
            except OSError:  # what `status` ends with 1 for
                health = "not read"
            wrong += [case] if (health == "up") is not ready else []
    return wrong


class Keys:
    """This box's pairing key, and the peer's once the peer offers its half: the answer to `advisor-key`."""

    def __init__(self, root, peer):
        self.root, self.peer = root, peer

    def private_key(self):
        return self.root / "own_key"

    def own_public(self):
        return " ".join((self.root / "own_key.pub").read_text().split()[:2])

    def peer_public(self, peer):
        try:
            return json.loads((self.peer / "machine/pair/offer.json").read_text())["key"]
        except OSError as error:
            raise RuntimeError(f"the key of {peer} could not be read") from error


def engine(root, words):
    """The arguments of ragon-advisor-packed, given to the small chain. Stage 0 gets its tokenizer and its stop token here."""
    box, given = json.loads((root / "box.json").read_text()), dict(zip(words[::2], words[1::2], strict=True))
    mode, stage = given["--mode"], given["--stage"]
    if os.environ.get("RAGON_ADVISOR_WINDOWS_PAIR") != "1" or given["--manifest-sha256"] != PIN or given["--stage-cuts"] != "24":
        sys.exit("not started as the engine is started")
    if mode == "inventory":
        few = box["fault"] == "too little memory" and stage == "1"
        print(json.dumps({"stage": int(stage), "dedicated_mb": 12288, "host_mb": 10239 if few else 10240, "commit_mb": 10240}))
        return 0
    small = [str(root / "chain"), mode, given["--ckpt"], hashlib.sha256(Path(given["--ckpt"], "manifest.json").read_bytes()).hexdigest()]
    small += [given.get("--listen", given.get("--peer")), given["--link-key"], given["--link-peers"]]
    if stage == "1":
        small[4] = "127.0.0.1" + small[4]
        os.execv(small[0], small)
    stop, runs = box["stop"], 0
    child = subprocess.Popen(small, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    asked = []

    def ask():
        for line in sys.stdin:
            job = json.loads(line)
            asked.append("messages" in job)
            if "messages" in job:
                job["tokens"] = [len(m["content"]) for m in job.pop("messages")]
            child.stdin.write(json.dumps(job) + "\n")
            child.stdin.flush()
        child.stdin.close()

    threading.Thread(target=ask, daemon=True).start()
    for line in child.stdout:
        said = json.loads(line)
        if "state" not in said:
            text = asked.pop(0)
        if "ids" in said:
            runs += 1
            if stop in said["ids"] and not text:
                at = said["ids"].index(stop) + 1
                said.update(ids=said["ids"][:at], digests=said["digests"][:at], end="stop")
            if text:
                said["text"] = " ".join(map(str, said["ids"]))
            if runs == 2 and not text and box["fault"] == "an answer that changes":
                said["ids"][-2] ^= 1
            # The small model takes no time of its own: two runs of it are the relay's scatter.
            if runs <= 2 and not text:
                said["decode_ms"] = 100.0 * (2 if runs == 2 and box["fault"] == "a slow second run" else 1) * (len(said["ids"]) - 1)
        print(json.dumps(said), flush=True)
    return child.wait()


def relay(listen, to, delay):
    """Passes bytes on, each `delay` seconds after it came. A side that ends is ended on the other."""

    def carry(source, target):
        waiting, more = [], threading.Condition()

        def send():
            while True:
                with more:
                    more.wait_for(lambda: waiting)
                    due, data = waiting.pop(0)
                time.sleep(max(0, due - time.monotonic()))
                try:
                    if not data:
                        target.shutdown(socket.SHUT_RDWR)
                        return
                    target.sendall(data)
                except OSError:
                    return

        threading.Thread(target=send, daemon=True).start()
        while True:
            try:
                data = source.recv(1 << 20)
            except OSError:
                data = b""
            with more:
                waiting.append((time.monotonic() + delay, data))
                more.notify()
            if not data:
                return

    def accept():
        while True:
            near, _ = server.accept()
            try:
                far = socket.create_connection(("127.0.0.1", to))
            except OSError:
                near.close()
                continue
            for one in (near, far):
                one.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for pair in ((near, far), (far, near)):
                threading.Thread(target=carry, args=pair, daemon=True).start()

    server = socket.create_server(("127.0.0.1", listen))
    threading.Thread(target=accept, daemon=True).start()


def free_ports(n):
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    ports = [s.getsockname()[1] for s in held]
    for s in held:
        s.close()
    return ports


def reference(chain, packs, pins):
    """What the two halves answer in one process, up to a stop token that it says once and late."""
    for first in range(1, 60):
        tokens = [first, 7, 21, 40]
        done = subprocess.run([chain, "single", packs / "pack0", pins[0], packs / "pack1", pins[1]], capture_output=True, text=True, check=True, timeout=60,
                              input=json.dumps({"id": 1, "tokens": tokens, "max_new": 56}) + "\n")  # fmt: skip
        ids = json.loads(done.stdout)["ids"]
        late = max(range(len(ids)), key=lambda i: i if ids[i] not in ids[:i] else -1)
        if late >= 20:
            return {"tokens": tokens, "ids": ids[: late + 1], "gaps": [9.0] * (late + 1), "stop": ids[late], "max_new": 56,
                    "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}  # fmt: skip
    raise SystemExit("no answer of the small model ends late")


def where(work, name):
    return Path(work) / re.sub("[^a-z0-9]+", "-", name or "as it should be")


def night(fault, args, packs, want):
    """One night on two new boxes: the rules that are broken, those that stay open, what was said, the exit code and what is left."""
    import advisor_pair_judge
    from advisor_pair_judge import judge, read
    from advisor_pair_night import Box, Night

    product, chain, probe, standin, work = args
    root = where(work, fault)
    ports = free_ports(6)
    link, back_link, front_http, probe_port, probe_relay, idle = ports
    relay(link, back_link, 0.0 if fault == "the loss comes too late" else DELAY_S)
    relay(probe_relay, probe_port, 0.1 if fault == "a slow link" else 0.0)
    want = json.loads(json.dumps(want))
    if fault == "another question":
        want["prompt_sha256"] = "0" * 64
    if fault == "a wrong token":
        want["ids"][10] ^= 1
    kit = {"label": "stand-in", "pin": PIN, "probe_port": probe_port, "probe_sha256": pair_box.sha(probe)}
    fixed = {"link_port": link, "front_port": front_http, "probe_to": f"127.0.0.1:{probe_relay}", "lose_after_s": 2, "pause_s": 0.1, "pack_there": False,
             "load_s": 5 if fault in NEVER_READY else 60, "beat_s": 1, "lease_s": 15, "tick_s": 2, "return_s": RETURN_S,
             "question": {"text": "x" * 9, "max_tokens": 60}, "reference": str(root / "reference.json")}  # fmt: skip
    for n, (name, peer) in enumerate((("front", "back"), ("back", "front"))):
        box = root / name
        (box / "node/bin").mkdir(parents=True)
        (box / "node/engine").mkdir()
        (box / "node/bin/ragon.exe").write_text("")
        program = box / "node/engine/ragon-advisor-packed.exe"
        # The same program on both boxes, as the pair demands: it finds its box by the folder that it is started from.
        extra = "# another build\n" if fault == "another engine on one box" and n else ""
        program.write_text(f"#!{sys.executable}\n{extra}import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom pathlib import Path\n"
                           "from advisor_pair_standin import engine\nsys.exit(engine(Path(__file__).resolve().parents[2], sys.argv[1:]))\n")  # fmt: skip
        program.chmod(0o755)
        shutil.copy(chain, box / "chain")
        shutil.copy(probe, box / "probe")
        (box / "lanes").mkdir()
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", box / "own_key"], check=True)
        (box / "config.toml").write_text("[server]\nport = 1\n")
        (box / "system.json").write_text(json.dumps({"service": 0, "rules": ["Ragon-Advisor-Link"] if fault == "an advisor's rule is there" and n else [], "programs": 0}))
        verdict = f"VERDICT stage {n}: {'MISS P5' if fault == 'a half alone failed' and n else 'PASS, 14 rules'}\n"
        (box / "verdict.txt").write_text(verdict)
        (box / "box.json").write_text(json.dumps({
            "product": str(product), "peer": peer, "fault": fault, "pack": str(packs / f"pack{n}"), "stop": want["stop"], "standin": str(standin),
            "link_port": back_link if n else link, "front_port": idle if n else front_http}))  # fmt: skip
        kit[name] = {
            "reach": [sys.executable, "-B", str(HERE / "pair_boxes.py"), "reach", str(box)], "python": [sys.executable], "peer": peer, "address": "127.0.0.1",
            "verdict": str(box / "verdict.txt"), "verdict_sha256": hashlib.sha256(verdict.encode()).hexdigest(),
            "advisor": [sys.executable, "-B", str(HERE / "advisor_pair_standin.py"), "admin", str(box)],
            "hook": ["true"] if fault == "a silent session" else [str(standin), "hook"],
            "paths": {"separator": "/", "state": str(box / "state"), "machine": str(box / "machine"), "work": str(box / "work"), "engine": str(program),
                      "process": str(box / "chain"), "probe": str(box / "probe"), "settings": str(box / "config.toml"), "lock": str(box / "lanes/box")},
        }  # fmt: skip
    kit["engine_sha256"] = pair_box.sha(kit["front"]["paths"]["engine"])
    (root / "kit.json").write_text(json.dumps(kit))
    (root / "fixed.json").write_text(json.dumps(fixed))
    (root / "reference.json").write_text(json.dumps(want))
    advisor_pair_judge.REFERENCE = root / "reference.json"  # the small model has its own

    class Adapted(Box):
        """A box with an adapter: what the probe moved in this machine's memory is given as its bytes."""

        moved = asked = 0

        def interface(self, _):
            self.moved += 10**12
            return {"Name": "cable", "medium": "Native 802.11" if fault == "wireless" and self.half else "802.3", "bps": 2_500_000_000,
                    "sent": self.moved, "received": self.moved, "route": "cable"}  # fmt: skip

        def asking(self):
            made = super().asking()
            self.asked += 1
            if self.asked == 2:
                (root / self.name / "asked twice").touch()
            return made

    class Watched(Night):
        """Marks where the night is, for the faults that begin or end there."""

        box = Adapted

        def setup(self):
            if fault == "an engine that is changed after the start":
                with Path(self.back.paths["engine"]).open("a") as program:
                    program.write("# another build\n")
            super().setup()

        def remove(self):
            (root / "front/removing").touch()
            super().remove()

        def answer(self):
            for box in self.boxes:
                (root / box.name / "asked").touch()
            super().answer()

        def keep(self, name, record):
            if name == "lost":
                (root / "back" / "lost").touch()
            if name == "blocks" and fault == "a block without end" and "loss" in record:
                record["loss"]["minutes"] = 60.01
            if name == "halves" and fault == "another verdict of a half":
                record["back"] = "VERDICT stage 1: MISS P5\n"
            super().keep(name, record)

    code = Watched(kit, root / "records", fixed, root / "kit.json").all()
    records = read(root / "records") if (root / "records").exists() else {}
    said = judge(records) if records else {}
    missed = [name for name, (holds, what) in said.items() if not holds and not what.startswith("open: ")]
    unknown = [name for name, (holds, what) in said.items() if not holds and what.startswith("open: ")]
    got = {"missed": missed, "open": unknown, "said": said, "code": code, "loaded": "setup" in records, "left": left(root)}
    for name in ("front", "back"):
        boxes.end_all(root / name)
    return got


def left(root):
    """What is not as it was made, looked at from outside the kit."""
    found = []
    for name in ("front", "back"):
        box = root / name
        found += [f"{name} {part}" for part in ("lanes/box", "work/armed") if (box / part).exists()]
        found += [f"{name} settings"] if (box / "config.toml").read_bytes() != b"[server]\nport = 1\n" else []
        now = pair_box.snapshot(box / "state", box / "machine", box / "work", box / "config.toml")
        found += [f"{name} {part}: {now[part]}" for part in ("state", "machine") if now[part]]
        found += [f"{name} {now['system']}"] if now["system"] != {"service": 0, "rules": [], "programs": 0} else []
        found += [f"{name} runs {pair_box.processes(box / program)}" for program in ("chain", "probe") if pair_box.processes(box / program)]
    return found


def cut_night(place, cut, args):
    """A night that is cut, and what the boxes make of it by themselves."""
    name = f"cut {place} {boxes.CUTS.index(cut)}"
    root, (box, there) = where(args[4], name), PLACES[place]
    host = subprocess.Popen([sys.executable, "-B", __file__, "night", name, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    reached = boxes.until(lambda: there(root), 300)
    if not reached:
        os.killpg(host.pid, signal.SIGKILL)
        return False, f"it did not come to {place}: {host.communicate()[0][-2000:]}"
    began = time.monotonic()
    boxes.cut_off(root, cut, host, box)
    back = boxes.until(lambda: boxes.home(root), RETURN_S)
    took, still = time.monotonic() - began, left(root)
    (root / box / "cut").unlink(missing_ok=True)
    said = host.communicate(timeout=2 * RETURN_S)[0]
    ended = f"with {json.loads(said.splitlines()[-1])['code']}" if host.returncode == 0 else "there"
    # A person's `remove` then has only the records to collect.
    from advisor_pair_night import Night

    whole = Night(json.loads((root / "kit.json").read_text()), root / "records", json.loads((root / "fixed.json").read_text()), root / "kit.json").home("a person asked")
    works = [str(root / name / "work") for name in ("front", "back") if (root / name / "work").exists()]
    for name in ("front", "back"):
        boxes.end_all(root / name)
    passed = "VERDICT PASS" in said
    right = back and not still and whole and not works and not passed
    return right, f"both boxes as before by themselves: {back}, after {took:.0f} s; left {still}; the night ended {ended}" + ("" if right else f"; {whole} {works}\n{said[-3000:]}")


def main(args, faults):
    from packed_chain import packs as make

    args = [str(Path(a).resolve()) for a in args]
    work = Path(args[4])
    work.mkdir(parents=True)
    pins = make(work)
    want = reference(args[1], work, pins)
    print(f"the small model answers {len(want['ids'])} tokens", flush=True)
    cuts = {f"cut at {place}: {cut}": (place, cut) for place in PLACES for cut in boxes.CUTS}
    todo = faults or ["", *FAULTS, *REFUSED, *cuts]
    bad = 0
    # Each night in a process of its own: its boxes' output stays its own.
    (work / "want.json").write_text(json.dumps(want))
    if not faults:
        for swap in ("", *SWAPS):
            done = subprocess.run([sys.executable, "-B", __file__, "starts", args[0], swap], capture_output=True, text=True, check=False)
            right = done.returncode == 0 and (json.loads(done.stdout.splitlines()[-1]) != []) is bool(swap)
            bad += not right
            print("ok  " if right else "BAD ", f"starts as Windows has them, {swap or 'as read'}: wrong in {done.stdout.strip()}", "" if right else done.stderr[-2000:], flush=True)
    with ThreadPoolExecutor(8) as pool:
        each = {fault: pool.submit(subprocess.run, [sys.executable, "-B", __file__, "night", fault, *args], capture_output=True, text=True, check=False)
                if fault not in cuts else pool.submit(cut_night, *cuts[fault], args) for fault in todo}  # fmt: skip
        for fault, run in each.items():
            done = run.result()
            if fault in cuts:
                right, what = done
                bad += not right
                print("ok  " if right else "BAD ", f"{fault}: {what}", flush=True)
                continue
            wanted = [FAULTS[fault]] if fault in FAULTS else []
            try:
                got = json.loads(done.stdout.splitlines()[-1])
            except (IndexError, ValueError):
                got = {"missed": ["no result"], "open": [], "said": {}, "code": done.returncode, "left": []}
            if fault in REFUSED:
                # Nothing was asked of the product, and what was there is still there.
                right = REFUSED[fault] in done.stdout and got["code"] == 1 and not got["said"] and not list(where(work, fault).glob("*/scm.pickle"))
                got["missed"] = ["refused"] if right else got["missed"]
            else:
                gated = bool(wanted) and wanted[0] in GATED
                right = got["missed"] == wanted and got["code"] == int(bool(fault)) and not got["open"] * (not gated) and got["loaded"] is not gated
                right = right and (not got["left"] or fault == "the firewall stays open")
            bad += not right
            print("ok  " if right else "BAD ", f"{fault or 'as it should be'}: missed {got['missed']}, exit {got['code']}", flush=True)
            for name in got["said"] if not fault or not right else wanted:
                print("     ", "PASS" if got["said"][name][0] else "FAIL", f"{name}: {got['said'][name][1]}")
            if not fault or not right:
                print(done.stdout[-3500:-1].rsplit("\n", 1)[0], done.stderr[-3000:], got["left"])
    print(f"{len(todo)} nights, {bad} not as they should be")
    return int(bool(bad))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "admin":
        sys.exit(admin(Path(sys.argv[2]), sys.argv[3:]))
    if what == "starts":
        print(json.dumps(starts(*sys.argv[2:])))
        sys.exit(0)
    if what == "night":
        folder = Path(sys.argv[7])
        print(json.dumps(night(sys.argv[2], sys.argv[3:8], folder, json.loads((folder / "want.json").read_text()))))
        sys.exit(0)
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:6], sys.argv[6:]))
