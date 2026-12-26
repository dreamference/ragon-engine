"""Runs the advisor pair's night (scripts/advisor_pair_night.py) on two stand-in boxes of one Linux machine.

advisor_pair_standin.py PRODUCT CHAIN PROBE STANDIN WORK [FAULT...]

PRODUCT is a checkout of the product repository, CHAIN and PROBE are ragon-packed-chain-tests and ragon-link-probe, and
STANDIN is advisor_pair_standin.rs built with the product's crates. Without a FAULT it runs the night as it should be and
then once with each of FAULTS, eight at a time. Each fault changes one thing and must fail exactly its own rule.

Real here: the kit, `ragon-admin advisor` and its files, the service, its HTTP front, the hook, the link and its keys, and two
packed halves as two processes. Stand-ins: Windows' service manager and firewall, the small random model with its tokenizer
and stop token, the memory readings and the network adapter. A relay delays the link, so that an answer lasts long enough
to be cut.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
PIN = hashlib.sha256(b"the pack of the stand-in boxes").hexdigest()
IDS = {"front": "a" * 32, "back": "b" * 32}
DELAY_S = 0.05  # each way
# Each fault and the one rule that it breaks.
FAULTS = {
    "a half alone failed": "halves",
    "wireless": "wire",
    "a slow link": "link",
    "the switch leaves a trace": "switch",
    "another engine on one box": "setup",
    "status says no": "health",
    "another question": "prompt",
    "a wrong token": "answer",
    "an answer that changes": "repeat",
    "a slow second run": "speed",
    "too little memory": "memory",
    "the loss comes too late": "lost",
    "a silent session": "continue",
    "the half does not come back": "recovery",
    "the firewall stays open": "removed",
    "a block without end": "blocks",
}


def admin(root, words):
    """`ragon-admin advisor` of the product, on a box whose service manager is the product's own test double."""
    os.environ["SYSTEMROOT"] = str(root)
    box = json.loads((root / "box.json").read_text())
    sys.path[:0] = [box["product"], box["product"] + "/tests"]
    import test_advisor_command as double

    from dreamference.advisor import AdvisorEnv, service, windows_service_manager
    from dreamference.advisor.packed_advisor_source import PackedAdvisorSource
    from dreamference.advisor.store import ModelStore
    from dreamference.cli.advisor_command import AdvisorCommand

    manager = windows_service_manager.WindowsServiceManager
    machine, node, record = root / "machine", root / "node", root / "scm.json"
    service.DEFAULT_PORT = box["front_port"]

    def folder():
        machine.mkdir(exist_ok=True)
        return machine

    manager.machine_folder = staticmethod(folder)
    manager.machine_path = staticmethod(lambda: machine)
    manager.node_folder = staticmethod(lambda: node)

    class Services(double.FakeWindowsSCM):
        """The double, which forgets nothing between two commands and starts the real service."""

        KEPT = ("image", "name", "opened", "port")

        def __init__(self):
            super().__init__()
            if record.exists():
                self.__dict__.update(json.loads(record.read_text()))

        def tell(self, *_):
            pass

        def _icacls(self, args):
            if args[2] in ("/reset", "/inheritance:r"):
                return self._folder_access(*args[1:])
            return ""  # what the double checks of the other grants is the product's own test

        def _powershell(self, args):
            script = args[-1]
            if "Start-Service" in script and not self.up():
                self.start()
            if "Stop-Service" in script and self.up():
                (root / "stop").touch()
                while self.up():
                    time.sleep(0.05)
            if "Remove-NetFirewallRule" in script and box["fault"] == "the firewall stays open" and "New-Net" not in script:
                return ""
            self.running = self.up()
            return super()._powershell(args) if "-Service" not in script else "Running\n" if self.running else "Stopped\n"

        def up(self):
            pid = root / "service.pid"
            if not pid.exists():
                return False
            stat = Path("/proc", pid.read_text(), "stat")
            return stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"

        def start(self):
            if box["fault"] == "the half does not come back" and (root / "lost").exists():
                return
            (root / "stop").unlink(missing_ok=True)
            words = self.image.split(" node advisor-stage ", 1)[1]
            argv = [box["standin"], "service", machine, root / "stop", str(box["link_port"]), str(box["front_port"]), *words.split()]
            with (root / "service.log").open("ab") as log:
                made = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            (root / "service.pid").write_text(str(made.pid))

    scm = Services()
    plain = subprocess.run

    def run(args, **given):
        windows = str(args[0]).endswith(("sc.exe", "icacls.exe", "powershell.exe"))
        return scm.run(args, **given) if windows else plain(args, **given)

    subprocess.run = run
    pack = PackedAdvisorSource(Path(box["pack"]))
    env = AdvisorEnv(root=root / "state", engine=double.FailingEngine(), source=pack, system=double.BrokenSystem(), probe=double.FakeProbe(),
                     keys=Keys(root, root.parent / box["peer"]), manifest_sha256=ModelStore.manifest_digest(pack.manifest()),
                     stage_manifest=PIN, peer_id=lambda peer: IDS[peer], windows=True, windows_service=manager(),
                     windows_pair_enabled=(switch := "advisor_windows_pair = true" in (root / "config.toml").read_text()))
    if words == ["status"] and box["fault"] == "status says no" and not (root / "asked").exists():
        manager.healthy = lambda _: False
    code = AdvisorCommand.run(words, env)
    record.write_text(json.dumps({name: getattr(scm, name) for name in Services.KEPT}))
    rules = [scm.port] if scm.port or (box["fault"] == "the switch leaves a trace" and not switch) else []
    (root / "system.json").write_text(json.dumps({"service": int(scm.image is not None), "rules": rules, "programs": int(scm.up())}))
    return code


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


def night(fault, args, packs, want):
    """One night on two new boxes; the names of the rules that failed, and what was said."""
    from advisor_pair_night import Night

    product, chain, probe, standin, work = args
    root = Path(work) / (fault or "as it should be").replace(" ", "-")
    ports = free_ports(6)
    link, back_link, front_http, probe_port, probe_relay, idle = ports
    relay(link, back_link, 0.0 if fault == "the loss comes too late" else DELAY_S)
    relay(probe_relay, probe_port, 0.1 if fault == "a slow link" else 0.0)
    want = json.loads(json.dumps(want))
    if fault == "another question":
        want["prompt_sha256"] = "0" * 64
    if fault == "a wrong token":
        want["ids"][10] ^= 1
    kit = {"label": "stand-in", "pin": PIN, "link_port": link, "front_port": front_http, "probe_port": probe_port, "probe_to": f"127.0.0.1:{probe_relay}",
           "load_s": 5 if fault in ("status says no", "the half does not come back") else 60, "pause_s": 0, "lose_after_s": 2,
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
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", box / "own_key"], check=True)
        (box / "config.toml").write_text("[server]\nport = 1\n")
        (box / "system.json").write_text(json.dumps({"service": 0, "rules": [], "programs": 0}))
        (box / "verdict.txt").write_text(f"VERDICT stage {n}: {'MISS P5' if fault == 'a half alone failed' and n else 'PASS, 14 rules'}\n")
        (box / "box.json").write_text(json.dumps({
            "product": str(product), "peer": peer, "fault": fault, "pack": str(packs / f"pack{n}"), "stop": want["stop"], "standin": str(standin),
            "link_port": back_link if n else link, "front_port": idle if n else front_http}))  # fmt: skip
        adapter = {"Name": "cable", "medium": "Native 802.11" if fault == "wireless" and n else "802.3", "bps": 2_500_000_000}
        kit[name] = {
            "reach": [], "python": [sys.executable], "peer": peer, "address": "127.0.0.1", "env": {}, "hook_env": {}, "verdict": str(box / "verdict.txt"),
            "advisor": [sys.executable, "-B", str(HERE / "advisor_pair_standin.py"), "admin", str(box)],
            "hook": ["true"] if fault == "a silent session" else [str(standin), "hook"],
            "interface": [sys.executable, "-c", f"print({json.dumps(adapter)!r})"],
            "paths": {"separator": "/", "state": str(box / "state"), "machine": str(box / "machine"), "work": str(box / "work"), "engine": str(program),
                      "process": str(box / "chain"), "probe": str(probe), "settings": str(box / "config.toml"), "lock": str(box / "lock")},
        }  # fmt: skip
    (root / "reference.json").write_text(json.dumps(want))

    class Watched(Night):
        """Marks where the night is, for the faults that begin or end there."""

        def answer(self):
            for box in self.boxes:
                (root / box.name / "asked").touch()
            super().answer()

        def keep(self, name, record):
            if name == "lost":
                (root / "back" / "lost").touch()
            if name == "blocks" and fault == "a block without end" and "loss" in record:
                record["loss"] = 60.01
            super().keep(name, record)

    code = Watched(kit, root / "records").all()
    import advisor_pair_judge

    said = advisor_pair_judge.judge(advisor_pair_judge.read(root / "records"))
    failed = [name for name, (holds, _) in said.items() if not holds]
    return failed, said, code, [str(root / name / "lock") for name in ("front", "back") if (root / name / "lock").exists()]


def main(args, faults):
    from packed_chain import packs as make

    args = [str(Path(a).resolve()) for a in args]
    work = Path(args[4])
    work.mkdir(parents=True)
    pins = make(work)
    want = reference(args[1], work, pins)
    print(f"the small model answers {len(want['ids'])} tokens", flush=True)
    todo = faults or ["", *FAULTS]
    bad = 0
    # Each night in a process of its own: its boxes' output stays its own.
    (work / "want.json").write_text(json.dumps(want))
    with ThreadPoolExecutor(8) as pool:
        each = {fault: pool.submit(subprocess.run, [sys.executable, "-B", __file__, "night", fault, *args], capture_output=True, text=True, check=False)
                for fault in todo}  # fmt: skip
        for fault, run in each.items():
            done = run.result()
            wanted = [FAULTS[fault]] if fault else []
            try:
                failed, said, code, locks = json.loads(done.stdout.splitlines()[-1])
            except (IndexError, ValueError):
                failed, said, code, locks = ["no result"], {}, done.returncode, []
            right = failed == wanted and code == int(bool(fault)) and not locks
            bad += not right
            print("ok  " if right else "BAD ", f"{fault or 'as it should be'}: failed {failed}, wanted {wanted}, exit {code}", flush=True)
            for name in said if not fault or not right else wanted:
                print("     ", "PASS" if said[name][0] else "FAIL", f"{name}: {said[name][1]}")
            if not right:
                print(done.stdout[-3000:], done.stderr[-3000:], locks)
    print(f"{len(todo) - bad} of {len(todo)} nights as they should be")
    return int(bool(bad))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "admin":
        sys.exit(admin(Path(sys.argv[2]), sys.argv[3:]))
    if what == "night":
        folder = Path(sys.argv[7])
        print(json.dumps(night(sys.argv[2], sys.argv[3:8], folder, json.loads((folder / "want.json").read_text()))))
        sys.exit(0)
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:6], sys.argv[6:]))
