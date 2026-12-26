"""The advisor pair's first whole answer on two Windows boxes, from one controlling host (docs/advisor-pair-night.md).

  advisor_pair_night.py KIT RECORDS link|setup|answer|loss|remove    one block; it holds both boxes' locks and gives them back
  advisor_pair_night.py KIT RECORDS all                              the five blocks, two minutes apart, and the judge

KIT is a JSON file that is kept outside the repository, because it names the boxes. Every block writes its records, one JSON
file each, and leaves the pair stopped. `all` ends at the first block that breaks off, and removes the pair even then.
Exit codes: 0 done (with `all`: every rule holds), 1 broken off or a rule fails, 75 a box is taken and nothing was started.
"""

import contextlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import advisor_pair_judge

HERE = Path(__file__).parent
REFERENCE = HERE.parent / "tests" / "glm53" / "ref" / "pair_night_reference.json"
BOXES = ("front", "back")
TAKEN = 75
PAUSE_S = 120
BLOCK_S = 55 * 60  # what a block may use of its 60 minutes; the rest stops the pair and gives the locks back
GIVE_BACK_S = 180
GRACE_S = 15  # how long after its time a connection that says nothing is cut
STEP = 32  # tokens of one round of the comparison
SWITCH = {"RAGON_ADVISOR_WINDOWS_PAIR": "1"}
QUESTION = {"text": "Explain step by step how a binary search finds a value in a sorted list, with one worked example.", "max_tokens": 1500}


class Broken(Exception):
    """A block cannot go on."""


class Box:
    def __init__(self, kit, name):
        self.kit, self.name, self.half = kit, name, BOXES.index(name)
        self.__dict__.update(kit[name])
        self.state, self.machine, self.work = self.paths["state"], self.paths["machine"], self.paths["work"]
        self.deadline = time.monotonic() + 600

    def path(self, *parts):
        return self.paths["separator"].join(parts)

    def start(self, action, **given):
        """The box's own program over standard input: nothing is quoted for a shell, and nothing is copied to the box."""
        request = json.dumps({"action": action, "with": given})
        text = (HERE / "advisor_pair_box.py").read_text("utf-8") + f"\nmain(json.loads({request!r}))\n"
        child = subprocess.Popen([*self.reach, *self.python, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        # The box ends its own commands in time; this is for a connection that hangs.
        child.limit = threading.Timer(max(0, self.deadline - time.monotonic()) + GRACE_S, child.kill)
        child.limit.daemon = True
        child.limit.start()
        with contextlib.suppress(BrokenPipeError), child.stdin:
            child.stdin.write(text)
        return child

    def end(self, child, action):
        out = child.stdout.read()
        code = child.wait()
        child.limit.cancel()
        if code or not out.strip():
            raise Broken(f"{self.name}: {action} ended with {child.returncode}: {out[-300:]}")
        return json.loads(out.splitlines()[-1])

    def do(self, action, **given):
        return self.end(self.start(action, **given), action)

    def left(self, most):
        """The seconds that a command may take: `most`, or what is left of the block."""
        left = self.deadline - time.monotonic()
        if left < 10:
            raise Broken(f"{self.name}: the block's time is up")
        return min(most, left)

    def run(self, argv, most=600, **given):
        return self.do("run", argv=argv, timeout=self.left(most), **given)

    def admin(self, *words, most=600):
        return self.run([*self.advisor, *words], most, env=self.env)

    def status(self, code=0, text="", most=None):
        return self.do("wait_status", status=[*self.advisor, "status"], code=code, text=text, timeout=self.left(most or self.kit.get("load_s", 1800)))

    def healthy(self):
        return self.status()

    def snapshot(self):
        return self.do("snapshot", state=self.state, machine=self.machine, work=self.work, config=self.paths["settings"])

    def engine(self, *words):
        return [self.paths["engine"], "--stage", str(self.half), "--stage-cuts", "24", "--manifest-sha256", self.kit["pin"], *words]

    def memory(self):
        return {"argv": self.engine("--mode", "inventory"), "env": SWITCH}

    def ask(self):
        asked = self.kit.get("question", QUESTION)
        body = {"model": "glm-5.3-advisor", "messages": [{"role": "user", "content": asked["text"]}], "max_tokens": asked["max_tokens"]}
        url = f"http://127.0.0.1:{self.kit.get('front_port', 8730)}/v1/chat/completions"
        return self.do("ask", url=url, body=body, timeout=self.left(900))

    def session(self):
        return self.do("hook", argv=self.hook, state=self.state, work=self.work, env=self.hook_env)


class Night:
    def __init__(self, kit, records):
        self.kit, self.records = kit, Path(records)
        self.records.mkdir(parents=True, exist_ok=True)
        self.front, self.back = self.boxes = [Box(kit, name) for name in BOXES]

    def keep(self, name, record):
        (self.records / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")

    def both(self, do):
        """The same on both boxes at the same time, by the box's name."""
        with ThreadPoolExecutor(2) as pool:
            return dict(zip(BOXES, pool.map(do, self.boxes), strict=True))

    def block(self, name):
        label, held = self.kit["label"], []
        began = time.monotonic()
        try:
            for box in self.boxes:
                box.deadline = began + BLOCK_S
                if box.do("lock", path=box.paths["lock"], label=label)["taken"]:
                    print(f"{box.name} is taken; {name} was not started")
                    return TAKEN
                held.append(box)
            getattr(self, name)()
            code = 0
        except (Broken, OSError, ValueError, KeyError) as error:
            print(f"{name}: broken off: {type(error).__name__} {error}")
            code = 1
        finally:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda box: self.give_back(box, label, stop=name in ("setup", "answer", "loss")), held))
        path = self.records / "blocks.json"
        took = json.loads(path.read_text()) if path.exists() else {}
        self.keep("blocks", {**took, name: round((time.monotonic() - began) / 60, 2)})
        print(f"{name}: {'done' if not code else 'BROKEN OFF'} after {(time.monotonic() - began) / 60:.1f} minutes", flush=True)
        return code

    def give_back(self, box, label, stop):
        """The stage is stopped first: a lock that is given back while it still has the GPU says something untrue."""
        try:
            box.deadline = time.monotonic() + GIVE_BACK_S
            if stop:
                box.admin("stop", most=120)
            box.do("unlock", path=box.paths["lock"], label=label)
        except (Broken, OSError, ValueError) as error:
            print(f"{box.name}: NOT GIVEN BACK: {error}")

    def link(self):
        """What the boxes are before, that the switch is off by itself, and the cable between them. No GPU."""
        self.keep("kit", {"pin": self.kit["pin"]})
        self.keep("reference", self.reference())
        self.keep("halves", {box.name: Path(box.verdict).read_text("utf-8", "replace") for box in self.boxes})
        self.keep("before", self.both(Box.snapshot))
        self.keep("interface", self.both(lambda box: box.run(box.interface, 60) if hasattr(box, "interface") else {"adapter": box.do("interface", address=box.address)}))
        self.keep("interface", {name: got.get("adapter") or json.loads(got["out"]) for name, got in self.read("interface").items()})
        keys = self.both(lambda box: box.do("key", work=box.work, name="probe.key")["public"])
        self.both(lambda box: box.do("write", path=box.path(box.work, "peers"), text=keys[BOXES[1 - box.half]]))
        self.keep("switch off", self.both(self.switched_off))
        here, there = ([box.paths["probe"], word, "--key", box.path(box.work, "probe.key"), "--peers", box.path(box.work, "peers")]
                       for box, word in zip(self.boxes, ("check", "serve"), strict=True))  # fmt: skip
        until = self.back.path(self.back.work, "probe.done")
        serving = self.back.start("hold", argv=[*there, "--listen", f"{self.back.address}:{self.kit['probe_port']}"], until=until, timeout=600)
        try:
            print("link probe:", serving.stdout.readline().strip())
            to = self.kit.get("probe_to", f"{self.back.address}:{self.kit['probe_port']}")
            self.keep("link", self.front.run([*here, "--to", to, "--json", "--idle", "5", "--seconds", "5", "--steps", "200", "--reconnects", "5"], 600))
        finally:
            self.back.do("write", path=until, text="")
            self.back.end(serving, "the probe")

    def switched_off(self, box):
        box.do("turn", settings=box.paths["settings"], work=box.work, on=False)
        before = box.snapshot()
        done = box.admin("setup", "--half", str(box.half), "--peer", box.peer)
        return {"before": before, "setup": done, "after": box.snapshot()}

    def setup(self):
        """The product's own three commands, and then its own word on both boxes."""
        self.both(lambda box: box.do("turn", settings=box.paths["settings"], work=box.work, on=True))
        done = {}
        for name, box in (("front first", self.front), ("back", self.back), ("front again", self.front)):
            done[name] = box.admin("setup", "--half", str(box.half), "--peer", box.peer, most=BLOCK_S)
            self.keep("setup", done)
        if done["back"]["exit"] or done["front again"]["exit"]:
            raise Broken("setup: " + "".join(done[name][text] for name in ("back", "front again") for text in ("out", "err")))
        # The back half is ready before the front half has connected, so it is asked last.
        self.keep("health", {box.name: box.status(text=says) for box, says in zip(self.boxes, advisor_pair_judge.HEALTHY, strict=True)})
        self.keep("stage", self.both(lambda box: box.do("stage", machine=box.machine)))

    def answer(self):
        """The reference's question to the engine itself: the back half as the service runs it, the front half by hand."""
        front, back, reference = self.front, self.back, self.reference()
        back.admin("start")
        back.healthy()
        link = [front.path(front.machine, "link", name) for name in ("link.key", "link.peers")]
        argv = front.engine("--mode", "drive", "--ckpt", front.path(front.state, "model"), "--peer", f"{back.address}:{self.kit.get('link_port', 7611)}",
                            "--link-key", link[0], "--link-peers", link[1])  # fmt: skip
        job = {"tokens": reference["tokens"], "max_new": reference["max_new"]}
        self.keep("job", job)
        self.keep("answer", front.do(
            "answer", argv=argv, env=SWITCH, log=front.path(front.work, "drive.log"), jobs=[{"id": n, **job} for n in ("first", "second")],
            reference={"ids": reference["ids"], "gaps": reference["gaps"]}, memory=front.memory(), limit=advisor_pair_judge.GAP, step=STEP,
            timeout=front.left(BLOCK_S)))  # fmt: skip
        said = self.read("answer")
        self.keep("memory", {"front": said["memory"], "back": back.run(**back.memory())})

    def loss(self):
        """The product's own way: a question, the same one with the back half lost in it, a session, and the way back."""
        front, back = self.front, self.back
        self.both(lambda box: box.admin("start"))
        self.both(Box.healthy)
        lost = {"before": front.ask()}
        began, said = time.monotonic(), {}

        def during():
            said["during"] = front.ask()
            said["ended_s"] = time.monotonic() - began

        asking = threading.Thread(target=during)
        asking.start()
        asking.join(self.kit.get("lose_after_s", 8))
        lost["asked_s"], lost["killed_s"] = 0, time.monotonic() - began
        lost["kill"] = back.do("lose", program=self.back.paths.get("process", self.back.paths["engine"]))
        asking.join()
        self.keep("lost", {**lost, **said, "status": front.status(1, advisor_pair_judge.WITHOUT, most=30)})
        self.keep("hook lost", front.session())
        start = back.admin("start")
        back.healthy()
        self.keep("recovery", {"start": start, "front": front.healthy(), "after": front.ask()})

    def remove(self):
        """The product's own removal, and the boxes compared with what they were."""
        self.keep("removed", self.both(lambda box: {"remove": box.admin("remove"), "status": box.admin("status")}))
        self.keep("hook removed", self.front.session())
        self.both(lambda box: box.do("restore", settings=box.paths["settings"], work=box.work))
        self.both(lambda box: box.do("clean", work=box.work))
        self.keep("after", self.both(Box.snapshot))

    def reference(self):
        return json.loads(Path(self.kit.get("reference", REFERENCE)).read_text("utf-8"))

    def read(self, name):
        return json.loads((self.records / f"{name}.json").read_text("utf-8"))

    def all(self):
        code = 0
        for name in ("link", "setup", "answer", "loss"):
            code = self.block(name)
            if code:
                break
            time.sleep(self.kit.get("pause_s", PAUSE_S))
        # A box that was taken at the very start has nothing to remove.
        if (self.records / "before.json").exists():
            self.block("remove")
        return advisor_pair_judge.main(self.records) or code if code != TAKEN else TAKEN


def main(kit, records, what):
    night = Night(json.loads(Path(kit).read_text("utf-8")), records)
    return night.all() if what == "all" else night.block(what)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("link", "setup", "answer", "loss", "remove", "all"):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
