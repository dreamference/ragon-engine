"""The advisor pair's first whole answer on two Windows boxes, from one controlling host (docs/advisor-pair-night.md).

  advisor_pair_night.py KIT - check          the kit's settings alone; no box is asked
  advisor_pair_night.py KIT RECORDS trial    the first block, then silence: each box must bring itself back (at most 35 min)
  advisor_pair_night.py KIT RECORDS all      the five blocks, two minutes apart, and the judge (at most 3 h 3 min)
  advisor_pair_night.py KIT RECORDS remove   brings both boxes back now, for a night whose controlling host went away

KIT is a JSON file that is kept outside the repository, because it names the boxes. RECORDS is a new folder; every record in it
names its night. Nothing is changed on a box before both have been looked at, and nothing before the box has its own guard,
which brings it back when this program is not heard of for five minutes.
Exit codes: 0 every rule holds, 1 broken off, refused or a rule fails, 2 the records do not say, 75 a box is taken: nothing ran.
"""

import contextlib
import hashlib
import json
import re
import secrets
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import advisor_pair_judge

HERE = Path(__file__).parent
BOXES = advisor_pair_judge.BOXES
TAKEN = 75
GIVE_BACK_S = 180  # the end of each block's time, in which the pair is stopped and the locks are given back
GRACE_S = 15  # how much longer than its action a connection may take
STEP = 32  # tokens of one round of the comparison
SWITCH = {"RAGON_ADVISOR_WINDOWS_PAIR": "1"}
# What a night on real boxes always is. The command line cannot change it; only the stand-in boxes' own program does.
REAL = {
    "link_port": 7611, "front_port": 8730, "probe_to": None, "load_s": 1800, "lose_after_s": 8, "pause_s": 120, "pack_there": True,
    "question": {"text": "Explain step by step how a binary search finds a value in a sorted list, with one worked example.", "max_tokens": 1500},
    "reference": advisor_pair_judge.REFERENCE,
    # A box that hears nothing for lease_s is brought back at its guard's next look, with back_s for all its attempts: 15 minutes in all.
    "beat_s": 60, "lease_s": 300, "tick_s": 60, "back_s": 480, "return_s": 900, "night_s": 200 * 60,
}  # fmt: skip
KIT = {"label": str, "pin": "sha", "engine_sha256": "sha", "probe_sha256": "sha", "probe_port": int, "front": dict, "back": dict}
BOX = {"reach": list, "python": list, "peer": str, "address": str, "advisor": list, "hook": list, "verdict": str, "verdict_sha256": "sha", "paths": dict}
PATHS = dict.fromkeys(("separator", "state", "machine", "work", "engine", "probe", "settings", "lock"), str)


class Broken(Exception):
    """The night cannot go on."""


class Busy(Exception):
    """Another job has a box."""


def wrong(found, wanted, where):
    """What is not as `wanted` in one part of the settings: missing, unknown, empty, still to fill, or of another kind."""
    if not isinstance(found, dict):
        return [f"{where} is missing"]
    said = [f"{where}: {name} is {'missing' if name in wanted else 'unknown'}" for name in sorted(set(found) ^ set(wanted))]
    for name in sorted(set(found) & set(wanted)):
        value, kind = found[name], wanted[name]
        if "FILL" in json.dumps(value) and kind is not dict:
            said.append(f"{where}: fill {name}")
        elif kind == "sha":
            said += [] if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) else [f"{where}: {name} is no SHA-256"]
        elif not isinstance(value, kind) or isinstance(value, bool) or not value or (kind is list and not all(isinstance(v, str) and v for v in value)):
            said.append(f"{where}: {name} is {value!r}")
    return said


def check(path):
    """The settings, if a night can be run with them, and all that is wrong with them."""
    path = Path(path)
    try:
        kit = advisor_pair_judge.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        return None, [f"no settings: {type(error).__name__} {error}"]
    said = wrong(kit, KIT, "kit")
    for name in BOXES if isinstance(kit, dict) else ():
        box = kit.get(name)
        said += wrong(box, BOX, name)
        said += wrong(box.get("paths"), PATHS, f"{name} paths") if isinstance(box, dict) else []
    if said:
        return None, said
    if not 1024 <= kit["probe_port"] <= 65535 or kit["probe_port"] in (REAL["link_port"], REAL["front_port"]):
        said.append(f"kit: probe_port {kit['probe_port']}")
    front, back = (kit[name] for name in BOXES)
    said += [f"front and back have the same {name}" for name in ("reach", "peer", "address", "verdict") if front[name] == back[name]]
    said += [f"front and back have the same {name}" for name in ("lock",) if front["paths"][name] == back["paths"][name]]
    for n, name in enumerate(BOXES):
        try:
            text = verdict_of(kit[name], path.parent)
        except (OSError, UnicodeDecodeError) as error:
            said.append(f"{name}: its half's own verdict: {error}")
            continue
        if hashlib.sha256(text.encode()).hexdigest() != kit[name]["verdict_sha256"]:
            said.append(f"{name}: verdict.txt is not the one that the kit names")
        if not advisor_pair_judge.passed(n, text):
            said.append(f"{name}: its half alone has not passed")
    return (None if said else kit), said


def verdict_of(box, beside="."):
    return (Path(beside) / box["verdict"]).read_bytes().decode("utf-8")


def digests(kit, path, fixed):
    """What the night is run with, in full: it stands beside the verdict."""
    return {"kit": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "engine": kit["engine_sha256"], "probe": kit["probe_sha256"], "pin": kit["pin"],
            "reference": advisor_pair_judge.sha(json.loads(Path(fixed["reference"]).read_text("utf-8"))),
            **{f"{name} half": kit[name]["verdict_sha256"] for name in BOXES}}  # fmt: skip


class Box:
    def __init__(self, kit, name, night=None, fixed=REAL):
        self.kit, self.name, self.half, self.night, self.fixed = kit, name, BOXES.index(name), night, fixed
        self.__dict__.update(kit[name])
        self.state, self.machine, self.work = self.paths["state"], self.paths["machine"], self.paths["work"]
        self.deadline = time.monotonic() + 600
        self.seen, self.lost, self.children = time.monotonic(), None, set()

    def path(self, *parts):
        return self.paths["separator"].join(parts)

    def start(self, action, most=600, **given):
        """The box's own program over standard input: nothing is quoted for a shell, and nothing is copied to the box."""
        if self.lost:
            raise Broken(f"{self.name}: {self.lost}")
        request = {"action": action, "with": given, "night": self.night, "work": self.work}
        text = program() + f"\nmain(json.loads({json.dumps(request)!r}))\n"
        child = subprocess.Popen([*self.reach, *self.python, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.children.add(child)
        # The box ends its own commands in time; this is for a connection that says nothing.
        child.limit = threading.Timer(most + min(GRACE_S, most), child.kill)
        child.limit.daemon = True
        child.limit.start()
        with contextlib.suppress(BrokenPipeError), child.stdin:
            child.stdin.write(text)
        return child

    def end(self, child, action):
        with child.stdout:
            out = child.stdout.read()
        code = child.wait()
        child.limit.cancel()
        self.children.discard(child)
        try:
            reply = json.loads(out.splitlines()[-1])
            said, night = reply["said"], reply["night"]
        except (IndexError, KeyError, TypeError, ValueError):
            raise Broken(f"{self.name}: {action} ended with {code}: {self.lost or out[-300:]}") from None
        if code or night != self.night:
            raise Broken(f"{self.name}: {action} ended with {code} for the night {night}")
        if "refused" in said:
            raise Broken(f"{self.name}: {action} refused: {said['refused']}")
        return said

    def do(self, action, most=60, **given):
        return self.end(self.start(action, self.left(most), **given), action)

    def left(self, most):
        """The seconds that an action may take: `most`, or what is left of the block."""
        left = self.deadline - time.monotonic()
        if left < min(most, 5):
            raise Broken(f"{self.name}: the block's time is up")
        return min(most, left)

    def timed(self, action, most, **given):
        """An action with a limit of its own on the box."""
        most = self.left(most)
        return self.do(action, most, timeout=most, **given)

    def run(self, argv, most=600, **given):
        return self.timed("run", most, argv=argv, **given)

    def admin(self, *words, most=600):
        """The product's own command. One that changes the pair runs only while the setup on the box is this night's."""
        return self.timed("run" if words == ("status",) else "advise", most, argv=[*self.advisor, *words])

    def started(self):
        if (done := self.admin("start"))["exit"] != 0:
            raise Broken(f"{self.name}: start ended with {done['exit']}: {done['out'][-300:]}")

    def set_up(self, most=600):
        return self.timed("set_up", most, argv=[*self.advisor, "setup", "--half", str(self.half), "--peer", self.peer])

    def status(self, code=0, text="", most=None):
        return self.timed("wait_status", most or self.fixed["load_s"], status=[*self.advisor, "status"], code=code, text=text)

    def healthy(self):
        return self.status(text=advisor_pair_judge.HEALTHY[self.half])

    def snapshot(self):
        return self.do("snapshot", state=self.state, machine=self.machine, work=self.work, config=self.paths["settings"])

    def taken(self):
        return self.do("taken", path=self.paths["lock"])

    def look(self):
        return self.do("look", 120, paths=self.paths)

    def interface(self, other):
        return self.do("interface", address=self.address, peer=other.address)

    def turn(self, on):
        return self.do("turn", settings=self.paths["settings"], work=self.work, on=on)

    def engine(self, *words):
        return [self.paths["engine"], "--stage", str(self.half), "--stage-cuts", "24", "--manifest-sha256", self.kit["pin"], *words]

    def memory(self):
        return {"argv": self.engine("--mode", "inventory"), "env": SWITCH}

    def asking(self):
        asked, most = self.fixed["question"], self.left(900)
        body = {"model": "glm-5.3-advisor", "messages": [{"role": "user", "content": asked["text"]}], "max_tokens": asked["max_tokens"]}
        return self.start("ask", most, url=f"http://127.0.0.1:{self.fixed['front_port']}/v1/chat/completions", body=body, timeout=most)

    def ask(self):
        return self.end(self.asking(), "ask")

    def session(self):
        return self.do("hook", 330, argv=self.hook, state=self.state, work=self.work)

    def beat(self, quiet):
        """Tells the box each minute that this program is there. A box that has given the night up, or that has not answered for
        as long as it waits itself, is lost: what runs there is not waited for.
        """
        while not quiet.wait(self.fixed["beat_s"]):
            try:
                self.end(self.start("renew", 30), "renew")
                self.seen = time.monotonic()
            except Broken as error:
                if quiet.is_set():
                    return
                if "refused" in str(error) or time.monotonic() - self.seen > self.fixed["lease_s"]:
                    self.lost = f"the box is lost: {error}"
                    for child in list(self.children):
                        child.kill()
                    return


def program():
    return (HERE / "advisor_pair_box.py").read_text("utf-8")


class Night:
    box = Box

    def __init__(self, kit, records, fixed=None, path=None):
        self.kit, self.path, self.records, self.fixed = kit, path, Path(records), {**REAL, **(fixed or {})}
        mark = self.records / "night.json"
        self.id = json.loads(mark.read_text("utf-8"))["night"] if mark.exists() else None
        self.began = False  # whether this very program began the night: the records may be of one that still runs
        self.front, self.back = self.boxes = [self.box(kit, name, self.id, self.fixed) for name in BOXES]
        self.quiet = threading.Event()

    def keep(self, name, record):
        self.records.mkdir(parents=True, exist_ok=True)
        new = self.records / f"{name}.new"
        new.write_text(json.dumps({"night": self.id, "record": record}, indent=1), encoding="utf-8")
        new.replace(self.records / f"{name}.json")

    def read(self, name):
        return json.loads((self.records / f"{name}.json").read_text("utf-8"))["record"]

    def both(self, do):
        """The same on both boxes at the same time, by the box's name."""
        with ThreadPoolExecutor(2) as pool:
            return dict(zip(BOXES, pool.map(do, self.boxes), strict=True))

    def start(self, what):
        """Looks at both boxes, and only when nothing is in the way gives each its guard. Nothing else is changed here."""
        if self.records.exists() and any(self.records.iterdir()):
            raise Broken(f"{self.records} has the records of another night")
        for n, name in enumerate(BOXES):
            if not advisor_pair_judge.passed(n, verdict_of(self.kit[name])):
                raise Broken(f"{name}: its half alone has not passed")
        seen = self.both(Box.look)
        if taken := [name for name in BOXES if seen[name]["taken"]]:
            raise Busy(", ".join(f"{name}: {seen[name]['label']}" for name in taken))
        if said := [f"{name}: {what}" for name in BOXES for what in self.in_the_way(seen[name])]:
            raise Broken("nothing was started: " + "; ".join(said))
        self.claim(what)
        self.keep("kit", digests(self.kit, self.path, self.fixed))
        self.keep("halves", {box.name: verdict_of(self.kit[box.name]) for box in self.boxes})
        self.keep("reference", self.reference())
        self.keep("before", {name: got["before"] for name, got in self.both(self.begin).items()})
        for box in self.boxes:
            threading.Thread(target=box.beat, args=(self.quiet,), daemon=True).start()
        self.both(self.guarded)

    def claim(self, what):
        """The records are of one night: of two that start at the same time only one can make their first file."""
        name, record = secrets.token_hex(16), {"what": what, "began": time.time(), "return_s": self.fixed["return_s"]}
        self.records.mkdir(parents=True, exist_ok=True)
        try:
            with (self.records / "night.json").open("x", encoding="utf-8") as mark:
                json.dump({"night": name, "record": {"id": name, **record}}, mark, indent=1)
        except FileExistsError:
            raise Broken(f"{self.records} has the records of another night") from None
        self.id, self.began = name, True
        for box in self.boxes:
            box.night = name

    def in_the_way(self, seen):
        """What keeps a night from starting on a box."""
        before, programs, want = seen["before"], seen["programs"], {"engine": self.kit["engine_sha256"], "probe": self.kit["probe_sha256"]}
        said = [f"{name} is {programs[name]}, not {want[name]}" for name in want if programs[name] != want[name]]
        said += [] if seen["python"] >= [3, 11] else [f"Python {seen['python']} is older than 3.11"]
        said += ["the work folder is there already"] if seen["work"] else [] if seen["above"] else ["the folder of the work or of the lock is not there"]
        said += [f"the pack is {seen['pack']}, not {self.kit['pin']}"] if self.fixed["pack_there"] and seen["pack"] != self.kit["pin"] else []
        system = before["system"]
        there = {"an advisor's service": system["service"], "its firewall rule": system["rules"], "a running stage": system["programs"] or seen["running"],
                 "another night's guard": before["guard"], "an advisor's setup": before["state"] or before["machine"]}  # fmt: skip
        return said + [f"{what} is there already" for what, found in there.items() if found]

    def begin(self, box):
        fixed = {name: self.fixed[name] for name in ("lease_s", "night_s", "tick_s", "back_s")}
        given = {"work": box.work, "night": self.id, "label": self.kit["label"], "paths": box.paths, "advisor": box.advisor, "program": program()}
        got = box.do("begin", 180, **given, **fixed)
        box.seen = time.monotonic()
        return got

    def guarded(self, box):
        """Waits for the guard's first look: before that nothing on the box would bring it back."""
        end = time.monotonic() + 3 * self.fixed["tick_s"]
        while not box.do("renew", 30)["ticked"]:
            if time.monotonic() > end:
                raise Broken(f"{box.name}: the guard does not run")
            time.sleep(1)

    def block(self, name):
        """One block: both locks, its work, and both locks back, all within its own minutes. What became of each is a record."""
        began, held, code, back = time.monotonic(), [], 1, {}
        said = {"failed": "it did not come to its end", "locks": back, "why": []}
        limit = advisor_pair_judge.MINUTES[name] * 60
        for box in self.boxes:
            box.deadline = began + limit - GIVE_BACK_S
        try:
            # The pair is stopped in every pause, so its removal needs no GPU and waits for nobody who has taken a box.
            if name != "remove" and (taken := [box for box, got in self.both(Box.taken).items() if got["taken"]]):
                said["failed"], code = f"{' and '.join(taken)} taken", TAKEN
            else:
                for box in self.boxes:
                    if not box.do("take")["taken"]:
                        held.append(box)
                    elif name == "remove":
                        back[box.name] = "another's"  # never taken, so not given back either
                    else:
                        said["failed"], code = f"{box.name} is taken", TAKEN
                        break
                else:
                    getattr(self, name)()
                    said["failed"], code = None, 0
            if code == TAKEN:
                print(f"{said['failed']}; {name} was not started")
        except (Broken, OSError, ValueError, KeyError, TypeError) as error:
            said["failed"] = f"{type(error).__name__} {error}"
            print(f"{name}: broken off: {said['failed']}")
        finally:
            for box in held:
                box.deadline = min(time.monotonic(), began + limit - GIVE_BACK_S) + GIVE_BACK_S
            with ThreadPoolExecutor(2) as pool:
                given = pool.map(lambda box: self.give(box, name not in ("link", "remove"), said["why"]), held)
                back.update(zip((box.name for box in held), given, strict=True))
            self.took(name, began, said)
        if not all(back.values()):
            code = 1
        if code != TAKEN:
            print(f"{name}: {'done' if not code else 'BROKEN OFF'} after {(time.monotonic() - began) / 60:.1f} minutes", flush=True)
        return code

    def took(self, name, began, said):
        blocks = self.read("blocks") if (self.records / "blocks.json").exists() else {}
        self.keep("blocks", {**blocks, name: {"minutes": round((time.monotonic() - began) / 60, 4), **said}})

    def give(self, box, stop, why):
        """Whether the pair is stopped on the box and its lock is given back. A lock that stays says that the box is not free."""
        try:
            if box.timed("give", GIVE_BACK_S - 2 * GRACE_S, stop=stop)["released"] is True:
                return True
            why.append(f"{box.name}: NOT GIVEN BACK: the lock is not this night's")
        except (Broken, OSError, ValueError, KeyError, TypeError) as error:
            why.append(f"{box.name}: NOT GIVEN BACK: {error}")
        print(why[-1])
        return False

    def link(self):
        """That the switch is off by itself, and the cable between the boxes. No GPU."""
        front, back = self.front, self.back
        keys = self.both(lambda box: box.do("key", work=box.work, name="probe.key")["public"])
        self.both(lambda box: box.do("write", path=box.path(box.work, "peers"), text=keys[BOXES[1 - box.half]]))
        self.keep("switch off", self.both(self.switched_off))
        here, there = ([box.paths["probe"], word, "--key", box.path(box.work, "probe.key"), "--peers", box.path(box.work, "peers")]
                       for box, word in zip(self.boxes, ("check", "serve"), strict=True))  # fmt: skip
        until, listen = back.path(back.work, "probe.done"), f"{back.address}:{self.kit['probe_port']}"
        most, ask = back.left(600), [word for name, value in advisor_pair_judge.PROBE.items() for word in (f"--{name}", str(value))]
        before = self.both(lambda box: box.interface(self.boxes[1 - box.half]))
        serving = back.start("serve", most, argv=[*there, "--listen", listen], until=until, timeout=most)
        try:
            print("link probe:", serving.stdout.readline().strip())
            self.keep("link", front.run([*here, "--to", self.fixed["probe_to"] or listen, "--json", *ask], most))
            after = self.both(lambda box: box.interface(self.boxes[1 - box.half]))
            self.keep("interface", {name: {"before": before[name], "after": after[name]} for name in BOXES})
        finally:
            back.do("write", path=until, text="")
            back.end(serving, "the probe")

    def switched_off(self, box):
        box.turn(False)
        before = box.snapshot()
        done = box.set_up()
        return {"before": before, "setup": done, "after": box.snapshot()}

    def setup(self):
        """The product's own three commands, and then its own word on both boxes."""
        self.both(lambda box: box.turn(True))
        done = {}
        for name, box in (("front first", self.front), ("back", self.back), ("front again", self.front)):
            done[name] = box.set_up(most=3600)
            self.keep("setup", done)
        if any(done[name]["exit"] != 0 for name in ("back", "front again")):  # one that ran out of time has no exit
            raise Broken("setup: " + "".join(done[name][text] for name in ("back", "front again") for text in ("out", "err")))
        # The back half is ready before the front half has connected, so it is asked last.
        self.keep("health", {box.name: box.healthy() for box in self.boxes})
        self.keep("stage", self.both(lambda box: box.do("stage", 300, machine=box.machine)))

    def answer(self):
        """The reference's question to the engine itself: the back half as the service runs it, the front half by hand."""
        front, back, reference = self.front, self.back, self.reference()
        back.started()
        back.status()
        link = [front.path(front.machine, "link", name) for name in ("link.key", "link.peers")]
        argv = front.engine("--mode", "drive", "--ckpt", front.path(front.state, "model"), "--peer", f"{back.address}:{self.fixed['link_port']}",
                            "--link-key", link[0], "--link-peers", link[1])  # fmt: skip
        job = {"tokens": reference["tokens"], "max_new": reference["max_new"]}
        self.keep("job", job)
        self.keep("answer", front.timed(
            "answer", 3600, argv=argv, env=SWITCH, log=front.path(front.work, "drive.log"), jobs=[{"id": n, **job} for n in ("first", "second")],
            reference={"ids": reference["ids"], "gaps": reference["gaps"]}, memory=front.memory(), limit=advisor_pair_judge.GAP, step=STEP))  # fmt: skip
        said = self.read("answer")
        self.keep("memory", {"front": said["memory"], "back": back.run(**back.memory())})

    def loss(self):
        """The product's own way: a question, the same one with the back half lost in it, a session, and the way back."""
        front, back = self.front, self.back
        self.both(Box.started)
        self.both(Box.healthy)
        lost, said = {"before": front.ask()}, {}
        began = time.monotonic()
        asked = front.asking()
        if not asked.stdout.readline().startswith('{"sent"'):
            raise Broken("the question was not sent")
        lost["sent_s"] = time.monotonic() - began

        def during():
            try:
                said["during"] = front.end(asked, "ask")
            except Broken as error:
                said["during"] = {"status": None, "body": str(error)}
            said["ended_s"] = time.monotonic() - began

        asking = threading.Thread(target=during)
        asking.start()
        asking.join(self.fixed["lose_after_s"])
        lost["open"], lost["killed_s"] = asking.is_alive(), time.monotonic() - began
        lost["kill"] = back.do("lose", program=back.paths.get("process", back.paths["engine"]))
        lost["acked_s"] = time.monotonic() - began
        asking.join()
        status = front.status(1, advisor_pair_judge.WITHOUT, most=advisor_pair_judge.STATUS_WITHIN_S)
        self.keep("lost", {**lost, **said, "status": status, "status_s": status["waited"]})
        self.keep("hook lost", front.session())
        start = back.admin("start")
        there = back.healthy()
        self.keep("recovery", {"start": start, "back": there, "front": front.healthy(), "after": front.ask()})

    def remove(self):
        """The product's own removal. That the boxes are as they were is the box's own work, after this block."""
        self.keep("removed", self.both(lambda box: {"remove": box.admin("remove", most=180), "status": box.admin("status", most=60)}))
        self.keep("hook removed", self.front.session())

    def home(self, why, ask=True):
        """Both boxes back as they were, by this program or by their own guards; whether they are, and what each says."""
        end, came = time.monotonic() + self.fixed["return_s"] + 2 * self.fixed["tick_s"], {}

        def back(box):
            box.lost, box.deadline, said = None, end, "nothing"
            while time.monotonic() < end:
                try:
                    # A box answers this in any state. Its own way back is never made twice at the same time.
                    said = box.do("bring_back", 600, why=why) if ask else box.do("outcome", 60)
                    if said["state"] in ("returned", "stuck"):
                        break
                except (Broken, OSError) as error:
                    if "no night has this box" in str(error):
                        return {"state": "nothing", "left": [], "why": "no night has this box"}
                    # What the box said before stays: it is more than that it cannot be asked now.
                    said = said if isinstance(said, dict) else str(error)
                    if "another night has this box" in str(error):
                        break
                time.sleep(min(10, self.fixed["tick_s"]))
            came[box.name] = time.monotonic()
            return said if isinstance(said, dict) else {"state": "not seen", "left": ["unknown"], "why": said}

        began = time.monotonic()
        said = self.both(back)
        if all(got["state"] == "nothing" for got in said.values()):
            return True  # both were collected before: what was seen of them then stays
        # A box that was collected before says nothing now: what it said then stays.
        kept = self.read("returned") if (self.records / "returned.json").exists() else {}
        self.keep("returned", {name: kept.get(name, got) if got["state"] == "nothing" else got for name, got in said.items()})
        self.keep("alone", {name: round(at - began, 1) for name, at in came.items()})
        whole = all(got["state"] in ("returned", "nothing") and got["left"] == [] for got in said.values())
        for box in self.boxes:
            box.deadline = time.monotonic() + 300
            if said[box.name]["state"] == "returned":
                box.do("clean")
            elif said[box.name]["state"] != "nothing":
                print(f"{box.name}: NOT AS BEFORE, and its lock stays: {json.dumps(said[box.name])[:600]}")
            if said[box.name]["state"] == "returned" and said[box.name]["left"]:
                print(f"{box.name}: the night has left it; not as before, by somebody else: {said[box.name]['left']}")
        self.keep("after", {name: got["before"] for name, got in self.both(Box.look).items()})
        return whole

    def reference(self):
        return json.loads(Path(self.fixed["reference"]).read_text("utf-8"))

    def bring_home(self, why, **how):
        try:
            return self.home(why, **how)
        except (Broken, OSError, ValueError, KeyError) as error:
            print(f"NOT AS BEFORE: {type(error).__name__} {error}")
            return False

    def begun(self, what):
        """Starts the night: 0, 1 when it was refused, or 75 when a box is taken."""
        try:
            self.start(what)
        except Busy as busy:
            print(f"taken: {busy}; nothing was started")
            return TAKEN
        except (Broken, OSError, ValueError, KeyError, TypeError) as error:
            print(f"REFUSED: {type(error).__name__} {error}")
            if self.began:  # a box may have its guard already; a night that another program began is not touched
                self.quiet.set()
                self.bring_home("the start was refused")
            return 1
        return 0

    def all(self):
        if code := self.begun("all"):
            return code
        for name in ("link", "setup", "answer", "loss"):
            code = self.block(name) or self.gate(name)
            if code:
                break
            time.sleep(self.fixed["pause_s"])
        # A lane that took a box in the pause has the GPU, which a removal does not need: the pair is stopped in every pause.
        code = (self.block("remove") and 1) or (code and 1)
        self.quiet.set()
        code = int(not self.bring_home("the night was over")) or code
        end = advisor_pair_judge.main(self.records)
        return code or end

    def gate(self, name):
        """What must hold before the next block may start: the cable's numbers before a half is loaded."""
        records = {name: self.read(name) for name in ("kit", "halves", "interface", "link", "switch off")} if name == "link" else {}
        said = advisor_pair_judge.judge(records, advisor_pair_judge.GATE if records else ())
        missed = {rule: what for rule, (holds, what) in said.items() if not holds}
        if missed:
            print(f"after {name}: {missed}; no half is loaded")
        return int(bool(missed))

    def trial(self):
        if code := self.begun("trial"):
            return code
        code = self.block("link")
        self.quiet.set()
        print("silent from now on; each box has to come back by itself", flush=True)
        code = int(not self.bring_home("", ask=False)) or code
        end = advisor_pair_judge.main(self.records)
        return code or end

    def bring(self):
        """For a night whose controlling host went away, or whose box said that it is stuck."""
        whole = self.bring_home("a person asked for it")
        print("both boxes are as before" if whole else "NOT AS BEFORE: see above")
        return int(not whole)


def main(path, records, what):
    kit, said = check(path)
    if said:
        print("REFUSED: " + "\n  ".join(said))
        return 1
    if what == "check":
        print("the settings are whole")
        for name, value in digests(kit, path, REAL).items():
            print(f"  {name} {value}")
        return 0
    for name in BOXES:
        kit[name]["verdict"] = str(Path(path).parent / kit[name]["verdict"])
    night = Night(kit, records, path=path)
    return {"all": night.all, "trial": night.trial, "remove": night.bring}[what]()


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("check", "trial", "all", "remove"):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
