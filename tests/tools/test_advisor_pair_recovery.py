"""The advisor pair's night on two small stand-in boxes (pair_boxes.py): what must not start, and that each box comes back.

The cuts are made at five places of a night: the controlling host is killed, the connection to a box is lost, a box restarts,
and the night's time is up. After each, both boxes must be as before, and nobody helps. A test waits for what happens, not for a time.
"""

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
import advisor_pair_box as box  # noqa: E402
import advisor_pair_judge as judge  # noqa: E402
import advisor_pair_night as night  # noqa: E402
import pair_boxes as boxes  # noqa: E402
from test_advisor_pair_night import good  # noqa: E402

MOST_S = 480  # only a night that hangs is waited for so long


def controller(folder, what="all"):
    out = Path(folder, f"{what}.log").open("w")
    return subprocess.Popen([sys.executable, "-B", str(HERE / "pair_boxes.py"), "night", str(folder), what], stdout=out, stderr=out, start_new_session=True)


def quietly(do):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        return do(), said.getvalue()


def left_on(root):
    """What is not as before on a box, looked at from outside the kit."""
    root, said = Path(root), []
    if not (root / "config.toml").exists() or (root / "config.toml").read_bytes() != boxes.SETTINGS:
        said.append("settings")
    if json.loads((root / "system.json").read_text()) != {"service": 0, "rules": [], "programs": 0}:
        said.append("system")
    said += [name for name in ("machine", "lanes/box", "work/armed") if (root / name).exists()]
    engine = str(root / "engine").encode()
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):
            said += ["program"] if entry.read_bytes().startswith(engine + b"\0") else []
    return said


class Folder(unittest.TestCase):
    def setUp(self):
        made = tempfile.TemporaryDirectory()
        self.addCleanup(made.cleanup)
        self.folder = Path(made.name).resolve()

    def tearDown(self):
        for name in judge.BOXES:
            boxes.end_all(self.folder / name)

    def asked(self):
        return [name for name in judge.BOXES if (self.folder / name / "asked.log").exists()]

    def refused(self, code=1):
        got, said = quietly(boxes.night_of(self.folder).all)
        self.assertEqual(got, code, said)
        self.assertEqual(self.asked(), [])
        for name in judge.BOXES:
            self.assertFalse((self.folder / name / "work/hold.json").exists())
        return said


class Before(Folder):
    """What is in the way is found before anything is changed on either box."""

    def test_a_box_that_is_taken_leaves_both_alone(self):
        boxes.make(self.folder)
        box.lock(self.folder / "back/lanes/box", "another-run")
        self.assertIn("back: another-run", self.refused(75))
        self.assertEqual((self.folder / "back/lanes/box/label.txt").read_text(), "another-run")
        self.assertFalse((self.folder / "front/lanes/box").exists())

    def test_a_half_that_has_not_passed_alone(self):
        boxes.make(self.folder)
        with (self.folder / "back/verdict.txt").open("a") as text:
            text.write("VERDICT stage 1: MISS rows\n")
        self.assertIn("its half alone has not passed", self.refused())

    def test_a_folder_that_is_there_is_somebody_elses(self):
        boxes.make(self.folder)
        (self.folder / "front/work").mkdir()
        (self.folder / "front/work/preexisting").write_text("before")
        self.assertIn("the work folder is there already", self.refused())
        box.clean(self.folder / "front/work")
        self.assertEqual((self.folder / "front/work/preexisting").read_text(), "before")

    def test_an_advisor_that_is_there(self):
        boxes.make(self.folder)
        (self.folder / "back/system.json").write_text(json.dumps({"service": 1, "rules": ["Ragon-Advisor-Link"], "programs": 0}))
        said = self.refused()
        self.assertIn("back: an advisor's service is there already", said)

    def test_another_program(self):
        boxes.make(self.folder)
        with (self.folder / "back/engine").open("ab") as program:
            program.write(b"x")
        self.assertIn("back: engine is", self.refused())

    def test_another_pack(self):
        boxes.make(self.folder)
        (self.folder / "back/state/model/manifest.json").write_text("{}")
        self.assertIn("back: the pack is", self.refused())

    def test_a_night_would_start_here(self):
        boxes.make(self.folder)
        made = boxes.night_of(self.folder)
        seen = made.both(night.Box.look)
        self.assertEqual({name: (made.in_the_way(seen[name]), seen[name]["taken"]) for name in judge.BOXES}, {name: ([], False) for name in judge.BOXES})

    def test_the_records_of_another_night(self):
        boxes.make(self.folder)
        (self.folder / "records").mkdir()
        (self.folder / "records/link.json").write_text("{}")
        self.assertIn("another night", self.refused())


class Settings(Folder):
    def kit(self, change=None):
        boxes.make(self.folder)
        path = self.folder / "kit.json"
        kit = json.loads(path.read_text())
        kit["back"]["reach"] = ["ssh", "back"]
        if change:
            change(kit)
        path.write_text(json.dumps(kit))
        return night.check(path)[1]

    def test_a_whole_kit(self):
        self.assertEqual(self.kit(), [])
        self.assertEqual(quietly(lambda: night.main(self.folder / "kit.json", "-", "check"))[0], 0)

    def test_no_kit(self):
        self.assertEqual(quietly(lambda: night.main(self.folder / "none.json", "-", "check"))[0], 1)

    def test_what_would_redirect_the_night(self):
        for name in ("reference", "pause_s", "load_s", "link_port", "front_port", "question", "probe_to", "lose_after_s", "lease_s"):
            self.assertEqual(self.kit(lambda kit, name=name: kit.update({name: 1})), [f"kit: {name} is unknown"])
            self.folder = self.folder / "n"
        self.assertEqual(self.kit(lambda kit: kit["front"].update(interface=["true"])), ["front: interface is unknown"])

    def test_what_is_missing_or_not_filled(self):
        for n, (change, said) in enumerate((
            (lambda kit: kit.pop("pin"), "kit: pin is missing"),
            (lambda kit: kit.update(engine_sha256="FILL: its SHA-256"), "kit: fill engine_sha256"),
            (lambda kit: kit.update(probe_sha256="ab"), "kit: probe_sha256 is no SHA-256"),
            (lambda kit: kit.update(probe_port=7611), "kit: probe_port 7611"),
            (lambda kit: kit["back"].update(address=kit["front"]["address"]), "front and back have the same address"),
            (lambda kit: kit["back"].update(verdict_sha256="0" * 64), "back: verdict.txt is not the one that the kit names"),
            (lambda kit: kit["back"].update(verdict=kit["front"]["verdict"]), "back: its half alone has not passed"),
        )):  # fmt: skip
            self.folder = self.folder / str(n)
            self.assertIn(said, self.kit(change))


class TheBox(Folder):
    """One box's own actions."""

    def switched(self, before):
        settings, work = self.folder / "made/here/config.toml", self.folder / "work"
        work.mkdir()
        if before is not None:
            settings.parent.mkdir(parents=True)
            settings.write_bytes(before)
        box.turn(settings, work, False)
        box.turn(settings, work, True)
        self.assertIn("advisor_windows_pair = true", settings.read_text())
        return settings, work

    def test_the_settings_come_back_as_they_were(self):
        for n, before in enumerate((b"", b"[server]\r\nport = 1", b"[features]\nadvisor_windows_pair = false\nother = true\n")):
            self.folder = self.folder / str(n)
            self.folder.mkdir()
            settings, work = self.switched(before)
            self.assertEqual(box.restore(settings, work), {"kept": True, "foreign": False})
            self.assertEqual(settings.read_bytes(), before)

    def test_settings_that_were_not_there_go_with_their_folders(self):
        settings, work = self.switched(None)
        box.restore(settings, work)
        self.assertFalse((self.folder / "made").exists())

    def test_what_somebody_else_wrote_since_then_stays(self):
        settings, work = self.switched(b"")
        settings.write_text("mine")
        self.assertTrue(box.restore(settings, work)["foreign"])
        self.assertEqual(settings.read_text(), "mine")

    def test_a_write_that_was_cut_off_is_undone(self):
        for on in (False, True):
            settings, work = self.switched(b"[server]\n")
            record, whole = box.load(work / "settings.json"), settings.read_bytes().replace(b"true", str(on).lower().encode())
            for at in (0, 12, len(whole)):  # as the box's record is while the night writes
                box.save(work / "settings.json", {**record, "writing": box.text64(whole)})
                settings.write_bytes(whole[:at])
                self.assertFalse(box.restore(settings, work)["foreign"])
                self.assertEqual(settings.read_bytes(), b"[server]\n")
            self.folder = self.folder / "n"
            self.folder.mkdir()

    def test_an_edit_between_two_switches_stays(self):
        for n, before in enumerate((None, b"", b"[server]\nport = 1\n")):
            for m, edit in enumerate((b"# mine\n", b"", b"[server]\n", None)):
                if edit == before:
                    continue
                folder = self.folder / f"{n}{m}"
                (folder / "work").mkdir(parents=True)
                settings, work = folder / "config.toml", folder / "work"
                if before is not None:
                    settings.write_bytes(before)
                box.turn(settings, work, False)
                settings.unlink() if edit is None else settings.write_bytes(edit)
                with contextlib.suppress(box.Refused):
                    box.turn(settings, work, True)
                self.assertEqual(settings.read_bytes() if settings.exists() else None, edit, (before, edit))
                self.assertTrue(box.restore(settings, work)["foreign"], (before, edit))
                self.assertEqual(settings.read_bytes() if settings.exists() else None, edit, (before, edit))

    def test_the_lock_of_somebody_else_is_never_given_back(self):
        path = self.folder / "lock"
        self.assertFalse(box.lock(path, "kit", "one")["taken"])
        self.assertTrue(box.lock(path, "kit", "two")["taken"])
        for label, name in (("other", "one"), ("kit", "two"), ("kit", None)):
            self.assertFalse(box.unlock(path, label, name)["released"])
        (path / "night.txt").rename(path / "away")  # a lock whose night cannot be read
        self.assertFalse(box.unlock(path, "kit", "one")["released"])
        (path / "away").rename(path / "night.txt")
        self.assertTrue(box.unlock(path, "kit", "one")["released"])
        self.assertEqual(list(self.folder.iterdir()), [])
        path.mkdir()  # a folder without a label, as somebody makes it who has not come to that yet
        self.assertTrue(box.lock(path, "kit", "one")["taken"])
        self.assertFalse(box.unlock(path, "kit", "one")["released"])

    def test_a_connection_that_says_nothing_ends_with_its_action(self):
        kit = boxes.make(self.folder)
        kit["front"]["reach"] = [sys.executable, "-c", "import sys, time; sys.stdin.read(); time.sleep(20)"]
        began = time.monotonic()
        with self.assertRaises(night.Broken):
            night.Box(kit, "front").run(["unused"], most=0.3)
        self.assertLess(time.monotonic() - began, 1)

    def test_a_windows_program_that_is_just_ending_has_no_path(self):
        with mock.patch.object(box, "WINDOWS", new=True), mock.patch.object(box, "powershell", return_value="12 4 99 C:\\a\\e.exe\n13 4 98 "):
            self.assertEqual(box.processes("C:\\a\\e.exe"), [12])

    def test_a_status_that_is_cut_off_at_the_end_does_not_hide_the_one_before(self):
        slow = f"import sys, time; from pathlib import Path; p = Path({str(self.folder / 'n')!r}); time.sleep(30 * p.exists()); p.touch(); print('not ready'); sys.exit(1)"
        said = box.wait_status([sys.executable, "-c", slow], 1.5, 0, "ready, and")
        self.assertEqual((said["exit"], said["out"]), (1, "not ready\n"))

    def test_a_clock_that_was_set_does_not_keep_a_box(self):
        now = time.time()
        held = {"heard": now, "lease_s": 300, "ends": now + 9999}
        self.assertIsNone(box.overdue(held))
        self.assertTrue(box.overdue({**held, "heard": now - 301}))
        self.assertTrue(box.overdue({**held, "heard": now + 3600}))
        self.assertTrue(box.overdue({**held, "ends": now - 1}))


# Where a night is cut, how a test sees that it is there, and which box hangs there.
PLACES = {
    "with the locks just taken": (None, lambda f: all((f / name / "lanes/box").exists() for name in judge.BOXES)),
    "with the switch set": (None, lambda f: all((f / name / "work/settings.json").exists() for name in judge.BOXES)),
    "in setup": (("back", "in setup"), lambda f: (f / "back/hangs").exists()),
    "in the answer": (("back", "in start"), lambda f: (f / "back/hangs").exists()),
    "in the removal": (("front", "in remove"), lambda f: (f / "front/hangs").exists()),
}


def cut_night(root, place, cut, slow=None):
    """One night with one cut. What is left on each box when they say that they are back, and how long that took. With `slow`
    each command comes to its box so many seconds late, up to the cut.
    """
    hang, there = PLACES[place]
    boxes.make(root, boxes.PATIENT)
    if hang:
        (root / hang[0] / "fault").write_text(hang[1])
    for name in judge.BOXES if slow else ():
        (root / name / "slow").write_text(str(slow))
    host = controller(root)
    said = {"reached": boxes.until(lambda: there(root), MOST_S)}
    for name in judge.BOXES:
        (root / name / "slow").unlink(missing_ok=True)
    began, hit = time.monotonic(), hang[0] if hang else "front"
    boxes.cut_off(root, cut, host, hit, lapsed=True)
    said["back"] = boxes.until(lambda: boxes.home(root), MOST_S)
    said["seconds"] = round(time.monotonic() - began, 1)
    said["left"] = {name: left_on(root / name) for name in judge.BOXES}
    (root / hit / "cut").unlink(missing_ok=True)
    said["exit"] = host.wait(MOST_S)
    # The person who comes back finds nothing to do but to collect.
    said["remove"] = quietly(boxes.night_of(root).bring)[0]
    said["work"] = [name for name in judge.BOXES if (root / name / "work").exists()]
    said["log"] = (root / "all.log").read_text()[-1500:]
    for name in judge.BOXES:
        boxes.end_all(root / name)
    return said


class Cuts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        made = tempfile.TemporaryDirectory()
        cls.addClassCleanup(made.cleanup)
        with ThreadPoolExecutor(10) as pool:
            cls.nights = {
                (place, cut): pool.submit(cut_night, Path(made.name).resolve() / f"{n}{m}", place, cut) for n, place in enumerate(PLACES) for m, cut in enumerate(boxes.CUTS)
            }

    def test_each_box_comes_back_by_itself(self):
        for name, night in self.nights.items():
            with self.subTest(name):
                got = night.result()
                self.assertTrue(got["reached"], got)
                self.assertTrue(got["back"], got)
                self.assertEqual(got["left"], {"front": [], "back": []}, got)
                self.assertNotEqual(got["exit"], 0, got)

    def test_what_is_left_is_only_to_be_collected(self):
        for name, night in self.nights.items():
            with self.subTest(name):
                got = night.result()
                self.assertEqual((got["remove"], got["work"]), (0, []), got)


class SlowHost(Folder):
    def test_a_night_on_a_slow_host_is_cut_where_the_test_says(self):
        """ragon-tracker #4293: the machine that runs the tests can need longer for one command than a guard's short lease."""
        got = cut_night(self.folder / "night", "with the locks just taken", boxes.CUTS[0], slow=boxes.FAST["lease_s"] + 1)
        self.assertTrue(got["reached"] and got["back"], got)
        self.assertEqual((got["left"], got["remove"], got["work"]), ({"front": [], "back": []}, 0, []), got)


class Nights(Folder):
    def test_the_trial_shows_that_the_boxes_come_back_alone(self):
        boxes.make(self.folder)
        code, said = quietly(boxes.night_of(self.folder).trial)
        self.assertEqual(code, 0, said)
        self.assertIn("VERDICT PASS of the trial", said)
        self.assertEqual([left_on(self.folder / name) for name in judge.BOXES], [[], []])
        self.assertFalse((self.folder / "front/work").exists())

    def test_a_night_that_is_broken_off_brings_the_boxes_back_before_it_ends(self):
        boxes.make(self.folder)
        (self.folder / "back/fault").write_text("a stop that fails")
        code, said = quietly(boxes.night_of(self.folder).all)
        self.assertEqual(code, 1, said)
        self.assertIn("setup: BROKEN OFF", said)
        self.assertEqual([left_on(self.folder / name) for name in judge.BOXES], [[], []])
        self.assertFalse((self.folder / "front/work").exists() or (self.folder / "back/work").exists())

    def running(self):
        """A night whose front box runs a long command: the asking process on the box, and the command's id."""
        boxes.make(self.folder)
        made, work = boxes.night_of(self.folder), self.folder / "front/work"
        self.addCleanup(made.quiet.set)
        self.assertEqual(quietly(lambda: made.begun("all"))[0], 0)
        asking = made.front.start("run", argv=["sleep", "300"])
        self.addCleanup(asking.stdout.close)
        self.assertTrue(boxes.until(lambda: list(work.glob("child-*.json")), 10))
        return work, int(next(work.glob("child-*.json")).stem.removeprefix("child-"))

    def test_a_command_ends_when_the_box_is_no_longer_the_nights(self):
        work, pid = self.running()
        with box.alone(work):
            box.save(work / "hold.json", {**box.hold_of(work), "state": "stuck"})  # in this state the guard does nothing
        self.assertTrue(boxes.until(lambda: boxes.born(pid) is None, 5))

    def test_a_command_whose_asking_process_was_killed_is_ended_too(self):
        work, pid = self.running()
        asking = int(Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()[1])
        os.kill(asking, signal.SIGKILL)
        self.assertIsNotNone(boxes.born(pid))
        self.assertEqual(box.bring_back(work, box.hold_of(work)["night"], "test")["state"], "returned")
        self.assertTrue(boxes.until(lambda: boxes.born(pid) is None, 5))

    def one_block(self, fault):
        """The setup on two boxes with a fault on one."""
        boxes.make(self.folder)
        made = boxes.night_of(self.folder)
        self.addCleanup(made.quiet.set)
        (self.folder / "back/fault").write_text(fault)
        self.assertEqual(quietly(lambda: made.begun("all"))[0], 0)
        return made, *quietly(lambda: made.block("setup"))

    def test_a_stop_that_fails_keeps_the_lock_and_the_block_fails(self):
        made, code, said = self.one_block("a stop that fails")
        self.assertEqual(code, 1)
        self.assertIn("back: NOT GIVEN BACK: back: give refused: the stage did not stop", said)
        self.assertEqual([(self.folder / name / "lanes/box").exists() for name in judge.BOXES], [False, True])
        # The way back does not need the stop: it ends the program, removes the pair, and only then gives the lock back.
        made.quiet.set()
        self.assertTrue(quietly(lambda: made.home("test"))[0])
        self.assertEqual([left_on(self.folder / name) for name in judge.BOXES], [[], []])

    def test_a_removal_is_tried_again(self):
        made, _, _ = self.one_block("a removal that fails twice")
        made.quiet.set()
        self.assertTrue(quietly(lambda: made.home("test"))[0])
        self.assertGreaterEqual((self.folder / "back/asked.log").read_text().count("remove"), 3)

    def test_a_box_that_cannot_come_back_keeps_its_lock_and_says_so(self):
        made, _, _ = self.one_block("a removal that fails")
        self.assertEqual(quietly(lambda: made.block("answer"))[0], 0)
        work = self.folder / "back/work"
        with box.alone(work):  # as if its time for the way back were nearly over
            box.save(work / "hold.json", {**box.hold_of(work), "spent": 480})
        box.take(work, made.id)
        made.quiet.set()
        whole, said = quietly(lambda: made.home("test"))
        self.assertFalse(whole)
        self.assertIn("back: NOT AS BEFORE, and its lock stays", said)
        self.assertTrue((self.folder / "back/lanes/box").exists())
        self.assertEqual(left_on(self.folder / "front"), [])
        # Once the fault is gone, a person's `remove` brings it back.
        (self.folder / "back/fault").write_text("")
        self.assertEqual(quietly(boxes.night_of(self.folder).bring)[0], 0)
        self.assertEqual(left_on(self.folder / "back"), [])

    def way_back(self, fault):
        """A controlling host that is killed in setup, on boxes with a thirtieth of the real times: what the back box says, and when."""
        real = night.REAL
        less = {name: real[name] / 30 for name in ("beat_s", "lease_s", "tick_s", "back_s", "return_s")}
        self.assertLessEqual(real["lease_s"] + real["tick_s"] + real["back_s"] + real["beat_s"], real["return_s"])
        boxes.make(self.folder, less)
        (self.folder / "back/fault").write_text(fault)
        host, work = controller(self.folder), self.folder / "back/work"
        self.assertTrue(boxes.until(lambda: json.loads((self.folder / "back/system.json").read_text())["programs"], 60))
        boxes.cut_off(self.folder, boxes.CUTS[0], host, "back")
        began = time.monotonic()
        host.wait()
        self.assertTrue(boxes.until(lambda: box.hold_of(work)["state"] in ("returned", "stuck"), 2 * less["return_s"]))
        self.assertLess(time.monotonic() - began, less["return_s"])
        return box.hold_of(work)["state"]

    def test_a_box_whose_removal_fails_twice_is_back_in_time(self):
        self.assertEqual(self.way_back("a removal that fails twice"), "returned")
        self.assertEqual(left_on(self.folder / "back"), [])

    def test_a_box_that_cannot_come_back_says_so_in_time(self):
        self.assertEqual(self.way_back("a removal that fails"), "stuck")

    def test_a_lock_that_names_no_night_is_not_given_back(self):
        boxes.make(self.folder)
        for name in judge.BOXES:
            box.lock(self.folder / name / "lanes/box", "stand-in")
        self.assertEqual(quietly(boxes.night_of(self.folder).bring)[0], 0)
        self.assertEqual([(self.folder / name / "lanes/box").exists() for name in judge.BOXES], [True, True])

    def test_a_setup_that_ran_out_of_time_is_no_success(self):
        boxes.make(self.folder)
        made = boxes.night_of(self.folder)
        made.id, no_end = "n", {"exit": None, "out": "", "err": "", "seconds": 1.0}
        for one in made.boxes:
            one.turn, one.set_up = lambda _: None, lambda **_: no_end
            one.healthy = one.do = lambda *_, **__: self.fail("it went on")
        with self.assertRaises(night.Broken):
            made.setup()


class SecondStart(Folder):
    """#4033: a start that is refused gives back what it took itself, and nothing of a night that runs."""

    def of(self):
        """All that says that the first night still has its boxes. The guard's own looks and the controller's go on."""
        found = {str(path.relative_to(self.folder)): path.read_bytes() for path in (self.folder / "records").rglob("*") if path.is_file()}
        for name in judge.BOXES:
            hold = box.hold_of(self.folder / name / "work")
            found[name] = hold and {part: value for part, value in hold.items() if part != "heard"}
            found[f"{name} lock"] = box.text_of(self.folder / name / "lanes/box/night.txt")
            found[f"{name} guard"] = (self.folder / name / "work/armed").exists()
        return found

    def test_a_second_start_leaves_the_first_night_alone(self):
        boxes.make(self.folder)
        first = boxes.night_of(self.folder)
        self.addCleanup(first.quiet.set)
        self.assertEqual(quietly(lambda: first.begun("trial"))[0], 0)
        self.assertEqual([one.do("take") for one in first.boxes], [{"taken": False}] * 2)
        before = self.of()
        self.assertEqual([before[f"{name} lock"] for name in judge.BOXES], [first.id] * 2)
        for what in ("trial", "all"):
            code, said = quietly(getattr(boxes.night_of(self.folder), what))
            self.assertEqual(code, 1, said)
            self.assertIn("another night", said)
            self.assertEqual(self.of(), before)
        # The night's own way back, also from another program that has its records, still works.
        first.quiet.set()
        self.assertEqual(quietly(boxes.night_of(self.folder).bring)[0], 0)
        self.assertEqual([left_on(self.folder / name) for name in judge.BOXES], [[], []])

    def test_of_two_starts_at_the_same_time_one_has_the_records(self):
        boxes.make(self.folder)
        first, second = boxes.night_of(self.folder), boxes.night_of(self.folder)
        self.addCleanup(first.quiet.set)
        looked = second.in_the_way

        def meanwhile(seen):  # the first night begins after the second has looked at both boxes
            if first.id is None:
                self.assertEqual(first.begun("trial"), 0)
                self.assertEqual([one.do("take") for one in first.boxes], [{"taken": False}] * 2)
                self.before = self.of()
            return looked(seen)

        second.in_the_way = meanwhile
        code, said = quietly(lambda: second.begun("trial"))
        self.assertEqual(code, 1, said)
        self.assertEqual(self.of(), self.before)

    def test_a_refused_start_gives_back_what_it_took(self):
        boxes.make(self.folder)
        made = boxes.night_of(self.folder)
        begin = made.begin

        def one(at):
            if at.half:
                boxes.until(lambda: (self.folder / "front/work/hold.json").exists(), 20)
                raise night.Broken("the back box cannot begin")
            return begin(at)

        made.begin = one
        code, said = quietly(lambda: made.begun("all"))
        self.assertEqual(code, 1, said)
        self.assertEqual([left_on(self.folder / name) for name in judge.BOXES], [[], []])
        self.assertFalse((self.folder / "front/work").exists())


class Owned(Folder):
    """#4160: the way back ends what is proved to be the night's, and nothing else."""

    def begun(self, setup=False):
        """A box that a night has, with a setup or without, and its paths. No guard looks at it."""
        kit = boxes.make(self.folder)
        paths, self.work, advisor = kit["back"]["paths"], self.folder / "back/work", kit["back"]["advisor"]
        os.environ["PAIR_BOX"] = str(self.folder / "back")
        self.addCleanup(os.environ.pop, "PAIR_BOX", None)
        with mock.patch.object(box, "arm"):
            box.begin(self.work, "one", "kit", paths, advisor, 300, 12000, 0.1, 480, "pass")
        if setup:
            (self.folder / "front/machine/pair").mkdir(parents=True)
            (self.folder / "front/machine/pair/offer.json").write_text("{}")
            self.assertFalse(box.lock(paths["lock"], "kit", "one")["taken"])
            box.turn(paths["settings"], self.work, True)
            self.assertEqual(box.set_up(self.work, "one", [*advisor, "setup", "--half", "1", "--peer", "front"], 20)["exit"], 0)
        return paths

    def another(self, paths):
        """A run of the same program that somebody else has started on the box."""
        made = subprocess.Popen([paths["engine"], "300"], start_new_session=True)
        self.addCleanup(made.wait)
        self.addCleanup(made.kill)
        return made

    def service(self):
        return json.loads((self.folder / "back/service.json").read_text())["process"]

    def test_a_program_of_the_next_lane_goes_on(self):
        paths = self.begun()
        box.lock(paths["lock"], "another lane", "two")
        other = self.another(paths)
        got = box.bring_back(self.work, "one", "test")
        self.assertIsNone(other.poll(), got)
        self.assertEqual((got["state"], got["left"], got["strangers"]), ("returned", ["programs"], [other.pid]))
        self.assertEqual(box.text_of(Path(paths["lock"], "night.txt")), "two")
        self.assertFalse(got["unlocked"])

    def test_the_nights_own_program_is_ended_and_the_other_lanes_goes_on(self):
        for fault in ("", "a stop that fails", "a removal that fails twice"):
            with self.subTest(fault):
                paths = self.begun(setup=True)
                (self.folder / "back/fault").write_text(fault)
                own = self.service()
                self.assertEqual(boxes.born(own[0]), own)
                box.unlock(paths["lock"], "kit", "one")
                box.lock(paths["lock"], "another lane", "two")
                other = self.another(paths)
                for _ in range(4):
                    got = box.bring_back(self.work, "one", "test")
                    if got["state"] == "returned":
                        break
                self.assertIsNone(boxes.born(own[0]), got)
                self.assertIsNone(other.poll(), got)
                self.assertEqual((got["state"], got["left"], got["strangers"]), ("returned", ["programs"], [other.pid]))
                self.assertFalse((self.folder / "back/machine").exists())
                self.folder = self.folder / "n"

    def test_a_program_that_nobody_can_prove_keeps_the_nights_lock(self):
        paths = self.begun(setup=True)
        other = self.another(paths)
        with mock.patch.object(box, "ENDED_S", 1):
            got = box.bring_back(self.work, "one", "test")
        self.assertIsNone(other.poll(), got)
        self.assertEqual((got["state"], got["left"]), ("returning", ["programs"]))
        self.assertTrue(Path(paths["lock"]).exists())
        other.kill()
        other.wait()
        got = box.bring_back(self.work, "one", "test")
        self.assertEqual((got["state"], got["left"]), ("returned", []))
        self.assertFalse(Path(paths["lock"]).exists())

    def test_the_setup_of_another_lane_is_not_removed(self):
        paths = self.begun(setup=True)
        advisor = [sys.executable, str(HERE / "pair_boxes.py"), "admin", str(self.folder / "back")]
        box.unlock(paths["lock"], "kit", "one")
        subprocess.run([*advisor, "remove"], check=True, capture_output=True)
        subprocess.run([*advisor, "setup", "--half", "1", "--peer", "front"], check=True, capture_output=True)
        theirs, asked = self.service(), (self.folder / "back/asked.log").read_text()
        for words in (["stop"], ["remove"], ["start"]):
            with self.assertRaises(box.Refused):
                box.advise(self.work, "one", [*advisor, *words], 20)
        got = box.bring_back(self.work, "one", "test")
        self.assertEqual(boxes.born(theirs[0]), theirs, got)
        self.assertEqual((self.folder / "back/asked.log").read_text(), asked)
        self.assertEqual((got["state"], got["setup"]), ("returned", "another's"))
        self.assertIn("system", got["left"])

    def test_a_setup_that_was_cut_off_is_the_nights_as_long_as_its_lock_is(self):
        for ours in (True, False):
            with self.subTest(ours):
                paths = self.begun(setup=True)
                box.save(self.work / "hold.json", {**box.hold_of(self.work), "open": True, "made": []})
                if not ours:
                    shutil.rmtree(paths["lock"])
                got = box.bring_back(self.work, "one", "test")
                self.assertEqual((got["state"], got["setup"]), ("returned", "ours") if ours else ("returning", "unknown"))
                self.assertEqual((self.folder / "back/machine").exists(), not ours)
                self.folder = self.folder / "n"

    def test_the_loss_ends_only_what_the_nights_own_service_runs(self):
        paths = self.begun()
        other = self.another(paths)
        self.assertEqual(box.lose(self.work, "one", paths["engine"])["killed"], 0)
        self.assertIsNone(other.poll())
        other.kill()
        other.wait()
        self.folder = self.folder / "n"
        paths = self.begun(setup=True)
        got = box.lose(self.work, "one", paths["engine"])
        self.assertEqual((got["killed"], got["gone"]), (1, True))
        self.assertIsNone(boxes.born(got["pid"]))

    def test_a_process_that_only_has_the_same_id_goes_on(self):
        paths = self.begun()
        other = self.another(paths)
        pid, since, at = boxes.born(other.pid)
        for n, who in enumerate(([pid, since, at - 1], [pid, since, at + 1], [pid, "another start of the box", at])):
            box.save(self.work / f"child-{n}.json", who)
            box.end_children(self.work)
            self.assertIsNone(other.poll(), who)
        box.save(self.work / "child-9.json", [pid, since, at])
        box.end_children(self.work)
        self.assertIsNotNone(other.wait(5))


class Scheduler:
    """Windows' scheduled tasks by name, and which of its steps fail."""

    def __init__(self, *fails, tasks=()):
        self.fails, self.tasks = set(fails), dict(tasks)

    def __call__(self, text):
        def step(name):
            if name in self.fails:
                raise subprocess.CalledProcessError(1, name, stderr=f"{name} failed")

        if " Register-ScheduledTask" in text:
            step("Register")
            if box.GUARD in self.tasks:
                raise subprocess.CalledProcessError(1, "Register", stderr="it is there already")
            self.tasks[box.GUARD] = text.split("-Argument '")[1].split("'")[0]
        if "Start-ScheduledTask" in text:
            step("Start")
        if "Get-ScheduledTask" in text:
            step("Unregister")
            for name in [name for name, argument in self.tasks.items() if ".Arguments" not in text or f"'{argument}'" in text]:
                del self.tasks[name]
        return ""


class Guard(Folder):
    """#4159: a scheduled task is never left without its program."""

    def begin(self, scheduler):
        kit = boxes.make(self.folder)
        self.paths, self.work = kit["back"]["paths"], self.folder / "back/work"
        seen = box.snapshot(self.paths["state"], self.paths["machine"], self.work, self.paths["settings"])
        for name, value in {"WINDOWS": True, "powershell": scheduler, "snapshot": lambda *_: seen, "msvcrt": mock.Mock(), "running": lambda _: [],
                            "registered": lambda _: None, "boot": lambda: ""}.items():  # fmt: skip
            patch = mock.patch.object(box, name, value, create=True)
            patch.start()
            self.addCleanup(patch.stop)
        try:
            return box.begin(self.work, "one", "kit", self.paths, ["false"], 300, 12000, 60, 480, "the program")
        except box.Refused as refused:
            return str(refused)

    def test_a_task_that_did_not_start_is_taken_back(self):
        tasks = Scheduler("Start")
        self.assertIn("no guard", self.begin(tasks))
        self.assertEqual((tasks.tasks, self.work.exists()), ({}, False))

    def test_a_task_that_was_not_registered(self):
        tasks = Scheduler("Register")
        self.assertIn("no guard", self.begin(tasks))
        self.assertEqual((tasks.tasks, self.work.exists()), ({}, False))

    def test_a_task_of_somebody_else_stays(self):
        theirs = {box.GUARD: '"C:\\other\\box.py" tick "C:\\other"'}
        tasks = Scheduler(tasks=theirs)
        self.assertIn("no guard", self.begin(tasks))
        self.assertEqual((tasks.tasks, self.work.exists()), (theirs, False))

    def test_a_task_that_cannot_be_taken_back_keeps_its_program(self):
        tasks = Scheduler("Start", "Unregister")
        said = self.begin(tasks)
        self.assertIn(f"the scheduled task {box.GUARD} may still be there", said)
        self.assertEqual(list(tasks.tasks), [box.GUARD])
        self.assertTrue((self.work / "box.py").exists())
        self.assertEqual(box.hold_of(self.work)["state"], "returning")  # so its next look ends the night
        with self.assertRaises(box.Refused):
            box.bring_back(self.work, "one", "test")
        with self.assertRaises(box.Refused):
            box.clean(self.work, "one")
        self.assertTrue((self.work / "box.py").exists())
        tasks.fails.clear()
        self.assertEqual(box.bring_back(self.work, "one", "test")["state"], "returned")
        self.assertFalse(box.clean(self.work, "one")["there"])
        self.assertEqual(tasks.tasks, {})


class Outcome(Folder):
    """#4031: what became of a block's work and of its locks is a record, and the judge reads it."""

    def judged(self, work=lambda: None, release=lambda one: None, before=lambda: None):
        """The verdict on a good night whose removal block did `work`, with its locks changed by `release` before they are given back."""
        boxes.make(self.folder)
        made = boxes.night_of(self.folder)
        self.addCleanup(made.quiet.set)
        self.assertEqual(quietly(lambda: made.begun("all"))[0], 0)
        for name, record in good().items():
            made.keep(name, record)

        def remove():
            work()
            for one in judge.BOXES:
                release(self.folder / one / "lanes/box")

        made.remove = remove
        before()
        code, _ = quietly(lambda: made.block("remove"))
        verdict, said = quietly(lambda: judge.main(made.records))
        return code, verdict, said

    def test_a_block_that_gave_its_locks_back(self):
        code, verdict, said = self.judged()
        self.assertEqual((code, verdict), (0, 0), said)

    def test_a_lock_that_was_not_given_back_fails_the_night(self):
        code, verdict, said = self.judged(release=lambda lock: (lock / "night.txt").write_text("another"))
        self.assertEqual((code, verdict), (1, 1), said)
        self.assertIn("FAIL blocks: remove: no lock was given back on front and back", said)

    def test_a_box_that_another_job_took_in_the_pause_does_not_spoil_the_night(self):
        lock = self.folder / "back/lanes/box"

        def before():
            lock.mkdir()
            (lock / "label.txt").write_text("another job")

        code, verdict, said = self.judged(before=before)
        self.assertEqual((code, verdict), (0, 0), said)
        self.assertEqual((lock / "label.txt").read_text(), "another job")

    def test_work_that_broke_off_fails_the_night(self):
        def broken():
            raise night.Broken("the removal stopped")

        code, verdict, said = self.judged(broken)
        self.assertEqual((code, verdict), (1, 1), said)
        self.assertIn("FAIL blocks: remove: broken off: Broken the removal stopped", said)


if __name__ == "__main__":
    unittest.main(verbosity=2)
