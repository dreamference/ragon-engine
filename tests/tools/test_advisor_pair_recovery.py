"""The advisor pair's night on two small stand-in boxes (pair_boxes.py): what must not start, and that each box comes back.

The cuts are made at five places of a night: the controlling host is killed, the connection to a box is lost, a box restarts,
and the night's time is up. After each, both boxes must be as before within the time that the kit names, and nobody helps.
"""

import contextlib
import io
import json
import os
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

RETURN_S = boxes.FAST["return_s"]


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
        settings, work = self.switched(b"[server]\n")
        settings.write_bytes(settings.read_bytes()[:12])
        self.assertFalse(box.restore(settings, work)["foreign"])
        self.assertEqual(settings.read_bytes(), b"[server]\n")

    def test_the_lock_of_somebody_else_is_never_given_back(self):
        path = self.folder / "lock"
        self.assertFalse(box.lock(path, "kit", "one")["taken"])
        self.assertTrue(box.lock(path, "kit", "two")["taken"])
        for label, name in (("other", "one"), ("kit", "two"), ("kit", None)):
            self.assertFalse(box.unlock(path, label, name)["released"])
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
        with mock.patch.object(box, "WINDOWS", new=True), mock.patch.object(box, "powershell", return_value="12 C:\\a\\e.exe\n13"):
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


def cut_night(root, place, cut):
    """One night with one cut. What is left on each box when they say that they are back, and how long that took."""
    hang, there = PLACES[place]
    boxes.make(root)
    if hang:
        (root / hang[0] / "fault").write_text(hang[1])
    host = controller(root)
    said = {"reached": boxes.until(lambda: there(root), 60)}
    began, hit = time.monotonic(), hang[0] if hang else "front"
    boxes.cut_off(root, cut, host, hit)
    said["back"] = boxes.until(lambda: boxes.home(root), RETURN_S)
    said["seconds"] = round(time.monotonic() - began, 1)
    said["left"] = {name: left_on(root / name) for name in judge.BOXES}
    (root / hit / "cut").unlink(missing_ok=True)
    said["exit"] = host.wait(3 * RETURN_S)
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
        return work, box.load(next(work.glob("child-*.json")))["pid"]

    def test_a_command_ends_when_the_box_is_no_longer_the_nights(self):
        work, pid = self.running()
        with box.alone(work):
            box.save(work / "hold.json", {**box.hold_of(work), "state": "stuck"})  # in this state the guard does nothing
        self.assertTrue(boxes.until(lambda: box.began(pid) is None, 5))

    def test_a_command_whose_asking_process_was_killed_is_ended_too(self):
        work, pid = self.running()
        asking = int(Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()[1])
        os.kill(asking, signal.SIGKILL)
        self.assertIsNotNone(box.began(pid))
        self.assertEqual(box.bring_back(work, box.hold_of(work)["night"], "test")["state"], "returned")
        self.assertTrue(boxes.until(lambda: box.began(pid) is None, 5))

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

    def test_the_lock_of_a_program_that_ended_before_its_night(self):
        boxes.make(self.folder)
        box.lock(self.folder / "front/lanes/box", "stand-in")
        box.lock(self.folder / "back/lanes/box", "another-run")
        self.assertEqual(quietly(boxes.night_of(self.folder).bring)[0], 0)
        self.assertEqual([(self.folder / name / "lanes/box").exists() for name in judge.BOXES], [False, True])


if __name__ == "__main__":
    unittest.main(verbosity=2)
